"""从已核验的新 A2 权重启动三模型盲测；逐题记录只留在隔离目录。"""
import argparse
import ctypes
import gc
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
import subprocess

from evaluator import evaluate_batch
from scripts.prepare_a2_followup import NEW
from scripts.prepare_seven_models import BASE, V3, WORK, REPO, SHARD, digest, put, require
from scripts.run_seven_final import encoded, freeze_config, load_model, predict


LOCK = "79cbeb460c38098c80bd79914a3760769ba969fa9d485a8edbbaa6ffdec19e17"
TEST = "3fee5b6de0cd28b5c280a3c6c925c5418bf127fb296dbb85f438994cdc25cbc8"
OUTPUT = WORK.parent / "a2-followup-three-results"
ARMS = ("original_A2", "new_A2", "B2")


def run(candidate, sha):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    official = json.loads((WORK / "official_files.json").read_bytes())
    require(digest(candidate / SHARD) == sha, "新权重与独立核验摘要不符")
    # 仅从已校验的原版目录取配置和分词器，避免混入候选目录的其他设置。
    staged = OUTPUT / "models" / sha
    staged.mkdir(parents=True, exist_ok=True)
    for name, expected in official.items():
        for arm, weight in (("A2", V3), ("C", BASE)):
            require(digest(WORK / arm / name) == (weight if name == SHARD else expected), "原模型校验失败")
        src = candidate / name if name == SHARD else WORK / "C" / name
        if not (staged / name).exists():
            os.link(src, staged / name)
        require(digest(staged / name) == (sha if name == SHARD else expected), "新候选装载文件校验失败")
    require(set(x.name for x in staged.iterdir()) == set(official), "新候选目录含额外文件")
    for name, expected in (("adapter_config.json","ac7d14a393392fcb2e91a9e13ae002c43c68aebaa0382e3f08f95d12d6905043"),
                           ("adapter_model.safetensors","fe978ac4567aca228c251307b3e90d30820c717bdd75372d8d95d57a5f38fd36")):
        require(digest(WORK / "B2" / name) == expected, "B2 摘要不符")
    config = freeze_config()
    prev = WORK / "config.lock.json"
    require(digest(prev) == "76c1b58d3440ff0c439a047917034f79b8cd545cd2108f6da00075e4d22170b6", "原配置锁不符")
    for k,val in json.loads(prev.read_bytes()).items():
        if k == "scoring_and_runner":
            for path, expected in val.items():
                if path != "data_engineering/production_pipeline.py":
                    require(config[k][path] == expected, "评分器或生成入口已改变")
        else:
            require(config[k] == val, "统一推理环境或参数已改变")
    config.update(arms=list(ARMS), original_A2=V3, new_A2=sha, trusted_test_lock=LOCK,
                  entry_sha256=digest(Path(__file__)), B2_weights=digest(WORK/"B2/adapter_model.safetensors"))
    manifest = OUTPUT / "run.lock.json"
    put(manifest, encoded(config))
    subprocess.run(["powershell","-NoProfile","-File",str(REPO/"watch_test_reads.ps1"),"-Mode","Allow",
                    "-ReaderPid",str(os.getpid()),"-Minutes","5","-Reason","追试三模型正式盲测读取冻结卷"],check=True)
    receipt = NEW / "followup_final.lock.json"
    require(digest(receipt)==LOCK,"追试锁不符")
    lock = json.loads(receipt.read_bytes())
    paper = NEW/"incoming_checks"/lock["submission_sha256"]/"accepted_volume/test_isolated/test_candidates.jsonl"
    data = paper.read_bytes()
    import hashlib
    require(hashlib.sha256(data).hexdigest()==lock["test_sha256"]==TEST and lock["review_pass"]==1000,"试卷校验失败")
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows)==len({r["skeleton_id"] for r in rows})==1000,"试卷分母或标识错误")
    system = (WORK/"system_prompt.txt").read_bytes().decode()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    # 数据库名称绑定运行身份，逐题事务使重启后能接着跑。
    with sqlite3.connect(NEW/("private_predictions_"+digest(manifest)+".sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS responses(arm TEXT, i INTEGER, sid TEXT, answer TEXT, stop TEXT, PRIMARY KEY(arm,i))")
        summary, scores = {}, {}
        for arm in ARMS:
            done = {i for i, in db.execute("SELECT i FROM responses WHERE arm=?",(arm,))}
            if len(done)<1000:
                if arm=="new_A2":
                    torch.manual_seed(42)
                    tok=AutoTokenizer.from_pretrained(staged,local_files_only=True,padding_side="left")
                    model=Qwen3_5ForConditionalGeneration.from_pretrained(staged,dtype=torch.bfloat16,device_map={"":"cuda:0"},
                                attn_implementation="sdpa",local_files_only=True).eval()
                else:
                    tok,model=load_model("A2" if arm=="original_A2" else "B2")
                for i,row in enumerate(rows):
                    if i in done:
                        continue
                    answer,finish=predict(tok,model,system,row["user_text"],512)
                    with db:
                        db.execute("INSERT INTO responses VALUES(?,?,?,?,?)",(arm,i,row["skeleton_id"],answer,finish))
                    if (i+1)%50==0 or i==0:
                        print(arm,i+1,flush=True)
                del tok,model
                gc.collect()
                torch.cuda.empty_cache()
            batch=[]
            for i,sid,answer,finish in db.execute("SELECT i,sid,answer,stop FROM responses WHERE arm=? ORDER BY i",(arm,)):
                require(i==len(batch) and rows[i]["skeleton_id"]==sid,"结果顺序或题号不符")
                batch.append(dict(raw_output=answer,reference=rows[i]["canonical_reference"],finish_reason=finish))
            require(len(batch)==1000,"答卷不全")
            results,total=evaluate_batch(batch,strict_audit=True)
            summary[arm]=total.to_dict()
            scores[arm]=[int(r.is_correct) for r in results]
        summary["paired_new_vs_original"]={
            "new_correct":sum(a>b for a,b in zip(scores["new_A2"],scores["original_A2"])),
            "new_wrong":sum(a<b for a,b in zip(scores["new_A2"],scores["original_A2"]))}
        put(OUTPUT/"aggregate.json",encoded(summary))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verified-model-dir",type=Path,required=True)
    ap.add_argument("--verified-sha256",required=True)
    args=ap.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"worker.guard").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.verified_model_dir,args.verified_sha256)
        except Exception as exc:
            import traceback
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            raise SystemExit(f"盲测中止：{type(exc).__name__}，{Path(frame.filename).name} 第 {frame.lineno} 行。") from None
