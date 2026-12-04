"""本机统一盲测。等待 B3，冻结七份身份后独立生成，逐题落盘支持断点续跑。"""
import argparse
import ctypes
import gc
import hashlib
import importlib.metadata as metadata
import json
import msvcrt
import os
import platform
import sqlite3
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from evaluator import evaluate_batch
from scripts.prepare_seven_models import (
    BASE, DATA, DOWNLOADS, E5, REPO, SHARD, V3, WORK, digest, prepare_b3, prepare_known, put, require,
)
from scripts.verify_final_test import verify_final_volume


ARMS = ("A1", "A2", "A3", "B1", "B2", "B3", "C")
ISO = DATA / "test-private/test_isolated"
TRUST = REPO / "experiments/v030_final_test_trusted.sha256"
PROMPT_SHA = "4b560943d49e4b7483e29e991bb23faaaf0689980c78221ffbc147889619836e"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def status(stage, **values):
    payload = {"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), **values}
    with tempfile.NamedTemporaryFile(dir=WORK, delete=False) as f:
        f.write(encoded(payload))
    os.replace(f.name, WORK / "status.json")
    print(stage, values, flush=True)


def freeze_config():
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "本机 CUDA BF16 环境不可用")
    require(digest(WORK / "system_prompt.txt") == PROMPT_SHA, "系统提示摘要不符")
    files = sorted((REPO / "evaluator").glob("*.py")) + [
        REPO / "schemas/response.schema.json", Path(__file__), REPO / "scripts/verify_final_test.py",
        REPO / "scripts/prepare_seven_models.py", REPO / "data_engineering/production_pipeline.py",
    ]
    return {
        "arms": list(ARMS), "batch_size": 1, "seed": 42, "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "python": platform.python_version(), "platform": platform.platform(),
        "attention": "sdpa", "adapter_mode": "unmerged_bfloat16", "padding_side": "left",
        "enable_thinking": False, "do_sample": False, "num_beams": 1,
        "max_new_tokens": 512, "eos_token_id": [248046, 248044], "pad_token_id": 248044,
        "use_cache": True, "prompt_sha256": PROMPT_SHA, "trusted_test_lock": TRUST.read_text().strip(),
        "packages": {n:metadata.version(n) for n in ["torch","transformers","peft","safetensors","accelerate","jsonschema"]},
        "scoring_and_runner": {p.resolve().relative_to(REPO).as_posix(): digest(p) for p in files},
    }


def weights():
    official = json.loads((WORK / "official_files.json").read_bytes())
    models = {}
    for name, expected in (("C", BASE), ("A2", V3), ("A3", E5)):
        for filename, sha in official.items():
            require(digest(WORK / name / filename) == (expected if filename == SHARD else sha),
                    f"{name} 的 {filename} 校验失败")
        models[name] = expected
    models["A1"] = BASE
    for name in ("B1","B2","B3"):
        models[name] = {n:digest(WORK / name / n) for n in ("adapter_model.safetensors","adapter_config.json")}
    return models


def load_model(name):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    torch.manual_seed(42)
    folder = WORK / (name if name in ("A2","A3") else "C")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        folder, dtype=torch.bfloat16, device_map={"":"cuda:0"}, attn_implementation="sdpa", local_files_only=True)
    if name.startswith("B"):
        model = PeftModel.from_pretrained(model, WORK / name, is_trainable=False,
                                          local_files_only=True, autocast_adapter_dtype=False)
        # 三份适配器加载在独立基座上，统一以 BF16 推理；不改写已冻结的权重文件。
        for key, parameter in model.named_parameters():
            if "lora_" in key:
                parameter.data = parameter.data.to(dtype=torch.bfloat16)
    return tok, model.eval()


def predict(tok, model, system, question, limit):
    import torch
    prompt = tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":question}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        seq = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=limit,
                             use_cache=True, eos_token_id=[248046,248044], pad_token_id=248044)
    ids = seq[0,inputs["input_ids"].shape[1]:].tolist()
    stop = next((i for i, token in enumerate(ids) if token in (248046,248044)), len(ids))
    return tok.decode(ids[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False), (
        "stop" if stop < len(ids) else "length")


def probe(name):
    tok, model = load_model(name)
    # 仅用自拟探针验证原生分词、模型重载与 GPU 推理，不读取正式卷。
    start = time.monotonic()
    predict(tok, model, (WORK / "system_prompt.txt").read_bytes().decode(), "打开客厅的灯。", 16)
    print(f"{name} 自拟探针通过，生成阶段 {time.monotonic()-start:.2f} 秒", flush=True)


def record_model(name, rows, db, system):
    import torch
    done = {row[0] for row in db.execute("SELECT idx FROM predictions WHERE arm=?", (name,))}
    if len(done) == len(rows):
        return
    tok, model = load_model(name)
    status("推理中", model=name, completed=len(done), total=len(rows))
    for i, row in enumerate(rows):
        if i in done:
            continue
        started = time.perf_counter()
        output, finish = predict(tok, model, system, row["user_text"], 512)
        elapsed = time.perf_counter() - started
        with db:
            db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?)", (name,i,row["skeleton_id"],output,finish,elapsed))
        if (i+1) % 10 == 0 or i == 0:
            status("推理中", model=name, completed=i+1, total=len(rows))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def score_all(rows, db):
    report = {}
    for arm in ARMS:
        outputs = list(db.execute("SELECT idx,sid,raw,finish FROM predictions WHERE arm=? ORDER BY idx", (arm,)))
        require(len(outputs) == len(rows), "逐题结果尚未齐全")
        samples = []
        for i, (idx, sid, raw, finish) in enumerate(outputs):
            require(idx == i and sid == rows[i]["skeleton_id"], "逐题结果顺序不符")
            samples.append({"raw_output":raw,"reference":rows[i]["canonical_reference"],"finish_reason":finish})
        _, total = evaluate_batch(samples, strict_audit=True)
        seconds = db.execute("SELECT SUM(seconds) FROM predictions WHERE arm=?", (arm,)).fetchone()[0]
        report[arm] = {"total": total.to_dict(), "generation_seconds": seconds}
        for key in ("category","data_source"):
            counts = {}
            for val in sorted({row[key] for row in rows}):
                _, group = evaluate_batch([s for s,r in zip(samples,rows) if r[key]==val], strict_audit=True)
                counts[val] = {"count":group.total_samples,"correct":group.correct_count,"tsr":group.task_success_rate}
            report[arm][key] = counts
    put(WORK / "aggregate.json", encoded(report))


def run():
    prepare_known()
    config = freeze_config()
    put(WORK / "config.lock.json", encoded(config))
    # 只在任务存活期间请求系统保持唤醒，显示器可照常熄灭。
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    while True:
        candidates = sorted(DOWNLOADS.glob("B3-seed2026-final*.zip"))
        ready = False
        for candidate in candidates:
            try:
                prepare_b3(candidate)
            except (zipfile.BadZipFile, PermissionError):
                continue
            ready = True
            break
        if ready:
            break
        status("等待 B3 冻结包", models=7)
        time.sleep(30)
    ledger = {"config_sha256":digest(WORK / "config.lock.json"),"weights":weights(),
              "b3_receipt_sha256":digest(WORK / "B3-evidence/run_summary.json")}
    put(WORK / "models.lock.json", encoded(ledger))
    authorize = ["powershell","-NoProfile","-File",str(REPO / "watch_test_reads.ps1"),"-Mode","Allow",
                 "-ReaderPid",str(os.getpid()),"-Minutes","60","-Reason","正式七模型匿名推理，仅汇总出区"]
    subprocess.run(authorize,check=True)
    lock = verify_final_volume(ISO, TRUST)
    rows = [json.loads(line) for line in (ISO / "test_candidates.jsonl").read_bytes().splitlines()]
    require(len(rows) == len({r["skeleton_id"] for r in rows}) == lock.sample_count == 1000, "正式卷编号异常")
    system = (WORK / "system_prompt.txt").read_bytes().decode()
    results = ISO / "formal-seven-v030"
    results.mkdir(exist_ok=True)
    with sqlite3.connect(results / "private_predictions.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, stamp TEXT NOT NULL)")
        stamp = digest(WORK / "models.lock.json")
        with db:
            db.execute("INSERT OR IGNORE INTO identity VALUES (1,?)",(stamp,))
        require(db.execute("SELECT stamp FROM identity WHERE id=1").fetchone()==(stamp,), "续跑配置或权重不同")
        db.execute("CREATE TABLE IF NOT EXISTS predictions (arm TEXT, idx INTEGER, sid TEXT, raw TEXT, finish TEXT, seconds REAL, PRIMARY KEY(arm,idx))")
        for arm in ARMS:
            record_model(arm,rows,db,system)
        score_all(rows,db)
    status("已完成", models=7, answers=7000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=ARMS)
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
    else:
        with (WORK / "worker.guard").open("a+b") as guard:
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                run()
            except Exception as exc:
                # 外部日志禁止带出样本原文，错误位置与异常类别足以定位代码。
                import traceback
                trace = traceback.extract_tb(exc.__traceback__)[-1]
                status("已中止", error=type(exc).__name__, location=f"{Path(trace.filename).name}:{trace.lineno}")
                raise SystemExit(1)
