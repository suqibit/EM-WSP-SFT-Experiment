"""准备 A2 参考 B2 的探索追试材料，控制台只报告汇总。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from data_engineering.models import SemanticSkeleton
from data_engineering.production_pipeline import (
    _HIGH_FREEDOM_NODE_IDS, export_next_proposition_batch, init_external_test_workspace,
    skeleton_semantic_fingerprint,
)
from scripts.verify_final_test import verify_final_volume


REPO = Path(__file__).resolve().parents[1]
DATA = Path("D:/EM-WSP-V030-Data")
OLD = DATA / "test-private/test_isolated"
NEW = OLD / "a2-b2-followup-01"
TRANSFER = Path.home() / "Downloads" / "EM-WSP-A2-followup-01"
RELEASE = DATA / "corpus-v030-regenerated-20261202/release_round_015"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path.read_bytes() == data, "既有材料摘要不匹配")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_zip(path, files):
    from io import BytesIO
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for n, raw in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(n), raw, compress_type=zipfile.ZIP_DEFLATED)
    publish(path, buffer.getvalue())
    return digest(buffer.getvalue())


def main():
    subprocess.run(["powershell", "-NoProfile", "-File", str(REPO/"watch_test_reads.ps1"),
                    "-Mode", "Allow", "-ReaderPid", str(os.getpid()), "-Minutes", "60",
                    "-Reason", "追试原材料机器隔离核验与任务分包，只输出汇总"], check=True)
    old = verify_final_volume(OLD, REPO/"experiments/v030_final_test_trusted.sha256")
    locked = (RELEASE/"training_data_lock.json").read_bytes()
    check(digest(locked)=="3c50a97991b13675c89386540e71ebe5c743c7b5a560739a87f4059d98ddbde7", "旧训练数据锁不符")
    prior = {}
    # 编辑包的唯一数据源是已定版训练文件；保留原字节，旧卷只参与隔离核验。
    train_bytes = (RELEASE/"train_val/train_candidates.jsonl").read_bytes()
    train_lock = json.loads(locked)["splits"]["train"]
    check(digest(train_bytes) == train_lock["candidates_sha256"] and
          len(train_bytes.splitlines()) == train_lock["actual"] == 9892, "原训练文件不匹配")
    train_ids = set()
    for split in ("train", "val", "test"):
        root = OLD if split=="test" else RELEASE/"train_val"
        sk = [SemanticSkeleton.from_dict(json.loads(line)) for line in (root/f"{split}_skeletons.jsonl").read_bytes().splitlines()]
        check(len(sk)==(9892 if split=="train" else 1000), "骨架条数有误")
        ids = {x.skeleton_id for x in sk}
        if split=="train":
            train_ids = {json.loads(line)["skeleton_id"] for line in train_bytes.splitlines()}
            check(len(train_ids)==9892 and train_ids==ids,"训练骨架对应有误")
        else:
            check(train_ids.isdisjoint(ids),"训练与独立材料编号交叉")
        prior[split] = sk
    train_path = NEW/"editor_only"/"A2-training-9892.zip"
    train_sha = write_zip(train_path, {"train_candidates.jsonl":train_bytes})
    with zipfile.ZipFile(train_path) as z:
        check(z.namelist()==["train_candidates.jsonl"] and
              z.read("train_candidates.jsonl")==train_bytes, "编辑包未精确复用原始训练文件")
    seen = prior["train"]+prior["val"]+prior["test"]
    init_external_test_workspace(workspace_dir=NEW, test_seed=int(os.environ["EM_WSP_FOLLOWUP_TEST_SEED"]), pool_samples_per_node=400,
                                 finite_node_cap=8, prior_skeletons=seen)
    path = NEW/"test_isolated/proposition_workspace/shard_plan_private.json"
    raw = path.read_bytes()
    sha = digest(raw)
    check(sha==path.with_suffix(".sha256").read_text().strip(),"计划摘要不符")
    plan = json.loads(raw)
    chosen = [SemanticSkeleton.from_dict(x) for x in plan["skeletons"]]
    fingerprints = {skeleton_semantic_fingerprint(x) for x in chosen}
    high = {skeleton_semantic_fingerprint(x) for x in chosen if x.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS}
    check(len({x.skeleton_id for x in chosen})==1000,"新卷骨架数量错误")
    check(not ({x.skeleton_id for x in chosen} & {x.skeleton_id for x in seen}),"骨架编号重复")
    check(not (set(plan["holdout_combo_groups"]) & {x.combo_group for x in seen}), "留出组合泄漏")
    overlaps = {}
    for label,pool in (("train",prior["train"]),("val",prior["val"]),("archived_test",prior["test"])):
        other={skeleton_semantic_fingerprint(x) for x in pool}
        check(not high & other,"高自由度语义泄漏")
        overlaps[label]=len(fingerprints & other)/min(len(fingerprints),len(other))
        check(overlaps[label]<=0.35,"语义重叠率超过原上限")
    packages = {}
    for source in ("astra","carbon"):
        files = {"TASK_SPEC.md":(REPO/"TASK_SPEC.md").read_bytes()}
        files["START_HERE.md"] = (f"你是本次独立 {source} 命题方。按 TASK_SPEC 和各批次说明，独立为所有 500 个骨架编写自然中文用户指令。"
            "保留缺省与歧义，不泄漏内部标签。逐批保存10条到同名 *_import.jsonl，打包为 ZIP。"
            "请在隔离会话完成，不输出题目、答案、样例或可还原片段，只报告总数、问题计数和文件链接。"
            "不要用模板、规则程序或其他模型代写文本。程序可用于计数、组装和机械校验。").encode()
        for batch in plan["batches"]:
            if batch["source"]!=source:
                continue
            item = export_next_proposition_batch(NEW,source=source,batch_id=batch["batch_id"],trusted_plan_sha256=sha)
            for k in ("tasks_path","prompt_path"):
                part=Path(item[k])
                files["batches/"+part.name]=part.read_bytes()
        packages[source]=write_zip(TRANSFER/f"{source}_batch.zip",files)
    receipt={"test_seed":int(os.environ["EM_WSP_FOLLOWUP_TEST_SEED"]),"target":1000,"batches":len(plan["batches"]),"training_count":9892,
             "training_file_sha256":digest(train_bytes),"former_test_rows_in_training":0,
             "train_archive_sha256":train_sha,"plan_sha256":sha,"author_packages":packages,
             "holdout_count":len(plan["holdout_combo_groups"]),"semantic_overlap":overlaps}
    publish(NEW/"generation_receipt_train9892.json",encode(receipt)+b"\n")
    print(json.dumps(receipt))


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        import traceback
        f=traceback.extract_tb(error.__traceback__)[-1]
        raise SystemExit(f"准备失败：{type(error).__name__}，{Path(f.filename).name} 第 {f.lineno} 行") from None
