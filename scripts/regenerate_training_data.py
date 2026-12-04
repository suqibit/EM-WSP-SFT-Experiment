"""用固定生产材料重建训练和验证集；控制台只报告计数、摘要和运行状态。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
BASE = Path("D:/EM-WSP-V030-Data")
RUN = BASE / "corpus-v030-regenerated-20261202"
MATERIALS = RUN / "materials"
PLAN = BASE / "test-private/train_val_plan"
LOCK = BASE / "test-private/test_isolated/private_test_lock_manifest.json"
PLAN_HASH = "5c4c018c2a72ea341b80e4cc67c719d88febf028c2f172b267497650044ac2e2"
LOCK_HASH = "7f33dba728c5ec2d3bf49d18b0d1285e4bcd4ede1543247f1d71380ab10d4baf"
GENERATION = "ce04f917b04950b1219a94ac11822d711affea71"
OPERATIONS = "744663dd7072ccefedb182241d510ec4e9373954"
ALLOCATION = RUN / "allocation"
FILES = ("teacher_skeletons.jsonl", "offline_candidates.jsonl", "public_leakage_guard.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("已有不同的断点文件")
        return
    with path.open("xb") as stream:
        stream.write(data)


def report(stage, **counts):
    print(json.dumps(dict(stage=stage, **counts), ensure_ascii=False), flush=True)


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], stderr=subprocess.DEVNULL)


def prepare():
    """运行目录只取指定 Git 对象，不导入工作区的未提交代码或任何旧语料。"""
    if digest((PLAN / "train_val_plan_manifest.json").read_bytes()) != PLAN_HASH:
        raise ValueError("骨架计划不匹配")
    RUN.mkdir(exist_ok=True)
    packages = ["data_engineering", "evaluator", "schemas", "prompts", "TASK_SPEC.md", "PROTOCOL.md"]
    archive = git("archive", "--format=zip", GENERATION, "--", *packages)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        files = {x.filename: z.read(x) for x in z.infolist() if not x.is_dir()}
    # 两份后续运维代码只提供来源分配、HTTP/2连接和进程锁。
    # 训练侧调用下方单独载入的原始教师模块；它的提示词和解析器按旧 Git 字节校验。
    files["frozen_teacher.py"] = files["data_engineering/deepseek_teacher.py"]
    for name in ("allocate_train_val_sources.py", "generate_allocated_teacher.py", "deepseek_teacher.py"):
        key = "data_engineering/" + name
        files[key] = git("show", OPERATIONS + ":" + key)
    hashes = {name: digest(buf) for name, buf in sorted(files.items())}
    if not MATERIALS.exists():
        with tempfile.TemporaryDirectory(dir=RUN, prefix="prepare-") as tmp:
            stage = Path(tmp) / "materials"
            stage.mkdir()
            for name, buf in files.items():
                path = (stage / name).resolve()
                if not path.is_relative_to(stage.resolve()):
                    raise ValueError("归档路径异常")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(buf)
            if stage.resolve().parent != Path(tmp).resolve() or MATERIALS.exists():
                raise FileExistsError("运行材料的目标路径异常")
            stage.rename(MATERIALS)
    for name, expected in hashes.items():
        if digest((MATERIALS / name).read_bytes()) != expected:
            raise ValueError("运行材料指纹不符")
    save_once(RUN / "materials_manifest.json", json_bytes({
        "generation_git_commit": GENERATION, "operations_git_commit": OPERATIONS,
        "plan_sha256": PLAN_HASH, "source_files": hashes,
    }))
    report("materials_verified", files=len(hashes), plan_sha256=PLAN_HASH)


def runtime():
    manifest = read_json(RUN / "materials_manifest.json")
    if manifest["generation_git_commit"] != GENERATION or manifest["operations_git_commit"] != OPERATIONS:
        raise ValueError("运行材料版本不一致")
    for name, expected in manifest["source_files"].items():
        path = (MATERIALS / name).resolve()
        if not path.is_relative_to(MATERIALS.resolve()) or digest(path.read_bytes()) != expected:
            raise ValueError("运行材料已变更")
    sys.path.insert(0, str(MATERIALS))


def register_reader():
    grant = subprocess.run([
        "pwsh.exe", "-NoProfile", "-File", str(REPO / "watch_test_reads.ps1"),
        "-Mode", "Allow", "-ReaderPid", str(os.getpid()), "-Minutes", "60",
        "-Reason", "离线程序校验训练验证切分，控制台仅返回计数或摘要",
    ], capture_output=True)
    if grant.returncode:
        raise PermissionError("读取审计登记失败")


def allocation_info():
    meta = read_json(ALLOCATION / "allocation.json")
    if meta["plan_sha256"] != PLAN_HASH:
        raise ValueError("来源分配和计划不符")
    for name in FILES:
        if digest((ALLOCATION / name).read_bytes()) != meta["sha256"][name]:
            raise ValueError("来源分配摘要不符")
    return meta


def allocate():
    from data_engineering.allocate_train_val_sources import allocate_sources

    if not ALLOCATION.exists():
        register_reader()
        allocate_sources(PLAN, PLAN_HASH, LOCK, LOCK_HASH, ALLOCATION, seed=42)
    meta = allocation_info()
    report("allocated", counts=meta["counts"], teacher=meta["teacher_total"], offline=meta["offline_total"])


def round_dir(i):
    return RUN / f"teacher_{i:03d}"


def checkpoint(i):
    return RUN / f"selection_{i:03d}"


def generate(i):
    from data_engineering.candidate_models import CorpusCandidate
    from data_engineering.generate_allocated_teacher import _direct_transport, _worker_lock
    from data_engineering.models import SemanticSkeleton
    from data_engineering.production_pipeline import hash_normalized_text

    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise ValueError("缺少 DeepSeek 凭据")
    allocation_info()
    source = MATERIALS / "frozen_teacher.py"
    spec = importlib.util.spec_from_file_location("frozen_teacher", source)
    teacher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = teacher
    spec.loader.exec_module(teacher)
    directory = round_dir(i)
    done = directory / "round_complete.json"
    with _worker_lock(ALLOCATION / "teacher.lock"), ExitStack() as stack:
        if done.exists():
            report("round_resumed", round=i, **read_json(done))
            return
        rows = list(records(ALLOCATION / "teacher_skeletons.jsonl"))
        refs = [CorpusCandidate.from_dict(r) for r in records(ALLOCATION / "offline_candidates.jsonl")]
        norms, cores, combos, _ = teacher.load_leakage_guard(ALLOCATION / "public_leakage_guard.json")
        if i > 1:
            prev = checkpoint(i - 1)
            needed = set(read_json(prev / "pending_ids.json"))
            rows = [r for r in rows if r["skeleton_id"] in needed]
            if len(rows) != len(needed):
                raise ValueError("续作编号与计划不匹配")
            refs.extend(CorpusCandidate.from_dict(r) for r in records(prev / "accepted_teacher.jsonl"))
            # 仅拦截本次重生成已被机械门禁退回的同一句面，避免反复重复付费。
            known = set()
            for j in range(1, i):
                p = round_dir(j) / "deepseek_candidates.jsonl"
                if p.exists():
                    known.update(hash_normalized_text(r["user_text"]) for r in records(p) if r["skeleton_id"] in needed)
            norms = norms | known
        if not rows or any(r["split"] not in ("train", "val") for r in rows):
            raise ValueError("教师输入切分或数量异常")
        sks = [SemanticSkeleton.from_dict(r) for r in rows]
        cfg = teacher.DeepSeekGenerationConfig(max_workers=1000, max_retries=3 if i == 1 else 5)
        stats = {}
        post = _direct_transport(stack, cfg.max_workers, stats)
        report("api_started", round=i, tasks=len(sks), max_workers=cfg.max_workers)
        result = teacher.generate_deepseek_candidates(
            sks, output_dir=directory, config=cfg, transport=post, show_progress=False,
            forbidden_reference_candidates=refs, forbidden_text_hashes=norms,
            forbidden_surface_core_hashes=cores, forbidden_combo_groups=combos,
        )
        info = dict(tasks=len(sks), accepted=result["completed_total"], failed=result["failed_count"],
                    attempts=result["usage_summary"]["api_calls"], tokens=result["usage_summary"]["total_tokens"],
                    peak_sent=stats["peak_sent"], http_status=dict(stats["responses"]))
        save_once(done, json_bytes(info))
        report("api_completed", round=i, **info)


def isolate(i):
    """仅执行锁内的结构、答案绑定、指纹和近似重复检查；不评价中文表述。"""
    from data_engineering.candidate_models import CorpusCandidate
    from data_engineering.models import SemanticSkeleton
    from data_engineering.production_pipeline import (
        _read_hashed_records, _serialize_records_jsonl, finalize_train_val_splits,
        find_near_duplicate_pairs, hash_surface_core_text, verify_manifest_trusted_hash,
    )

    directory = checkpoint(i)
    if directory.exists():
        report("isolation_resumed", round=i, **read_json(directory / "summary.json"))
        return
    meta = allocation_info()
    register_reader()
    lock = verify_manifest_trusted_hash(LOCK, LOCK_HASH)
    plan = read_json(PLAN / "train_val_plan_manifest.json")
    if digest((PLAN / "train_val_plan_manifest.json").read_bytes()) != PLAN_HASH:
        raise ValueError("骨架计划已变更")
    skeletons = {}
    for split in ("train", "val"):
        for r in _read_hashed_records(PLAN / f"{split}_skeletons.jsonl", plan[f"{split}_skeletons_sha256"]):
            sk = SemanticSkeleton.from_dict(r)
            if sk.skeleton_id in skeletons or sk.split != split:
                raise ValueError("骨架身份或切分不符")
            skeletons[sk.skeleton_id] = sk
    local = ALLOCATION / "offline_candidates.jsonl"
    chosen = {r["skeleton_id"]: CorpusCandidate.from_dict(r, skeleton=skeletons[r["skeleton_id"]])
              for r in records(local)}
    fixed = set(chosen)
    paths = [round_dir(i) / "deepseek_candidates.jsonl"]
    if i > 1:
        paths.insert(0, checkpoint(i - 1) / "accepted_teacher.jsonl")
    for path in paths:
        if path.exists():
            for r in records(path):
                sid = r["skeleton_id"]
                if sid in chosen or r["data_source"] != "deepseek_v4_1_flash":
                    raise ValueError("来源或一对一绑定不符")
                chosen[sid] = CorpusCandidate.from_dict(r, skeleton=skeletons[sid])
    test_path = LOCK.parent / "test_candidates.jsonl"
    held = [CorpusCandidate.from_dict(r) for r in _read_hashed_records(test_path, lock.candidates_sha256)]
    held_cores = set(lock.test_surface_core_hashes)
    remove = {hit["skeleton_id_b"] for hit in find_near_duplicate_pairs(held, list(chosen.values()))}
    remove.update(sid for sid, c in chosen.items() if hash_surface_core_text(c.user_text) in held_cores)
    if fixed & remove:
        raise ValueError("本地来源预检指纹与终检不一致")
    for sid in remove:
        chosen.pop(sid)
    while True:
        parts = {s: [chosen[k] for k, sk in skeletons.items() if sk.split == s and k in chosen]
                 for s in ("train", "val")}
        remove = set()
        cores = {s: defaultdict(set) for s in parts}
        for s, rows in parts.items():
            for c in rows:
                cores[s][hash_surface_core_text(c.user_text)].add(c.skeleton_id)
        for h in cores["train"].keys() & cores["val"].keys():
            a, b = cores["train"][h], cores["val"][h]
            if a & fixed and b & fixed:
                raise ValueError("本地来源核心指纹冲突")
            remove.update(a if b & fixed or (not a & fixed and len(a) < len(b)) else b)
        for a, b in [(parts["train"], None), (parts["val"], None), (parts["train"], parts["val"])]:
            for hit in find_near_duplicate_pairs(a, b):
                x, y = hit["skeleton_id_a"], hit["skeleton_id_b"]
                if x in fixed and y in fixed:
                    raise ValueError("本地来源近似重复")
                remove.add(x if y in fixed else y)
        if not remove:
            break
        for sid in remove:
            chosen.pop(sid)
    missing = [k for k in skeletons if k not in chosen]
    selected = [chosen[k].to_dict() for k in skeletons if k in chosen and k not in fixed]
    if len(selected) + len(missing) != meta["teacher_total"] or len(fixed) != meta["offline_total"]:
        raise ValueError("机械结果不满足来源计数")
    summary = dict(teacher_accepted=len(selected), local_accepted=len(fixed), missing=len(missing))
    with tempfile.TemporaryDirectory(dir=RUN, prefix="verify-") as tmp:
        stage = Path(tmp) / "selection"
        stage.mkdir()
        (stage / "accepted_teacher.jsonl").write_bytes(_serialize_records_jsonl(selected))
        (stage / "pending_ids.json").write_bytes(json_bytes(missing))
        if not missing:
            bundle = finalize_train_val_splits(
                LOCK, trusted_lock_sha256=LOCK_HASH, skeleton_plan_dir=PLAN,
                candidate_paths=[local, stage / "accepted_teacher.jsonl"],
                isolated_test_candidates=test_path, output_dir=RUN,
            )
            summary["isolation_passed"] = bundle.isolation_audit["passed"]
        (stage / "summary.json").write_bytes(json_bytes(summary))
        if stage.resolve().parent != Path(tmp).resolve() or directory.exists():
            raise FileExistsError("发布断点路径异常")
        stage.rename(directory)
    report("isolation", round=i, **summary)


def freeze(i):
    """核对正式文件并封存数据准备阶段的计数与哈希。"""
    if not read_json(checkpoint(i) / "summary.json").get("isolation_passed"):
        raise ValueError("正式隔离核验尚未通过")
    folder = RUN / "train_val"
    manifest_path = folder / "train_val_manifest.json"
    m = read_json(manifest_path)
    audit = m["isolation_audit"]
    if not audit["passed"] or audit["violations"] or any(audit["near_duplicate_pair_counts"].values()):
        raise ValueError("隔离结果不符")
    splits = {}
    seen = set()
    for split, size in (("train", 10000), ("val", 1000)):
        cand = folder / f"{split}_candidates.jsonl"
        sks = folder / f"{split}_skeletons.jsonl"
        if digest(cand.read_bytes()) != m[split]["candidates_sha256"] or digest(sks.read_bytes()) != m[split]["skeletons_sha256"]:
            raise ValueError("导出文件哈希不符")
        nodes, sources, reviews, categories = set(), Counter(), Counter(), Counter()
        for c, sk in zip(records(cand), records(sks), strict=True):
            sid = c["skeleton_id"]
            if sid in seen or sid != sk["skeleton_id"] or c["split"] != split or c["canonical_reference"] != sk["canonical_reference"]:
                raise ValueError("导出的真值绑定不符")
            seen.add(sid)
            nodes.add(c["taxonomy_node_id"])
            sources[c["data_source"]] += 1
            reviews[c["review_meta"]["status"]] += 1
            categories[c["category"]] += 1
        if len(nodes) != 84 or reviews != {"pending_review": size} or len(categories) != 4 or set(categories.values()) != {size // 4}:
            raise ValueError("审核标记、覆盖或配额不符")
        splits[split] = dict(count=size, nodes=len(nodes), sources=sources, review_status=reviews,
                             candidates_sha256=m[split]["candidates_sha256"], skeletons_sha256=m[split]["skeletons_sha256"])
    runs = [read_json(round_dir(j) / "round_complete.json") for j in range(1, i + 1)]
    result = dict(protocol_version=m["protocol_version"], generation_git_commit=GENERATION,
                  operations_git_commit=OPERATIONS, plan_sha256=PLAN_HASH,
                  materials_manifest_sha256=digest((RUN / "materials_manifest.json").read_bytes()),
                  final_manifest_sha256=digest(manifest_path.read_bytes()), splits=splits,
                  near_duplicate_pair_counts=audit["near_duplicate_pair_counts"],
                  surface_core_overlap=audit["surface_core_overlap"],
                  high_freedom_semantic_overlap=audit["high_freedom_semantic_overlap"],
                  rounds=i, api_attempts=sum(r["attempts"] for r in runs),
                  returned_tokens=sum(r["tokens"] for r in runs),
                  note="只执行既有机械契约、配额、真值和去重隔离检查；未做人或 Astra 语义审核。")
    save_once(RUN / "training_data_lock.json", json_bytes(result))
    report("frozen", **result)


def paused():
    """只查看暂停凭证，防止普通运行或单独派发命令意外续作。"""
    marker = RUN / "PAUSED.json"
    if not marker.is_file():
        return False
    record = read_json(marker)
    report("paused", checkpoint=record.get("retained_checkpoint", record.get("latest_completed_checkpoint")))
    return True


def run_to_completion(resume=False):
    """网络进程与私有测试核验进程分开运行，任何阶段都不向控制台传递样本文字。"""
    if not resume and paused():
        return

    def child(stage, number=1):
        environment = os.environ.copy()
        if stage != "generate":
            environment.pop("DEEPSEEK_API_KEY", None)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()),
             stage, "--round", str(number)],
            env=environment,
        )
        if result.returncode:
            raise RuntimeError(f"子进程 {stage} 未完成")

    child("prepare")
    # 整个控制进程持锁，避免两个续作进程同时派发请求或争用发布断点。
    runtime()
    from data_engineering.generate_allocated_teacher import _worker_lock

    with _worker_lock(RUN / "run.lock"):
        marker = RUN / "PAUSED.json"
        if marker.is_file():
            if not resume:
                paused()
                return
            # 显式续作时保留暂停凭证，既有回包仍按原程序的断点规则处理。
            history = RUN / f"pause_history_{digest(marker.read_bytes())}.json"
            if history.exists() or marker.resolve().parent != RUN.resolve():
                raise ValueError("暂停凭证的归档路径异常")
            marker.rename(history)
        child("allocate")
        i = 1
        while True:
            if paused():
                return
            state = checkpoint(i) / "summary.json"
            if not state.exists():
                child("generate", i)
                if paused():
                    return
                child("isolate", i)
            if paused():
                return
            summary = read_json(state)
            if not summary["missing"]:
                child("freeze", i)
                return
            i += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "allocate", "generate", "isolate", "freeze", "run"))
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="负责人明确恢复时，归档暂停凭证并从已有断点续作")
    args = parser.parse_args()
    if args.round < 1:
        parser.error("轮次必须大于零")
    if args.resume and args.stage != "run":
        parser.error("显式续作仅适用于完整运行入口")
    if args.stage == "run":
        run_to_completion(resume=args.resume)
        return
    if args.stage == "prepare":
        prepare()
        return
    if paused():
        return
    runtime()
    if args.stage == "allocate":
        allocate()
    else:
        {"generate": generate, "isolate": isolate, "freeze": freeze}[args.stage](args.round)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # 底层异常可能含候选原文、响应片段或私有编号；诊断屏幕只呈现出错的代码位置。
        report("error", kind=type(error).__name__,
               frames=[(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(error.__traceback__)[-4:]])
        raise SystemExit(1)
