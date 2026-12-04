"""在隔离环境核对实产候选，只向生成端返回训练侧的待补编号。"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.deepseek_teacher import DEEPSEEK_DATA_SOURCE, check_explicit_values
from data_engineering.generate_allocated_teacher import _rows
from data_engineering.models import SemanticSkeleton
from data_engineering.production_pipeline import (
    _read_hashed_records, _serialize_records_jsonl, finalize_train_val_splits,
    find_near_duplicate_pairs, hash_surface_core_text, verify_manifest_trusted_hash,
)


def reconcile(
    allocation: Path, plan_dir: Path, plan_sha256: str, lock_path: Path, lock_sha256: str,
    runs: list[Path], output: Path, final_root: Path,
) -> dict:
    """保留原始生产日志；一条骨架只选一条合格候选，全部到齐后交给正式导出入口。"""
    if output.exists():
        raise FileExistsError("本轮筛查目录已存在，请使用新的轮次目录")
    plan_bytes = (plan_dir / "train_val_plan_manifest.json").read_bytes()
    plan = json.loads(plan_bytes)
    meta = json.loads((allocation / "allocation.json").read_bytes())
    if hashlib.sha256(plan_bytes).hexdigest() != plan_sha256 or meta["plan_sha256"] != plan_sha256:
        raise ValueError("骨架计划摘要不一致")
    lock = verify_manifest_trusted_hash(lock_path, lock_sha256)
    skeletons = {}
    for split in ("train", "val"):
        for row in _read_hashed_records(plan_dir / f"{split}_skeletons.jsonl", plan[f"{split}_skeletons_sha256"]):
            sk = SemanticSkeleton.from_dict(row)
            if sk.split != split or sk.skeleton_id in skeletons:
                raise ValueError("骨架切分或唯一性异常")
            skeletons[sk.skeleton_id] = sk

    offline = allocation / "offline_candidates.jsonl"
    sources = _read_hashed_records(offline, meta["sha256"][offline.name])
    selected = {}
    for row in sources:
        sid = row["skeleton_id"]
        selected[sid] = CorpusCandidate.from_dict(row, skeleton=skeletons[sid])
    local_ids = set(selected)
    if len(local_ids) != meta["offline_total"]:
        raise ValueError("本地来源数量与分配表不一致")
    rejected = Counter()
    for path in runs:
        for row in _rows(path):
            sid = row["skeleton_id"]
            if sid in local_ids or row["data_source"] != DEEPSEEK_DATA_SOURCE:
                raise ValueError("教师候选与分配来源不一致")
            sk = skeletons[sid]
            candidate = CorpusCandidate.from_dict(row, skeleton=sk)
            try:
                check_explicit_values(sk, candidate.user_text)
            except ValueError:
                rejected["explicit_value"] += 1
                continue
            selected[sid] = candidate

    test_path = lock_path.parent / "test_candidates.jsonl"
    test = [CorpusCandidate.from_dict(row) for row in _read_hashed_records(test_path, lock.candidates_sha256)]
    held_out = {pair["skeleton_id_b"] for pair in find_near_duplicate_pairs(test, list(selected.values()))}
    test_cores = set(lock.test_surface_core_hashes)
    held_out.update(sid for sid, row in selected.items() if hash_surface_core_text(row.user_text) in test_cores)
    for sid in held_out:
        if sid in local_ids:
            raise ValueError("本地来源与隔离分配时的审计结果不符")
        selected.pop(sid)
        rejected["held_out_overlap"] += 1

    # 对齐正式导出的比较顺序。优先保留来源已经固定的模板和 OHF 样本。
    while True:
        splits = {key: [selected[sid] for sid, sk in skeletons.items()
                        if sk.split == key and sid in selected] for key in ("train", "val")}
        conflicts = set()
        # 成对匹配忽略空核心，最终指纹门禁仍要求两个切分的全部核心摘要互斥。
        cores = {split: defaultdict(set) for split in splits}
        for split, rows in splits.items():
            for row in rows:
                cores[split][hash_surface_core_text(row.user_text)].add(row.skeleton_id)
        for core in cores["train"].keys() & cores["val"].keys():
            left, right = cores["train"][core], cores["val"][core]
            if left & local_ids and right & local_ids:
                raise ValueError("本地来源存在跨切分核心指纹重叠，须修正来源分配")
            if right & local_ids or (not left & local_ids and len(left) < len(right)):
                conflicts.update(left)
            else:
                conflicts.update(right)
        for first, second in ((splits["train"], None), (splits["val"], None), (splits["train"], splits["val"])):
            for pair in find_near_duplicate_pairs(first, second):
                a, b = pair["skeleton_id_a"], pair["skeleton_id_b"]
                if a in local_ids and b in local_ids:
                    raise ValueError("本地来源内部出现分配时未发现的近似重复")
                conflicts.add(b if b not in local_ids else a)
        if not conflicts:
            break
        for sid in conflicts:
            selected.pop(sid)
        rejected["train_val_overlap"] += len(conflicts)

    missing = [sid for sid in skeletons if sid not in selected]
    keepers = [selected[sid].to_dict() for sid in skeletons if sid in selected and sid not in local_ids]
    summary = {"teacher_selected": len(keepers), "offline_selected": len(local_ids),
               "missing": len(missing), "rejected": dict(rejected)}
    if len(keepers) + len(missing) != meta["teacher_total"]:
        raise ValueError("教师来源与计划总数不一致")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="teacher-audit-") as tmp:
        stage = Path(tmp) / "selection"
        stage.mkdir()
        (stage / "selected_teacher.jsonl").write_bytes(_serialize_records_jsonl(keepers))
        (stage / "rewrite_ids.json").write_text(json.dumps(missing) + "\n", encoding="utf-8")
        if not missing:
            bundle = finalize_train_val_splits(
                lock_path, trusted_lock_sha256=lock_sha256, skeleton_plan_dir=plan_dir,
                isolated_test_candidates=test_path, candidate_paths=[offline, stage / "selected_teacher.jsonl"],
                output_dir=final_root,
            )
            summary["isolation_passed"] = bundle.isolation_audit["passed"]
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if stage.resolve().parent != Path(tmp).resolve() or output.exists():
            raise FileExistsError("本轮筛查目标无效或已被占用")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allocation", "plan-dir", "test-lock", "output-dir", "final-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--run", required=True, action="append", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconcile(
        args.allocation, args.plan_dir, args.plan_sha256, args.test_lock, args.lock_sha256,
        args.run, args.output_dir, args.final_root,
    ), ensure_ascii=False))
