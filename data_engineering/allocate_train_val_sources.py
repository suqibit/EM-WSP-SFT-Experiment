"""在隔离环境为锁定骨架选择模板、OHF 或教师来源，并导出生产输入。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.models import SemanticSkeleton
from data_engineering.ohf_voice import OHF_SOURCE, generate_ohf_comparison
from data_engineering.production_pipeline import (
    PROTOCOL_VERSION, PublicLeakageGuardManifest, _NearDupIndex, _read_hashed_records,
    _serialize_records_jsonl, find_near_duplicate_pairs, hash_surface_core_text, verify_manifest_trusted_hash,
)


def _node_order(rows: list[SemanticSkeleton], seed: int) -> list[SemanticSkeleton]:
    """逐节点轮取，把有限的非重复表达分散到不同题型。"""
    rng = random.Random(seed)
    buckets: dict[str, list[SemanticSkeleton]] = defaultdict(list)
    for row in rows:
        buckets[row.taxonomy_node_id].append(row)
    groups = list(buckets.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    ordered = []
    while groups:
        for group in groups:
            ordered.append(group.pop())
        groups = [group for group in groups if group]
    return ordered


def allocate_sources(
    plan_dir: Path, plan_sha256: str, lock_path: Path, lock_sha256: str,
    output_dir: Path, *, seed: int = 42,
) -> dict:
    """保留实际可用的独立本地候选，其余骨架交给教师生成。"""
    manifest_bytes = (plan_dir / "train_val_plan_manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != plan_sha256:
        raise ValueError("训练与验证骨架计划摘要不一致")
    plan = json.loads(manifest_bytes)
    lock = verify_manifest_trusted_hash(lock_path, lock_sha256)
    guard_bytes = (plan_dir / "public_leakage_guard.json").read_bytes()
    guard = PublicLeakageGuardManifest.from_dict(json.loads(guard_bytes))
    if plan["protocol_version"] != PROTOCOL_VERSION or guard != lock.to_public_guard() or guard.guard_sha256 != plan["public_guard_sha256"]:
        raise ValueError("计划的协议版本或公开防泄漏清单不匹配")
    if output_dir.exists():
        raise FileExistsError("来源分配目录已经存在")

    splits = {}
    for split in ("train", "val"):
        raw = _read_hashed_records(plan_dir / f"{split}_skeletons.jsonl", plan[f"{split}_skeletons_sha256"])
        rows = [SemanticSkeleton.from_dict(row) for row in raw]
        if Counter(row.category for row in rows) != plan[f"{split}_quotas"] or any(row.split != split for row in rows):
            raise ValueError("骨架切分或配额与计划不一致")
        splits[split] = rows
    all_rows = [*splits["val"], *splits["train"]]
    if len({row.skeleton_id for row in all_rows}) != len(all_rows):
        raise ValueError("训练与验证计划含重复骨架")
    comparisons = generate_ohf_comparison(all_rows, seed=seed, allow_formal_splits=True)
    if comparisons.baseline_gaps:
        raise ValueError("模板渲染存在缺口")
    options: dict[str, dict[str, list[CorpusCandidate]]] = {
        OHF_SOURCE: defaultdict(list), "python_template": defaultdict(list),
    }
    for candidate in comparisons.with_ohf:
        if candidate.data_source == OHF_SOURCE:
            options[OHF_SOURCE][candidate.skeleton_id].append(candidate)
    for candidate in comparisons.baseline:
        options["python_template"][candidate.skeleton_id].append(candidate)

    test = [CorpusCandidate.from_dict(row) for row in _read_hashed_records(
        lock_path.parent / "test_candidates.jsonl", lock.candidates_sha256,
    )]
    index = _NearDupIndex()
    for candidate in test:
        index.add(candidate)
    # 跨切分指纹审计也比较空核心；纯问候语在去掉礼貌词后可能完全相同。
    core_by_split = {"train": set(), "val": set()}
    test_cores = set(lock.test_surface_core_hashes)
    selected: dict[str, CorpusCandidate] = {}
    for source, percent in ((OHF_SOURCE, 10), ("python_template", 8)):
        for split in ("val", "train"):
            target = round(len(splits[split]) * percent / 100)
            chosen = 0
            for skeleton in _node_order(splits[split], seed):
                if chosen >= target:
                    break
                if skeleton.skeleton_id in selected:
                    continue
                for candidate in options[source].get(skeleton.skeleton_id, ()):
                    core = hash_surface_core_text(candidate.user_text)
                    if core in test_cores or core in core_by_split["train" if split == "val" else "val"]:
                        continue
                    if not index.matches(candidate)[0]:
                        selected[skeleton.skeleton_id] = candidate
                        core_by_split[split].add(core)
                        index.add(candidate)
                        chosen += 1
                        break

    # 最终审计按测试、训练、验证的方向比较，再核对一次比对顺序。
    train = [selected[row.skeleton_id] for row in splits["train"] if row.skeleton_id in selected]
    val = [selected[row.skeleton_id] for row in splits["val"] if row.skeleton_id in selected]
    for first, second in ((test, train), (test, val), (train, val), (train, None), (val, None)):
        for pair in find_near_duplicate_pairs(first, second):
            selected.pop(pair["skeleton_id_b"], None)
    local = [selected[row.skeleton_id] for row in all_rows if row.skeleton_id in selected]
    teacher = [row for row in all_rows if row.skeleton_id not in selected]
    random.Random(seed).shuffle(teacher)
    if len(local) + len(teacher) != len(all_rows):
        raise ValueError("来源分配与骨架计划数量不一致")
    counts = {}
    for split, rows in splits.items():
        distribution = Counter(selected[row.skeleton_id].data_source if row.skeleton_id in selected
                               else "deepseek_v4_1_flash" for row in rows)
        counts[split] = dict(distribution)
    payloads = {
        "offline_candidates.jsonl": _serialize_records_jsonl([row.to_dict() for row in local]),
        "teacher_skeletons.jsonl": _serialize_records_jsonl([row.to_dict() for row in teacher]),
        "public_leakage_guard.json": guard_bytes,
    }
    summary = {
        "protocol_version": PROTOCOL_VERSION, "plan_sha256": plan_sha256, "seed": seed,
        "counts": counts, "teacher_total": len(teacher), "offline_total": len(local),
        "sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
    }
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="source-allocation-", dir=output_dir.parent) as staging:
        stage = Path(staging).resolve()
        if stage.parent != output_dir.parent:
            raise ValueError("临时目录超出来源分配目录")
        publish = stage / "allocation"
        publish.mkdir()
        for name, payload in payloads.items():
            (publish / name).write_bytes(payload)
        (publish / "allocation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if publish.resolve().parent != stage or output_dir.exists():
            raise FileExistsError("来源分配发布目标无效或已经存在")
        publish.rename(output_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--test-lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(allocate_sources(args.plan_dir, args.plan_sha256, args.test_lock,
                                     args.lock_sha256, args.output_dir), ensure_ascii=False, indent=2))
