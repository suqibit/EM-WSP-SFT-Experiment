"""从定版验证集导出隔离的 WSP 开发反馈题与冻结后选点题。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


SOURCE_SHA256 = "a8ec7a8b0b29d8bf7d4a69448087d6a6aa32e4b82c3824fa8a04edcf15ebd9a0"
CATEGORIES = ("basic", "domain_composition", "nl_generalization", "robustness")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(source, destination):
    raw = source.read_bytes()
    if digest(raw) != SOURCE_SHA256:
        raise ValueError("定版验证文件的摘要不一致")
    lines = raw.splitlines(keepends=True)
    if len(lines) != 1000:
        raise ValueError("定版验证集条数不一致")
    rows = [json.loads(line) for line in lines]
    if Counter(r["category"] for r in rows) != {c: 250 for c in CATEGORIES}:
        raise ValueError("定版验证集类别与清单不一致")
    if any(r["split"] != "val" for r in rows) or len({r["skeleton_id"] for r in rows}) != 1000:
        raise ValueError("验证切分或样本标识不一致")

    # 原轮使用 NumPy 的默认随机生成器选 32 条，保留既有集合和顺序。
    selection = sorted(np.random.default_rng(42).choice(1000, size=32, replace=False).tolist())
    held = set(selection)
    feedback = []
    for category in CATEGORIES:
        available = [i for i, r in enumerate(rows) if i not in held and r["category"] == category]
        # 按带固定前缀的标识摘要排序，不根据输出文字、分数或以往结果挑题。
        available.sort(key=lambda i: digest(("wsp-feedback-v1/" + rows[i]["skeleton_id"]).encode()))
        feedback.extend(available[:17])
    feedback.sort()
    if len(set(feedback) | held) != 100 or set(feedback) & held:
        raise ValueError("两个集合的大小或交集异常")
    normalize = lambda s: " ".join(s.split()).casefold()
    if {normalize(rows[i]["user_text"]) for i in feedback} & {normalize(rows[i]["user_text"]) for i in selection}:
        raise ValueError("反馈题和选点题存在相同文本")

    products = {}
    stats = {}
    for group, indices in (("editor_feedback", feedback), ("coordinator_selection", selection)):
        data = b"".join(lines[i] for i in indices)
        products[f"{group}/val_candidates.jsonl"] = data
        stats[group] = {"count": len(indices), "sha256": digest(data),
                        "categories": dict(sorted(Counter(rows[i]["category"] for i in indices).items()))}
    receipt = {"source_sha256": SOURCE_SHA256, "source_count": 1000, "outside_panel": 900,
               "overlap_ids": 0, "overlap_normalized_text": 0, "groups": stats}
    products["coordinator_receipt.json"] = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "panel"
            for name, data in products.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            stage.rename(destination)
    for name, data in products.items():
        if (destination / name).read_bytes() != data:
            raise ValueError("已有输出与预定切分不一致")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
