r"""
模块职责：
运行能力分类树与确定性真值骨架生成器 MVP 验证脚本，生成少量独立开发样例至
prototypes/skeleton_mvp/dev_skeletons_seed42.jsonl，并输出覆盖矩阵与可复现性审计结果。

运行方式：
    .\.venv\Scripts\python.exe -m data_engineering.run_skeleton_mvp
"""

from __future__ import annotations

import json
from pathlib import Path

from data_engineering.skeleton_generator import (
    compute_coverage_report,
    generate_dev_skeletons,
    write_skeletons_jsonl,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MVP_OUTPUT = ROOT / "prototypes" / "skeleton_mvp" / "dev_skeletons_seed42.jsonl"

# 挑选涵盖核心规则与关键交叉情形的 8 个代表性节点用于现场审阅展示
_REPRESENTATIVE_NODE_IDS = (
    "L1.light.brightness_boundary_zero",
    "L2.self_corr.retract_invalid_param",
    "L2.scene.s04_away",
    "L2.scene.r02a_override_light_off_clear",
    "L2.scene.r02b_skip_dnd",
    "L3.clarify.missing_value_or_bare_ac_on",
    "L3.reject.unsupported_kitchen_ac",
    "L3.priority.invalid_over_missing_and_ambiguous",
)


def main() -> None:
    """生成少量独立开发骨架、检查固定种子可复现性并打印覆盖报告。"""
    skeletons_a = generate_dev_skeletons(seed=42, samples_per_node=1)
    skeletons_b = generate_dev_skeletons(seed=42, samples_per_node=1)
    skeletons_s123 = generate_dev_skeletons(seed=123, samples_per_node=1)

    sha256_a = write_skeletons_jsonl(skeletons_a, DEFAULT_MVP_OUTPUT)
    same_seed_exact = [s.to_dict() for s in skeletons_a] == [s.to_dict() for s in skeletons_b]
    diff_count_s123 = sum(
        1
        for a, b in zip(skeletons_a, skeletons_s123)
        if a.raw_intent != b.raw_intent
    )

    report = compute_coverage_report(skeletons_a)

    print("=== 1. 开发骨架生成与可复现性审计 ===")
    print(f"  输出文件: {DEFAULT_MVP_OUTPUT}")
    print(f"  SHA-256 : {sha256_a}")
    print(f"  seed=42 两次生成逐字段完全一致: {same_seed_exact}")
    print(f"  seed=42 vs seed=123 参数差异样本数: {diff_count_s123}/{len(skeletons_a)}")

    print("\n=== 2. 覆盖矩阵与 evaluator 审计报告 ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    print("\n=== 3. 代表性完整 §7.4 骨架样例 ===")
    by_node = {sk.taxonomy_node_id: sk for sk in skeletons_a}
    for nid in _REPRESENTATIVE_NODE_IDS:
        print(f"\n--- {nid} ---")
        print(json.dumps(by_node[nid].to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
