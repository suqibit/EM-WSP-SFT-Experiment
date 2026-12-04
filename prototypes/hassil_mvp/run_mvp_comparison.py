r"""
模块职责：
一键运行 HassIL 数据生成最小可行性验证（MVP）与纯 Python 模板横向对比脚本。

运行方式：
    .\.venv\Scripts\python.exe -m prototypes.hassil_mvp.run_mvp_comparison

验证内容：
1. 实测 HassIL zh-CN RBNF 数字输出问题及 CJK 空格残留情况。
2. 展示 6 种 EM 动作的中文字面展开、中文数字与单位处理结果。
3. 验证固定随机种子下的完全可复现性及不同种子的表达多样性。
4. 调用现有 evaluator 验证标准答案合法性，并用 HassIL recognize() 验证反向回环一致性。
5. 输出纯 Python 与 HassIL 两种实现的代码量、候选空间与耗时对比。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from evaluator import evaluate_batch, validate_reference
from prototypes.hassil_mvp.hassil_generator import (
    DEFAULT_TEMPLATE_PATH,
    estimate_hassil_candidate_counts,
    generate_with_hassil,
    probe_hassil_zh_rbnf,
    verify_hassil_roundtrip,
)
from prototypes.hassil_mvp.python_generator import (
    estimate_python_candidate_counts,
    generate_with_python,
)
from prototypes.hassil_mvp.skeletons import build_dev_skeletons


def _count_non_empty_lines(path: Path) -> int:
    """统计文件非空行数，用于粗略衡量实现维护体量。"""
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    """执行 MVP 全流程验证并打印可审计报告。"""
    skeletons = build_dev_skeletons()
    sk_by_id = {sk.skeleton_id: sk for sk in skeletons}

    print("=== 1. HassIL zh-CN RBNF 数字实测探测 ===")
    rbnf_probe = probe_hassil_zh_rbnf((0, 18, 24, 80, 100))
    for num, forms in rbnf_probe.items():
        print(f"  {num}: {forms}")

    print("\n=== 2. 展开生成与耗时对比（19 条开发骨架 × 每骨架 3 条 = 57 条样例） ===")
    t0 = time.perf_counter()
    hassil_records_s42 = generate_with_hassil(skeletons, samples_per_skeleton=3, seed=42)
    hassil_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    py_records_s42 = generate_with_python(skeletons, samples_per_skeleton=3, seed=42)
    py_ms = (time.perf_counter() - t1) * 1000.0

    raw_space_diff = sum(
        1 for r in hassil_records_s42 if r["raw_hassil_utterance"] != r["utterance"]
    )
    print(f"  HassIL 生成耗时: {hassil_ms:.2f} ms | CJK 空格需后处理清理条数: {raw_space_diff}/{len(hassil_records_s42)}")
    print(f"  纯 Python 生成耗时: {py_ms:.2f} ms")

    print("\n=== 3. 各动作典型中文展开样例（HassIL vs 纯 Python） ===")
    shown_actions: set[str] = set()
    for h_rec, p_rec in zip(hassil_records_s42, py_records_s42):
        act = h_rec["action"]
        if act in shown_actions:
            continue
        shown_actions.add(act)
        print(f"  [{act}] params={h_rec['parameters']}")
        print(f"    HassIL raw   : {h_rec['raw_hassil_utterance']!r}")
        print(f"    HassIL clean : {h_rec['utterance']!r}")
        print(f"    Python       : {p_rec['utterance']!r}")

    print("\n=== 4. 固定随机种子可复现性验证 ===")
    hassil_repeat = generate_with_hassil(skeletons, samples_per_skeleton=3, seed=42)
    hassil_s123 = generate_with_hassil(skeletons, samples_per_skeleton=3, seed=123)
    py_repeat = generate_with_python(skeletons, samples_per_skeleton=3, seed=42)
    py_s123 = generate_with_python(skeletons, samples_per_skeleton=3, seed=123)

    print(f"  HassIL seed=42 两次完全一致: {hassil_records_s42 == hassil_repeat}")
    print(f"  HassIL seed=42 vs 123 差异条数: {sum(a['utterance'] != b['utterance'] for a, b in zip(hassil_records_s42, hassil_s123))}/{len(hassil_records_s42)}")
    print(f"  Python seed=42 两次完全一致: {py_records_s42 == py_repeat}")
    print(f"  Python seed=42 vs 123 差异条数: {sum(a['utterance'] != b['utterance'] for a, b in zip(py_records_s42, py_s123))}/{len(py_records_s42)}")

    print("\n=== 5. 语义一致性与 evaluator 标准答案校验 ===")
    for label, records in (("HassIL", hassil_records_s42), ("Python", py_records_s42)):
        ref_valid_count = sum(1 for r in records if validate_reference(r["reference"])[0])
        batch_inputs = [
            {
                "sample_id": r["sample_id"],
                "raw_output": json.dumps(r["reference"], ensure_ascii=False),
                "reference": r["reference"],
                "finish_reason": "stop",
            }
            for r in records
        ]
        _, summary = evaluate_batch(batch_inputs, strict_audit=True)

        roundtrip_ok = 0
        for r in records:
            ok, msg = verify_hassil_roundtrip(r["utterance"], sk_by_id[r["skeleton_id"]])
            if not ok:
                raise AssertionError(f"回环校验失败 ({label}): {msg}")
            roundtrip_ok += 1

        print(
            f"  [{label}] validate_reference 通过: {ref_valid_count}/{len(records)} | "
            f"evaluate_batch audit_passed={summary.audit_passed}, TSR={summary.task_success_rate} | "
            f"HassIL recognize 回环通过: {roundtrip_ok}/{len(records)}"
        )

    print("\n=== 6. 候选句多样性与代码体量对比 ===")
    hassil_counts = estimate_hassil_candidate_counts(skeletons)
    py_counts = estimate_python_candidate_counts(skeletons)
    print(f"  HassIL 全部 19 骨架唯一候选总数: {sum(hassil_counts.values())}")
    print(f"  Python 全部 19 骨架唯一候选总数: {sum(py_counts.values())}")

    base_dir = Path(__file__).resolve().parent
    hassil_lines = _count_non_empty_lines(base_dir / "hassil_generator.py")
    yaml_lines = _count_non_empty_lines(DEFAULT_TEMPLATE_PATH)
    py_lines = _count_non_empty_lines(base_dir / "python_generator.py")
    print(
        f"  代码/模板非空行数: HassIL = {hassil_lines} 行 Python + {yaml_lines} 行 YAML（合计 {hassil_lines + yaml_lines}） | "
        f"纯 Python = {py_lines} 行"
    )


if __name__ == "__main__":
    main()
