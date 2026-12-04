"""运行 OHF-Voice 与现有 Python 模板的等预算开发对照试验。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.models import SemanticSkeleton
from data_engineering.ohf_voice import OHF_SOURCE, generate_ohf_comparison
from data_engineering.run_skeleton_mvp import ROOT
from data_engineering.run_template_mvp import load_dev_skeletons, serialize_candidates_jsonl
from data_engineering.skeleton_generator import generate_dev_skeletons
from data_engineering.taxonomy import get_taxonomy_map
from data_engineering.template_generator import _ROOMS

_OUTPUT = ROOT / "prototypes" / "ohf_voice_mvp"
_ROOMS_RE = re.compile("|".join(sorted(set(_ROOMS.values()), key=lambda word: (-len(word), word))))
_DEVICES_RE = re.compile(
    r"中央新风系统|新风系统|勿扰模式|厨余处理机|加湿器|扫地机|灯光|空调|新风|窗帘|灯"
)
_NUM = r"(?:-?\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
_UNITS_RE = re.compile(rf"百分之{_NUM}|{_NUM}\s*[%％]|{_NUM}\s*(?:摄氏度|℃|°C|度|分钟)")
_ARABIC_RE = re.compile(r"-?\d+(?:\.\d+)?")
_PUNCT_RE = re.compile(r"[\s。！？!?，,、；;：:]+")


def delexicalize(text: str, *, structural: bool = False) -> str:
    """统一房间、设备及完整数值表示。结构口径另折叠常见同义词和可选修饰。"""
    text = _ROOMS_RE.sub("〈房间〉", text)
    text = _DEVICES_RE.sub("〈设备〉", text)
    text = _UNITS_RE.sub("〈数值〉", text)
    text = _ARABIC_RE.sub("〈数值〉", text)
    if structural:
        text = re.sub(r"^(?:麻烦你|麻烦|你好呀|你好)[，,]\s*", "", text)
        text = re.sub(r"(?:调节|设置|设定|调|设)(?:为|到|成|至)?", "〈设〉", text)
        text = re.sub(r"关闭|关掉|关了|关", "〈关〉", text)
        text = re.sub(r"打开|开启|开", "〈开〉", text)
        text = text.replace("将", "把").replace("的", "")
    return _PUNCT_RE.sub("", text)


def _coverage(rows: Sequence[CorpusCandidate]) -> dict[str, Any]:
    """节点覆盖以叶节点和任务分层统计，避免按高频候选重复计数。"""
    taxonomy = get_taxonomy_map()
    by_category = Counter(node.category for node in taxonomy.values())
    nodes = {row.taxonomy_node_id for row in rows}
    counts = Counter(taxonomy[node].category for node in nodes)
    return {
        "covered": len(nodes), "total": len(taxonomy),
        "by_category": {key: {"covered": counts[key], "total": count} for key, count in by_category.items()},
        "missing_nodes": sorted(taxonomy.keys() - nodes),
    }


def _answers_by_text(*arms: Sequence[CorpusCandidate]) -> dict[str, set[str]]:
    """按完全相同的用户文本聚合规范答案，保留可审查的冲突文本。"""
    answers = defaultdict(set)
    for rows in arms:
        for row in rows:
            answers[row.user_text].add(json.dumps(row.canonical_reference, sort_keys=True, ensure_ascii=False))
    return answers


def compare_metrics(a: Sequence[CorpusCandidate], b: Sequence[CorpusCandidate]) -> dict[str, Any]:
    """使用相同指标比较两组候选，区分词面、去槽位句式和保守结构。"""
    stats = []
    vocabularies = []
    for rows in (a, b):
        text_answers = _answers_by_text(rows)
        texts = set(text_answers)
        delex = {delexicalize(text) for text in texts}
        structural = {delexicalize(text, structural=True) for text in texts}
        vocabularies.append((texts, delex, structural))
        stats.append({
            "candidates": len(rows),
            "different_texts": len(texts),
            "exact_repeat_rate": (len(rows) - len(texts)) / len(rows) if rows else 0.0,
            "delexicalized_forms": len(delex),
            "structural_forms": len(structural),
            "conflicting_texts": sorted(text for text, answers in text_answers.items() if len(answers) > 1),
            "coverage": _coverage(rows),
            "by_source": dict(Counter(row.data_source for row in rows)),
        })
    a_vocab, b_vocab = vocabularies
    merged_answers = _answers_by_text(a, b)
    return {
        "a_python": stats[0], "b_with_ohf": stats[1],
        "new_texts_in_b": len(b_vocab[0] - a_vocab[0]),
        "new_delexicalized_forms_in_b": len(b_vocab[1] - a_vocab[1]),
        "new_structural_forms_in_b": len(b_vocab[2] - a_vocab[2]),
        "conflicting_texts_across_arms": sorted(
            text for text, answers in merged_answers.items() if len(answers) > 1
        ),
    }


def _run(skeletons: list[SemanticSkeleton], seed: int, *, include_unmapped: bool = True) -> tuple[bytes, dict]:
    """生成两组候选并校验同一骨架的实际配额，返回落盘所需数据。"""
    result = generate_ohf_comparison(skeletons, seed=seed)
    if Counter(r.skeleton_id for r in result.baseline) != Counter(r.skeleton_id for r in result.with_ohf):
        raise ValueError("A/B 两组骨架候选预算不一致")
    derived = [row for row in result.with_ohf if row.data_source == OHF_SOURCE]
    payload_a = serialize_candidates_jsonl(result.baseline)
    payload_b = serialize_candidates_jsonl(result.with_ohf)
    report = {
        "seed": seed, "input_skeletons": len(skeletons), "budget_per_skeleton": 2,
        "a_sha256": hashlib.sha256(payload_a).hexdigest(),
        "b_sha256": hashlib.sha256(payload_b).hexdigest(),
        **compare_metrics(result.baseline, result.with_ohf),
        "ohf_only_coverage": _coverage(derived),
        "unmapped_skeleton_count": len(result.unmapped),
        "baseline_gaps": result.baseline_gaps,
    }
    if include_unmapped:
        report["unmapped_skeletons"] = result.unmapped
    return payload_b, report


def main() -> None:
    """默认比较固定开发骨架。扩展压力测试在内存运行，写出仅针对固定开发骨架。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="保存固定开发骨架的 B 组和对照报告")
    mode.add_argument("--stress", action="store_true", help="在内存对照四种开发骨架种子、每节点五条")
    args = parser.parse_args()

    if args.stress:
        skeletons = [
            skeleton
            for seed in (0, 1, 123, 2026)
            for skeleton in generate_dev_skeletons(seed=seed, samples_per_node=5)
        ]
    else:
        skeletons = load_dev_skeletons()
    payload, report = _run(skeletons, args.seed, include_unmapped=not args.stress)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        candidate_path = _OUTPUT / f"dev_ohf_candidates_seed{args.seed}.jsonl"
        report_path = _OUTPUT / f"comparison_seed{args.seed}.json"
        if candidate_path.exists() or report_path.exists():
            parser.exit(1, "开发候选或报告文件已存在\n")
        _OUTPUT.mkdir(parents=True, exist_ok=True)
        with candidate_path.open("xb") as stream:
            stream.write(payload)
        with report_path.open("xb") as stream:
            stream.write(rendered.encode("utf-8"))
    print(rendered, end="")


if __name__ == "__main__":
    main()
