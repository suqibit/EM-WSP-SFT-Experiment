r"""用已保存的开发骨架运行模板 MVP 并打印覆盖及可复现性所需的摘要。

运行 .\.venv\Scripts\python.exe -m data_engineering.run_template_mvp 可预览摘要。
追加 --write 可将待审核候选写入 prototypes/template_mvp 下的开发 JSONL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from typing import Any

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.models import SemanticSkeleton, validate_skeleton_contract
from data_engineering.run_skeleton_mvp import DEFAULT_MVP_OUTPUT, ROOT
from data_engineering.skeleton_generator import DEV_MVP_SPLIT, read_skeletons_jsonl
from data_engineering.taxonomy import get_taxonomy_map
from data_engineering.template_generator import generate_template_candidates

_OUTPUT_DIR = ROOT / "prototypes" / "template_mvp"


def load_dev_skeletons() -> list[SemanticSkeleton]:
    """读取固定的开发骨架文件，反序列化前核验原记录以避免类型强制转换。"""
    skeletons = []
    for record in read_skeletons_jsonl(DEFAULT_MVP_OUTPUT):
        ok, errors = validate_skeleton_contract(record)
        if not ok or record["split"] != DEV_MVP_SPLIT:
            raise ValueError(f"开发骨架文件含不可用记录：{record.get('skeleton_id')} {errors}")
        skeletons.append(SemanticSkeleton.from_dict(record))
    return skeletons


def summarize_coverage(
    skeletons: list[SemanticSkeleton], candidates: list[CorpusCandidate], gaps: dict[str, str]
) -> dict[str, Any]:
    """统计候选和已表达骨架的覆盖范围，原始缺陷按骨架计一次。"""
    covered_ids = {row.skeleton_id for row in candidates}
    covered = [skeleton for skeleton in skeletons if skeleton.skeleton_id in covered_ids]
    taxonomy = get_taxonomy_map()
    nodes = {skeleton.taxonomy_node_id for skeleton in covered}
    defects = Counter(
        defect["reason"]
        for skeleton in covered
        for defect in skeleton.raw_intent["error_triggers"]["clause_defects"]
    )
    return {
        "input_skeletons": len(skeletons),
        "covered_skeletons": len(covered),
        "candidate_count": len(candidates),
        "covered_nodes": len(nodes),
        "total_nodes": len(taxonomy),
        "missing_nodes": sorted(taxonomy.keys() - nodes),
        "by_category_skeletons": dict(Counter(skeleton.category for skeleton in covered)),
        "by_style_skeletons": dict(Counter(skeleton.style_tier for skeleton in covered)),
        "by_style_candidates": dict(Counter(row.style_tier for row in candidates)),
        "by_status_skeletons": dict(Counter(sk.canonical_reference["status"] for sk in covered)),
        "by_winning_reason_skeletons": dict(Counter(
            sk.canonical_reference["reason"] for sk in covered if sk.canonical_reference["reason"]
        )),
        "by_raw_defect_occurrences": dict(defects),
        "multi_error_skeletons": [
            sk.skeleton_id
            for sk in covered
            if len({d["reason"] for d in sk.raw_intent["error_triggers"]["clause_defects"]}) > 1
        ],
        "gaps": gaps,
    }


def serialize_candidates_jsonl(candidates: list[CorpusCandidate]) -> bytes:
    """序列化只含开发候选的 UTF-8 JSONL，固定换行符以支持字节级比较。"""
    if any(row.split != DEV_MVP_SPLIT for row in candidates):
        raise ValueError("MVP 导出仅允许 dev_mvp 候选")
    return "".join(
        json.dumps(row.to_dict(), ensure_ascii=False, allow_nan=False) + "\n" for row in candidates
    ).encode("utf-8")


def main() -> None:
    """从固定开发文件生成候选，按需写入新文件并输出覆盖摘要与哈希。"""
    parser = argparse.ArgumentParser(description="生成待审核的中文开发候选")
    parser.add_argument("--seed", type=int, default=42, help="句式顺序与候选 ID 使用的种子")
    parser.add_argument("--write", action="store_true", help="保存新开发 JSONL 文件")
    args = parser.parse_args()
    skeletons = load_dev_skeletons()
    candidates, gaps = generate_template_candidates(skeletons, seed=args.seed)
    payload = serialize_candidates_jsonl(candidates)
    output = None
    if args.write:
        output = _OUTPUT_DIR / f"dev_candidates_seed{args.seed}.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        # 排他创建，重复运行时保护已保存的开发资产。
        try:
            with output.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            parser.exit(1, f"开发候选文件已存在：{output}\n")
    report = summarize_coverage(skeletons, candidates, gaps)
    report.update(seed=args.seed, sha256=hashlib.sha256(payload).hexdigest())
    if output:
        report["output_path"] = str(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
