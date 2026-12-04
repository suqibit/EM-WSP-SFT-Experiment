"""定义中文候选语料记录，以及供不同生成来源共用的结构和骨架关联校验。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from evaluator import check_canonical_form, validate_reference

from data_engineering.models import RESERVED_SPLITS, STYLE_TIERS, VALID_CATEGORIES, SemanticSkeleton
from data_engineering.taxonomy import get_taxonomy_map


def default_candidate_review_meta() -> dict[str, Any]:
    """为新候选创建独立的待审核记录，三项检查结果初始均未知。"""
    return {
        "status": "pending_review",
        "double_critic_passed": None,
        "dedup_checked": None,
        "human_reviewed": None,
        "notes": [],
    }


@dataclass(frozen=True)
class CorpusCandidate:
    """单条待审核文本、原骨架真值、分组及来源记录。

    data_source 记录来源类别。license 保存状态、许可证标识和可追溯的来源引用。
    generator_version 和 seed 允许为 None，供没有对应版本或随机种子的来源使用。
    review_meta 保存后续审核结果，供规则筛选、双向审核及去重流程消费。
    """

    candidate_id: str
    skeleton_id: str
    user_text: str
    canonical_reference: dict[str, Any]
    taxonomy_node_id: str
    category: str
    style_tier: str
    combo_group: str
    intent_structure_group: str
    split: str
    data_source: str
    license: dict[str, Any]
    generator_version: str | None
    seed: int | None
    review_meta: dict[str, Any] = field(default_factory=default_candidate_review_meta)

    def to_dict(self) -> dict[str, Any]:
        """返回独立的基础类型字典，可直接写入 JSONL 或交给审核器。"""
        return asdict(self)

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, skeleton: SemanticSkeleton | None = None
    ) -> CorpusCandidate:
        """读取候选记录，校验字段并在提供骨架时核验关联。"""
        ok, errors = validate_candidate_contract(data, skeleton=skeleton)
        if not ok:
            raise ValueError("候选契约校验失败：" + "，".join(errors))
        # 经过校验的 JSON 基础类型可安全复制，避免上游随后修改嵌套字段。
        return cls(**json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False)))


_CANDIDATE_FIELDS = {item.name for item in fields(CorpusCandidate)}
_LINKED_FIELDS = (
    "skeleton_id",
    "taxonomy_node_id",
    "category",
    "style_tier",
    "combo_group",
    "intent_structure_group",
    "split",
    "canonical_reference",
)


def _non_empty_text(value: Any) -> bool:
    """识别实际含有内容的字符串。"""
    return isinstance(value, str) and bool(value.strip())


def validate_candidate_contract(
    data: dict[str, Any], *, skeleton: SemanticSkeleton | None = None
) -> tuple[bool, list[str]]:
    """核验候选结构及标准答案，按需检查与已审计骨架的逐字段一致性。

    此处校验的是候选记录与真值的关联。文本对原始意图的忠实度由后续语义审核判定。
    """
    if not isinstance(data, dict):
        return False, ["候选必须为字典"]
    errors = [f"缺少字段 {key}" for key in sorted(_CANDIDATE_FIELDS - data.keys())]
    errors.extend(f"未知字段 {key!r}" for key in data if key not in _CANDIDATE_FIELDS)
    if errors:
        return False, errors

    for key in (
        "candidate_id", "skeleton_id", "user_text", "taxonomy_node_id",
        "combo_group", "intent_structure_group", "data_source",
    ):
        if not _non_empty_text(data[key]):
            errors.append(f"{key} 必须为非空字符串")

    for key, allowed in (
        ("category", VALID_CATEGORIES), ("style_tier", STYLE_TIERS), ("split", RESERVED_SPLITS),
    ):
        if data[key] not in allowed:
            errors.append(f"{key} 非法：{data[key]!r}")

    if isinstance(data["taxonomy_node_id"], str):
        node = get_taxonomy_map().get(data["taxonomy_node_id"])
        if node is None:
            errors.append("taxonomy_node_id 必须指向现有分类叶节点")
        elif data["category"] != node.category:
            errors.append("category 与分类叶节点不一致")
    if data["generator_version"] is not None and not _non_empty_text(data["generator_version"]):
        errors.append("generator_version 必须为空值或非空字符串")
    if data["seed"] is not None and type(data["seed"]) is not int:
        errors.append("seed 必须为空值或整数")

    license_meta = data["license"]
    if not isinstance(license_meta, dict) or license_meta.keys() != {
        "status", "identifier", "source_ref"
    }:
        errors.append("license 必须包含 status、identifier 和 source_ref")
    else:
        if not _non_empty_text(license_meta["status"]) or not _non_empty_text(
            license_meta["source_ref"]
        ):
            errors.append("license.status 和 license.source_ref 必须为非空字符串")
        if license_meta["identifier"] is not None and not _non_empty_text(license_meta["identifier"]):
            errors.append("license.identifier 必须为空值或非空字符串")

    review = data["review_meta"]
    if not isinstance(review, dict) or review.keys() != default_candidate_review_meta().keys():
        errors.append("review_meta 必须包含状态、三项检查标记及备注")
    else:
        if not _non_empty_text(review["status"]):
            errors.append("review_meta.status 必须为非空字符串")
        for key in ("double_critic_passed", "dedup_checked", "human_reviewed"):
            if review[key] is not None and type(review[key]) is not bool:
                errors.append(f"review_meta.{key} 必须为空值或布尔值")
        if not isinstance(review["notes"], list) or not all(
            _non_empty_text(note) for note in review["notes"]
        ):
            errors.append("review_meta.notes 必须为非空字符串组成的列表，允许空列表")

    reference = data["canonical_reference"]
    if not isinstance(reference, dict):
        errors.append("canonical_reference 必须为 JSON 对象")
    else:
        ok, _, error = validate_reference(reference)
        if not ok:
            errors.append(f"canonical_reference 非法：{error}")
        elif not check_canonical_form(reference)[0]:
            errors.append("canonical_reference 须符合 R08 推荐形式")

    if skeleton is not None:
        for key in _LINKED_FIELDS:
            if data[key] != getattr(skeleton, key):
                errors.append(f"{key} 与对应骨架不一致")

    # 确保候选可作为严格 JSON 和 UTF-8 序列化，避免异常浮点或孤立代理项漏入 JSONL。
    try:
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        errors.append("候选无法序列化为严格的 UTF-8 JSON")
    return not errors, errors
