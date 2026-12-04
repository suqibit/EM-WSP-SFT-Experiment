"""
模块职责：
定义符合 TASK_SPEC.md v0.2.0 §7.4 语义骨架契约的数据结构、下游流水线预留字段，
以及结合现有 evaluator 模块的骨架契约确定性校验器。

设计原因：
1. 严格遵循 TASK_SPEC.md v0.2.0 §7.4，不仅保存 canonical_reference，还强制完整保存
   raw_intent（原始子句、场景修改、自我纠正修正链、异常触发清单）、applied_rules 与
   nl_generation_constraints，确保自然语言命题阶段零语义丢失且全程可审计。
2. 提前定义 style_tier、data_source、combo_group、split、review_meta 等预留字段接口，
   为后续多源自然语言生成、组合级留出（StratifiedGroupKFold）、语义去重与人工盲审
   提供稳定契约，同时避免提前耦合尚未建设的模块。
3. 直接复用 evaluator.validate_reference 与 evaluator.check_canonical_form，
   确保生成的每一个规范标准答案均合法且严格满足 R08 推荐规范输出形式（CFCR）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from evaluator import check_canonical_form, validate_reference

# 与 TASK_SPEC.md v0.2.0 §7.2 & §7.4 对齐的四类任务分层
VALID_CATEGORIES: tuple[str, ...] = (
    "basic",
    "nl_generalization",
    "domain_composition",
    "robustness",
)

# 与 Simula 双轴多样性设计对齐的局部语言风格层级（预留接口）
STYLE_TIERS: tuple[str, ...] = (
    "S1_explicit",
    "S2_colloquial",
    "S3_implicit_or_distractor",
)

# 数据切分预留标识：开发验证样本固定使用 dev_mvp，严禁混入 train/val/test
RESERVED_SPLITS: tuple[str, ...] = ("dev_mvp", "train", "val", "test")

# §7.4 契约要求的 raw_intent 必需子键
REQUIRED_RAW_INTENT_KEYS: tuple[str, ...] = (
    "utterance_type",
    "clauses",
    "scene_triggers",
    "scene_modifications",
    "self_correction",
    "error_triggers",
)

# nl_generation_constraints 必需控制键
REQUIRED_NL_CONSTRAINT_KEYS: tuple[str, ...] = (
    "style_tier",
    "required_markers",
    "surface_hints",
    "forbidden_additions",
    "keep_clause_order",
    "allow_polite_prefix",
)


def default_review_meta() -> dict[str, Any]:
    """
    构造预留质量审核与防泄漏元数据字典。

    设计原因：
    在骨架生成阶段仅置为待自然语言生成状态，不提前实现 Double-Critic 或去重逻辑，
    保持模块边界清晰。
    """
    return {
        "status": "pending_nl_generation",
        "double_critic_passed": None,
        "dedup_checked": None,
        "human_reviewed": None,
        "notes": [],
    }


@dataclass(frozen=True)
class RuleResolutionResult:
    """
    确定性业务规则归约引擎的输出结果。

    字段说明：
    - canonical_reference: 经 R01–R08 与五级优先级裁决后的唯一规范标准答案。
    - applied_rules: 本样本实际命中的规则标识符元组（去重有序）。
    - resolved_error_triggers: 各无效/缺陷子句触发的原始缺陷与优先级明细。
    - winning_error_reason: 若最终为 clarify/rejected，记录获胜的最高优先级原因或无关原因。
    - combo_group: 基于规范化有效目标设备与接口集合的有效动作组合分组键，供组合级留出防泄漏使用。
    - intent_structure_group: 保留原始场景、修改、广播与异常分类信息的意图结构分组键。
    - resolved_scene_modifications: 规则引擎回填的场景修改记录（含关联默认属性清理明细）。
    """

    canonical_reference: dict[str, Any]
    applied_rules: tuple[str, ...]
    resolved_error_triggers: tuple[dict[str, Any], ...]
    winning_error_reason: str | None
    combo_group: str
    intent_structure_group: str
    resolved_scene_modifications: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class SemanticSkeleton:
    """
    符合 TASK_SPEC.md v0.2.0 §7.4 契约的完整语义骨架对象。

    必填核心字段（§7.4）：
    - skeleton_id: 唯一确定性骨架标识符。
    - category: 所属能力分层（basic / nl_generalization / domain_composition / robustness）。
    - raw_intent: 完整原始结构化请求意图。
    - applied_rules: 命中的规则标识符列表。
    - canonical_reference: 经确定性归约生成的唯一规范标准答案。
    - nl_generation_constraints: 控制自然语言表达的显式约束。

    下游预留接口字段：
    - taxonomy_node_id: 能力分类树叶节点 ID。
    - combo_group: 有效动作组合分组键（仅依赖规范化目标设备+接口集合，用于组合级留出防泄漏）。
    - intent_structure_group: 原始意图结构分组键（保留场景、修改、广播与异常结构分类）。
    - style_tier: 局部语言风格层级。
    - split: 数据集切分标识（开发验证阶段固定使用 dev_mvp）。
    - data_source: 预留自然语言生成来源标签（当前为 None）。
    - review_meta: 预留后续审核与防泄漏状态字典。
    """

    skeleton_id: str
    category: str
    raw_intent: dict[str, Any]
    applied_rules: list[str]
    canonical_reference: dict[str, Any]
    nl_generation_constraints: dict[str, Any]
    taxonomy_node_id: str
    combo_group: str
    intent_structure_group: str
    style_tier: str
    split: str = "dev_mvp"
    data_source: str | None = None
    auxiliary_tags: list[str] = field(default_factory=list)
    review_meta: dict[str, Any] = field(default_factory=default_review_meta)

    def to_dict(self) -> dict[str, Any]:
        """转换为纯基础类型字典，便于确定性 JSONL 序列化与审计。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SemanticSkeleton:
        """从字典反序列化为 SemanticSkeleton 实例。"""
        return cls(
            skeleton_id=str(data["skeleton_id"]),
            category=str(data["category"]),
            raw_intent=dict(data["raw_intent"]),
            applied_rules=list(data["applied_rules"]),
            canonical_reference=dict(data["canonical_reference"]),
            nl_generation_constraints=dict(data["nl_generation_constraints"]),
            taxonomy_node_id=str(data["taxonomy_node_id"]),
            combo_group=str(data["combo_group"]),
            intent_structure_group=str(data["intent_structure_group"]),
            style_tier=str(data["style_tier"]),
            split=str(data["split"]),
            data_source=data.get("data_source"),
            auxiliary_tags=list(data.get("auxiliary_tags") or []),
            review_meta=dict(data.get("review_meta") or default_review_meta()),
        )


def _is_non_empty_str(value: Any) -> bool:
    """判断值是否为非空字符串。"""
    return isinstance(value, str) and bool(value.strip())


def _is_str_list(value: Any, *, allow_empty_str: bool = False) -> bool:
    """判断值是否为字符串列表。"""
    if not isinstance(value, list):
        return False
    if allow_empty_str:
        return all(isinstance(item, str) for item in value)
    return all(_is_non_empty_str(item) for item in value)


def validate_skeleton_contract(skeleton_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    校验单条骨架字典是否严格符合 TASK_SPEC.md v0.2.0 §7.4 契约、嵌套结构类型约束
    与规则引擎归约一致性。

    注意：
    函数内部通过重算 rule_engine.resolve_raw_intent(raw_intent) 核验 raw_intent 与
    canonical_reference 之间未发生篡改或漂移；此类程序自洽校验仅用于保障数据契约完整性，
    不等同于真实业务语义正确性（真实语义须由独立人工预期单元测试与人工审核验证）。

    返回：
        (is_valid, error_messages)
    """
    errors: list[str] = []

    if not isinstance(skeleton_dict, dict):
        return False, ["骨架对象必须为字典类型"]

    required_top_keys = (
        "skeleton_id",
        "category",
        "raw_intent",
        "applied_rules",
        "canonical_reference",
        "nl_generation_constraints",
        "taxonomy_node_id",
        "combo_group",
        "intent_structure_group",
        "style_tier",
        "split",
        "data_source",
        "review_meta",
    )
    for key in required_top_keys:
        if key not in skeleton_dict:
            errors.append(f"缺少必填顶层字段: {key!r}")

    if errors:
        return False, errors

    if not _is_non_empty_str(skeleton_dict["skeleton_id"]):
        errors.append("skeleton_id 必须为非空字符串")

    if skeleton_dict["category"] not in VALID_CATEGORIES:
        errors.append(f"category 非法: {skeleton_dict['category']!r}")

    if skeleton_dict["style_tier"] not in STYLE_TIERS:
        errors.append(f"style_tier 非法: {skeleton_dict['style_tier']!r}")

    if skeleton_dict["split"] not in RESERVED_SPLITS:
        errors.append(f"split 非法: {skeleton_dict['split']!r}")

    if not _is_non_empty_str(skeleton_dict["taxonomy_node_id"]):
        errors.append("taxonomy_node_id 必须为非空字符串")

    if not _is_non_empty_str(skeleton_dict["combo_group"]):
        errors.append("combo_group 必须为非空字符串")

    if not _is_non_empty_str(skeleton_dict["intent_structure_group"]):
        errors.append("intent_structure_group 必须为非空字符串")

    if skeleton_dict["data_source"] is not None and not _is_non_empty_str(
        skeleton_dict["data_source"]
    ):
        errors.append("data_source 必须为 None 或非空字符串")

    if "auxiliary_tags" in skeleton_dict and not _is_str_list(skeleton_dict["auxiliary_tags"]):
        errors.append("auxiliary_tags 必须为非空字符串列表")

    # 1. 深度校验 raw_intent 及其全部嵌套字段类型与内部引用关系
    raw_intent = skeleton_dict["raw_intent"]
    raw_intent_struct_ok = True
    clause_ids: set[str] = set()

    if not isinstance(raw_intent, dict):
        errors.append("raw_intent 必须为字典")
        raw_intent_struct_ok = False
    else:
        for sub_key in REQUIRED_RAW_INTENT_KEYS:
            if sub_key not in raw_intent:
                errors.append(f"raw_intent 缺少必填子键: {sub_key!r}")
                raw_intent_struct_ok = False

        if "utterance_type" in raw_intent and not _is_non_empty_str(
            raw_intent["utterance_type"]
        ):
            errors.append("raw_intent.utterance_type 必须为非空字符串")
            raw_intent_struct_ok = False

        clauses = raw_intent.get("clauses")
        if not isinstance(clauses, list) or len(clauses) == 0:
            errors.append("raw_intent.clauses 必须为非空列表")
            raw_intent_struct_ok = False
        else:
            for idx, clause in enumerate(clauses):
                if not isinstance(clause, dict):
                    errors.append(f"raw_intent.clauses[{idx}] 必须为字典")
                    raw_intent_struct_ok = False
                    continue
                cid = clause.get("clause_id")
                kind = clause.get("kind")
                if not _is_non_empty_str(cid):
                    errors.append(f"raw_intent.clauses[{idx}].clause_id 必须为非空字符串")
                    raw_intent_struct_ok = False
                else:
                    if cid in clause_ids:
                        errors.append(f"raw_intent.clauses 存在重复 clause_id: {cid!r}")
                        raw_intent_struct_ok = False
                    clause_ids.add(cid)
                if not _is_non_empty_str(kind):
                    errors.append(f"raw_intent.clauses[{idx}].kind 必须为非空字符串")
                    raw_intent_struct_ok = False
                if "parameters" in clause and not isinstance(clause["parameters"], dict):
                    errors.append(f"raw_intent.clauses[{idx}].parameters 必须为字典")
                    raw_intent_struct_ok = False
                if "unsupported_attrs" in clause and not _is_str_list(
                    clause["unsupported_attrs"]
                ):
                    errors.append(
                        f"raw_intent.clauses[{idx}].unsupported_attrs 必须为非空字符串列表"
                    )
                    raw_intent_struct_ok = False
                if "missing_fields" in clause and not _is_str_list(
                    clause["missing_fields"]
                ):
                    errors.append(
                        f"raw_intent.clauses[{idx}].missing_fields 必须为非空字符串列表"
                    )
                    raw_intent_struct_ok = False

        scene_triggers = raw_intent.get("scene_triggers")
        if not _is_str_list(scene_triggers):
            errors.append("raw_intent.scene_triggers 必须为非空字符串列表")
            raw_intent_struct_ok = False

        scene_mods = raw_intent.get("scene_modifications")
        if not isinstance(scene_mods, list):
            errors.append("raw_intent.scene_modifications 必须为列表")
            raw_intent_struct_ok = False
        else:
            for idx, mod in enumerate(scene_mods):
                if not isinstance(mod, dict):
                    errors.append(f"raw_intent.scene_modifications[{idx}] 必须为字典")
                    raw_intent_struct_ok = False
                    continue
                if mod.get("operation") not in ("override", "skip_cancel"):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].operation 非法: {mod.get('operation')!r}"
                    )
                    raw_intent_struct_ok = False
                if not _is_non_empty_str(mod.get("device_type")):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].device_type 必须为非空字符串"
                    )
                    raw_intent_struct_ok = False
                if not isinstance(mod.get("parameters"), dict):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].parameters 必须为字典"
                    )
                    raw_intent_struct_ok = False
                if "room" in mod and mod["room"] is not None and not _is_non_empty_str(
                    mod["room"]
                ):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].room 必须为 None 或非空字符串"
                    )
                    raw_intent_struct_ok = False
                if not isinstance(mod.get("default_before_mod"), dict):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].default_before_mod 必须为字典"
                    )
                    raw_intent_struct_ok = False
                if not _is_str_list(mod.get("cleared_default_attributes")):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].cleared_default_attributes 必须为字符串列表"
                    )
                    raw_intent_struct_ok = False
                if (
                    "target_after_mod" not in mod
                    or (
                        mod["target_after_mod"] is not None
                        and not isinstance(mod["target_after_mod"], dict)
                    )
                ):
                    errors.append(
                        f"raw_intent.scene_modifications[{idx}].target_after_mod 必须为 None 或字典"
                    )
                    raw_intent_struct_ok = False

        self_corr = raw_intent.get("self_correction")
        if not isinstance(self_corr, dict):
            errors.append("raw_intent.self_correction 必须为字典")
            raw_intent_struct_ok = False
        else:
            has_sc = self_corr.get("has_self_correction")
            retracted = self_corr.get("retracted_clauses")
            effective = self_corr.get("effective_clauses")
            chain = self_corr.get("correction_chain")
            if not isinstance(has_sc, bool):
                errors.append("raw_intent.self_correction.has_self_correction 必须为布尔值")
                raw_intent_struct_ok = False
            if not _is_str_list(retracted):
                errors.append("raw_intent.self_correction.retracted_clauses 必须为字符串列表")
                raw_intent_struct_ok = False
            if not _is_str_list(effective):
                errors.append("raw_intent.self_correction.effective_clauses 必须为字符串列表")
                raw_intent_struct_ok = False
            if not isinstance(chain, list) or not all(isinstance(x, dict) for x in chain):
                errors.append("raw_intent.self_correction.correction_chain 必须为字典列表")
                raw_intent_struct_ok = False
            if (
                isinstance(has_sc, bool)
                and isinstance(retracted, list)
                and isinstance(effective, list)
            ):
                if has_sc and len(retracted) == 0:
                    errors.append(
                        "raw_intent.self_correction.has_self_correction=True 时 retracted_clauses 不能为空"
                    )
                if not has_sc and len(retracted) > 0:
                    errors.append(
                        "raw_intent.self_correction.has_self_correction=False 时 retracted_clauses 必须为空"
                    )
                retracted_set = set(retracted)
                effective_set = set(effective)
                if retracted_set & effective_set:
                    errors.append("retracted_clauses 与 effective_clauses 存在重叠子句 ID")
                if clause_ids:
                    unknown_refs = (retracted_set | effective_set) - clause_ids
                    if unknown_refs:
                        errors.append(
                            f"self_correction 引用了不存在的 clause_id: {sorted(unknown_refs)}"
                        )

        err_triggers = raw_intent.get("error_triggers")
        if not isinstance(err_triggers, dict):
            errors.append("raw_intent.error_triggers 必须为字典")
            raw_intent_struct_ok = False
        else:
            has_err = err_triggers.get("has_errors")
            clause_defects = err_triggers.get("clause_defects")
            winning_reason = err_triggers.get("winning_reason")
            if not isinstance(has_err, bool):
                errors.append("raw_intent.error_triggers.has_errors 必须为布尔值")
                raw_intent_struct_ok = False
            if not isinstance(clause_defects, list) or not all(
                isinstance(d, dict) for d in clause_defects
            ):
                errors.append("raw_intent.error_triggers.clause_defects 必须为字典列表")
                raw_intent_struct_ok = False
            if winning_reason is not None and not _is_non_empty_str(winning_reason):
                errors.append(
                    "raw_intent.error_triggers.winning_reason 必须为 None 或非空字符串"
                )
                raw_intent_struct_ok = False
            if isinstance(has_err, bool) and isinstance(clause_defects, list):
                if has_err and (len(clause_defects) == 0 or winning_reason is None):
                    errors.append(
                        "raw_intent.error_triggers.has_errors=True 时必须包含非空 clause_defects 与 winning_reason"
                    )
                if not has_err and (len(clause_defects) > 0 or winning_reason is not None):
                    errors.append(
                        "raw_intent.error_triggers.has_errors=False 时 clause_defects 须为空且 winning_reason 须为 None"
                    )

    # 2. 校验 applied_rules、nl_generation_constraints 与 review_meta
    applied_rules = skeleton_dict["applied_rules"]
    if not _is_str_list(applied_rules):
        errors.append("applied_rules 必须为非空字符串列表")
    elif len(set(applied_rules)) != len(applied_rules):
        errors.append("applied_rules 不得包含重复规则标识")

    nl_constraints = skeleton_dict["nl_generation_constraints"]
    if not isinstance(nl_constraints, dict):
        errors.append("nl_generation_constraints 必须为字典")
    else:
        for sub_key in REQUIRED_NL_CONSTRAINT_KEYS:
            if sub_key not in nl_constraints:
                errors.append(f"nl_generation_constraints 缺少必填子键: {sub_key!r}")
        if nl_constraints.get("style_tier") not in STYLE_TIERS:
            errors.append(
                f"nl_generation_constraints.style_tier 非法: {nl_constraints.get('style_tier')!r}"
            )
        elif nl_constraints.get("style_tier") != skeleton_dict["style_tier"]:
            errors.append(
                "nl_generation_constraints.style_tier 与顶层 style_tier 不一致"
            )
        if not _is_str_list(nl_constraints.get("required_markers")):
            errors.append("nl_generation_constraints.required_markers 必须为字符串列表")
        if not isinstance(nl_constraints.get("surface_hints"), dict):
            errors.append("nl_generation_constraints.surface_hints 必须为字典")
        if not _is_str_list(nl_constraints.get("forbidden_additions")):
            errors.append("nl_generation_constraints.forbidden_additions 必须为字符串列表")
        if not isinstance(nl_constraints.get("keep_clause_order"), bool):
            errors.append("nl_generation_constraints.keep_clause_order 必须为布尔值")
        if not isinstance(nl_constraints.get("allow_polite_prefix"), bool):
            errors.append("nl_generation_constraints.allow_polite_prefix 必须为布尔值")

    review_meta = skeleton_dict["review_meta"]
    if not isinstance(review_meta, dict) or not _is_non_empty_str(
        review_meta.get("status")
    ):
        errors.append("review_meta 必须为包含非空 status 的字典")
    elif not isinstance(review_meta.get("notes"), list):
        errors.append("review_meta.notes 必须为列表")

    # 3. 复用现有 evaluator 校验 canonical_reference 本身是否合法且满足 CFCR
    ref = skeleton_dict["canonical_reference"]
    ref_valid, _, ref_err = validate_reference(ref)
    if not ref_valid:
        errors.append(f"canonical_reference 未通过 evaluator.validate_reference: {ref_err}")
    elif isinstance(ref, dict) and ref.get("status") == "success":
        is_canonical, non_canonical_reasons = check_canonical_form(ref)
        if not is_canonical:
            errors.append(
                f"canonical_reference 未满足推荐规范形式 CFCR: {list(non_canonical_reasons)}"
            )

    # 4. 意图-真值归约一致性核验（局部延迟导入，避免 models <-> rule_engine 循环导入）
    if raw_intent_struct_ok and ref_valid:
        from data_engineering.rule_engine import resolve_raw_intent

        resolution = resolve_raw_intent(raw_intent)
        if resolution.canonical_reference != ref:
            errors.append(
                "canonical_reference 与 raw_intent 经确定性规则引擎归约的结果不一致"
            )
        if isinstance(applied_rules, list) and list(resolution.applied_rules) != applied_rules:
            errors.append(
                f"applied_rules 与规则引擎归约结果不一致: expected={list(resolution.applied_rules)}, actual={applied_rules}"
            )
        if skeleton_dict["combo_group"] != resolution.combo_group:
            errors.append(
                f"combo_group 与规则引擎计算结果不一致: expected={resolution.combo_group!r}, actual={skeleton_dict['combo_group']!r}"
            )
        if skeleton_dict["intent_structure_group"] != resolution.intent_structure_group:
            errors.append(
                f"intent_structure_group 与规则引擎计算结果不一致: expected={resolution.intent_structure_group!r}, actual={skeleton_dict['intent_structure_group']!r}"
            )
        err_triggers = raw_intent["error_triggers"]
        expected_has_err = bool(resolution.resolved_error_triggers)
        if err_triggers["has_errors"] != expected_has_err:
            errors.append("raw_intent.error_triggers.has_errors 与规则引擎裁决状态不一致")
        if err_triggers["winning_reason"] != resolution.winning_error_reason:
            errors.append(
                f"raw_intent.error_triggers.winning_reason 与规则引擎裁决不一致: expected={resolution.winning_error_reason!r}, actual={err_triggers['winning_reason']!r}"
            )
        if err_triggers["clause_defects"] != list(resolution.resolved_error_triggers):
            errors.append("raw_intent.error_triggers.clause_defects 与规则引擎收集的缺陷明细不一致")
        if raw_intent["scene_modifications"] != [
            dict(item) for item in resolution.resolved_scene_modifications
        ]:
            errors.append(
                "raw_intent.scene_modifications（含关联属性清理明细）与规则引擎解析结果不一致"
            )

    return len(errors) == 0, errors
