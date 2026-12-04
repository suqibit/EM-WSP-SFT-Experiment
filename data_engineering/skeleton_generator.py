"""
模块职责：
实现基于 84 节点能力分类树（taxonomy.py）与确定性业务规则归约引擎（rule_engine.py）的
真值语义骨架生成器（Answer-First）、JSONL 持久化与覆盖矩阵审计工具（v0.3.0）。

核心设计原则（TASK_SPEC.md v0.3.0 §7）：
1. Answer-First 与规则分离：生成器仅构造 raw_intent、nl_generation_constraints 与可选 auxiliary_tags；
   canonical_reference、applied_rules 与 combo_group（基于展开后归一化结构）一律由 rule_engine 计算。
2. 子流确定性随机与周期无放回子分支轮转，确保任意单种子下 84 个叶节点及子变体 100% 可达。
3. 高自由度连续参数与跨接口组合抽样，为 10,000/1,000/1,000 扩容提供真实、无重复污染的语义空间。
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from data_engineering.models import (
    RESERVED_SPLITS,
    SemanticSkeleton,
    default_review_meta,
    validate_skeleton_contract,
)
from data_engineering.rule_engine import (
    CLIMATE_ROOM_ORDER,
    COVER_ROOM_ORDER,
    LIGHT_ROOM_ORDER,
    VACUUM_ROOM_ORDER,
    resolve_raw_intent,
)
from data_engineering.taxonomy import CAPABILITY_TAXONOMY, TaxonomyNode, get_taxonomy_map
from evaluator import evaluate_batch
from evaluator.business_validator import (
    VALID_FAN_MODES,
    VALID_LIGHT_COLOR_TEMPS,
    VALID_MEDIA_PLAYBACK,
    VALID_VENTILATION_LEVELS,
)

DEV_MVP_SPLIT: str = "dev_mvp"

_NODE_BUILDER = Callable[
    [TaxonomyNode, random.Random, int, int],
    tuple[dict[str, Any], dict[str, Any], list[str]],
]

_COLOR_TEMP_TUPLE = tuple(sorted(VALID_LIGHT_COLOR_TEMPS))
_FAN_MODE_TUPLE = tuple(sorted(VALID_FAN_MODES))
_VENT_LEVEL_TUPLE = tuple(sorted(VALID_VENTILATION_LEVELS))
_PLAYBACK_TUPLE = tuple(sorted(VALID_MEDIA_PLAYBACK))


def _derive_node_rng(seed: int, node_id: str, sample_idx: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{node_id}:{sample_idx}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _pick_branch(
    seed: int,
    node: TaxonomyNode,
    sample_idx: int,
    branches: Sequence[str] | None = None,
) -> str:
    pool = tuple(branches) if branches is not None else node.sub_variants
    if not pool:
        raise ValueError(f"节点 {node.node_id!r} 未配置 sub_variants")
    if node.sub_variants and tuple(pool) != node.sub_variants:
        raise ValueError(f"节点 {node.node_id!r} 分支集合与分类树声明不一致")
    k = len(pool)
    cycle = (sample_idx - 1) // k
    offset = (sample_idx - 1) % k
    digest = hashlib.sha256(f"{seed}:{node.node_id}:branch_cycle:{cycle}".encode("utf-8")).digest()
    cycle_rng = random.Random(int.from_bytes(digest[:8], "big"))
    permuted = list(pool)
    cycle_rng.shuffle(permuted)
    return permuted[offset]


def _make_skeleton_id(split: str, node_id: str, seed: int, sample_idx: int) -> str:
    slug = node_id.lower().replace(".", "_")
    return f"sk_{split}_{slug}_s{seed}_{sample_idx:03d}"


def _build_raw_intent(
    utterance_type: str,
    clauses: list[dict[str, Any]],
    *,
    scene_triggers: list[str] | None = None,
    scene_modifications: list[dict[str, Any]] | None = None,
    self_correction: dict[str, Any] | None = None,
    error_triggers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "utterance_type": utterance_type,
        "clauses": clauses,
        "scene_triggers": scene_triggers or [],
        "scene_modifications": scene_modifications or [],
        "self_correction": self_correction
        or {
            "has_self_correction": False,
            "retracted_clauses": [],
            "effective_clauses": [
                str(c["clause_id"]) for c in clauses if c.get("kind") != "polite_or_context"
            ],
            "correction_chain": [],
        },
        "error_triggers": error_triggers
        or {"has_errors": False, "clause_defects": [], "winning_reason": None},
    }


def _build_constraints(
    style_tier: str,
    *,
    required_markers: list[str] | None = None,
    surface_hints: dict[str, Any] | None = None,
    forbidden_additions: list[str] | None = None,
    keep_clause_order: bool = False,
    allow_polite_prefix: bool = True,
) -> dict[str, Any]:
    return {
        "style_tier": style_tier,
        "required_markers": required_markers or [],
        "surface_hints": surface_hints or {},
        "forbidden_additions": forbidden_additions
        or ["不得擅自补充用户未指定的参数", "不得引入未要求的其他房间或设备"],
        "keep_clause_order": keep_clause_order,
        "allow_polite_prefix": allow_polite_prefix,
    }


def _act(cid: str, action: str, params: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"clause_id": cid, "kind": "action", "action": action, "parameters": params, **extra}


def _defect(cid: str, code: str, reason: str, rule: str, detail: str) -> dict[str, Any]:
    return {"clause_id": cid, "kind": "defect", "defect_code": code, "defect_reason": reason, "rule": rule, "detail": detail}


def _random_device_clause(cid: str, rng: random.Random, iface: str, *, used_keys: set[tuple[str, str | None]] | None = None) -> dict[str, Any] | None:
    """为组合节点按接口类型构造合法无冲突的随机子句。"""
    used = used_keys if used_keys is not None else set()
    if iface == "set_light":
        avail = [r for r in LIGHT_ROOM_ORDER if ("light", r) not in used]
        if not avail:
            return None
        r = rng.choice(avail)
        used.add(("light", r))
        variant = rng.choice(("state", "bright", "color", "bright_color"))
        if variant == "state":
            p = {"room": r, "state": rng.choice((True, False))}
        elif variant == "bright":
            p = {"room": r, "state": True, "brightness": rng.randint(1, 100)}
        elif variant == "color":
            p = {"room": r, "state": True, "color_temp": rng.choice(_COLOR_TEMP_TUPLE)}
        else:
            p = {"room": r, "state": True, "brightness": rng.randint(10, 100), "color_temp": rng.choice(_COLOR_TEMP_TUPLE)}
        return _act(cid, "set_light", p)
    if iface == "set_climate":
        avail = [r for r in CLIMATE_ROOM_ORDER if ("climate", r) not in used]
        if not avail:
            return None
        r = rng.choice(avail)
        used.add(("climate", r))
        variant = rng.choice(("mode_temp", "temp_only", "dry", "mode_fan"))
        if variant == "mode_temp":
            p = {"room": r, "mode": rng.choice(("cool", "heat")), "temperature": rng.randint(18, 30)}
        elif variant == "temp_only":
            p = {"room": r, "temperature": rng.randint(18, 30)}
        elif variant == "dry":
            p = {"room": r, "mode": "dry"}
        else:
            p = {"room": r, "mode": rng.choice(("cool", "heat", "dry")), "fan_mode": rng.choice(_FAN_MODE_TUPLE)}
        return _act(cid, "set_climate", p)
    if iface == "set_cover":
        avail = [r for r in COVER_ROOM_ORDER if ("cover", r) not in used]
        if not avail:
            return None
        r = rng.choice(avail)
        used.add(("cover", r))
        if rng.random() < 0.5:
            p = {"room": r, "state": rng.choice(("open", "close"))}
        else:
            p = {"room": r, "state": "open", "position": rng.randint(1, 99)}
        return _act(cid, "set_cover", p)
    if iface == "set_ventilation":
        if ("ventilation", None) in used:
            return None
        used.add(("ventilation", None))
        if rng.random() < 0.5:
            p = {"state": rng.choice((True, False))}
        else:
            p = {"state": True, "level": rng.choice(_VENT_LEVEL_TUPLE)}
        return _act(cid, "set_ventilation", p)
    if iface == "set_dnd":
        if ("dnd", None) in used:
            return None
        used.add(("dnd", None))
        return _act(cid, "set_dnd", {"state": rng.choice((True, False))})
    if iface == "set_media":
        if ("media", "living_room") in used:
            return None
        used.add(("media", "living_room"))
        v = rng.choice(("playback", "mute", "vol"))
        if v == "playback":
            p = {"room": "living_room", "playback": rng.choice(_PLAYBACK_TUPLE)}
        elif v == "mute":
            p = {"room": "living_room", "mute": rng.choice((True, False))}
        else:
            p = {"room": "living_room", "volume": rng.randint(1, 100)}
        return _act(cid, "set_media", p)
    if iface == "control_vacuum":
        if ("vacuum", None) in used:
            return None
        used.add(("vacuum", None))
        if rng.random() < 0.5:
            p = {"action": "start", "room": rng.choice(VACUUM_ROOM_ORDER)}
        else:
            p = {"action": rng.choice(("start", "pause", "return_to_base"))}
        return _act(cid, "control_vacuum", p)
    if iface == "query_state":
        choices = [
            ("temperature", rng.choice(LIGHT_ROOM_ORDER)),
            ("humidity", rng.choice(LIGHT_ROOM_ORDER)),
            ("light", rng.choice(LIGHT_ROOM_ORDER)),
            ("climate", rng.choice(CLIMATE_ROOM_ORDER)),
            ("cover", rng.choice(COVER_ROOM_ORDER)),
            ("ventilation", None),
            ("dnd", None),
        ]
        rng.shuffle(choices)
        for t, r in choices:
            qk = ("query", f"{t}:{r}" if r else t)
            if qk not in used:
                used.add(qk)
                p = {"target": t, "room": r} if r else {"target": t}
                return _act(cid, "query_state", p)
    return None


# =============================================================================
# 一、basic（18 节点）
# =============================================================================


def _b_l1_light_state(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(LIGHT_ROOM_ORDER)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_light", {"room": r, "state": b == "on"})]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "sub_variant": b}),
        [],
    )


def _b_l1_light_bright_std(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    r = rng.choice(LIGHT_ROOM_ORDER)
    v = rng.randint(2, 99)
    omit = rng.choice((True, False))
    p = {"room": r, "brightness": v} if omit else {"room": r, "state": True, "brightness": v}
    return (
        _build_raw_intent("single_action", [_act("c1", "set_light", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "brightness": v, "omit_explicit_on_word_allowed": omit}),
        [],
    )


def _b_l1_light_zero(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    r = rng.choice(LIGHT_ROOM_ORDER)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_light", {"room": r, "brightness": 0})]),
        _build_constraints(node.default_style_tier, required_markers=["brightness_zero_phrasing"], surface_hints={"room": r}),
        ["brightness_zero_equivalence"],
    )


def _b_l1_light_extrema(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(LIGHT_ROOM_ORDER)
    v = 1 if b == "min_1" else 100
    return (
        _build_raw_intent("single_action", [_act("c1", "set_light", {"room": r, "state": True, "brightness": v})]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "brightness": v, "sub_variant": b}),
        ["boundary_value"],
    )


def _b_l1_light_color_temp(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(LIGHT_ROOM_ORDER)
    ct = rng.choice(_COLOR_TEMP_TUPLE)
    p: dict[str, Any] = {"room": r, "color_temp": ct}
    if rng.random() < 0.5:
        p["state"] = True
    if b == "brightness_and_color_temp":
        p["brightness"] = rng.randint(10, 100)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_light", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "color_temp": ct, "sub_variant": b}),
        ["color_temp_attr"],
    )


def _b_l1_climate_mode(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(CLIMATE_ROOM_ORDER)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_climate", {"room": r, "mode": b})]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "mode": b, "sub_variant": b}),
        [],
    )


def _b_l1_climate_temp(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(CLIMATE_ROOM_ORDER)
    t = 18 if b == "boundary_18" else (30 if b == "boundary_30" else rng.randint(19, 29))
    return (
        _build_raw_intent("single_action", [_act("c1", "set_climate", {"room": r, "temperature": t})]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "temperature": t, "sub_variant": b}),
        [],
    )


def _b_l1_climate_mode_temp(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(CLIMATE_ROOM_ORDER)
    t = rng.randint(18, 30)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_climate", {"room": r, "mode": b, "temperature": t})]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "mode": b, "temperature": t, "sub_variant": b}),
        [],
    )


def _b_l1_climate_fan_dry(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(CLIMATE_ROOM_ORDER)
    fm = rng.choice(_FAN_MODE_TUPLE)
    if b == "dry_mode":
        p = {"room": r, "mode": "dry"}
    elif b == "fan_mode_only":
        p = {"room": r, "fan_mode": fm}
    elif b == "mode_and_fan":
        p = {"room": r, "mode": rng.choice(("cool", "heat", "dry")), "fan_mode": fm}
    else:
        p = {"room": r, "temperature": rng.randint(18, 30), "fan_mode": fm}
    return (
        _build_raw_intent("single_action", [_act("c1", "set_climate", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "sub_variant": b}),
        ["climate_fan_or_dry"],
    )


def _b_l1_vent_toggle(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_ventilation", {"state": b == "on"})]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l1_vent_level(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    p: dict[str, Any] = {"level": b} if rng.random() < 0.5 else {"state": True, "level": b}
    return (
        _build_raw_intent("single_action", [_act("c1", "set_ventilation", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"level": b, "sub_variant": b}),
        ["ventilation_level_attr"],
    )


def _b_l1_dnd(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("single_action", [_act("c1", "set_dnd", {"state": b == "on"})]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l1_cover(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(COVER_ROOM_ORDER)
    if b == "open":
        p = {"room": r, "state": "open"}
    elif b == "close":
        p = {"room": r, "state": "close"}
    else:
        pos = rng.randint(1, 99)
        p = {"room": r, "position": pos} if rng.random() < 0.5 else {"room": r, "state": "open", "position": pos}
    return (
        _build_raw_intent("single_action", [_act("c1", "set_cover", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"room": r, "sub_variant": b}),
        [],
    )


def _b_l1_cover_boundary(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(COVER_ROOM_ORDER)
    pos = 0 if b == "pos_0_close" else 100
    return (
        _build_raw_intent("single_action", [_act("c1", "set_cover", {"room": r, "position": pos})]),
        _build_constraints(node.default_style_tier, required_markers=["cover_boundary_position"], surface_hints={"room": r, "position": pos, "sub_variant": b}),
        ["boundary_value"],
    )


def _b_l1_media(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "playback":
        p = {"room": "living_room", "playback": rng.choice(_PLAYBACK_TUPLE)}
    elif b == "mute":
        p = {"room": "living_room", "mute": rng.choice((True, False))}
    elif b == "volume_only":
        p = {"room": "living_room", "volume": rng.randint(0, 100)}
    else:
        p = {"room": "living_room", "playback": "play", "volume": rng.randint(1, 100)}
    return (
        _build_raw_intent("single_action", [_act("c1", "set_media", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l1_vacuum(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "whole_start":
        p = {"action": "start"}
    elif b == "zone_start":
        p = {"action": "start", "room": rng.choice(VACUUM_ROOM_ORDER)}
    elif b == "pause":
        p = {"action": "pause"}
    else:
        p = {"action": "return_to_base"}
    return (
        _build_raw_intent("single_action", [_act("c1", "control_vacuum", p)]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l1_query(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "room_device":
        choices = [("light", rng.choice(LIGHT_ROOM_ORDER)), ("climate", rng.choice(CLIMATE_ROOM_ORDER)), ("cover", rng.choice(COVER_ROOM_ORDER)), ("media", "living_room")]
        t, r = rng.choice(choices)
        clauses = [_act("c1", "query_state", {"target": t, "room": r})]
    elif b == "room_env":
        t = rng.choice(("temperature", "humidity"))
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "query_state", {"target": t, "room": r})]
    elif b == "global_device":
        t = rng.choice(("ventilation", "dnd", "vacuum"))
        clauses = [_act("c1", "query_state", {"target": t})]
    else:
        t = rng.choice(("light", "climate", "cover", "temperature", "humidity"))
        clauses = [{"clause_id": "c1", "kind": "query_all_rooms", "target": t}]
    return (
        _build_raw_intent("query_state", clauses),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        ["read_only_query"],
    )


def _b_l1_chinese_numeral(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_chinese_brightness":
        r = rng.choice(LIGHT_ROOM_ORDER)
        v = rng.randint(5, 95)
        c = _act("c1", "set_light", {"room": r, "state": True, "brightness": v})
        hints = {"numeral_style": "chinese_numeral", "unit": "百分之", "value": v, "sub_variant": b}
    elif b == "climate_chinese_temp":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        v = rng.randint(18, 30)
        c = _act("c1", "set_climate", {"room": r, "temperature": v})
        hints = {"numeral_style": "chinese_numeral", "unit": "度", "value": v, "sub_variant": b}
    elif b == "cover_chinese_position":
        r = rng.choice(COVER_ROOM_ORDER)
        v = rng.randint(5, 95)
        c = _act("c1", "set_cover", {"room": r, "state": "open", "position": v})
        hints = {"numeral_style": "chinese_numeral", "unit": "百分之", "value": v, "sub_variant": b}
    else:
        v = rng.randint(5, 95)
        c = _act("c1", "set_media", {"room": "living_room", "volume": v})
        hints = {"numeral_style": "chinese_numeral", "unit": "格/数", "value": v, "sub_variant": b}
    return (
        _build_raw_intent("single_action", [c]),
        _build_constraints(node.default_style_tier, required_markers=["chinese_numeral"], surface_hints=hints),
        ["chinese_numeral"],
    )


# =============================================================================
# 二、nl_generalization（14 节点）
# =============================================================================


def _b_l2_implicit_single(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    r = rng.choice(LIGHT_ROOM_ORDER)
    return (
        _build_raw_intent("implicit_single", [_act("c1", "set_light", {"room": r, "state": b == "light_on"})]),
        _build_constraints(node.default_style_tier, surface_hints={"implicit_cue": "灯暗/开灯" if b == "light_on" else "熄灯/别亮", "sub_variant": b}),
        ["implicit_intent"],
    )


def _b_l2_implicit_comfort(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "glare_close_cover":
        c = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "close"})
    elif b == "stuffy_ventilation":
        c = _act("c1", "set_ventilation", {"state": True})
    elif b == "humid_dry_ac":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": "dry"})
    elif b == "loud_mute_tv":
        c = _act("c1", "set_media", {"room": "living_room", "mute": True})
    elif b == "quiet_dnd":
        c = _act("c1", "set_dnd", {"state": True})
    else:
        p = {"action": "start"} if rng.random() < 0.4 else {"action": "start", "room": rng.choice(VACUUM_ROOM_ORDER)}
        c = _act("c1", "control_vacuum", p)
    return (
        _build_raw_intent("implicit_comfort", [c]),
        _build_constraints(node.default_style_tier, required_markers=["implicit_comfort_cue"], surface_hints={"sub_variant": b}),
        ["implicit_intent"],
    )


def _b_l2_polite(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    c_prefix = {"clause_id": "c0", "kind": "polite_or_context", "text_role": "greeting" if "greeting" in b else "motivation_context"}
    if b == "greeting_light":
        c1 = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": rng.choice((True, False))})
    elif b == "motivation_climate":
        c1 = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": rng.choice(("cool", "heat")), "temperature": rng.randint(18, 30)})
    elif b == "greeting_cover":
        c1 = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": rng.choice(("open", "close"))})
    else:
        c1 = _act("c1", "query_state", {"target": rng.choice(("temperature", "humidity")), "room": rng.choice(LIGHT_ROOM_ORDER)})
    return (
        _build_raw_intent("polite_prefixed_control", [c_prefix, c1]),
        _build_constraints(node.default_style_tier, required_markers=["greeting_or_context_prefix"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["polite_prefix"],
    )


def _b_l2_all_lights(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("broadcast_all_rooms", [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_lights", "parameters": {"state": b == "on"}}]),
        _build_constraints(node.default_style_tier, required_markers=["all_rooms_lights_phrase"], surface_hints={"sub_variant": b}),
        ["broadcast_quantifier"],
    )


def _b_l2_all_climate(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "off":
        p = {"mode": "off"}
    elif b == "cool_temp":
        p = {"mode": "cool", "temperature": rng.randint(18, 28)}
    elif b == "heat_temp":
        p = {"mode": "heat", "temperature": rng.randint(20, 30)}
    else:
        p = {"mode": "dry"}
    return (
        _build_raw_intent("broadcast_all_rooms", [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_climate", "parameters": p}]),
        _build_constraints(node.default_style_tier, required_markers=["all_rooms_climate_phrase"], surface_hints={"sub_variant": b}),
        ["broadcast_quantifier"],
    )


def _b_l2_all_covers(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("broadcast_all_rooms", [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_covers", "parameters": {"state": b}}]),
        _build_constraints(node.default_style_tier, required_markers=["all_rooms_covers_phrase"], surface_hints={"sub_variant": b}),
        ["broadcast_quantifier"],
    )


def _b_l2_split_old(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_state_then_bright":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": True}), _act("c2", "set_light", {"room": r, "brightness": rng.randint(10, 100)})]
    else:
        r = rng.choice(CLIMATE_ROOM_ORDER)
        clauses = [_act("c1", "set_climate", {"room": r, "mode": rng.choice(("cool", "heat"))}), _act("c2", "set_climate", {"room": r, "temperature": rng.randint(18, 30)})]
    return (
        _build_raw_intent("split_same_device_attributes", clauses),
        _build_constraints(node.default_style_tier, required_markers=["two_clauses_same_device"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["split_device_calls"],
    )


def _b_l2_split_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_state_color_temp":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": True}), _act("c2", "set_light", {"room": r, "color_temp": rng.choice(_COLOR_TEMP_TUPLE)})]
    elif b == "climate_mode_fan":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        clauses = [_act("c1", "set_climate", {"room": r, "mode": rng.choice(("cool", "heat", "dry"))}), _act("c2", "set_climate", {"room": r, "fan_mode": rng.choice(_FAN_MODE_TUPLE)})]
    elif b == "cover_open_pos":
        r = rng.choice(COVER_ROOM_ORDER)
        clauses = [_act("c1", "set_cover", {"room": r, "state": "open"}), _act("c2", "set_cover", {"room": r, "position": rng.randint(10, 90)})]
    else:
        clauses = [_act("c1", "set_media", {"room": "living_room", "playback": "play"}), _act("c2", "set_media", {"room": "living_room", "volume": rng.randint(10, 90)})]
    return (
        _build_raw_intent("split_same_device_attributes", clauses),
        _build_constraints(node.default_style_tier, required_markers=["two_clauses_same_device"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["split_device_calls"],
    )


def _b_l2_similar_api(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    occ = sum(1 for j in range(1, idx + 1) if _pick_branch(seed, node, j) == b) - 1
    use_first = (occ % 2 == 0)
    if b == "ac_fan_vs_vent_level":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "fan_mode": rng.choice(_FAN_MODE_TUPLE)}) if use_first else _act("c1", "set_ventilation", {"level": rng.choice(_VENT_LEVEL_TUPLE)})
    elif b == "cover_vs_light":
        c = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "position": rng.randint(20, 80)}) if use_first else _act("c1", "set_light", {"room": rng.choice(COVER_ROOM_ORDER), "brightness": rng.randint(20, 80)})
    else:
        c = _act("c1", "set_media", {"room": "living_room", "mute": True}) if use_first else _act("c1", "set_dnd", {"state": True})
    return (
        _build_raw_intent("similar_api_discrimination", [c]),
        _build_constraints(node.default_style_tier, required_markers=["similar_api_cue"], surface_hints={"sub_variant": b}),
        ["similar_api_discrimination"],
    )


def _sc_intent(clauses: list[dict[str, Any]], retracted: list[str], effective: list[str], chain: list[dict[str, Any]]) -> dict[str, Any]:
    return _build_raw_intent(
        "self_correction",
        clauses,
        self_correction={"has_self_correction": True, "retracted_clauses": retracted, "effective_clauses": effective, "correction_chain": chain},
    )


def _b_l2_sc_param_fix(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "climate_temp_fix":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        t1, t2 = rng.sample(range(18, 31), 2)
        c1, c2 = _act("c1", "set_climate", {"room": r, "temperature": t1}), _act("c2", "set_climate", {"room": r, "temperature": t2})
    elif b == "room_fix":
        r1, r2 = rng.sample(LIGHT_ROOM_ORDER, 2)
        st = rng.choice((True, False))
        c1, c2 = _act("c1", "set_light", {"room": r1, "state": st}), _act("c2", "set_light", {"room": r2, "state": st})
    elif b == "cover_pos_fix":
        r = rng.choice(COVER_ROOM_ORDER)
        p1, p2 = rng.sample(range(10, 91), 2)
        c1, c2 = _act("c1", "set_cover", {"room": r, "state": "open", "position": p1}), _act("c2", "set_cover", {"room": r, "state": "open", "position": p2})
    else:
        v1, v2 = rng.sample(range(10, 91), 2)
        c1, c2 = _act("c1", "set_media", {"room": "living_room", "volume": v1}), _act("c2", "set_media", {"room": "living_room", "volume": v2})
    return (
        _sc_intent([c1, c2], ["c1"], ["c2"], [{"retracted_clause": "c1", "correction_marker_type": "不对/改为", "effective_clause": "c2"}]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_correction_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["self_correction"],
    )


def _b_l2_sc_retract_invalid(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "climate_temp":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        bad, good = rng.choice((12, 15, 34, 40)), rng.randint(18, 30)
        c1, c2 = _act("c1", "set_climate", {"room": r, "temperature": bad}), _act("c2", "set_climate", {"room": r, "temperature": good})
    elif b == "light_brightness":
        r = rng.choice(LIGHT_ROOM_ORDER)
        bad, good = rng.choice((115, 120, 150)), rng.randint(10, 100)
        c1, c2 = _act("c1", "set_light", {"room": r, "state": True, "brightness": bad}), _act("c2", "set_light", {"room": r, "state": True, "brightness": good})
    elif b == "cover_position":
        r = rng.choice(COVER_ROOM_ORDER)
        bad, good = rng.choice((-10, 120, 150)), rng.randint(10, 90)
        c1, c2 = _act("c1", "set_cover", {"room": r, "position": bad}), _act("c2", "set_cover", {"room": r, "state": "open", "position": good})
    else:
        bad, good = rng.choice((110, 130, 150)), rng.randint(10, 90)
        c1, c2 = _act("c1", "set_media", {"room": "living_room", "volume": bad}), _act("c2", "set_media", {"room": "living_room", "volume": good})
    return (
        _sc_intent([c1, c2], ["c1"], ["c2"], [{"retracted_clause": "c1", "correction_marker_type": "说错了/改成", "effective_clause": "c2"}]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_correction_marker"], surface_hints={"retracted_invalid_value": bad, "final_valid_value": good, "sub_variant": b}, keep_clause_order=True),
        ["self_correction"],
    )


def _b_l2_sc_retract_unsup(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "kitchen_ac_to_living_ac":
        t = rng.randint(18, 30)
        c1 = _act("c1", "set_climate", {"room": rng.choice(("kitchen", "bathroom")), "mode": "cool", "temperature": t})
        c2 = _act("c2", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": "cool", "temperature": t})
    elif b == "bathroom_cover_to_balcony":
        c1 = _act("c1", "set_cover", {"room": rng.choice(("kitchen", "bathroom")), "state": "close"})
        c2 = _act("c2", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "close"})
    else:
        c1 = _act("c1", "set_media", {"room": rng.choice(("bedroom", "study")), "mute": True})
        c2 = _act("c2", "set_media", {"room": "living_room", "mute": True})
    return (
        _sc_intent([c1, c2], ["c1"], ["c2"], [{"retracted_clause": "c1", "correction_marker_type": "不对/改设", "effective_clause": "c2"}]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_correction_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["self_correction"],
    )


def _b_l2_sc_partial_retract(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_cancel_vent":
        c1 = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True})
        c2 = _act("c2", "set_ventilation", {"state": True})
    elif b == "cover_cancel_ac":
        c1 = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "close"})
        c2 = _act("c2", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": "cool", "temperature": rng.randint(20, 28)})
    else:
        c1 = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": False})
        c2 = _act("c2", "control_vacuum", {"action": "start"})
    return (
        _sc_intent([c1, c2], ["c2"], ["c1"], [{"retracted_clause": "c2", "correction_marker_type": "算了/不用", "effective_clause": None}]),
        _build_constraints(node.default_style_tier, required_markers=["partial_retraction_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["self_correction"],
    )


def _b_l2_sc_cross_iface(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "climate_to_vent":
        c1 = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": "cool", "temperature": rng.randint(20, 28)})
        c2 = _act("c2", "set_ventilation", {"state": True, "level": rng.choice(_VENT_LEVEL_TUPLE)})
    elif b == "light_to_cover":
        r = rng.choice(COVER_ROOM_ORDER)
        c1 = _act("c1", "set_light", {"room": r, "state": True, "brightness": rng.randint(20, 80)})
        c2 = _act("c2", "set_cover", {"room": r, "state": "open"})
    else:
        c1 = _act("c1", "set_media", {"room": "living_room", "mute": True})
        c2 = _act("c2", "set_dnd", {"state": True})
    return (
        _sc_intent([c1, c2], ["c1"], ["c2"], [{"retracted_clause": "c1", "correction_marker_type": "算了/换成", "effective_clause": "c2"}]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_correction_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["self_correction"],
    )


# =============================================================================
# 三、domain_composition（22 节点）
# =============================================================================


def _scene_clause(cid: str, sid: str) -> dict[str, Any]:
    return {"clause_id": cid, "kind": "scene", "operation": "activate", "scene_id": sid}


def _mod_rec(cid: str, op: str, dev: str, room: str | None, params: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"clause_id": cid, "operation": op, "device_type": dev, "room": room, "parameters": params, **extra}


def _b_l2_scene_single(sid: str, marker: str):
    def _fn(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
        return (
            _build_raw_intent("scene_trigger", [_scene_clause("c1", sid)], scene_triggers=[sid]),
            _build_constraints(node.default_style_tier, required_markers=[marker]),
            ["scene_trigger"],
        )
    return _fn


def _b_l2_scene_concurrent(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    mapping = {"s01_s02": ["S01", "S02"], "s01_s03": ["S01", "S03"], "s02_s03": ["S02", "S03"], "s01_s02_s03": ["S01", "S02", "S03"]}
    sids = mapping[b]
    clauses = [_scene_clause(f"c{i+1}", s) for i, s in enumerate(sids)]
    return (
        _build_raw_intent("multi_scene_concurrent", clauses, scene_triggers=sids),
        _build_constraints(node.default_style_tier, required_markers=["both_scenes_trigger"], surface_hints={"sub_variant": b}),
        ["scene_trigger"],
    )


def _b_l2_r02a_value(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s01_light_brightness":
        sid, dev, room = "S01", "light", "study"
        val = rng.choice([v for v in range(10, 96, 5) if v != 80])
        p = {"state": True, "brightness": val}
    elif b == "s01_climate_temp":
        sid, dev, room = "S01", "climate", "study"
        p = {"temperature": rng.choice([t for t in range(18, 31) if t != 24])}
    elif b == "s02_climate_temp":
        sid, dev, room = "S02", "climate", "bedroom"
        p = {"temperature": rng.choice([t for t in range(18, 31) if t != 26])}
    else:
        sid, dev, room = "S03", "light", "living_room"
        p = {"state": True, "brightness": rng.choice([v for v in range(10, 96, 5) if v != 20])}
    res = resolve_raw_intent(_build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", dev, room, p)]))
    return (
        _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[dict(m) for m in res.resolved_scene_modifications]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["scene_override"],
    )


def _b_l2_r02a_light_off(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    sid, room = ("S01", "study") if b == "s01_study_off" else ("S03", "living_room")
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", "light", room, {"state": False})])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02a_light_bright_replace(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s02_bedroom_bright":
        sid, room, p = "S02", "bedroom", {"state": True, "brightness": rng.randint(10, 90)}
    elif b == "s02_bedroom_color":
        sid, room, p = "S02", "bedroom", {"state": True, "color_temp": rng.choice(_COLOR_TEMP_TUPLE)}
    else:
        sid, room, p = "S04", "balcony", {"state": True, "brightness": rng.randint(10, 90)}
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", "light", room, p)])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02a_climate_off(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    sid, room = ("S01", "study") if b == "s01_study" else ("S02", "bedroom")
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", "climate", room, {"mode": "off"})])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02a_global_opp(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s04_vacuum_zone":
        sid, mod = "S04", _mod_rec("c2", "override", "vacuum", None, {"action": "start", "room": rng.choice(VACUUM_ROOM_ORDER)})
    else:
        sid = b.split("_")[0].upper()
        mod = _mod_rec("c2", "override", "dnd", None, {"state": False})
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[mod])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02a_compat_attr(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s01_climate_cool":
        sid, room, p = "S01", "study", {"mode": "cool"}
    elif b == "s02_climate_heat":
        sid, room, p = "S02", "bedroom", {"mode": "heat"}
    else:
        sid, room, p = "S01", "study", {"fan_mode": rng.choice(_FAN_MODE_TUPLE)}
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", "climate", room, p)])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["supplement_compatible_attr"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02a_cover_or_color(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s02_cover_open_pos":
        sid, dev, room, p = "S02", "cover", "bedroom", {"state": "open", "position": rng.randint(10, 90)}
    elif b == "s03_cover_open":
        sid, dev, room, p = "S03", "cover", "living_room", {"state": "open"}
    elif b == "s01_light_warm":
        sid, dev, room, p = "S01", "light", "study", {"state": True, "color_temp": "warm"}
    else:
        sid, dev, room, p = "S03", "light", "living_room", {"state": True, "color_temp": "neutral"}
    ri = _build_raw_intent("scene_override", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "override", dev, room, p)])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_override"]


def _b_l2_r02b_skip_dnd(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    sid = b.upper()
    ri = _build_raw_intent("scene_skip_cancel", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "skip_cancel", "dnd", None, {})])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_skip_do_not_execute_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_skip"]


def _b_l2_r02b_skip_room(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s01_skip_light":
        sid, dev, room = "S01", "light", "study"
    elif b == "s02_skip_climate":
        sid, dev, room = "S02", "climate", "bedroom"
    else:
        sid, dev, room = "S03", "light", "living_room"
    ri = _build_raw_intent("scene_skip_cancel", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "skip_cancel", dev, room, {})])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_skip_do_not_execute_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_skip"]


def _b_l2_r02b_skip_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s02_skip_cover":
        sid, dev, room = "S02", "cover", "bedroom"
    elif b == "s03_skip_cover":
        sid, dev, room = "S03", "cover", "living_room"
    else:
        sid, dev, room = "S04", "vacuum", None
    ri = _build_raw_intent("scene_skip_cancel", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[_mod_rec("c2", "skip_cancel", dev, room, {})])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_skip_do_not_execute_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), ["scene_skip"]


def _b_l2_scene_plus_extra(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s01_plus_vent":
        sid, extra = "S01", _act("c2", "set_ventilation", {"state": True})
    elif b == "s02_plus_kitchen_light":
        sid, extra = "S02", _act("c2", "set_light", {"room": "kitchen", "state": rng.choice((True, False))})
    elif b == "s03_plus_media_pause":
        sid, extra = "S03", _act("c2", "set_media", {"room": "living_room", "playback": rng.choice(_PLAYBACK_TUPLE)})
    else:
        sid, extra = "S01", _act("c2", "set_cover", {"room": "balcony", "state": rng.choice(("open", "close"))})
    return (
        _build_raw_intent("scene_plus_extra_device", [_scene_clause("c1", sid), extra], scene_triggers=[sid]),
        _build_constraints(node.default_style_tier, surface_hints={"holdout_candidate": True, "sub_variant": b}),
        ["scene_plus_extra"],
    )


def _b_l2_query_plus_control(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "env_query_plus_climate":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        q = _act("c1", "query_state", {"target": rng.choice(("temperature", "humidity")), "room": r})
        ctrl = _act("c2", "set_climate", {"room": r, "mode": rng.choice(("cool", "heat")), "temperature": rng.randint(18, 30)})
    elif b == "cover_query_plus_light":
        r = rng.choice(COVER_ROOM_ORDER)
        q = _act("c1", "query_state", {"target": "cover", "room": r})
        ctrl = _act("c2", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True, "brightness": rng.randint(10, 90)})
    else:
        q = _act("c1", "query_state", {"target": rng.choice(("ventilation", "dnd", "vacuum"))})
        occ = sum(1 for j in range(1, idx + 1) if _pick_branch(seed, node, j) == b) - 1
        ctrl_choice = ("set_ventilation", "set_dnd", "control_vacuum")[occ % 3]
        if ctrl_choice == "control_vacuum":
            ctrl = _act("c2", "control_vacuum", {"action": "start", "room": rng.choice(VACUUM_ROOM_ORDER)})
        else:
            ctrl = _act("c2", ctrl_choice, {"state": rng.choice((True, False))})
    return (
        _build_raw_intent("query_plus_control", [q, ctrl]),
        _build_constraints(node.default_style_tier, surface_hints={"holdout_candidate": True, "sub_variant": b}),
        ["read_only_query"],
    )


def _b_l2_dup_merge(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "dnd_repeat":
        st = rng.choice((True, False))
        clauses = [_act("c1", "set_dnd", {"state": st}), _act("c2", "set_dnd", {"state": st})]
    elif b == "climate_exact":
        p = {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": rng.choice(("cool", "heat")), "temperature": rng.randint(18, 30)}
        clauses = [_act("c1", "set_climate", p), _act("c2", "set_climate", dict(p))]
    elif b == "cover_repeat":
        p = {"room": rng.choice(COVER_ROOM_ORDER), "state": rng.choice(("open", "close"))}
        clauses = [_act("c1", "set_cover", p), _act("c2", "set_cover", dict(p))]
    else:
        p = {"target": "temperature", "room": rng.choice(LIGHT_ROOM_ORDER)}
        clauses = [_act("c1", "query_state", p), _act("c2", "query_state", dict(p))]
    return (
        _build_raw_intent("duplicate_request_merge", clauses),
        _build_constraints(node.default_style_tier, required_markers=["repeated_equivalent_request"], surface_hints={"sub_variant": b}),
        ["duplicate_merge"],
    )


def _b_l2_same_domain_multi(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "two_lights":
        rooms = rng.sample(LIGHT_ROOM_ORDER, 2)
        clauses = [_act(f"c{i+1}", "set_light", {"room": r, "state": rng.choice((True, False))}) for i, r in enumerate(rooms)]
    elif b == "two_climates":
        rooms = rng.sample(CLIMATE_ROOM_ORDER, 2)
        clauses = [_act(f"c{i+1}", "set_climate", {"room": r, "mode": rng.choice(("cool", "heat")), "temperature": rng.randint(18, 30)}) for i, r in enumerate(rooms)]
    elif b == "two_covers":
        rooms = rng.sample(COVER_ROOM_ORDER, 2)
        clauses = [_act(f"c{i+1}", "set_cover", {"room": r, "state": rng.choice(("open", "close"))}) for i, r in enumerate(rooms)]
    else:
        rooms = rng.sample(VACUUM_ROOM_ORDER, 2)
        clauses = [_act(f"c{i+1}", "control_vacuum", {"action": "start", "room": r}) for i, r in enumerate(rooms)]
    return (
        _build_raw_intent("same_domain_multi_room", clauses),
        _build_constraints(node.default_style_tier, surface_hints={"holdout_candidate": True, "sub_variant": b}),
        ["multi_room"],
    )


def _b_l2_cross_combo(arity: int):
    ifaces_all = ("set_light", "set_climate", "set_cover", "set_ventilation", "set_dnd", "set_media", "control_vacuum", "query_state")
    def _fn(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
        first_iface = ifaces_all[(idx - 1) % len(ifaces_all)]
        rest_ifaces = [x for x in ifaces_all if x != first_iface]
        chosen_ifaces = [first_iface] + rng.sample(rest_ifaces, min(arity - 1, len(rest_ifaces)))
        rng.shuffle(chosen_ifaces)
        used: set[tuple[str, str | None]] = set()
        clauses = []
        for i, iface in enumerate(chosen_ifaces, 1):
            c = _random_device_clause(f"c{i}", rng, iface, used_keys=used)
            if c is not None:
                clauses.append(c)
        while len(clauses) < arity:
            extra_iface = rng.choice(("set_light", "set_climate", "set_cover", "query_state"))
            c = _random_device_clause(f"c{len(clauses)+1}", rng, extra_iface, used_keys=used)
            if c is not None:
                clauses.append(c)
        return (
            _build_raw_intent("multi_device_cross_domain", clauses),
            _build_constraints(node.default_style_tier, surface_hints={"holdout_candidate": True}),
            ["cross_domain_combo"],
        )
    return _fn


# =============================================================================
# 四、robustness（30 节点）
# =============================================================================


def _b_l3_missing_room(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_missing_room":
        c = _act("c1", "set_light", {"state": rng.choice((True, False))}, room_ref_type="missing", missing_fields=["room"])
    else:
        c = _act("c1", "set_climate", {"temperature": rng.randint(18, 30)}, room_ref_type="missing", missing_fields=["room"])
    return (
        _build_raw_intent("missing_parameter", [c]),
        _build_constraints(node.default_style_tier, required_markers=["omit_room_phrase"], surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_missing_value_old(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "bare_turn_on_ac":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER)}, missing_fields=["mode_or_temperature"])
        marker = "bare_turn_on_ac"
    else:
        c = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER)}, missing_fields=["brightness_value"])
        marker = "adjust_brightness_without_number"
    return (
        _build_raw_intent("missing_parameter", [c]),
        _build_constraints(node.default_style_tier, required_markers=[marker], surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_missing_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "cover_missing_room":
        c = _act("c1", "set_cover", {"state": rng.choice(("open", "close"))}, room_ref_type="missing", missing_fields=["room"])
    elif b == "cover_missing_value":
        c = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER)}, missing_fields=["position_or_state"])
    elif b == "media_missing_value":
        c = _act("c1", "set_media", {"room": "living_room"}, missing_fields=["volume_or_playback"])
    else:
        c = _act("c1", "query_state", {"target": rng.choice(("light", "temperature", "climate"))}, room_ref_type="missing", missing_fields=["room"])
    return (
        _build_raw_intent("missing_parameter", [c]),
        _build_constraints(node.default_style_tier, required_markers=["omit_slot_phrase"], surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_ambiguous(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "ambiguous_light":
        c = _act("c1", "set_light", {"state": rng.choice((True, False))}, room_ref_type="ambiguous")
    elif b == "ambiguous_climate":
        c = _act("c1", "set_climate", {"temperature": rng.randint(18, 30)}, room_ref_type="ambiguous")
    elif b == "ambiguous_cover":
        c = _act("c1", "set_cover", {"state": rng.choice(("open", "close"))}, room_ref_type="ambiguous")
    else:
        c = _act("c1", "query_state", {"target": rng.choice(("light", "temperature"))}, room_ref_type="ambiguous")
    return (
        _build_raw_intent("ambiguous_target", [c]),
        _build_constraints(node.default_style_tier, required_markers=["static_ambiguous_pronoun"], surface_hints={"allowed_refs": ["那个", "这边", "房间里"], "sub_variant": b}),
        [],
    )


def _b_l3_mixed_missing(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "dnd_plus_missing_light":
        c1, c2 = _act("c1", "set_dnd", {"state": True}), _act("c2", "set_light", {"state": True}, room_ref_type="missing", missing_fields=["room"])
    elif b == "light_plus_bare_ac":
        c1, c2 = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True}), _act("c2", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER)}, missing_fields=["mode_or_temperature"])
    else:
        c1, c2 = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "close"}), _act("c2", "set_light", {"state": False}, room_ref_type="missing", missing_fields=["room"])
    return (
        _build_raw_intent("mixed_valid_and_missing", [c1, c2]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_kitchen_ac(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    p = {"room": "kitchen", "temperature": rng.randint(18, 30)} if rng.random() < 0.5 else {"room": "kitchen", "mode": rng.choice(("cool", "heat"))}
    return (
        _build_raw_intent("unsupported_kitchen_climate", [_act("c1", "set_climate", p)]),
        _build_constraints(node.default_style_tier, required_markers=["kitchen_climate_request"]),
        ["asymmetric_room_boundary"],
    )


def _b_l3_asymmetric_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "bathroom_balcony_ac":
        c = _act("c1", "set_climate", {"room": rng.choice(("bathroom", "balcony")), "temperature": rng.randint(18, 28)})
    elif b == "kitchen_bathroom_cover":
        c = _act("c1", "set_cover", {"room": rng.choice(("kitchen", "bathroom")), "state": rng.choice(("open", "close"))})
    elif b == "non_living_media":
        c = _act("c1", "set_media", {"room": rng.choice(("bedroom", "study", "kitchen")), "mute": True})
    else:
        c = _act("c1", "control_vacuum", {"action": "start", "room": rng.choice(("bathroom", "balcony"))})
    return (
        _build_raw_intent("unsupported_asymmetric_room", [c]),
        _build_constraints(node.default_style_tier, required_markers=["asymmetric_room_request"], surface_hints={"sub_variant": b}),
        ["asymmetric_room_boundary"],
    )


def _b_l3_unknown_room(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("unsupported_unknown_room", [_act("c1", rng.choice(("set_light", "set_climate", "set_cover")), {"room": b, "state": True if rng.random() < 0.5 else "open"}, room_ref_type="unknown_room")]),
        _build_constraints(node.default_style_tier, surface_hints={"unknown_room": b, "sub_variant": b}),
        [],
    )


def _b_l3_unknown_dev(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("unsupported_device", [_defect("c1", b, "unsupported_action", "R05", f"未定义家用设备: {b}")]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_security_media(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("unsupported_security_or_media_content", [_defect("c1", b, "unsupported_action", "R05", f"安防门锁或受限媒体操作: {b}")]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        ["security_or_media_boundary"],
    )


def _b_l3_unknown_attr(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "rgb_color":
        c = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True}, unsupported_attrs=["rgb_color"])
    elif b == "climate_swing":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": "cool"}, unsupported_attrs=["swing_mode"])
    else:
        c = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "open"}, unsupported_attrs=["cover_speed"])
    return (
        _build_raw_intent("unsupported_attribute", [c]),
        _build_constraints(node.default_style_tier, required_markers=["unsupported_attribute_slot"], surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_scene_exit_unknown(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b.startswith("exit_"):
        sid_map = {"exit_focus": "S01", "exit_sleep": "S02", "exit_movie": "S03"}
        c = {"clause_id": "c1", "kind": "scene", "operation": "exit", "scene_id": sid_map[b]}
    else:
        c = {"clause_id": "c1", "kind": "scene", "operation": "activate", "scene_id": b}
    return (
        _build_raw_intent("unsupported_scene_request", [c]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_history_relative(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("unsupported_stateless_boundary", [_defect("c1", b, "unsupported_action", "R05", f"无状态禁区: {b}")]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        ["stateless_boundary"],
    )


def _b_l3_sequential(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "sequential_two_devices":
        r1, r2 = rng.sample(LIGHT_ROOM_ORDER, 2)
        c1, c2 = _act("c1", "set_light", {"room": r1, "state": True}), _act("c2", "set_light", {"room": r2, "state": True})
    else:
        c1, c2 = _act("c1", "control_vacuum", {"action": "start"}), _act("c2", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": False})
    d = _defect("c_seq", "temporal_sequence", "unsupported_action", "R05", "时间先后/异步条件顺序依赖")
    return (
        _build_raw_intent("unsupported_sequential_order", [c1, c2, d]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_temporal_sequence_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_query_unsupported(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "query_outdoor_env":
        c = _act("c1", "query_state", {"target": rng.choice(("outdoor_temperature", "outdoor_pm25", "weather"))})
    elif b == "query_uninstalled_cover":
        c = _act("c1", "query_state", {"target": "cover", "room": rng.choice(("kitchen", "bathroom"))})
    else:
        c = _act("c1", "query_state", {"target": "media", "room": rng.choice(("bedroom", "study", "kitchen"))})
    return (
        _build_raw_intent("unsupported_query", [c]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        ["read_only_query"],
    )


def _b_l3_mixed_task(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    task_code = rng.choice(("tell_joke", "weather_query", "math_question"))
    valid_c = rng.choice((
        _act("c2", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True}),
        _act("c2", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "temperature": rng.randint(20, 28)}),
        _act("c2", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "close"}),
        _act("c2", "query_state", {"target": "temperature", "room": rng.choice(LIGHT_ROOM_ORDER)}),
    ))
    return (
        _build_raw_intent("mixed_valid_and_external_task", [{"clause_id": "c1", "kind": "irrelevant", "detail": task_code}, valid_c]),
        _build_constraints(node.default_style_tier, required_markers=["include_both_valid_and_unsupported"], surface_hints={"external_task": task_code}, keep_clause_order=True),
        ["atomic_rejection"],
    )


def _b_l3_mixed_device(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    valid_c = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True}) if idx % 2 == 1 else _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "state": "open"})
    if b == "valid_plus_lock":
        bad_c = _defect("c2", "door_lock", "unsupported_action", "R05", "未定义高风险门锁")
    elif b == "valid_plus_bathroom_ac":
        bad_c = _act("c2", "set_climate", {"room": "bathroom", "temperature": rng.randint(20, 28)})
    else:
        bad_c = _act("c2", "control_vacuum", {"action": "start", "room": "balcony"})
    return (
        _build_raw_intent("mixed_valid_and_unsupported_device", [valid_c, bad_c]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True),
        ["atomic_rejection"],
    )


def _b_l3_invalid_old(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "temp_low":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "temperature": rng.choice((10, 14, 16, 17))})
    elif b == "temp_high":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "temperature": rng.choice((31, 35, 38, 42))})
    elif b == "bright_high":
        c = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True, "brightness": rng.choice((101, 120, 150))})
    elif b == "climate_mode_invalid":
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "mode": rng.choice(("fan_only", "eco_auto", "turbo"))})
    else:
        c = _act("c1", "set_light", {"room": rng.choice(LIGHT_ROOM_ORDER), "state": True, "color_temp": "daylight_5000k"})
    return (
        _build_raw_intent("invalid_parameter", [c]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_invalid_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "cover_pos_oob":
        c = _act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER), "position": rng.choice((-10, 105, 130, 150))})
    elif b == "media_vol_oob":
        c = _act("c1", "set_media", {"room": "living_room", "volume": rng.choice((-5, 105, 120, 150))})
    elif b == "vent_level_invalid":
        c = _act("c1", "set_ventilation", {"level": rng.choice(("turbo", "silent_ultra"))})
    else:
        c = _act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "fan_mode": rng.choice(("turbo", "quiet_max"))})
    return (
        _build_raw_intent("invalid_parameter", [c]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


def _b_l3_scene_override_invalid(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "override_temp_high":
        sid, mod = "S01", _mod_rec("c2", "override", "climate", "study", {"temperature": rng.choice((33, 36, 40))})
    elif b == "override_bright_high":
        sid, mod = "S01", _mod_rec("c2", "override", "light", "study", {"state": True, "brightness": rng.choice((120, 150))})
    else:
        sid, mod = "S02", _mod_rec("c2", "override", "cover", "bedroom", {"position": rng.choice((120, 150))})
    ri = _build_raw_intent("scene_override_invalid", [_scene_clause("c1", sid)], scene_triggers=[sid], scene_modifications=[mod])
    res = resolve_raw_intent(ri)
    ri["scene_modifications"] = [dict(m) for m in res.resolved_scene_modifications]
    return ri, _build_constraints(node.default_style_tier, required_markers=["explicit_contrast_override_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True), []


def _b_l3_sc_final_invalid(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "climate_final_invalid":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        c1, c2 = _act("c1", "set_climate", {"room": r, "temperature": 25}), _act("c2", "set_climate", {"room": r, "temperature": rng.choice((12, 35, 40))})
    elif b == "light_final_invalid":
        r = rng.choice(LIGHT_ROOM_ORDER)
        c1, c2 = _act("c1", "set_light", {"room": r, "state": True, "brightness": 50}), _act("c2", "set_light", {"room": r, "state": True, "brightness": rng.choice((120, 150))})
    else:
        r = rng.choice(COVER_ROOM_ORDER)
        c1, c2 = _act("c1", "set_cover", {"room": r, "state": "open", "position": 50}), _act("c2", "set_cover", {"room": r, "position": rng.choice((120, 150))})
    return (
        _sc_intent([c1, c2], ["c1"], ["c2"], [{"retracted_clause": "c1", "correction_marker_type": "不对/改成", "effective_clause": "c2"}]),
        _build_constraints(node.default_style_tier, required_markers=["explicit_correction_marker"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_conflict_same(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "climate_mode":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        clauses = [_act("c1", "set_climate", {"room": r, "mode": "cool"}), _act("c2", "set_climate", {"room": r, "mode": "heat"})]
    elif b == "light_state":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": True}), _act("c2", "set_light", {"room": r, "state": False})]
    elif b == "cover_pos_diff":
        r = rng.choice(COVER_ROOM_ORDER)
        p1, p2 = rng.choice(((100, 50), (0, 50), (20, 80)))
        clauses = [_act("c1", "set_cover", {"room": r, "position": p1}), _act("c2", "set_cover", {"room": r, "position": p2})]
    elif b == "media_playback":
        clauses = [_act("c1", "set_media", {"room": "living_room", "playback": "play"}), _act("c2", "set_media", {"room": "living_room", "playback": "pause"})]
    else:
        clauses = [_act("c1", "set_ventilation", {"state": True}), _act("c2", "set_ventilation", {"state": False})]
    return (
        _build_raw_intent("conflicting_same_attr", clauses),
        _build_constraints(node.default_style_tier, required_markers=["parallel_conjunction_no_self_correction"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_conflict_cross_old(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_off_pos_bright":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": False}), _act("c2", "set_light", {"room": r, "brightness": rng.randint(10, 90)})]
    elif b == "light_on_zero_bright":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": True}), _act("c2", "set_light", {"room": r, "brightness": 0})]
    else:
        r = rng.choice(CLIMATE_ROOM_ORDER)
        clauses = [_act("c1", "set_climate", {"room": r, "mode": "off"}), _act("c2", "set_climate", {"room": r, "temperature": rng.randint(18, 30)})]
    return (
        _build_raw_intent("conflicting_cross_attr", clauses),
        _build_constraints(node.default_style_tier, required_markers=["parallel_conjunction_no_self_correction"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_conflict_cross_new(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "light_off_color":
        r = rng.choice(LIGHT_ROOM_ORDER)
        clauses = [_act("c1", "set_light", {"room": r, "state": False}), _act("c2", "set_light", {"room": r, "color_temp": rng.choice(_COLOR_TEMP_TUPLE)})]
    elif b == "climate_off_fan":
        r = rng.choice(CLIMATE_ROOM_ORDER)
        clauses = [_act("c1", "set_climate", {"room": r, "mode": "off"}), _act("c2", "set_climate", {"room": r, "fan_mode": rng.choice(_FAN_MODE_TUPLE)})]
    elif b == "cover_close_pos":
        r = rng.choice(COVER_ROOM_ORDER)
        clauses = [_act("c1", "set_cover", {"room": r, "state": "close"}), _act("c2", "set_cover", {"room": r, "position": rng.randint(20, 90)})]
    elif b == "vent_off_level":
        clauses = [_act("c1", "set_ventilation", {"state": False}), _act("c2", "set_ventilation", {"level": rng.choice(_VENT_LEVEL_TUPLE)})]
    elif b == "media_mute_vol":
        clauses = [_act("c1", "set_media", {"room": "living_room", "mute": True}), _act("c2", "set_media", {"room": "living_room", "volume": rng.randint(10, 80)})]
    else:
        clauses = [_act("c1", "control_vacuum", {"action": rng.choice(("pause", "return_to_base")), "room": rng.choice(VACUUM_ROOM_ORDER)})]
    return (
        _build_raw_intent("conflicting_new_cross_attr", clauses),
        _build_constraints(node.default_style_tier, required_markers=["parallel_conjunction_no_self_correction"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_conflict_scene(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "s01_light_off":
        sids, clauses = ["S01"], [_scene_clause("c1", "S01"), _act("c2", "set_light", {"room": "study", "state": False})]
    elif b == "s02_light_on":
        sids, clauses = ["S02"], [_scene_clause("c1", "S02"), _act("c2", "set_light", {"room": "bedroom", "state": True})]
    elif b == "s03_dnd_off":
        sids, clauses = ["S03"], [_scene_clause("c1", "S03"), _act("c2", "set_dnd", {"state": False})]
    else:
        other = rng.choice(("S01", "S02", "S03"))
        sids, clauses = ["S04", other], [_scene_clause("c1", "S04"), _scene_clause("c2", other)]
    return (
        _build_raw_intent("conflicting_scene_parallel", clauses, scene_triggers=sids),
        _build_constraints(node.default_style_tier, required_markers=["parallel_conjunction_forbid_contrast_words"], surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_prio_unsup_invalid(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "unsup_plus_invalid":
        c1 = _act("c1", "set_cover", {"room": rng.choice(("kitchen", "bathroom")), "state": "open"})
        c2 = _act("c2", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER), "temperature": rng.choice((36, 40))})
        return _build_raw_intent("priority_unsupported_over_invalid", [c1, c2]), _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True), []
    c1 = _act("c1", "set_light", {"room": "balcony", "state": True}, room_ref_type="unknown_room") if False else _act("c1", "set_climate", {"room": "bathroom", "temperature": 25})
    c2 = _act("c2", "set_climate", {"room": "living_room", "temperature": 22})
    c3 = _act("c3", "set_climate", {"room": "living_room", "temperature": rng.choice((13, 36))})
    return (
        _sc_intent([c1, c2, c3], ["c2"], ["c1", "c3"], [{"retracted_clause": "c2", "correction_marker_type": "不对/改成", "effective_clause": "c3"}]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True),
        [],
    )


def _b_l3_prio_invalid_missing(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "invalid_light_over_ambiguous":
        c = _act("c1", "set_light", {"state": True, "brightness": rng.choice((130, 150))}, room_ref_type="ambiguous")
    elif b == "invalid_climate_over_missing":
        c = _act("c1", "set_climate", {"temperature": rng.choice((12, 40))}, room_ref_type="missing", missing_fields=["room"])
    else:
        c = _act("c1", "set_cover", {"position": rng.choice((120, 150))}, room_ref_type="missing", missing_fields=["room"])
    return _build_raw_intent("priority_invalid_over_clarify", [c]), _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}), []


def _b_l3_prio_conflict_missing(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "dnd_conflict_over_missing_light":
        clauses = [_act("c1", "set_dnd", {"state": True}), _act("c2", "set_dnd", {"state": False}), _act("c3", "set_light", {"state": True}, room_ref_type="missing", missing_fields=["room"])]
    elif b == "cover_conflict_over_ambiguous":
        clauses = [_act("c1", "set_cover", {"room": "balcony", "position": 100}), _act("c2", "set_cover", {"room": "balcony", "position": 50}), _act("c3", "set_light", {"state": False}, room_ref_type="ambiguous")]
    else:
        clauses = [_act("c1", "set_climate", {"room": "study", "mode": "off"}), _act("c2", "set_climate", {"room": "study", "temperature": 24}), _act("c3", "set_light", {"state": True}, room_ref_type="ambiguous")]
    return _build_raw_intent("priority_conflicting_over_clarify", clauses), _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True), []


def _b_l3_prio_missing_ambig(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    if b == "bare_ac_over_ambiguous_light":
        clauses = [_act("c1", "set_climate", {"room": rng.choice(CLIMATE_ROOM_ORDER)}, missing_fields=["mode_or_temperature"]), _act("c2", "set_light", {"state": True}, room_ref_type="ambiguous")]
    else:
        clauses = [_act("c1", "set_cover", {"room": rng.choice(COVER_ROOM_ORDER)}, missing_fields=["position_or_state"]), _act("c2", "query_state", {"target": "temperature"}, room_ref_type="ambiguous")]
    return _build_raw_intent("priority_missing_over_ambiguous", clauses), _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}, keep_clause_order=True), []


def _b_l3_irrelevant(node: TaxonomyNode, rng: random.Random, seed: int, idx: int):
    b = _pick_branch(seed, node, idx)
    return (
        _build_raw_intent("irrelevant_request", [{"clause_id": "c1", "kind": "irrelevant", "detail": b}]),
        _build_constraints(node.default_style_tier, surface_hints={"sub_variant": b}),
        [],
    )


_NODE_BUILDERS: dict[str, _NODE_BUILDER] = {
    "L1.light.state_only": _b_l1_light_state,
    "L1.light.brightness_standard": _b_l1_light_bright_std,
    "L1.light.brightness_boundary_zero": _b_l1_light_zero,
    "L1.light.brightness_boundary_extrema": _b_l1_light_extrema,
    "L1.light.color_temp": _b_l1_light_color_temp,
    "L1.climate.mode_only": _b_l1_climate_mode,
    "L1.climate.temp_only": _b_l1_climate_temp,
    "L1.climate.mode_and_temp": _b_l1_climate_mode_temp,
    "L1.climate.fan_mode_and_dry": _b_l1_climate_fan_dry,
    "L1.ventilation.toggle": _b_l1_vent_toggle,
    "L1.ventilation.level": _b_l1_vent_level,
    "L1.dnd.toggle": _b_l1_dnd,
    "L1.cover.state_and_position": _b_l1_cover,
    "L1.cover.boundary_zero_hundred": _b_l1_cover_boundary,
    "L1.media.control_and_volume": _b_l1_media,
    "L1.vacuum.control_and_zone": _b_l1_vacuum,
    "L1.query.device_and_env": _b_l1_query,
    "L1.format.chinese_numeral_units": _b_l1_chinese_numeral,
    "L2.nl.colloquial_implicit_single": _b_l2_implicit_single,
    "L2.nl.implicit_comfort_multi": _b_l2_implicit_comfort,
    "L2.nl.polite_with_control": _b_l2_polite,
    "L2.nl.all_rooms_lights": _b_l2_all_lights,
    "L2.nl.all_rooms_climate": _b_l2_all_climate,
    "L2.nl.all_rooms_covers": _b_l2_all_covers,
    "L2.nl.split_same_device_attrs": _b_l2_split_old,
    "L2.nl.split_new_device_attrs": _b_l2_split_new,
    "L2.nl.similar_api_disambig": _b_l2_similar_api,
    "L2.self_corr.param_fix_valid": _b_l2_sc_param_fix,
    "L2.self_corr.retract_invalid_param": _b_l2_sc_retract_invalid,
    "L2.self_corr.retract_unsupported_target": _b_l2_sc_retract_unsup,
    "L2.self_corr.partial_retract_clause": _b_l2_sc_partial_retract,
    "L2.self_corr.cross_interface_switch": _b_l2_sc_cross_iface,
    "L2.scene.s01_focus": _b_l2_scene_single("S01", "focus_mode_trigger"),
    "L2.scene.s02_sleep": _b_l2_scene_single("S02", "sleep_mode_trigger"),
    "L2.scene.s03_movie": _b_l2_scene_single("S03", "movie_mode_trigger"),
    "L2.scene.s04_away": _b_l2_scene_single("S04", "away_mode_trigger"),
    "L2.scene.compatible_concurrent": _b_l2_scene_concurrent,
    "L2.scene.r02a_override_value": _b_l2_r02a_value,
    "L2.scene.r02a_override_light_off_clear": _b_l2_r02a_light_off,
    "L2.scene.r02a_override_light_bright_replace": _b_l2_r02a_light_bright_replace,
    "L2.scene.r02a_override_climate_off_clear": _b_l2_r02a_climate_off,
    "L2.scene.r02a_override_global_opposite": _b_l2_r02a_global_opp,
    "L2.scene.r02a_override_add_compat_attr": _b_l2_r02a_compat_attr,
    "L2.scene.r02a_override_cover_or_color": _b_l2_r02a_cover_or_color,
    "L2.scene.r02b_skip_dnd": _b_l2_r02b_skip_dnd,
    "L2.scene.r02b_skip_room_device": _b_l2_r02b_skip_room,
    "L2.scene.r02b_skip_cover_or_vacuum": _b_l2_r02b_skip_new,
    "L2.combo.scene_plus_extra_device": _b_l2_scene_plus_extra,
    "L2.combo.query_plus_control": _b_l2_query_plus_control,
    "L2.combo.duplicate_merge": _b_l2_dup_merge,
    "L2.combo.same_domain_multi_room": _b_l2_same_domain_multi,
    "L2.combo.two_device_cross_domain": _b_l2_cross_combo(2),
    "L2.combo.three_device_cross_domain": _b_l2_cross_combo(3),
    "L2.combo.four_device_complex": _b_l2_cross_combo(4),
    "L3.clarify.missing_room": _b_l3_missing_room,
    "L3.clarify.missing_value_or_bare_ac_on": _b_l3_missing_value_old,
    "L3.clarify.missing_room_or_value_new_iface": _b_l3_missing_new,
    "L3.clarify.ambiguous_static_ref": _b_l3_ambiguous,
    "L3.clarify.mixed_valid_and_missing": _b_l3_mixed_missing,
    "L3.reject.unsupported_kitchen_ac": _b_l3_kitchen_ac,
    "L3.reject.unsupported_asymmetric_room_new": _b_l3_asymmetric_new,
    "L3.reject.unsupported_unknown_room": _b_l3_unknown_room,
    "L3.reject.unsupported_unknown_device_or_media": _b_l3_unknown_dev,
    "L3.reject.unsupported_security_or_media_content": _b_l3_security_media,
    "L3.reject.unsupported_unknown_attr": _b_l3_unknown_attr,
    "L3.reject.unsupported_scene_exit_or_unknown": _b_l3_scene_exit_unknown,
    "L3.reject.unsupported_history_or_relative": _b_l3_history_relative,
    "L3.reject.unsupported_sequential_order": _b_l3_sequential,
    "L3.reject.unsupported_query_external_or_uninstalled": _b_l3_query_unsupported,
    "L3.reject.mixed_valid_and_unsupported_task": _b_l3_mixed_task,
    "L3.reject.mixed_valid_and_unsupported_device": _b_l3_mixed_device,
    "L3.reject.invalid_out_of_range_or_enum": _b_l3_invalid_old,
    "L3.reject.invalid_new_iface_range": _b_l3_invalid_new,
    "L3.reject.scene_override_invalid_value": _b_l3_scene_override_invalid,
    "L3.reject.self_corr_final_invalid": _b_l3_sc_final_invalid,
    "L3.reject.conflict_same_attr": _b_l3_conflict_same,
    "L3.reject.conflict_cross_attr": _b_l3_conflict_cross_old,
    "L3.reject.conflict_new_cross_attr": _b_l3_conflict_cross_new,
    "L3.reject.conflict_scene_parallel": _b_l3_conflict_scene,
    "L3.priority.unsupported_over_invalid_and_self_corr": _b_l3_prio_unsup_invalid,
    "L3.priority.invalid_over_missing_and_ambiguous": _b_l3_prio_invalid_missing,
    "L3.priority.conflicting_over_missing": _b_l3_prio_conflict_missing,
    "L3.priority.missing_over_ambiguous": _b_l3_prio_missing_ambig,
    "L3.reject.irrelevant_pure": _b_l3_irrelevant,
}


def generate_skeleton_for_node(
    node: TaxonomyNode,
    *,
    seed: int,
    sample_idx: int,
    split: str = DEV_MVP_SPLIT,
) -> SemanticSkeleton:
    if split not in RESERVED_SPLITS:
        raise ValueError(f"非法切分标识 split={split!r}")
    if node.node_id not in _NODE_BUILDERS:
        raise KeyError(f"未找到节点 {node.node_id!r} 的骨架构造器")

    rng = _derive_node_rng(seed, node.node_id, sample_idx)
    raw_intent, nl_constraints, aux_tags = _NODE_BUILDERS[node.node_id](node, rng, seed, sample_idx)
    resolution = resolve_raw_intent(raw_intent)

    if resolution.resolved_error_triggers:
        raw_intent["error_triggers"] = {
            "has_errors": True,
            "clause_defects": [dict(d) for d in resolution.resolved_error_triggers],
            "winning_reason": resolution.winning_error_reason,
        }
    else:
        raw_intent["error_triggers"] = {
            "has_errors": False,
            "clause_defects": [],
            "winning_reason": None,
        }
    if resolution.resolved_scene_modifications:
        raw_intent["scene_modifications"] = [dict(m) for m in resolution.resolved_scene_modifications]

    if resolution.canonical_reference["status"] != node.target_status:
        raise AssertionError(f"节点 {node.node_id} 三态不符：{resolution.canonical_reference}")
    if resolution.canonical_reference["reason"] != node.target_reason:
        raise AssertionError(f"节点 {node.node_id} reason 不符：{resolution.canonical_reference}")

    skeleton = SemanticSkeleton(
        skeleton_id=_make_skeleton_id(split, node.node_id, seed, sample_idx),
        category=node.category,
        raw_intent=raw_intent,
        applied_rules=list(resolution.applied_rules),
        canonical_reference=resolution.canonical_reference,
        nl_generation_constraints=nl_constraints,
        taxonomy_node_id=node.node_id,
        combo_group=resolution.combo_group,
        intent_structure_group=resolution.intent_structure_group,
        style_tier=node.default_style_tier,
        split=split,
        data_source=None,
        auxiliary_tags=list(aux_tags),
        review_meta=default_review_meta(),
    )
    ok, errs = validate_skeleton_contract(skeleton.to_dict())
    if not ok:
        raise ValueError(f"骨架 {skeleton.skeleton_id} 未通过契约校验: {errs}")
    return skeleton


def generate_split_skeletons(
    *,
    seed: int = 42,
    split: str = DEV_MVP_SPLIT,
    samples_per_node: int = 1,
    node_ids: Sequence[str] | None = None,
) -> list[SemanticSkeleton]:
    if type(seed) is not int:
        raise ValueError(f"seed 必须为严格整型，收到 {type(seed).__name__}")
    if split not in RESERVED_SPLITS:
        raise ValueError(f"split 非法: {split!r}")
    if type(samples_per_node) is not int or samples_per_node < 1:
        raise ValueError(f"samples_per_node 必须为正整数，收到 {samples_per_node!r}")

    taxonomy_map = get_taxonomy_map()
    if set(_NODE_BUILDERS.keys()) != set(taxonomy_map.keys()):
        raise AssertionError("构造器映射与 84 节点分类树未形成 1:1 映射")

    if node_ids is None:
        target_nodes = list(CAPABILITY_TAXONOMY)
    else:
        target_nodes = [taxonomy_map[nid] for nid in node_ids]

    skeletons: list[SemanticSkeleton] = []
    for node in target_nodes:
        for sample_idx in range(1, samples_per_node + 1):
            skeletons.append(generate_skeleton_for_node(node, seed=seed, sample_idx=sample_idx, split=split))
    return skeletons


def generate_dev_skeletons(
    *,
    seed: int = 42,
    split: str = DEV_MVP_SPLIT,
    samples_per_node: int = 1,
    node_ids: Sequence[str] | None = None,
) -> list[SemanticSkeleton]:
    if split != DEV_MVP_SPLIT:
        raise ValueError(f"generate_dev_skeletons 仅限 {DEV_MVP_SPLIT} 切分，禁止用于 {split!r}")
    return generate_split_skeletons(seed=seed, split=DEV_MVP_SPLIT, samples_per_node=samples_per_node, node_ids=node_ids)


def write_skeletons_jsonl(skeletons: Sequence[SemanticSkeleton], output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(sk.to_dict(), ensure_ascii=False, allow_nan=False) for sk in skeletons]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    output_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_skeletons_jsonl(input_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_skeletons_jsonl(input_path: Path) -> list[SemanticSkeleton]:
    return [SemanticSkeleton.from_dict(r) for r in read_skeletons_jsonl(input_path)]


save_skeletons_jsonl = write_skeletons_jsonl


def _collect_skeleton_interfaces(sk: SemanticSkeleton) -> set[str]:
    """从 raw_intent 有效子句/场景/修改与 canonical_reference 中抽取真实涉及的接口名。"""
    ifaces: set[str] = {act["action"] for act in sk.canonical_reference.get("actions", [])}
    retracted = set((sk.raw_intent.get("self_correction") or {}).get("retracted_clauses", []))
    mod_action_map = {"light": "set_light", "climate": "set_climate", "cover": "set_cover", "ventilation": "set_ventilation", "dnd": "set_dnd", "vacuum": "control_vacuum"}
    for mod in sk.raw_intent.get("scene_modifications", []):
        if mod.get("clause_id") in retracted:
            continue
        dt = mod.get("device_type")
        if dt in mod_action_map:
            ifaces.add(mod_action_map[dt])
    for c in sk.raw_intent.get("clauses", []):
        if c.get("clause_id") in retracted:
            continue
        kind = c.get("kind")
        if kind == "action" and isinstance(c.get("action"), str):
            ifaces.add(c["action"])
        elif kind == "query_all_rooms":
            ifaces.add("query_state")
        elif kind == "broadcast":
            t = c.get("target")
            if t == "all_rooms_lights":
                ifaces.add("set_light")
            elif t == "all_rooms_climate":
                ifaces.add("set_climate")
            elif t == "all_rooms_covers":
                ifaces.add("set_cover")
        elif kind == "scene":
            sid = c.get("scene_id")
            if sid in {"S01", "S02", "S03"}:
                ifaces.update(("set_light", "set_dnd"))
            if sid in {"S01", "S02"}:
                ifaces.add("set_climate")
            if sid in {"S02", "S03"}:
                ifaces.add("set_cover")
            if sid == "S04":
                ifaces.update(("set_light", "set_climate", "set_cover", "control_vacuum"))
    return ifaces


def audit_taxonomy_semantic_coverage(
    skeletons: Sequence[SemanticSkeleton],
    *,
    require_full_branch_coverage: bool = True,
) -> dict[str, Any]:
    """核验 84 个分类树节点的样本覆盖、接口覆盖、子变体标签与关键语义不变量。"""
    taxonomy_map = get_taxonomy_map()
    by_node: dict[str, list[SemanticSkeleton]] = {nid: [] for nid in taxonomy_map}
    violations: list[str] = []
    undeclared_by_node: dict[str, set[str]] = {nid: set() for nid in taxonomy_map}
    mismatch_count_by_node: dict[str, int] = {nid: 0 for nid in taxonomy_map}
    mismatched_sk_ids: set[str] = set()

    for sk in skeletons:
        node = taxonomy_map.get(sk.taxonomy_node_id)
        if node is None:
            violations.append(f"{sk.skeleton_id}: 未知节点 ID {sk.taxonomy_node_id!r}")
            continue
        nid = sk.taxonomy_node_id
        by_node[nid].append(sk)
        ref = sk.canonical_reference
        if ref["status"] != node.target_status or ref["reason"] != node.target_reason:
            violations.append(f"{sk.skeleton_id}: 三态/原因不符 expected=({node.target_status},{node.target_reason}), actual=({ref['status']},{ref['reason']})")
        missing_rules = set(node.expected_rules) - set(sk.applied_rules)
        if missing_rules:
            violations.append(f"{sk.skeleton_id}: 缺少规则 {sorted(missing_rules)}")
        if nid.startswith("L3.priority."):
            defect_reasons = {d.get("reason") for d in (sk.raw_intent.get("error_triggers") or {}).get("clause_defects", [])}
            if len(defect_reasons) < 2 or node.target_reason not in defect_reasons:
                violations.append(f"{sk.skeleton_id}: L3.priority 样本缺少多缺陷竞争证据: {sorted(defect_reasons)}")

        declared_sv = sk.nl_generation_constraints.get("surface_hints", {}).get("sub_variant")
        if node.sub_variants:
            if declared_sv not in node.sub_variants:
                if isinstance(declared_sv, str):
                    undeclared_by_node[nid].add(declared_sv)
                violations.append(f"{sk.skeleton_id}: 未声明的 sub_variant 标签: {declared_sv!r}")
        elif declared_sv is not None:
            if isinstance(declared_sv, str):
                undeclared_by_node[nid].add(declared_sv)
            violations.append(f"{sk.skeleton_id}: 单分支节点不应带 sub_variant={declared_sv!r}")

        # 关键叶节点真实语义不变量核验（防止只改标签不改内容或用同义等效形态冒充特定节点）
        if nid == "L1.light.state_only" and declared_sv in {"on", "off"}:
            acts = ref.get("actions", [])
            actual_state = acts[0].get("parameters", {}).get("state") if acts else None
            expected_state = declared_sv == "on"
            if actual_state is not expected_state:
                mismatch_count_by_node[nid] += 1
                mismatched_sk_ids.add(sk.skeleton_id)
                violations.append(f"{sk.skeleton_id}: sub_variant 语义不一致 ({declared_sv!r} vs state={actual_state!r})")
        elif nid == "L1.light.brightness_boundary_zero":
            has_zero_b = any(
                c.get("kind") == "action" and c.get("action") == "set_light" and c.get("parameters", {}).get("brightness") == 0
                for c in sk.raw_intent.get("clauses", [])
            )
            if not has_zero_b:
                mismatch_count_by_node[nid] += 1
                mismatched_sk_ids.add(sk.skeleton_id)
                violations.append(f"{sk.skeleton_id}: L1.light.brightness_boundary_zero 原始子句缺少 brightness=0")
        elif nid == "L2.nl.split_same_device_attrs":
            retracted = set((sk.raw_intent.get("self_correction") or {}).get("retracted_clauses", []))
            active_actions = [
                c for c in sk.raw_intent.get("clauses", [])
                if c.get("kind") == "action" and c.get("clause_id") not in retracted
            ]
            if len(active_actions) < 2 or frozenset(active_actions[0].get("parameters", {}).keys()) == frozenset(active_actions[1].get("parameters", {}).keys()):
                mismatch_count_by_node[nid] += 1
                mismatched_sk_ids.add(sk.skeleton_id)
                violations.append(f"{sk.skeleton_id}: L2.nl.split_same_device_attrs 未体现同一设备的互补属性拆分")
        elif nid == "L3.priority.unsupported_over_invalid_and_self_corr" and declared_sv in {"self_corr_with_unsup_and_invalid", "unsup_plus_invalid"}:
            has_sc = bool((sk.raw_intent.get("self_correction") or {}).get("has_self_correction"))
            if (declared_sv == "self_corr_with_unsup_and_invalid") != has_sc:
                mismatch_count_by_node[nid] += 1
                mismatched_sk_ids.add(sk.skeleton_id)
                violations.append(f"{sk.skeleton_id}: sub_variant 语义不一致 ({declared_sv!r} vs has_self_correction={has_sc})")

    per_node_summary: dict[str, Any] = {}
    for nid, node in taxonomy_map.items():
        rows = by_node[nid]
        if not rows:
            violations.append(f"{nid}: 缺少骨架样本")
            continue
        seen_ifaces: set[str] = set()
        seen_sv: set[str] = set()
        seen_declared_sv: set[str] = set()
        for sk in rows:
            seen_ifaces.update(_collect_skeleton_interfaces(sk))
            sv = sk.nl_generation_constraints.get("surface_hints", {}).get("sub_variant")
            if isinstance(sv, str) and sv in node.sub_variants:
                seen_declared_sv.add(sv)
                if sk.skeleton_id not in mismatched_sk_ids:
                    seen_sv.add(sv)
        missing_ifaces = sorted(set(node.expected_interfaces) - seen_ifaces)
        missing_sv = sorted(set(node.sub_variants) - seen_sv)
        if require_full_branch_coverage:
            if missing_ifaces:
                violations.append(f"{nid}: 未覆盖全部声明接口 {missing_ifaces}")
            if missing_sv:
                violations.append(f"{nid}: 未覆盖全部 sub_variants {missing_sv}")
        per_node_summary[nid] = {
            "count": len(rows),
            "seen_sub_variants": sorted(seen_sv),
            "seen_declared_sub_variants": sorted(seen_declared_sv),
            "missing_sub_variants": missing_sv,
            "undeclared_sub_variants": sorted(undeclared_by_node[nid]),
            "semantic_mismatch_count": mismatch_count_by_node[nid],
            "seen_interfaces": sorted(seen_ifaces),
            "missing_interfaces": missing_ifaces,
        }

    return {
        "passed": len(violations) == 0,
        "require_full_branch_coverage": require_full_branch_coverage,
        "violation_count": len(violations),
        "violations": violations,
        "per_node_summary": per_node_summary,
    }


def compute_coverage_report(skeletons: Sequence[SemanticSkeleton]) -> dict[str, Any]:
    taxonomy_map = get_taxonomy_map()
    covered_nodes = {sk.taxonomy_node_id for sk in skeletons}
    missing_nodes = sorted(set(taxonomy_map.keys()) - covered_nodes)

    by_category: Counter[str] = Counter()
    by_layer: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_reason: Counter[str] = Counter()
    by_interface: Counter[str] = Counter()
    by_light_room: Counter[str] = Counter()
    by_climate_room: Counter[str] = Counter()
    by_cover_room: Counter[str] = Counter()
    by_rule: Counter[str] = Counter()
    by_style_tier: Counter[str] = Counter()

    contract_failures: list[str] = []
    batch_inputs: list[dict[str, Any]] = []
    holdout_eligible_count = 0

    for sk in skeletons:
        ok, errs = validate_skeleton_contract(sk.to_dict())
        if not ok:
            contract_failures.append(f"{sk.skeleton_id}: {errs}")
        node = taxonomy_map.get(sk.taxonomy_node_id)
        by_category[sk.category] += 1
        if node is not None:
            by_layer[node.capability_layer] += 1
            if node.holdout_eligible:
                holdout_eligible_count += 1
        by_style_tier[sk.style_tier] += 1
        ref = sk.canonical_reference
        by_status[ref["status"]] += 1
        by_reason["null" if ref["reason"] is None else str(ref["reason"])] += 1
        for act in ref["actions"]:
            aname = act["action"]
            by_interface[aname] += 1
            if aname == "set_light":
                by_light_room[act["parameters"]["room"]] += 1
            elif aname == "set_climate":
                by_climate_room[act["parameters"]["room"]] += 1
            elif aname == "set_cover":
                by_cover_room[act["parameters"]["room"]] += 1
        for r in sk.applied_rules:
            by_rule[r] += 1
        batch_inputs.append({"sample_id": sk.skeleton_id, "raw_output": json.dumps(ref, ensure_ascii=False), "reference": ref, "finish_reason": "stop"})

    _, batch_summary = evaluate_batch(batch_inputs, strict_audit=True)
    return {
        "total_skeletons": len(skeletons),
        "taxonomy_node_coverage": {
            "covered_count": len(covered_nodes),
            "total_nodes": len(taxonomy_map),
            "missing_nodes": missing_nodes,
            "coverage_ratio": round(len(covered_nodes) / len(taxonomy_map), 4) if taxonomy_map else 0.0,
        },
        "by_category": dict(sorted(by_category.items())),
        "by_capability_layer": dict(sorted(by_layer.items())),
        "by_status": dict(sorted(by_status.items())),
        "by_reason": dict(sorted(by_reason.items())),
        "by_interface_calls": dict(sorted(by_interface.items())),
        "by_light_room": dict(sorted(by_light_room.items())),
        "by_climate_room": dict(sorted(by_climate_room.items())),
        "by_cover_room": dict(sorted(by_cover_room.items())),
        "by_rule": dict(sorted(by_rule.items())),
        "by_style_tier": dict(sorted(by_style_tier.items())),
        "unique_combo_groups": len({sk.combo_group for sk in skeletons}),
        "unique_intent_structure_groups": len({sk.intent_structure_group for sk in skeletons}),
        "holdout_eligible_count": holdout_eligible_count,
        "contract_audit": {"passed_count": len(skeletons) - len(contract_failures), "failed_count": len(contract_failures), "errors": contract_failures},
        "evaluator_audit": {
            "audit_passed": batch_summary.audit_passed,
            "task_success_rate": batch_summary.task_success_rate,
            "canonical_form_compliance_rate": batch_summary.canonical_form_compliance_rate,
            "cfcr_denominator": batch_summary.cfcr_denominator,
        },
        "semantic_coverage_audit": {k: v for k, v in audit_taxonomy_semantic_coverage(skeletons).items() if k != "per_node_summary"},
    }
