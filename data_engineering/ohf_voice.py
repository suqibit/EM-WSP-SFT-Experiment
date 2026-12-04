"""把已审核的 OHF-Voice 句式绑定到 EM 原始子句，并保留未映射样本的自研候选。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.models import SemanticSkeleton
from data_engineering.ohf_voice_extract import RESOURCE_DIR
from data_engineering.rule_engine import LIGHT_ROOM_ORDER
from data_engineering.template_generator import _ROOMS, _number_text, _render_text, generate_template_candidates

OHF_SOURCE = "ohf_voice_derived"
ADAPTER_VERSION = "0.3.1"
_UPSTREAM = "https://github.com/OHF-Voice/intents"


@dataclass(frozen=True)
class OhfComparison:
    """保存同批骨架、同样本预算下的纯模板和 OHF-Voice 适配结果。"""

    baseline: list[CorpusCandidate]
    with_ohf: list[CorpusCandidate]
    baseline_gaps: dict[str, str]
    unmapped: dict[str, list[str]]


def load_catalog(resource_dir: Path = RESOURCE_DIR) -> dict[str, Any]:
    """读取离线提取结果，核对固定提交、许可和语言资源配置。"""
    catalog = json.loads((resource_dir / "zh_cn.json").read_text(encoding="utf-8"))
    manifest = json.loads((resource_dir / "manifest.json").read_text(encoding="utf-8"))
    if catalog["commit"] != manifest["commit"] or catalog["license"] != manifest["license"]:
        raise ValueError("OHF-Voice 目录的版本或许可证与来源清单不一致")
    return catalog


def _select_profile(
    clause: dict[str, Any], constraints: dict[str, Any], catalog: dict[str, Any],
) -> tuple[str, dict[str, str]] | str:
    """只为能够保留原始目标、参数和措辞约束的子句选择句式类型。"""
    kind = clause["kind"]
    if kind not in {"action", "broadcast"}:
        return f"保留 {kind} 子句的自研表达"
    hints = constraints["surface_hints"]
    markers = set(constraints.get("required_markers", ()))
    if "implicit_cue" in hints or "implicit_comfort_cue" in markers or "similar_api_cue" in markers:
        return "隐含控制、背景提示或相似接口辨析须沿用自研表达"
    params = clause["parameters"]
    if kind == "broadcast":
        if clause["target"] == "all_rooms_lights" and set(params) == {"state"} and type(params["state"]) is bool:
            return ("light_on_all" if params["state"] else "light_off_all"), {}
        return "全屋空调、全屋窗帘及其模式没有审核过的上游句式"
    if clause.get("unsupported_attrs") or clause.get("missing_fields"):
        return "原始属性不支持或明确缺值，保留原句的错误触发方式"

    action = clause["action"]
    if action not in {"set_light", "set_climate"}:
        return "新风、勿扰等全局设备没有审定的 OHF-Voice 句式"
    room_ref = clause.get("room_ref_type")
    room = params.get("room")
    bindings = {}
    if room_ref in (None, "explicit") and room in LIGHT_ROOM_ORDER:
        bindings["room"] = _ROOMS[room]
        target = "room"
    elif room_ref == "missing" and room is None:
        target = "missing"
    elif room_ref == "ambiguous" and room is None:
        allowed = hints.get("allowed_refs", catalog["references"])
        ref = next((value for value in catalog["references"] if value in allowed), None)
        if ref is None:
            return "上游指代无法满足骨架的静态指代约束"
        bindings["ref"] = ref
        target = "ambiguous"
    else:
        return "保留对未定义房间或未审核指代的原始表达"

    keys = params.keys() - {"room"}
    if action == "set_light" and keys == {"state"} and type(params["state"]) is bool:
        verb = "on" if params["state"] else "off"
        return f"light_{verb}_{target}", bindings

    if action == "set_light" and keys == {"brightness"}:
        if target == "missing":
            return "上游亮度句式缺少保留此房间指代方式的形式"
        value = params["brightness"]
        if type(value) is not int:
            return "当前亮度词面未审核非整数值"
        chinese = hints.get("numeral_style") == "chinese_numeral" or "chinese_numeral" in constraints["required_markers"]
        if chinese and not 0 <= value <= 100:
            return "当前中文数字词面无法无损表示该值"
        number = _number_text(value, chinese=chinese)
        notation = "chinese" if chinese else "digits"
        bindings["value"] = catalog["brightness_formats"][notation].format(number=number)
        return f"brightness_{target}", bindings

    if action == "set_climate" and keys == {"temperature"} and target != "ambiguous":
        value = params["temperature"]
        unit = hints.get("unit")
        if type(value) is not int or (unit is not None and unit not in catalog["temperature_units"]):
            return "上游温度句式无法保留原来的数值形态或指定单位"
        chinese = hints.get("numeral_style") == "chinese_numeral" or "chinese_numeral" in constraints["required_markers"]
        if chinese and not 0 <= value <= 100:
            return "当前中文数字词面无法无损表示该值"
        bindings["value"] = _number_text(value, chinese=chinese)
        if unit:
            bindings["unit"] = unit
        return f"temperature_{target}", bindings

    return "当前资源仅审核了灯光开关、数值亮度和单独设温，原动作含其他属性或模式"


def _adapt_clause(
    clause: dict[str, Any], skeleton: SemanticSkeleton, catalog: dict[str, Any],
    seed: int, variant: int, used: set[str], skipped: set[str],
) -> str | None:
    """为一个可映射子句选择完整词面，并保存固定版本的源文件行号。"""
    constraints = skeleton.nl_generation_constraints
    selection = _select_profile(clause, constraints, catalog)
    if isinstance(selection, str):
        skipped.add(selection)
        return None
    profile, fields = selection
    forms = catalog["patterns"][profile]
    rng = random.Random(f"{seed}:{skeleton.skeleton_id}:{clause['clause_id']}:{profile}")
    shape = forms[(rng.randrange(len(forms)) + variant) % len(forms)]
    lights = catalog["lights"]
    fields["light"] = lights[(rng.randrange(len(lights)) + variant) % len(lights)]
    if profile.startswith("temperature"):
        fields["value"] += fields.pop("unit", catalog["temperature_units"][variant])
    text = shape["text"].format(**fields)
    used.add(f"{shape['path']}#L{shape['line']}")
    used.update(shape["rules"])

    # 礼貌词只用于单子句，避免改口、异常或多动作语句中改变子句关系。
    raw = skeleton.raw_intent
    if (
        variant == 1 and len(raw["clauses"]) == 1 and not raw["error_triggers"]["has_errors"]
        and constraints["allow_polite_prefix"] and skeleton.style_tier == "S2_colloquial"
    ):
        polite = catalog["polite"]
        text = f"{polite['text']}，{text}"
        used.add(polite["path"])
    return text


def generate_ohf_comparison(
    skeletons: Iterable[SemanticSkeleton],
    *,
    seed: int = 42,
    allow_formal_splits: bool = False,
) -> OhfComparison:
    """生成 A/B 候选。每条骨架的 B 预算等于 A 实际产出，缺口用自研候选补齐。"""
    skeletons = list(skeletons)
    baseline, baseline_gaps = generate_template_candidates(
        skeletons, seed=seed, allow_formal_splits=allow_formal_splits
    )
    catalog = load_catalog()
    by_skeleton = defaultdict(list)
    for row in baseline:
        by_skeleton[row.skeleton_id].append(row)

    combined = []
    unmapped = {}
    for skeleton in skeletons:
        original = by_skeleton[skeleton.skeleton_id]
        if not original:
            continue
        selected = {}
        skipped: set[str] = set()
        for variant in range(len(original)):
            used: set[str] = set()
            text = _render_text(
                skeleton.raw_intent, skeleton.nl_generation_constraints, variant,
                adapt_clause=lambda clause: _adapt_clause(clause, skeleton, catalog, seed, variant, used, skipped),
            )
            if not used or text in selected:
                continue
            # 候选契约继续复用已审计骨架和原标准答案，来源明确指向实际使用的句式。
            record = original[variant].to_dict()
            refs = [
                f"{_UPSTREAM}/blob/{catalog['commit']}/{path}" for path in sorted(used)
            ]
            identity = [OHF_SOURCE, ADAPTER_VERSION, catalog["commit"], skeleton.skeleton_id, seed, text, refs]
            fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8"))
            record.update(
                candidate_id="cand_" + fingerprint.hexdigest(),
                user_text=text,
                data_source=OHF_SOURCE,
                license={
                    "identifier": catalog["license"],
                    "status": "pending_review",
                    "source_ref": " | ".join(refs),
                },
                generator_version=ADAPTER_VERSION,
            )
            record["review_meta"]["notes"].append(
                "OHF-Voice/intents contributors。由 EM 筛选并绑定骨架子句。"
            )
            selected[text] = CorpusCandidate.from_dict(record, skeleton=skeleton)
        if not selected:
            unmapped[skeleton.skeleton_id] = sorted(skipped) or ["时序、场景修改及其他整体句式沿用自研表达"]
        for row in original:
            if len(selected) == len(original):
                break
            selected.setdefault(row.user_text, row)
        combined.extend(selected.values())
    return OhfComparison(baseline, combined, baseline_gaps, unmapped)
