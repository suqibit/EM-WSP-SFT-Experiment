"""
模块职责：
针对能力分类树（data_engineering.taxonomy）、确定性业务规则归约引擎
（data_engineering.rule_engine）及真值语义骨架生成器（data_engineering.skeleton_generator）
的综合单元测试套件。

防循环自证设计：
TestRuleEngineIndependentExpectedCases 不调用 skeleton_generator，而是完全依据
TASK_SPEC.md v0.2.0 人工手写原始请求意图 raw_intent 及人工逐字段推导的预期 JSON 标准答案，
独立验证 rule_engine 的归约逻辑与所有边界裁决。
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any

from data_engineering import (
    CAPABILITY_TAXONOMY,
    RESERVED_SPLITS,
    STYLE_TIERS,
    VALID_CATEGORIES,
    SemanticSkeleton,
    audit_taxonomy_semantic_coverage,
    compute_coverage_report,
    generate_dev_skeletons,
    get_nodes_by_category,
    get_taxonomy_map,
    read_skeletons_jsonl,
    resolve_raw_intent,
    validate_skeleton_contract,
    write_skeletons_jsonl,
)
from data_engineering.ohf_voice import generate_ohf_comparison
from data_engineering.run_ohf_voice_mvp import compare_metrics
from data_engineering.template_generator import generate_template_candidates
from evaluator import check_canonical_form, validate_reference


def _manual_intent(
    utterance_type: str,
    clauses: list[dict[str, Any]],
    *,
    scene_triggers: list[str] | None = None,
    scene_modifications: list[dict[str, Any]] | None = None,
    self_correction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """人工构造独立测试用的 raw_intent 字典（不依赖 skeleton_generator）。"""
    return {
        "utterance_type": utterance_type,
        "clauses": clauses,
        "scene_triggers": scene_triggers or [],
        "scene_modifications": scene_modifications or [],
        "self_correction": self_correction
        or {
            "has_self_correction": False,
            "retracted_clauses": [],
            "effective_clauses": [str(c["clause_id"]) for c in clauses],
            "correction_chain": [],
        },
        "error_triggers": {
            "has_errors": False,
            "clause_defects": [],
            "winning_reason": None,
        },
    }


class TestRuleEngineIndependentExpectedCases(unittest.TestCase):
    """使用人工独立构造的 raw_intent 与预期 JSON 验证规则归约引擎，杜绝循环自证。"""

    def _assert_expected(self, raw_intent: dict[str, Any], expected_ref: dict[str, Any]) -> None:
        res = resolve_raw_intent(raw_intent)
        self.assertEqual(res.canonical_reference, expected_ref)
        valid, _, err = validate_reference(res.canonical_reference)
        self.assertTrue(valid, msg=f"标准答案未通过 evaluator 校验: {err}")
        if expected_ref["status"] == "success":
            is_cfcr, reasons = check_canonical_form(res.canonical_reference)
            self.assertTrue(is_cfcr, msg=f"未满足 CFCR 规范形式: {reasons}")

    def test_r01_scenes_and_concurrent_dedup(self) -> None:
        """验证 S01–S04 展开、S01+S02 双场景兼容并发（6 动作去重 dnd）与退出/未定义场景。"""
        # S01 专注模式（v0.3.0 含 study_light color_temp='cool'）
        s01_intent = _manual_intent(
            "scene_trigger",
            [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
            scene_triggers=["S01"],
        )
        self._assert_expected(
            s01_intent,
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80, "color_temp": "cool"}},
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # S02 睡眠模式（v0.3.0 含 bedroom 窗帘关闭）
        s02_intent = _manual_intent(
            "scene_trigger",
            [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
            scene_triggers=["S02"],
        )
        self._assert_expected(
            s02_intent,
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # S03 观影模式 & S04 离家模式（7 动作含 6 房间相关设备与扫地机）
        s03_intent = _manual_intent(
            "scene_trigger",
            [{"clause_id": "c1", "kind": "scene", "scene_id": "S03", "operation": "activate"}],
            scene_triggers=["S03"],
        )
        self._assert_expected(
            s03_intent,
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "living_room", "state": True, "brightness": 20, "color_temp": "warm"}},
                    {"action": "set_cover", "parameters": {"room": "living_room", "state": "close"}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )
        s04_intent = _manual_intent(
            "scene_trigger",
            [{"clause_id": "c1", "kind": "scene", "scene_id": "S04", "operation": "activate"}],
            scene_triggers=["S04"],
        )
        self._assert_expected(
            s04_intent,
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "living_room", "state": False}},
                    {"action": "set_light", "parameters": {"room": "study", "state": False}},
                    {"action": "set_light", "parameters": {"room": "kitchen", "state": False}},
                    {"action": "set_light", "parameters": {"room": "bathroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "balcony", "state": False}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "mode": "off"}},
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "off"}},
                    {"action": "set_climate", "parameters": {"room": "study", "mode": "off"}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                    {"action": "set_cover", "parameters": {"room": "living_room", "state": "close"}},
                    {"action": "set_cover", "parameters": {"room": "study", "state": "close"}},
                    {"action": "set_cover", "parameters": {"room": "balcony", "state": "close"}},
                    {"action": "control_vacuum", "parameters": {"action": "start"}},
                ],
                "reason": None,
            },
        )

        # S01 + S02 并发（6 个动作，勿扰自动合并为 1 条）
        both_intent = _manual_intent(
            "scene_concurrent",
            [
                {"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"},
                {"clause_id": "c2", "kind": "scene", "scene_id": "S02", "operation": "activate"},
            ],
            scene_triggers=["S01", "S02"],
        )
        self._assert_expected(
            both_intent,
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80, "color_temp": "cool"}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # 退出已定义场景与未定义场景均拒绝
        for bad_scene in (
            [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "exit"}],
            [{"clause_id": "c1", "kind": "scene", "scene_id": "away_mode", "operation": "activate"}],
        ):
            self._assert_expected(
                _manual_intent("unsupported_scene", bad_scene),
                {"status": "rejected", "actions": [], "reason": "unsupported_action"},
            )

    def test_r02a_and_r02b_scene_override_cleanup_and_skip(self) -> None:
        """验证 R02a 覆盖关联属性清理、兼容追加、越界拒绝，以及 R02b 跳过省略动作而非反向关闭。"""
        # R02a 1：S01 覆盖书房灯关 → 必须移除默认 brightness=80
        self._assert_expected(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "light", "room": "study", "parameters": {"state": False}}
                ],
            ),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "study", "state": False}},
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # R02a 2：S02 覆盖卧室灯正亮度 30 → 替换 state=False 为 (state=True, brightness=30)
        self._assert_expected(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "override", "device_type": "light", "room": "bedroom", "parameters": {"brightness": 30}}
                ],
            ),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": True, "brightness": 30}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # R02a 3：S02 覆盖卧室空调关闭 → 必须移除默认 temperature=26
        self._assert_expected(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "override", "device_type": "climate", "room": "bedroom", "parameters": {"mode": "off"}}
                ],
            ),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "mode": "off"}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # R02a 4：S01 补充兼容空调 mode=cool（保留默认 temperature=24）
        self._assert_expected(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "climate", "room": "study", "parameters": {"mode": "cool"}}
                ],
            ),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80, "color_temp": "cool"}},
                    {"action": "set_climate", "parameters": {"room": "study", "mode": "cool", "temperature": 24}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ],
                "reason": None,
            },
        )

        # R02a 5：S01 覆盖温度 35 越界 → rejected / invalid_parameter
        self._assert_expected(
            _manual_intent(
                "scene_override_invalid",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "climate", "room": "study", "parameters": {"temperature": 35}}
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )

        # R02b 1：S02 跳过勿扰模式 → 保留卧室灯、空调与窗帘，绝不输出 set_dnd(false)
        self._assert_expected(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "skip_cancel", "device_type": "dnd", "room": None, "parameters": {}}
                ],
            ),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "state": "close"}},
                ],
                "reason": None,
            },
        )

        # R02b 2：假设全部 4 项默认动作均被跳过 → 空动作集合不可返回 success，按冲突拒绝
        self._assert_expected(
            _manual_intent(
                "scene_all_skipped",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "skip_cancel", "device_type": "light", "room": "bedroom", "parameters": {}},
                    {"mod_id": "m2", "clause_id": "c3", "scene_id": "S02", "operation": "skip_cancel", "device_type": "climate", "room": "bedroom", "parameters": {}},
                    {"mod_id": "m3", "clause_id": "c4", "scene_id": "S02", "operation": "skip_cancel", "device_type": "cover", "room": "bedroom", "parameters": {}},
                    {"mod_id": "m4", "clause_id": "c5", "scene_id": "S02", "operation": "skip_cancel", "device_type": "dnd", "room": None, "parameters": {}},
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )

        # R02 vs R03 边界：无转折并列提出互斥（“开启专注模式并关闭书房灯”）→ conflicting_actions
        self._assert_expected(
            _manual_intent(
                "conflicting_scene_parallel",
                [
                    {"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"},
                    {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"room": "study", "state": False}, "room_ref_type": "explicit"},
                ],
                scene_triggers=["S01"],
            ),
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )

    def test_r03_conflicts_and_self_correction_boundary_cases(self) -> None:
        """验证 R03 同/跨属性冲突与单句自我纠正（含撤回脏子句、部分撤回及未撤回非法子句）。"""
        # 1. 撤回越界 40℃ 改 26℃ → success
        self._assert_expected(
            _manual_intent(
                "self_correction",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "temperature": 40}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "temperature": 26}, "room_ref_type": "explicit"},
                ],
                self_correction={"has_self_correction": True, "retracted_clauses": ["c1"], "effective_clauses": ["c2"], "correction_chain": []},
            ),
            {
                "status": "success",
                "actions": [{"action": "set_climate", "parameters": {"room": "living_room", "temperature": 26}}],
                "reason": None,
            },
        )

        # 2. 撤回厨房空调口误改为客厅空调制冷 25℃ → success
        self._assert_expected(
            _manual_intent(
                "self_correction",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "kitchen", "temperature": 25}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "mode": "cool", "temperature": 25}, "room_ref_type": "explicit"},
                ],
                self_correction={"has_self_correction": True, "retracted_clauses": ["c1"], "effective_clauses": ["c2"], "correction_chain": []},
            ),
            {
                "status": "success",
                "actions": [{"action": "set_climate", "parameters": {"room": "living_room", "mode": "cool", "temperature": 25}}],
                "reason": None,
            },
        )

        # 3. 多动作局部撤回新风 → 仅留卧室灯
        self._assert_expected(
            _manual_intent(
                "self_correction",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "state": True}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_ventilation", "parameters": {"state": True}},
                ],
                self_correction={"has_self_correction": True, "retracted_clauses": ["c2"], "effective_clauses": ["c1"], "correction_chain": []},
            ),
            {
                "status": "success",
                "actions": [{"action": "set_light", "parameters": {"room": "bedroom", "state": True}}],
                "reason": None,
            },
        )

        # 4. 纠错后最终仍越界（35℃）→ invalid_parameter
        self._assert_expected(
            _manual_intent(
                "self_correction",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "temperature": 25}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "temperature": 35}, "room_ref_type": "explicit"},
                ],
                self_correction={"has_self_correction": True, "retracted_clauses": ["c1"], "effective_clauses": ["c2"], "correction_chain": []},
            ),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )

        # 5. 纠错时另含未撤回的卫生间灯 → unsupported_action
        self._assert_expected(
            _manual_intent(
                "self_correction",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "bathroom", "state": True}, "room_ref_type": "unknown_room"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "temperature": 22}, "room_ref_type": "explicit"},
                    {"clause_id": "c3", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "temperature": 25}, "room_ref_type": "explicit"},
                ],
                self_correction={"has_self_correction": True, "retracted_clauses": ["c2"], "effective_clauses": ["c1", "c3"], "correction_chain": []},
            ),
            {"status": "rejected", "actions": [], "reason": "unsupported_action"},
        )

        # 6. 跨属性冲突约定（关灯+正亮度、开灯+亮度0、关空调+设温）
        for conflict_clauses in (
            [
                {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "state": False}, "room_ref_type": "explicit"},
                {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "brightness": 40}, "room_ref_type": "explicit"},
            ],
            [
                {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 0}, "room_ref_type": "explicit"},
            ],
            [
                {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "mode": "off"}, "room_ref_type": "explicit"},
                {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "temperature": 24}, "room_ref_type": "explicit"},
            ],
        ):
            self._assert_expected(
                _manual_intent("conflict", conflict_clauses),
                {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
            )

    def test_r04_r05_r06_r07_r08_and_five_level_priority(self) -> None:
        """验证 R04 混合请求、R05 边界、R06 澄清/全屋展开、R07/R08 规范归约及五级优先级全链路。"""
        # 1. R04 礼貌用语 + 合法控制 → success
        self._assert_expected(
            _manual_intent(
                "polite_control",
                [
                    {"clause_id": "c1", "kind": "polite_or_context"},
                    {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "state": True}, "room_ref_type": "explicit"},
                ],
            ),
            {
                "status": "success",
                "actions": [{"action": "set_light", "parameters": {"room": "bedroom", "state": True}}],
                "reason": None,
            },
        )

        # 2. R04 讲笑话 + 打开卧室灯 → unsupported_action
        self._assert_expected(
            _manual_intent(
                "mixed_unsup",
                [
                    {"clause_id": "c1", "kind": "irrelevant", "detail": "tell_joke"},
                    {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "state": True}, "room_ref_type": "explicit"},
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "unsupported_action"},
        )

        # 3. R05 厨房空调 / 色温 → unsupported_action；除湿模式 → invalid_parameter
        self._assert_expected(
            _manual_intent("kitchen_ac", [{"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "kitchen", "temperature": 25}, "room_ref_type": "explicit"}]),
            {"status": "rejected", "actions": [], "reason": "unsupported_action"},
        )
        self._assert_expected(
            _manual_intent("dehumidify", [{"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "mode": "dehumidify"}, "room_ref_type": "explicit"}]),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )

        # 4. R06 单纯开卧室空调 → clarify / missing_parameter；静态“那个灯” → clarify / ambiguous_target
        self._assert_expected(
            _manual_intent("bare_ac", [{"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom"}, "room_ref_type": "explicit", "missing_fields": ["mode_or_temperature"]}]),
            {"status": "clarify", "actions": [], "reason": "missing_parameter"},
        )
        self._assert_expected(
            _manual_intent("ambig_light", [{"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"state": False}, "room_ref_type": "ambiguous"}]),
            {"status": "clarify", "actions": [], "reason": "ambiguous_target"},
        )

        # 5. 全屋灯光（6 房间）与全屋空调（3 房间不含厨房/卫生间/阳台）
        self._assert_expected(
            _manual_intent("broadcast", [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_lights", "parameters": {"state": False}}]),
            {
                "status": "success",
                "actions": [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "living_room", "state": False}},
                    {"action": "set_light", "parameters": {"room": "study", "state": False}},
                    {"action": "set_light", "parameters": {"room": "kitchen", "state": False}},
                    {"action": "set_light", "parameters": {"room": "bathroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "balcony", "state": False}},
                ],
                "reason": None,
            },
        )
        self._assert_expected(
            _manual_intent("broadcast", [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_climate", "parameters": {"mode": "off"}}]),
            {
                "status": "success",
                "actions": [
                    {"action": "set_climate", "parameters": {"room": "bedroom", "mode": "off"}},
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "off"}},
                    {"action": "set_climate", "parameters": {"room": "study", "mode": "off"}},
                ],
                "reason": None,
            },
        )

        # 6. 五级优先级链路校验：unsupported > invalid > conflicting > missing > ambiguous
        # 6a. invalid > missing（把空调调到 40 度，缺房）
        self._assert_expected(
            _manual_intent("prio", [{"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"temperature": 40}, "room_ref_type": "missing"}]),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )
        # 6b. invalid > ambiguous（把那个灯亮度调到 150%）
        self._assert_expected(
            _manual_intent("prio", [{"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"brightness": 150}, "room_ref_type": "ambiguous"}]),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )
        # 6c. conflicting > missing
        self._assert_expected(
            _manual_intent(
                "prio",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_dnd", "parameters": {"state": True}},
                    {"clause_id": "c2", "kind": "action", "action": "set_dnd", "parameters": {"state": False}},
                    {"clause_id": "c3", "kind": "action", "action": "set_light", "parameters": {"state": True}, "room_ref_type": "missing"},
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )
        # 6d. missing > ambiguous
        self._assert_expected(
            _manual_intent(
                "prio",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "study"}, "room_ref_type": "explicit", "missing_fields": ["mode_or_temperature"]},
                    {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"state": False}, "room_ref_type": "ambiguous"},
                ],
            ),
            {"status": "clarify", "actions": [], "reason": "missing_parameter"},
        )

        # 7. R08 亮度 0% 规范化归约 + 分句同设备属性合并
        self._assert_expected(
            _manual_intent("zero_bright", [{"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "kitchen", "brightness": 0}, "room_ref_type": "explicit"}]),
            {
                "status": "success",
                "actions": [{"action": "set_light", "parameters": {"room": "kitchen", "state": False}}],
                "reason": None,
            },
        )
        self._assert_expected(
            _manual_intent(
                "split_climate",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "mode": "cool"}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "temperature": 24}, "room_ref_type": "explicit"},
                ],
            ),
            {
                "status": "success",
                "actions": [{"action": "set_climate", "parameters": {"room": "bedroom", "mode": "cool", "temperature": 24}}],
                "reason": None,
            },
        )

        # 8. 纯闲聊
        self._assert_expected(
            _manual_intent("irrelevant_request", [{"clause_id": "c1", "kind": "irrelevant", "detail": "weather_query"}]),
            {"status": "rejected", "actions": [], "reason": "irrelevant_request"},
        )

    def test_intra_action_conflict_outranks_missing_and_ambiguous_target(self) -> None:
        """
        独立人工预期回归测试：单动作内同时存在低优先级房间缺陷（缺失/模糊）与跨属性冲突时，
        必须完整收集所有可判定缺陷后再执行五级优先级裁决，不得被提前返回掩盖。
        """
        # 1. 复现用例 1：set_light + room_ref_type="missing" + {state: False, brightness: 50}
        # 预期：conflicting_actions > missing_parameter → rejected / conflicting_actions
        light_missing_conflict = _manual_intent(
            "intra_conflict_missing_room",
            [
                {
                    "clause_id": "c1",
                    "kind": "action",
                    "action": "set_light",
                    "parameters": {"state": False, "brightness": 50},
                    "room_ref_type": "missing",
                }
            ],
        )
        res_light = resolve_raw_intent(light_missing_conflict)
        self.assertEqual(
            res_light.canonical_reference,
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )
        light_reasons = {d["reason"] for d in res_light.resolved_error_triggers}
        self.assertEqual(light_reasons, {"missing_parameter", "conflicting_actions"})

        # 2. 复现用例 2：set_climate + room_ref_type="ambiguous" + {mode: "off", temperature: 24}
        # 预期：conflicting_actions > ambiguous_target → rejected / conflicting_actions
        climate_ambig_conflict = _manual_intent(
            "intra_conflict_ambiguous_room",
            [
                {
                    "clause_id": "c1",
                    "kind": "action",
                    "action": "set_climate",
                    "parameters": {"mode": "off", "temperature": 24},
                    "room_ref_type": "ambiguous",
                }
            ],
        )
        res_climate = resolve_raw_intent(climate_ambig_conflict)
        self.assertEqual(
            res_climate.canonical_reference,
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )
        climate_reasons = {d["reason"] for d in res_climate.resolved_error_triggers}
        self.assertEqual(climate_reasons, {"ambiguous_target", "conflicting_actions"})

        # 3. 对称情形：set_light 模糊指代 + {state: True, brightness: 0} → conflicting_actions
        self._assert_expected(
            _manual_intent(
                "intra_conflict_ambiguous_light_zero",
                [
                    {
                        "clause_id": "c1",
                        "kind": "action",
                        "action": "set_light",
                        "parameters": {"state": True, "brightness": 0},
                        "room_ref_type": "ambiguous",
                    }
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "conflicting_actions"},
        )

        # 4. 更高优先级校验：unsupported_action > conflicting_actions（厨房空调关机+设温）
        kitchen_conflict = _manual_intent(
            "unsupported_outranks_conflict",
            [
                {
                    "clause_id": "c1",
                    "kind": "action",
                    "action": "set_climate",
                    "parameters": {"room": "kitchen", "mode": "off", "temperature": 24},
                    "room_ref_type": "explicit",
                }
            ],
        )
        res_kitchen = resolve_raw_intent(kitchen_conflict)
        self.assertEqual(
            res_kitchen.canonical_reference,
            {"status": "rejected", "actions": [], "reason": "unsupported_action"},
        )
        self.assertEqual(
            {d["reason"] for d in res_kitchen.resolved_error_triggers},
            {"unsupported_action", "conflicting_actions"},
        )

        # 5. 更高优先级校验：invalid_parameter > missing_parameter（亮度 150 + 缺房 + state=False）
        self._assert_expected(
            _manual_intent(
                "invalid_outranks_missing",
                [
                    {
                        "clause_id": "c1",
                        "kind": "action",
                        "action": "set_light",
                        "parameters": {"state": False, "brightness": 150},
                        "room_ref_type": "missing",
                    }
                ],
            ),
            {"status": "rejected", "actions": [], "reason": "invalid_parameter"},
        )

    def test_r02a_and_r02b_structured_cleanup_records(self) -> None:
        """验证 rule_engine 在场景修改时直接生成结构化的关联默认属性清理明细。"""
        # 1. R02a：S01 覆盖书房灯关 → 清理默认 brightness 与 color_temp
        res_light_off = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "light", "room": "study", "parameters": {"state": False}}
                ],
            )
        )
        self.assertEqual(len(res_light_off.resolved_scene_modifications), 1)
        mod_off = res_light_off.resolved_scene_modifications[0]
        self.assertEqual(mod_off["default_before_mod"], {"state": True, "brightness": 80, "color_temp": "cool"})
        self.assertEqual(mod_off["cleared_default_attributes"], ["brightness", "color_temp"])
        self.assertEqual(mod_off["target_after_mod"], {"state": False})

        # 2. R02a：S02 覆盖卧室灯正亮度 30 → 清理/替换默认 state=False
        res_bright = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "override", "device_type": "light", "room": "bedroom", "parameters": {"brightness": 30}}
                ],
            )
        )
        mod_bright = res_bright.resolved_scene_modifications[0]
        self.assertEqual(mod_bright["default_before_mod"], {"state": False})
        self.assertEqual(mod_bright["cleared_default_attributes"], ["state"])
        self.assertEqual(mod_bright["target_after_mod"], {"state": True, "brightness": 30})

        # 3. R02a：S02 覆盖卧室空调关闭 → 清理默认 temperature
        res_clim_off = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "override", "device_type": "climate", "room": "bedroom", "parameters": {"mode": "off"}}
                ],
            )
        )
        mod_clim = res_clim_off.resolved_scene_modifications[0]
        self.assertEqual(mod_clim["default_before_mod"], {"temperature": 26})
        self.assertEqual(mod_clim["cleared_default_attributes"], ["temperature"])
        self.assertEqual(mod_clim["target_after_mod"], {"mode": "off"})

        # 4. R02a：S01 仅改温度值（无关联属性冲突清理）→ cleared_default_attributes 为空
        res_temp_only = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "climate", "room": "study", "parameters": {"temperature": 22}}
                ],
            )
        )
        self.assertEqual(res_temp_only.resolved_scene_modifications[0]["cleared_default_attributes"], [])

        # 5. R02b：S02 跳过勿扰模式 → 记录 omitted_default_action=True 与被省略属性
        res_skip = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S02", "operation": "activate"}],
                scene_triggers=["S02"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S02", "operation": "skip_cancel", "device_type": "dnd", "room": None, "parameters": {}}
                ],
            )
        )
        mod_skip = res_skip.resolved_scene_modifications[0]
        self.assertTrue(mod_skip["omitted_default_action"])
        self.assertEqual(mod_skip["cleared_default_attributes"], ["state"])
        self.assertIsNone(mod_skip["target_after_mod"])

    def test_dual_grouping_equivalence_order_and_param_invariance(self) -> None:
        """
        验证组合级留出分组（combo_group）与原始意图结构分组（intent_structure_group）的分离特性：
        1. 场景展开、全屋广播与等价直接多动作映射到相同 combo_group，但保留不同 intent_structure_group；
        2. 动作子句顺序变化不改变 combo_group；
        3. 合法参数取值变化不改变 combo_group。
        """
        # 1. S01 专注模式 vs 等价直接三动作（顺序打乱且参数值不同）
        s01_res = resolve_raw_intent(
            _manual_intent(
                "scene_trigger",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
            )
        )
        direct_s01_same_vals = resolve_raw_intent(
            _manual_intent(
                "multi_action",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "study", "temperature": 24}, "room_ref_type": "explicit"},
                    {"clause_id": "c3", "kind": "action", "action": "set_dnd", "parameters": {"state": True}},
                ],
            )
        )
        direct_s01_reordered_diff_params = resolve_raw_intent(
            _manual_intent(
                "multi_action",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_dnd", "parameters": {"state": False}},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "study", "mode": "heat", "temperature": 28}, "room_ref_type": "explicit"},
                    {"clause_id": "c3", "kind": "action", "action": "set_light", "parameters": {"room": "study", "state": False}, "room_ref_type": "explicit"},
                ],
            )
        )
        s01_override_res = resolve_raw_intent(
            _manual_intent(
                "scene_modified",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S01", "operation": "activate"}],
                scene_triggers=["S01"],
                scene_modifications=[
                    {"mod_id": "m1", "clause_id": "c2", "scene_id": "S01", "operation": "override", "device_type": "climate", "room": "study", "parameters": {"temperature": 27}}
                ],
            )
        )

        expected_s01_combo = "actions:set_climate:study+set_dnd:global+set_light:study"
        self.assertEqual(s01_res.combo_group, expected_s01_combo)
        self.assertEqual(direct_s01_same_vals.combo_group, expected_s01_combo)
        self.assertEqual(direct_s01_reordered_diff_params.combo_group, expected_s01_combo)
        self.assertEqual(s01_override_res.combo_group, expected_s01_combo)

        # 同时，原始意图结构分组必须准确区分场景、场景覆盖与直接组合
        self.assertEqual(s01_res.intent_structure_group, "scene:S01")
        self.assertEqual(s01_override_res.intent_structure_group, "scene:S01|mods:override_climate")
        self.assertNotEqual(s01_res.intent_structure_group, direct_s01_same_vals.intent_structure_group)

        # 2. 全屋灯光广播 vs 直接 6 房间灯光控制（含反序与不同亮度/开关值）
        broadcast_lights = resolve_raw_intent(
            _manual_intent(
                "broadcast",
                [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_lights", "parameters": {"state": False}}],
            )
        )
        direct_6_lights = resolve_raw_intent(
            _manual_intent(
                "multi_action",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_light", "parameters": {"room": "balcony", "state": True}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_light", "parameters": {"room": "bathroom", "state": False}, "room_ref_type": "explicit"},
                    {"clause_id": "c3", "kind": "action", "action": "set_light", "parameters": {"room": "kitchen", "brightness": 40}, "room_ref_type": "explicit"},
                    {"clause_id": "c4", "kind": "action", "action": "set_light", "parameters": {"room": "study", "state": True}, "room_ref_type": "explicit"},
                    {"clause_id": "c5", "kind": "action", "action": "set_light", "parameters": {"room": "living_room", "state": False}, "room_ref_type": "explicit"},
                    {"clause_id": "c6", "kind": "action", "action": "set_light", "parameters": {"room": "bedroom", "brightness": 90}, "room_ref_type": "explicit"},
                ],
            )
        )
        self.assertEqual(broadcast_lights.combo_group, direct_6_lights.combo_group)
        self.assertEqual(broadcast_lights.intent_structure_group, "broadcast:set_light")
        self.assertNotEqual(
            broadcast_lights.intent_structure_group,
            direct_6_lights.intent_structure_group,
        )

        # 2b. 反场景别名绕过：S03 观影模式场景与等价显式三动作 combo_group 必须完全相同
        s03_res = resolve_raw_intent(
            _manual_intent(
                "scene_trigger",
                [{"clause_id": "c1", "kind": "scene", "scene_id": "S03", "operation": "activate"}],
                scene_triggers=["S03"],
            )
        )
        direct_s03 = resolve_raw_intent(
            _manual_intent(
                "multi_action",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_cover", "parameters": {"room": "living_room", "position": 0}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_dnd", "parameters": {"state": True}},
                    {"clause_id": "c3", "kind": "action", "action": "set_light", "parameters": {"room": "living_room", "brightness": 20}, "room_ref_type": "explicit"},
                ],
            )
        )
        self.assertEqual(s03_res.combo_group, direct_s03.combo_group)

        # 3. 全屋空调广播 vs 直接 3 房间空调控制（不含厨房）
        broadcast_clim = resolve_raw_intent(
            _manual_intent(
                "broadcast",
                [{"clause_id": "c1", "kind": "broadcast", "target": "all_rooms_climate", "parameters": {"mode": "off"}}],
            )
        )
        direct_3_clim = resolve_raw_intent(
            _manual_intent(
                "multi_action",
                [
                    {"clause_id": "c1", "kind": "action", "action": "set_climate", "parameters": {"room": "study", "temperature": 25}, "room_ref_type": "explicit"},
                    {"clause_id": "c2", "kind": "action", "action": "set_climate", "parameters": {"room": "bedroom", "mode": "cool", "temperature": 22}, "room_ref_type": "explicit"},
                    {"clause_id": "c3", "kind": "action", "action": "set_climate", "parameters": {"room": "living_room", "mode": "heat"}, "room_ref_type": "explicit"},
                ],
            )
        )
        self.assertEqual(broadcast_clim.combo_group, direct_3_clim.combo_group)
        self.assertEqual(broadcast_clim.intent_structure_group, "broadcast:set_climate")
        self.assertNotEqual(
            broadcast_clim.intent_structure_group,
            direct_3_clim.intent_structure_group,
        )


class TestTaxonomyCoverage(unittest.TestCase):
    """验证能力分类树的结构完整性、唯一性与覆盖广度。"""

    def test_taxonomy_integrity_and_dimensions(self) -> None:
        taxonomy_map = get_taxonomy_map()
        self.assertEqual(len(taxonomy_map), len(CAPABILITY_TAXONOMY))
        self.assertEqual(len(CAPABILITY_TAXONOMY), 84)

        # 验证四大分类数量符合 18/14/22/30 规划
        self.assertEqual(len(get_nodes_by_category("basic")), 18)
        self.assertEqual(len(get_nodes_by_category("nl_generalization")), 14)
        self.assertEqual(len(get_nodes_by_category("domain_composition")), 22)
        self.assertEqual(len(get_nodes_by_category("robustness")), 30)

        # 验证三态与六原因全覆盖
        statuses = {node.target_status for node in CAPABILITY_TAXONOMY}
        self.assertEqual(statuses, {"success", "clarify", "rejected"})

        reasons = {node.target_reason for node in CAPABILITY_TAXONOMY if node.target_reason is not None}
        self.assertEqual(
            reasons,
            {
                "missing_parameter",
                "ambiguous_target",
                "unsupported_action",
                "invalid_parameter",
                "conflicting_actions",
                "irrelevant_request",
            },
        )

        # 验证八接口、三风格层级、R01–R11 全覆盖
        interfaces = {iface for node in CAPABILITY_TAXONOMY for iface in node.expected_interfaces}
        self.assertEqual(
            interfaces,
            {
                "set_light",
                "set_climate",
                "set_cover",
                "set_ventilation",
                "set_dnd",
                "set_media",
                "control_vacuum",
                "query_state",
            },
        )

        styles = {node.default_style_tier for node in CAPABILITY_TAXONOMY}
        self.assertEqual(styles, set(STYLE_TIERS))

        rules = {rule for node in CAPABILITY_TAXONOMY for rule in node.expected_rules}
        for expected_rule in (
            "R01", "R02a", "R02b", "R03", "R03_self_correction", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R11"
        ):
            self.assertIn(expected_rule, rules)


class TestSkeletonGeneratorAndContract(unittest.TestCase):
    """验证确定性骨架生成器、§7.4 契约审计、可复现性与 JSONL 序列化。"""

    def test_generate_dev_skeletons_contract_and_coverage(self) -> None:
        """samples_per_node=1 与 2 均须全量通过 §7.4 契约与 evaluator 严格审计（CFCR=1.0）。"""
        for samples_per_node in (1, 2):
            with self.subTest(samples_per_node=samples_per_node):
                skeletons = generate_dev_skeletons(
                    seed=42, split="dev_mvp", samples_per_node=samples_per_node
                )
                self.assertEqual(len(skeletons), len(CAPABILITY_TAXONOMY) * samples_per_node)

                for sk in skeletons:
                    sk_dict = sk.to_dict()
                    ok, errors = validate_skeleton_contract(sk_dict)
                    self.assertTrue(ok, msg=f"{sk.skeleton_id} 契约失败: {errors}")

                    # 检查预留字段接口存在且符合初始约定
                    self.assertIn(sk.split, RESERVED_SPLITS)
                    self.assertEqual(sk.split, "dev_mvp")
                    self.assertIsNone(sk.data_source)
                    self.assertEqual(sk.review_meta["status"], "pending_nl_generation")

                report = compute_coverage_report(skeletons)
                self.assertEqual(report["taxonomy_node_coverage"]["coverage_ratio"], 1.0)
                self.assertEqual(report["contract_audit"]["failed_count"], 0)
                self.assertTrue(report["evaluator_audit"]["audit_passed"])
                self.assertEqual(report["evaluator_audit"]["task_success_rate"], 1.0)
                self.assertEqual(report["evaluator_audit"]["canonical_form_compliance_rate"], 1.0)
                self.assertEqual(
                    set(report["by_light_room"].keys()),
                    {"bedroom", "living_room", "study", "kitchen", "bathroom", "balcony"},
                )
                self.assertEqual(
                    set(report["by_climate_room"].keys()),
                    {"bedroom", "living_room", "study"},
                )
                self.assertTrue(
                    set(report["by_cover_room"].keys()).issubset(
                        {"bedroom", "living_room", "study", "balcony"}
                    )
                )

    def test_reproducibility_and_seed_variation(self) -> None:
        """同一随机种子两次运行完全一致；不同种子产生活跃参数差异且样本 ID 稳定。"""
        s42_a = generate_dev_skeletons(seed=42, split="dev_mvp", samples_per_node=1)
        s42_b = generate_dev_skeletons(seed=42, split="dev_mvp", samples_per_node=1)
        s123 = generate_dev_skeletons(seed=123, split="dev_mvp", samples_per_node=1)

        self.assertEqual([s.to_dict() for s in s42_a], [s.to_dict() for s in s42_b])
        diff_count = sum(1 for a, b in zip(s42_a, s123) if a.raw_intent != b.raw_intent)
        self.assertGreater(diff_count, 10)

        # 验证选取单个子集节点时，其 skeleton_id 与参数与全量生成完全相同
        subset = generate_dev_skeletons(
            seed=42,
            split="dev_mvp",
            samples_per_node=1,
            node_ids=("L2.scene.r02a_override_light_off_clear",),
        )
        full_match = next(
            s for s in s42_a if s.taxonomy_node_id == "L2.scene.r02a_override_light_off_clear"
        )
        self.assertEqual(subset[0].to_dict(), full_match.to_dict())

    def test_jsonl_serialization_and_sha256_integrity(self) -> None:
        """验证 JSONL 序列化/反序列化无损且 SHA-256 校验精确。"""
        skeletons = generate_dev_skeletons(seed=42, split="dev_mvp", samples_per_node=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "dev_skeletons.jsonl"
            sha256_written = write_skeletons_jsonl(skeletons, out_path)
            sha256_actual = hashlib.sha256(out_path.read_bytes()).hexdigest()
            self.assertEqual(sha256_written, sha256_actual)

            loaded = read_skeletons_jsonl(out_path)
            self.assertEqual(len(loaded), len(skeletons))
            for raw_dict, orig in zip(loaded, skeletons):
                restored = SemanticSkeleton.from_dict(raw_dict)
                self.assertEqual(restored.to_dict(), orig.to_dict())
                ok, errors = validate_skeleton_contract(raw_dict)
                self.assertTrue(ok, msg=errors)

    def test_generated_scene_modifications_carry_engine_cleanup_records(self) -> None:
        """验证生成器产出的 R02a/R02b 骨架已在 raw_intent.scene_modifications 内写入引擎清理记录。"""
        skeletons = generate_dev_skeletons(
            seed=42,
            split="dev_mvp",
            samples_per_node=1,
            node_ids=(
                "L2.scene.r02a_override_light_off_clear",
                "L2.scene.r02a_override_light_bright_replace",
                "L2.scene.r02a_override_climate_off_clear",
                "L2.scene.r02b_skip_dnd",
            ),
        )
        by_node = {sk.taxonomy_node_id: sk for sk in skeletons}

        self.assertEqual(
            by_node["L2.scene.r02a_override_light_off_clear"].raw_intent["scene_modifications"][0][
                "cleared_default_attributes"
            ],
            ["brightness", "color_temp"],
        )
        bright_mod = by_node["L2.scene.r02a_override_light_bright_replace"].raw_intent["scene_modifications"][0]
        self.assertEqual(bright_mod["operation"], "override")
        self.assertTrue(bright_mod["target_after_mod"]["state"])
        self.assertEqual(
            by_node["L2.scene.r02a_override_climate_off_clear"].raw_intent["scene_modifications"][0][
                "cleared_default_attributes"
            ],
            ["temperature"],
        )
        self.assertTrue(
            by_node["L2.scene.r02b_skip_dnd"].raw_intent["scene_modifications"][0][
                "omitted_default_action"
            ]
        )

    def test_generated_sequential_intent_preserves_dependency_and_rejects_atomically(self) -> None:
        """按人工预期核对两个先后动作、中间的 temporal_sequence 缺陷与 R05 原子拒绝。"""
        skeleton, = generate_dev_skeletons(
            seed=42, node_ids=("L3.reject.unsupported_sequential_order",)
        )
        clauses = skeleton.raw_intent["clauses"]
        self.assertEqual(len(clauses), 3)
        self.assertEqual(clauses[0]["kind"], "action")
        self.assertEqual(clauses[1]["kind"], "action")
        self.assertEqual(clauses[2]["kind"], "defect")
        self.assertEqual(clauses[2]["defect_code"], "temporal_sequence")
        self.assertTrue(skeleton.nl_generation_constraints["keep_clause_order"])
        self.assertIn("R05", skeleton.applied_rules)
        self.assertEqual(skeleton.canonical_reference, {
            "status": "rejected", "actions": [], "reason": "unsupported_action",
        })

    def test_validate_skeleton_contract_rejects_malformed_nested_types_and_tampered_truth(
        self,
    ) -> None:
        """验证强化后的 validate_skeleton_contract 拦截非法嵌套类型、字段错配与真值篡改。"""
        import copy

        base = generate_dev_skeletons(
            seed=42,
            split="dev_mvp",
            samples_per_node=1,
            node_ids=("L2.scene.r02a_override_light_off_clear",),
        )[0].to_dict()

        ok, errs = validate_skeleton_contract(base)
        self.assertTrue(ok, msg=errs)

        # 1. 复现审查发现：raw_intent.scene_modifications 被篡改为字符串
        bad_mod_type = copy.deepcopy(base)
        bad_mod_type["raw_intent"]["scene_modifications"] = "not_a_list"
        ok, errs = validate_skeleton_contract(bad_mod_type)
        self.assertFalse(ok)
        self.assertTrue(any("scene_modifications" in e for e in errs))

        # 2. 复现审查发现：canonical_reference 被替换为另一个本身合法但与 raw_intent 无关的标准答案
        tampered_ref = copy.deepcopy(base)
        tampered_ref["canonical_reference"] = {
            "status": "success",
            "actions": [{"action": "set_ventilation", "parameters": {"state": True}}],
            "reason": None,
        }
        ok, errs = validate_skeleton_contract(tampered_ref)
        self.assertFalse(ok)
        self.assertTrue(any("canonical_reference" in e for e in errs))

        # 3. 篡改 scene_modifications 内的 cleared_default_attributes
        tampered_cleanup = copy.deepcopy(base)
        tampered_cleanup["raw_intent"]["scene_modifications"][0]["cleared_default_attributes"] = []
        ok, errs = validate_skeleton_contract(tampered_cleanup)
        self.assertFalse(ok)
        self.assertTrue(any("scene_modifications" in e for e in errs))

        # 4. 篡改 combo_group 或 intent_structure_group
        tampered_group = copy.deepcopy(base)
        tampered_group["combo_group"] = "actions:set_dnd:global"
        ok, errs = validate_skeleton_contract(tampered_group)
        self.assertFalse(ok)
        self.assertTrue(any("combo_group" in e for e in errs))

        # 5. 顶层 style_tier 与 nl_generation_constraints.style_tier 不一致
        bad_style = copy.deepcopy(base)
        bad_style["nl_generation_constraints"]["style_tier"] = "S1_explicit"
        ok, errs = validate_skeleton_contract(bad_style)
        self.assertFalse(ok)
        self.assertTrue(any("style_tier" in e for e in errs))

        # 6. self_correction 引用不存在的 clause_id
        bad_sc = copy.deepcopy(base)
        bad_sc["raw_intent"]["self_correction"]["effective_clauses"] = ["nonexistent_clause"]
        ok, errs = validate_skeleton_contract(bad_sc)
        self.assertFalse(ok)
        self.assertTrue(any("clause_id" in e for e in errs))

    def test_dev_skeleton_generator_enforces_dev_mvp_split_isolation(self) -> None:
        """验证开发入口 generate_dev_skeletons 严格限制为 dev_mvp，禁止生成正式切分。"""
        for forbidden_split in ("train", "val", "test", "formal", ""):
            with self.subTest(split=forbidden_split):
                with self.assertRaises(ValueError):
                    generate_dev_skeletons(
                        seed=42,
                        split=forbidden_split,
                        samples_per_node=1,
                        node_ids=("L1.dnd.toggle",),
                    )

    def test_all_84_nodes_semantic_branch_and_priority_coverage_audit(self) -> None:
        """
        v0.3.0 84 个叶节点分类语义覆盖审计回归测试：
        1. 验证单样本（seed=42）通过非全分支语义覆盖审计；
        2. 验证 (42, 123, 2026) 共 3 组种子、每组 10 样本/节点（合计 2,520 条）均通过
           require_full_branch_coverage=True 全分支与全接口覆盖审计；
        3. 验证全部 2,520 条骨架输入模板与 OHF 对照流水线零缺口、零同文异答冲突。
        """
        sks_s42 = generate_dev_skeletons(seed=42, split="dev_mvp", samples_per_node=1)
        audit_s42 = audit_taxonomy_semantic_coverage(sks_s42, require_full_branch_coverage=False)
        self.assertTrue(audit_s42["passed"], msg=audit_s42["violations"])
        by_nid_s42 = {sk.taxonomy_node_id: sk for sk in sks_s42}

        prio_s42 = by_nid_s42["L3.priority.unsupported_over_invalid_and_self_corr"]
        self.assertEqual(
            {d["reason"] for d in prio_s42.raw_intent["error_triggers"]["clause_defects"]},
            {"unsupported_action", "invalid_parameter"},
        )
        r02a_val_s42 = by_nid_s42["L2.scene.r02a_override_value"]
        self.assertNotIn("R04", r02a_val_s42.applied_rules)

        all_rows: list[SemanticSkeleton] = []
        for seed in (42, 123, 2026):
            sks = generate_dev_skeletons(seed=seed, split="dev_mvp", samples_per_node=15)
            audit = audit_taxonomy_semantic_coverage(
                sks, require_full_branch_coverage=True
            )
            self.assertTrue(
                audit["passed"],
                msg=f"seed={seed} 全分支语义覆盖审计失败: {audit['violations']}",
            )
            all_rows.extend(sks)

        prio_unsup_rows = [
            sk for sk in all_rows
            if sk.taxonomy_node_id == "L3.priority.unsupported_over_invalid_and_self_corr"
        ]
        self.assertEqual(len(prio_unsup_rows), 45)
        for sk in prio_unsup_rows:
            self.assertEqual(
                {d["reason"] for d in sk.raw_intent["error_triggers"]["clause_defects"]},
                {"unsupported_action", "invalid_parameter"},
            )
        self.assertTrue(any("R03_self_correction" in sk.applied_rules for sk in prio_unsup_rows))
        self.assertTrue(any("R03_self_correction" not in sk.applied_rules for sk in prio_unsup_rows))

        cands, gaps = generate_template_candidates(all_rows, seed=42)
        self.assertEqual(gaps, {})
        self.assertGreaterEqual(len(cands), len(all_rows))

        cmp_res = generate_ohf_comparison(all_rows, seed=42)
        metrics = compare_metrics(cmp_res.baseline, cmp_res.with_ohf)
        self.assertEqual(metrics["a_python"]["conflicting_texts"], [])
        self.assertEqual(metrics["b_with_ohf"]["conflicting_texts"], [])
        self.assertEqual(metrics["conflicting_texts_across_arms"], [])

    def test_semantic_coverage_audit_rejects_fault_injected_sub_variants(self) -> None:
        """
        REV-02 负向故障注入回归测试：
        1. 将 L1.light.state_only 的全部 off 骨架替换为合法 on 骨架但保留 off 标签，审计必须失败；
        2. 互换多分支节点的 sub_variant 标签（含基础节点与优先级复合节点），审计必须拦截；
        3. 向多分支节点或单分支节点注入未声明的未知 sub_variant 标签，审计必须拒绝。
        """
        base = generate_dev_skeletons(seed=42, samples_per_node=10)
        self.assertTrue(
            audit_taxonomy_semantic_coverage(base, require_full_branch_coverage=True)["passed"]
        )

        # 故障注入 1：将 L1.light.state_only 的所有 off 替换为合法 on，仅保留 off 标签
        on_template = next(
            sk
            for sk in base
            if sk.taxonomy_node_id == "L1.light.state_only"
            and sk.canonical_reference["actions"][0]["parameters"]["state"] is True
        )
        forged_off_list: list[SemanticSkeleton] = []
        for sk in base:
            if (
                sk.taxonomy_node_id == "L1.light.state_only"
                and sk.canonical_reference["actions"][0]["parameters"]["state"] is False
            ):
                fake_dict = copy.deepcopy(on_template.to_dict())
                fake_dict["skeleton_id"] = sk.skeleton_id
                fake_dict["nl_generation_constraints"]["surface_hints"]["sub_variant"] = "off"
                forged_off_list.append(SemanticSkeleton.from_dict(fake_dict))
            else:
                forged_off_list.append(sk)

        res_forged_full = audit_taxonomy_semantic_coverage(
            forged_off_list, require_full_branch_coverage=True
        )
        self.assertFalse(res_forged_full["passed"])
        light_summary = res_forged_full["per_node_summary"]["L1.light.state_only"]
        self.assertEqual(light_summary["seen_sub_variants"], ["on"])
        self.assertEqual(light_summary["missing_sub_variants"], ["off"])
        self.assertEqual(light_summary["seen_declared_sub_variants"], ["off", "on"])
        self.assertGreater(light_summary["semantic_mismatch_count"], 0)
        self.assertTrue(
            any("sub_variant 语义不一致" in v for v in res_forged_full["violations"])
        )
        self.assertFalse(
            audit_taxonomy_semantic_coverage(
                forged_off_list, require_full_branch_coverage=False
            )["passed"]
        )

        # 故障注入 2：交换两个子变体标签（L1.light.state_only 与 L3.priority.unsupported_over_invalid_and_self_corr）
        swapped_list: list[SemanticSkeleton] = []
        for sk in base:
            if sk.taxonomy_node_id == "L1.light.state_only":
                d = copy.deepcopy(sk.to_dict())
                cur = d["nl_generation_constraints"]["surface_hints"]["sub_variant"]
                d["nl_generation_constraints"]["surface_hints"]["sub_variant"] = (
                    "off" if cur == "on" else "on"
                )
                swapped_list.append(SemanticSkeleton.from_dict(d))
            elif sk.taxonomy_node_id == "L3.priority.unsupported_over_invalid_and_self_corr":
                d = copy.deepcopy(sk.to_dict())
                cur = d["nl_generation_constraints"]["surface_hints"]["sub_variant"]
                d["nl_generation_constraints"]["surface_hints"]["sub_variant"] = (
                    "unsup_plus_invalid"
                    if cur == "self_corr_with_unsup_and_invalid"
                    else "self_corr_with_unsup_and_invalid"
                )
                swapped_list.append(SemanticSkeleton.from_dict(d))
            else:
                swapped_list.append(sk)

        res_swapped = audit_taxonomy_semantic_coverage(
            swapped_list, require_full_branch_coverage=False
        )
        self.assertFalse(res_swapped["passed"])
        self.assertGreater(
            res_swapped["per_node_summary"]["L1.light.state_only"]["semantic_mismatch_count"], 0
        )
        self.assertGreater(
            res_swapped["per_node_summary"]["L3.priority.unsupported_over_invalid_and_self_corr"][
                "semantic_mismatch_count"
            ],
            0,
        )

        # 故障注入 3：向多分支节点与单分支节点注入未声明的未知 sub_variant 标签
        undeclared_list: list[SemanticSkeleton] = []
        injected_multi = False
        injected_single = False
        for sk in base:
            if sk.taxonomy_node_id == "L1.light.state_only" and not injected_multi:
                d = copy.deepcopy(sk.to_dict())
                d["nl_generation_constraints"]["surface_hints"]["sub_variant"] = "dim_50"
                undeclared_list.append(SemanticSkeleton.from_dict(d))
                injected_multi = True
            elif sk.taxonomy_node_id == "L2.scene.s01_focus" and not injected_single:
                d = copy.deepcopy(sk.to_dict())
                d["nl_generation_constraints"]["surface_hints"]["sub_variant"] = "bogus_variant"
                undeclared_list.append(SemanticSkeleton.from_dict(d))
                injected_single = True
            else:
                undeclared_list.append(sk)

        res_undeclared = audit_taxonomy_semantic_coverage(
            undeclared_list, require_full_branch_coverage=False
        )
        self.assertFalse(res_undeclared["passed"])
        self.assertEqual(
            res_undeclared["per_node_summary"]["L1.light.state_only"]["undeclared_sub_variants"],
            ["dim_50"],
        )
        self.assertEqual(
            res_undeclared["per_node_summary"]["L2.scene.s01_focus"]["undeclared_sub_variants"],
            ["bogus_variant"],
        )
        self.assertTrue(any("未声明的 sub_variant 标签" in v for v in res_undeclared["violations"]))
        self.assertTrue(any("单分支节点" in v for v in res_undeclared["violations"]))

    def test_semantic_coverage_audit_closes_brightness_zero_and_split_attr_gaps(self) -> None:
        """
        关闭 REVIEW.md §4.6 记录的两项剩余语义审计缺陷的负向故障注入测试：
        1. 将 L1.light.brightness_boundary_zero 替换为普通关灯骨架（无 brightness=0），审计必须失败；
        2. 将 L2.nl.split_same_device_attrs 替换为重复完整属性子句（非互补拆分），审计必须失败。
        """
        base = generate_dev_skeletons(seed=42, samples_per_node=10)
        self.assertTrue(
            audit_taxonomy_semantic_coverage(base, require_full_branch_coverage=True)["passed"]
        )

        # 故障注入 A：用普通关灯骨架替换 L1.light.brightness_boundary_zero
        plain_off = next(
            sk
            for sk in base
            if sk.taxonomy_node_id == "L1.light.state_only"
            and sk.canonical_reference["actions"][0]["parameters"]["state"] is False
        )
        replaced_zero: list[SemanticSkeleton] = []
        for sk in base:
            if sk.taxonomy_node_id == "L1.light.brightness_boundary_zero":
                fake = copy.deepcopy(plain_off.to_dict())
                fake["skeleton_id"] = sk.skeleton_id
                fake["taxonomy_node_id"] = "L1.light.brightness_boundary_zero"
                fake["nl_generation_constraints"]["surface_hints"].pop("sub_variant", None)
                replaced_zero.append(SemanticSkeleton.from_dict(fake))
            else:
                replaced_zero.append(sk)

        res_zero = audit_taxonomy_semantic_coverage(
            replaced_zero, require_full_branch_coverage=False
        )
        self.assertFalse(res_zero["passed"])
        self.assertTrue(
            any("brightness=0" in v for v in res_zero["violations"])
        )

        # 故障注入 B：将 L2.nl.split_same_device_attrs 替换为重复完整属性子句（同设备重复调用，非拆分）
        replaced_split: list[SemanticSkeleton] = []
        for sk in base:
            if sk.taxonomy_node_id == "L2.nl.split_same_device_attrs":
                fake = copy.deepcopy(sk.to_dict())
                act = fake["canonical_reference"]["actions"][0]
                full_params = dict(act["parameters"])
                fake["raw_intent"]["clauses"] = [
                    {
                        "clause_id": "c1",
                        "kind": "action",
                        "action": act["action"],
                        "parameters": dict(full_params),
                        "room_ref_type": "explicit",
                    },
                    {
                        "clause_id": "c2",
                        "kind": "action",
                        "action": act["action"],
                        "parameters": dict(full_params),
                        "room_ref_type": "explicit",
                    },
                ]
                res_rule = resolve_raw_intent(fake["raw_intent"])
                fake["applied_rules"] = list(res_rule.applied_rules)
                fake["combo_group"] = res_rule.combo_group
                fake["intent_structure_group"] = res_rule.intent_structure_group
                replaced_split.append(SemanticSkeleton.from_dict(fake))
            else:
                replaced_split.append(sk)

        res_split = audit_taxonomy_semantic_coverage(
            replaced_split, require_full_branch_coverage=True
        )
        self.assertFalse(res_split["passed"])
        split_summary = res_split["per_node_summary"]["L2.nl.split_same_device_attrs"]
        self.assertEqual(split_summary["seen_sub_variants"], [])
        self.assertGreater(split_summary["semantic_mismatch_count"], 0)


if __name__ == "__main__":
    unittest.main()
