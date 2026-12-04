"""
模块职责：
针对 EM 模拟领域统一三态响应 JSON Schema（schemas/response.schema.json）的单元测试套件。

测试范围（依据 TASK_SPEC.md v0.2.0）：
1. Schema 自身符合 JSON Schema Draft 2020-12 元规范。
2. 全部 4 个合并动作（set_light、set_climate、set_ventilation、set_dnd）的参数类型、
   合法枚举、anyOf 至少一项控制属性及房间部署差异（厨房支持灯光但不支持空调）。
3. 已废弃旧版动作（set_brightness、set_temperature、set_hvac）与未定义动作被拒绝。
4. 三态响应（success / clarify / rejected）与 actions、reason 字段的严格联动约束。
5. 顶层对象、动作对象及参数对象的必填字段与禁止额外字段（additionalProperties）约束。
6. 多动作组合（含 S01 专注模式、S02 睡眠模式、双场景兼容并发）及重复动作去重（uniqueItems）。
"""

import json
import unittest
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

# 定位项目根目录，避免因工作目录不同导致相对路径读取失败
ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schemas" / "response.schema.json"

with open(SCHEMA_PATH, "r", encoding="utf-8") as schema_file:
    SCHEMA: dict[str, Any] = json.load(schema_file)

# 初始化 Draft 2020-12 校验器实例，供所有测试用例复用
VALIDATOR = Draft202012Validator(SCHEMA)

# TASK_SPEC.md v0.3.0 定义的房间部署集合与三态原因
LIGHT_ROOMS = ("bedroom", "living_room", "study", "kitchen", "bathroom", "balcony")
CLIMATE_ROOMS = ("bedroom", "living_room", "study")
COVER_ROOMS = ("bedroom", "living_room", "study", "balcony")
CLARIFY_REASONS = ("missing_parameter", "ambiguous_target")
REJECTED_REASONS = (
    "unsupported_action",
    "invalid_parameter",
    "conflicting_actions",
    "irrelevant_request",
)


def make_success_response(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """构造标准成功响应对象，减少测试代码重复。"""
    return {
        "status": "success",
        "actions": actions,
        "reason": None,
    }


def make_single_action_response(action_name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """构造仅包含单个动作的成功响应对象。"""
    return make_success_response([{"action": action_name, "parameters": parameters}])


class TestResponseSchema(unittest.TestCase):
    """验证 EM v0.2.0 三态响应 JSON Schema 的结构与约束规则。"""

    def test_schema_definition(self) -> None:
        """检查 Schema 本身是否符合 JSON Schema Draft 2020-12 元规范。"""
        Draft202012Validator.check_schema(SCHEMA)

    def test_set_light(self) -> None:
        """测试 v0.3.0 set_light 动作：6 个合法房间、开关/亮度/色温及非法输入。"""
        for room in LIGHT_ROOMS:
            for params in (
                {"room": room, "state": True},
                {"room": room, "state": False},
                {"room": room, "brightness": 0},
                {"room": room, "brightness": 1},
                {"room": room, "brightness": 100},
                {"room": room, "color_temp": "warm"},
                {"room": room, "color_temp": "neutral"},
                {"room": room, "state": True, "brightness": 80, "color_temp": "cool"},
            ):
                with self.subTest(case="valid", params=params):
                    resp = make_single_action_response("set_light", params)
                    self.assertTrue(VALIDATOR.is_valid(resp))

        invalid_params: list[dict[str, Any]] = [
            {"room": "garage", "state": True},
            {"room": "", "state": True},
            {"room": "bedroom"},
            {"state": True},
            {"room": "bedroom", "state": "on"},
            {"room": "bedroom", "state": 1},
            {"room": "bedroom", "state": None},
            {"room": "study", "brightness": -1},
            {"room": "study", "brightness": 101},
            {"room": "study", "brightness": 50.5},
            {"room": "study", "brightness": "80"},
            {"room": "study", "brightness": True},
            {"room": "study", "brightness": False},
            {"room": "bedroom", "state": True, "color_temp": 4000},
            {"room": "bedroom", "brightness": 80, "unit": "%"},
        ]
        for params in invalid_params:
            with self.subTest(case="invalid", params=params):
                resp = make_single_action_response("set_light", params)
                self.assertFalse(VALIDATOR.is_valid(resp))

    def test_set_climate(self) -> None:
        """测试 v0.3.0 set_climate 动作：3 房间（含 dry 与 fan_mode）及非法输入。"""
        for room in CLIMATE_ROOMS:
            for params in (
                {"room": room, "mode": "cool"},
                {"room": room, "mode": "heat"},
                {"room": room, "mode": "dry"},
                {"room": room, "mode": "off"},
                {"room": room, "temperature": 18},
                {"room": room, "temperature": 30},
                {"room": room, "fan_mode": "auto"},
                {"room": room, "mode": "cool", "temperature": 25, "fan_mode": "low"},
            ):
                with self.subTest(case="valid", params=params):
                    resp = make_single_action_response("set_climate", params)
                    self.assertTrue(VALIDATOR.is_valid(resp))

        invalid_params: list[dict[str, Any]] = [
            {"room": "kitchen", "mode": "cool"},
            {"room": "kitchen", "temperature": 24},
            {"room": "bathroom", "mode": "cool"},
            {"room": "bedroom"},
            {"mode": "cool"},
            {"temperature": 24},
            {"room": "bedroom", "mode": "auto"},
            {"room": "bedroom", "mode": "turbo"},
            {"room": "bedroom", "mode": "COOL"},
            {"room": "bedroom", "temperature": 17},
            {"room": "bedroom", "temperature": 31},
            {"room": "bedroom", "temperature": 24.5},
            {"room": "bedroom", "temperature": "24"},
            {"room": "bedroom", "temperature": True},
            {"room": "bedroom", "temperature": 24, "fan_speed": "high"},
        ]
        for params in invalid_params:
            with self.subTest(case="invalid", params=params):
                resp = make_single_action_response("set_climate", params)
                self.assertFalse(VALIDATOR.is_valid(resp))

    def test_v030_new_interfaces_schema_boundaries(self) -> None:
        """测试 v0.3.0 新增 4 个接口（set_cover、set_media、control_vacuum、query_state）结构边界。"""
        for act, params in (
            ("set_cover", {"room": "balcony", "state": "open"}),
            ("set_cover", {"room": "living_room", "position": 50}),
            ("set_media", {"room": "living_room", "playback": "pause"}),
            ("set_media", {"room": "living_room", "mute": True}),
            ("set_media", {"room": "living_room", "volume": 30}),
            ("control_vacuum", {"action": "start"}),
            ("control_vacuum", {"action": "start", "room": "bedroom"}),
            ("control_vacuum", {"action": "pause"}),
            ("control_vacuum", {"action": "return_to_base"}),
            ("query_state", {"target": "temperature", "room": "bathroom"}),
            ("query_state", {"target": "vacuum"}),
        ):
            with self.subTest(valid=(act, params)):
                self.assertTrue(VALIDATOR.is_valid(make_single_action_response(act, params)))

        for act, params in (
            ("set_cover", {"room": "kitchen", "state": "open"}),
            ("set_media", {"room": "bedroom", "volume": 20}),
            ("control_vacuum", {"action": "dock"}),
            ("control_vacuum", {"action": "start", "room": "bathroom"}),
            ("query_state", {"target": "vacuum", "room": "living_room"}),
            ("query_state", {"target": "climate", "room": "kitchen"}),
        ):
            with self.subTest(invalid=(act, params)):
                self.assertFalse(VALIDATOR.is_valid(make_single_action_response(act, params)))

    def test_global_boolean_actions(self) -> None:
        """测试全局布尔控制动作（set_ventilation 与 set_dnd）。"""
        for action_name in ("set_ventilation", "set_dnd"):
            for state in (True, False):
                with self.subTest(action=action_name, state=state):
                    resp = make_single_action_response(action_name, {"state": state})
                    self.assertTrue(VALIDATOR.is_valid(resp))

            invalid_params: list[dict[str, Any]] = [
                {"state": "true"},
                {"state": 1},
                {"state": None},
                {},
                {"state": True, "room": "living_room"},
            ]
            for params in invalid_params:
                with self.subTest(action=action_name, invalid_params=params):
                    resp = make_single_action_response(action_name, params)
                    self.assertFalse(VALIDATOR.is_valid(resp))

    def test_deprecated_and_undefined_actions_rejected(self) -> None:
        """测试旧版已合并动作与未定义动作标识符（如 set_curtain）均必须被 Schema 拒绝。"""
        bad_actions = [
            make_single_action_response("set_brightness", {"room": "study", "value": 80}),
            make_single_action_response("set_temperature", {"value": 24}),
            make_single_action_response("set_hvac", {"mode": "cool"}),
            make_single_action_response("set_curtain", {"room": "bedroom", "state": True}),
        ]
        for resp in bad_actions:
            with self.subTest(resp=resp):
                self.assertFalse(VALIDATOR.is_valid(resp))

    def test_three_state_status_and_reason_constraints(self) -> None:
        """测试三态响应（success / clarify / rejected）与 actions、reason 的互斥联动约束。"""
        # 合法的 clarify 响应：仅允许 missing_parameter / ambiguous_target
        for reason in CLARIFY_REASONS:
            with self.subTest(case="valid_clarify", reason=reason):
                resp = {"status": "clarify", "actions": [], "reason": reason}
                self.assertTrue(VALIDATOR.is_valid(resp))

        # 合法的 rejected 响应：覆盖全部 4 种拒绝原因
        for reason in REJECTED_REASONS:
            with self.subTest(case="valid_rejected", reason=reason):
                resp = {"status": "rejected", "actions": [], "reason": reason}
                self.assertTrue(VALIDATOR.is_valid(resp))

        invalid_responses = [
            # success 状态但 actions 为空或 reason 非 null
            {"status": "success", "actions": [], "reason": None},
            {
                "status": "success",
                "actions": [{"action": "set_dnd", "parameters": {"state": True}}],
                "reason": "unsupported_action",
            },
            # clarify 状态不能使用 rejected 原因、null 或非空 actions
            {"status": "clarify", "actions": [], "reason": None},
            {"status": "clarify", "actions": [], "reason": "invalid_parameter"},
            {
                "status": "clarify",
                "actions": [{"action": "set_dnd", "parameters": {"state": True}}],
                "reason": "missing_parameter",
            },
            # rejected 状态不能使用 clarify 原因、null 或非空 actions
            {"status": "rejected", "actions": [], "reason": None},
            {"status": "rejected", "actions": [], "reason": "missing_parameter"},
            {"status": "rejected", "actions": [], "reason": "ambiguous_target"},
            {"status": "rejected", "actions": [], "reason": "unknown_error"},
            {
                "status": "rejected",
                "actions": [{"action": "set_dnd", "parameters": {"state": True}}],
                "reason": "conflicting_actions",
            },
            # 未定义 status
            {"status": "pending", "actions": [], "reason": None},
        ]
        for resp in invalid_responses:
            with self.subTest(case="invalid_status_combo", resp=resp):
                self.assertFalse(VALIDATOR.is_valid(resp))

    def test_required_and_additional_properties(self) -> None:
        """测试顶层对象与动作对象的必填字段及禁止额外字段约束。"""
        valid_action = {"action": "set_dnd", "parameters": {"state": True}}

        invalid_responses = [
            {"actions": [valid_action], "reason": None},
            {"status": "success", "reason": None},
            {"status": "success", "actions": [valid_action]},
            {"status": "success", "actions": [valid_action], "reason": None, "extra": "bad"},
            make_success_response([{"action": "set_dnd"}]),
            make_success_response([{"parameters": {"state": True}}]),
            make_success_response([{"action": "set_dnd", "parameters": {"state": True}, "order": 1}]),
        ]
        for resp in invalid_responses:
            with self.subTest(resp=resp):
                self.assertFalse(VALIDATOR.is_valid(resp))

    def test_multi_action_scenes_and_uniqueness(self) -> None:
        """测试多动作组合（含 S01 专注模式、S02 睡眠模式、双场景并发）及重复动作去重。"""
        # S01：专注模式展开后的 3 个合并动作
        focus_mode_actions = [
            {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}},
            {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
            {"action": "set_dnd", "parameters": {"state": True}},
        ]
        self.assertTrue(VALIDATOR.is_valid(make_success_response(focus_mode_actions)))

        # S02：睡眠模式展开后的 3 个合并动作
        sleep_mode_actions = [
            {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
            {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
            {"action": "set_dnd", "parameters": {"state": True}},
        ]
        self.assertTrue(VALIDATOR.is_valid(make_success_response(sleep_mode_actions)))

        # S01 + S02 兼容并发（5 个动作，共享唯一 set_dnd）
        combined_scene_actions = [
            {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}},
            {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
            {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
            {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
            {"action": "set_dnd", "parameters": {"state": True}},
        ]
        self.assertTrue(VALIDATOR.is_valid(make_success_response(combined_scene_actions)))

        # R07：完全相同的重复动作应被 uniqueItems 拒绝
        duplicated_actions = [
            {"action": "set_dnd", "parameters": {"state": True}},
            {"action": "set_dnd", "parameters": {"state": True}},
        ]
        self.assertFalse(VALIDATOR.is_valid(make_success_response(duplicated_actions)))


if __name__ == "__main__":
    unittest.main()
