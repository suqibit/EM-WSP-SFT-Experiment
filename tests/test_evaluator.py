"""
模块职责：
针对 EM v0.2.0 确定性业务逻辑校验器（evaluator.business_validator）与自动评分程序
（evaluator.scorer / evaluator.json_parser / evaluator.schema_validator）及统一系统提示词
一致性进行完整单元测试。

测试覆盖范围（所有测试样本均为人工构造的小型用例）：
1. 严格 JSON 解析：RFC 8259 空白、空输出、非字符串、残缺 JSON、额外文本、多对象拼接、
   Markdown 代码围栏、任意层级重复键、NaN/Infinity、顶层非对象、UTF-8 BOM，以及
   非标准整数字面量（24.0 / 2.4e1 / -0.0 / -0）的原始保留。
2. 业务逻辑校验与设备级语义归约：
   - 同设备同属性冲突（4 类动作）与本模拟环境跨属性冲突约定（关灯+正亮度、开灯+亮度0、
     关空调+设温，同时覆盖单动作内与跨条拆分冲突）；
   - S01+S02 双场景并发及 R02a 覆盖移除关联默认属性（关灯移除默认亮度、关空调移除默认温度）；
   - R07 独立调用重复动作检测与三态/厨房空调防御性校验。
3. 语义等价评分与 CFCR 推荐规范形式检查：
   - 键顺序、多动作顺序无关性；
   - brightness=0 ≡ state=false 等价（TSR=1，CFCR=False）；
   - 灯光与空调合法属性拆分等价（TSR=1，CFCR=False）；
   - 数学整数等价（24/24.0/2.4e1/-0.0/30位尾零）保留 TSR=1 但非标准字面量触发 CFCR=False；
   - 高精度非整数（24.0000000000000001 / 23.9999999999999999 / 1e-20 / 38位小数 / 1e1000000）拒绝；
   - clarify 与 rejected 正确样本 canonical_form=None（不计入 CFCR 分母）。
4. 工具调用幻觉独立识别（含旧版废弃接口与未定义接口）及幻觉率统计。
5. 输出截断预留接口（仅依据 finish_reason）。
6. 批量评估与数据审计：CFCR 分母严格为 TSR=1 的 success 样本、分母为 0 时 CFCR 记 None、
   无效标准答案单样本 score=None 且 strict_audit=True 抛出 DataAuditError。
7. 系统提示词规范同步性验证：prompts/system_prompt.txt 与 v0.2.0 Schema/规范保持一致。
"""

from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any

from evaluator import (
    DataAuditError,
    ErrorType,
    canonicalize_device_targets,
    canonicalize_scalar,
    check_canonical_form,
    classify_truncation,
    decimal_to_exact_int,
    detect_hallucinated_actions,
    evaluate_batch,
    get_defined_actions,
    is_exact_integer_decimal,
    parse_strict_json,
    score_response,
    summarize_results,
    validate_business_logic,
    validate_response,
)

from evaluator.json_parser import MAX_JSON_NESTING_DEPTH

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_success(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """构造标准 success 响应字典。"""
    return {"status": "success", "actions": actions, "reason": None}


def make_clarify(reason: str) -> dict[str, Any]:
    """构造标准 clarify 响应字典。"""
    return {"status": "clarify", "actions": [], "reason": reason}


def make_rejected(reason: str) -> dict[str, Any]:
    """构造标准 rejected 响应字典。"""
    return {"status": "rejected", "actions": [], "reason": reason}


class TestStrictJsonParsing(unittest.TestCase):
    """测试严格 JSON 解析器对合法、非法文本及原始整数字面量保留的处理。"""

    def test_valid_json_with_rfc8259_whitespace(self) -> None:
        """仅允许单 JSON 对象及前后合法 RFC 8259 空白字符，且标准整数不记录非规范字面量。"""
        raw = ' \t\r\n{"status": "rejected", "actions": [], "reason": "irrelevant_request"}\n\t '
        res = parse_strict_json(raw)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.data, make_rejected("irrelevant_request"))
        self.assertIsNone(res.error_type)
        self.assertEqual(res.non_canonical_int_literals, ())

    def test_preserves_non_canonical_integer_literals(self) -> None:
        """24.0、2.4e1、-0.0、-0 等数学等价整数须成功转为 int 并保留原始非标准字面量文本。"""
        raw = (
            '{"status": "success", "actions": ['
            '{"action": "set_climate", "parameters": {"room": "study", "temperature": 2.4e1}}, '
            '{"action": "set_light", "parameters": {"room": "bedroom", "brightness": -0}}'
            '], "reason": null}'
        )
        res = parse_strict_json(raw)
        self.assertTrue(res.is_valid)
        assert res.data is not None
        self.assertEqual(res.data["actions"][0]["parameters"]["temperature"], 24)
        self.assertEqual(type(res.data["actions"][0]["parameters"]["temperature"]), int)
        self.assertEqual(res.data["actions"][1]["parameters"]["brightness"], 0)
        self.assertEqual(res.non_canonical_int_literals, ("2.4e1", "-0"))

    def test_empty_and_non_string_inputs(self) -> None:
        """空字符串、纯空白及非字符串类型必须被拒绝。"""
        for bad_input in ("", "   \n\t\r  "):
            with self.subTest(bad_input=repr(bad_input)):
                res = parse_strict_json(bad_input)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.EMPTY_OUTPUT.value)

        for non_str in (None, 123, {"status": "success"}):
            with self.subTest(non_str=type(non_str).__name__):
                res = parse_strict_json(non_str)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.JSON_PARSE_ERROR.value)

    def test_malformed_extra_text_and_bom(self) -> None:
        """残缺截断 JSON、附加解释文本、多 JSON 对象拼接及 UTF-8 BOM 均应拒绝。"""
        cases = [
            '{"status": "success", "actions": [',
            '好的，已为您解析：{"status": "rejected", "actions": [], "reason": "irrelevant_request"}',
            '{"status": "rejected", "actions": [], "reason": "irrelevant_request"} 以上是结果。',
            '{"a": 1}{"b": 2}',
            '\ufeff{"status": "rejected", "actions": [], "reason": "irrelevant_request"}',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                res = parse_strict_json(raw)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.JSON_PARSE_ERROR.value)

    def test_markdown_fenced_json_rejected(self) -> None:
        """Markdown 代码围栏包裹的 JSON 必须被拒绝并归类为 markdown_wrapped_json。"""
        fenced_cases = [
            '```json\n{"status": "rejected", "actions": [], "reason": "unsupported_action"}\n```',
            '```\n{"status": "clarify", "actions": [], "reason": "missing_parameter"}\n```',
        ]
        for raw in fenced_cases:
            with self.subTest(raw=raw):
                res = parse_strict_json(raw)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.MARKDOWN_WRAPPED_JSON.value)

    def test_duplicate_keys_rejected_at_any_level(self) -> None:
        """顶层、动作对象及 parameters 任意层级的重复键均应被拒绝。"""
        dup_cases = [
            '{"status": "rejected", "status": "success", "actions": [], "reason": "irrelevant_request"}',
            '{"status": "success", "actions": [{"action": "set_dnd", "action": "set_dnd", "parameters": {"state": true}}], "reason": null}',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 24, "temperature": 26}}], "reason": null}',
        ]
        for raw in dup_cases:
            with self.subTest(raw=raw):
                res = parse_strict_json(raw)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.DUPLICATE_JSON_KEY.value)

    def test_non_standard_json_numbers_rejected(self) -> None:
        """NaN、Infinity、-Infinity 等非标准 JSON 数值常量必须被拒绝。"""
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token):
                raw = (
                    '{"status": "success", "actions": [{"action": "set_climate", '
                    f'"parameters": {{"room": "bedroom", "temperature": {token}}}}}], "reason": null}}'
                )
                res = parse_strict_json(raw)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.NON_STANDARD_JSON_NUMBER.value)

    def test_non_object_top_level_rejected(self) -> None:
        """顶层为数组、字符串、数字、布尔或 null 时必须拒绝（仅允许单 JSON 对象）。"""
        for raw in ("[]", '[{"action": "set_dnd"}]', '"hello"', "42", "true", "null"):
            with self.subTest(raw=raw):
                res = parse_strict_json(raw)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.NON_OBJECT_JSON.value)

    def test_extreme_numbers_and_deep_nesting_do_not_crash(self) -> None:
        """极端科学计数法、超长数字串（>4300位）及过深嵌套均应安全处理而不抛出异常。"""
        ref = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])

        # 1. Decimal 指数溢出、超过 int_max_str_digits 的纯整数及过深嵌套：在解析阶段安全拒绝
        parse_rejected_cases = [
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e9999999999999999999}}], "reason": null}',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e-9999999999999999999}}], "reason": null}',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": '
            + "9" * 5000
            + '}}], "reason": null}',
            '{"a": ' + "[" * 5000 + "]" * 5000 + "}",
        ]
        for raw in parse_rejected_cases:
            with self.subTest(kind="parse_rejected", raw_prefix=raw[:80]):
                parse_res = parse_strict_json(raw)
                self.assertFalse(parse_res.is_valid)
                self.assertEqual(parse_res.error_type, ErrorType.JSON_PARSE_ERROR.value)

                score_res = score_response(raw, ref)
                self.assertEqual(score_res.score, 0)
                self.assertFalse(score_res.json_valid)
                self.assertIsNone(score_res.has_tool_hallucination)
                self.assertEqual(score_res.error_type, ErrorType.JSON_PARSE_ERROR.value)

        # 2. 带小数点的 5000 位精确整数由 Decimal 安全承载且不触发 int() 位数异常，随后由 Schema 越界拦截
        huge_decimal_raw = (
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": '
            + "9" * 5000
            + '.0}}], "reason": null}'
        )
        huge_parse = parse_strict_json(huge_decimal_raw)
        self.assertTrue(huge_parse.is_valid)
        huge_score = score_response(huge_decimal_raw, ref)
        self.assertEqual(huge_score.score, 0)
        self.assertTrue(huge_score.json_valid)
        self.assertFalse(huge_score.schema_valid)
        self.assertFalse(huge_score.has_tool_hallucination)
        self.assertEqual(huge_score.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

    def test_json_nesting_depth_guard_and_string_escape_safety(self) -> None:
        """显式跨版本最大嵌套深度保护应在边界处准确拦截，同时忽略字符串内括号与转义序列。"""
        # 1. 恰好等于 MAX_JSON_NESTING_DEPTH（顶层对象 1 层 + 数组 MAX-1 层）：深度守卫放行
        at_limit_raw = '{"a": ' + "[" * (MAX_JSON_NESTING_DEPTH - 1) + "]" * (MAX_JSON_NESTING_DEPTH - 1) + "}"
        at_limit_res = parse_strict_json(at_limit_raw)
        self.assertTrue(at_limit_res.is_valid)

        # 2. 超过 MAX_JSON_NESTING_DEPTH 1 层（无论 Python 3.12 还是 3.13+）必须立即拒绝
        over_limit_raw = '{"a": ' + "[" * MAX_JSON_NESTING_DEPTH + "]" * MAX_JSON_NESTING_DEPTH + "}"
        over_limit_res = parse_strict_json(over_limit_raw)
        self.assertFalse(over_limit_res.is_valid)
        self.assertEqual(over_limit_res.error_type, ErrorType.JSON_PARSE_ERROR.value)

        # 3. 合法字符串中包含大量括号、转义引号 \" 以及转义反斜杠 \\" 时，绝不得误触发深度限制
        noisy_text = '\\"' + ("{[}]" * 200) + '\\\\' + '\\"' + ("[" * 300) + '\\\\'
        valid_with_noisy_string = (
            '{"status": "rejected", "actions": [], "reason": "' + noisy_text + '"}'
        )
        noisy_res = parse_strict_json(valid_with_noisy_string)
        self.assertTrue(noisy_res.is_valid, msg=f"字符串内括号被误判为嵌套超限: {noisy_res.error_message}")
        self.assertIsInstance(noisy_res.data, dict)

        # 4. 正常业务响应叠加带转义斜杠结尾的字符串键/值不受任何影响
        escaped_backslash_end = '{"a": "hello\\\\", "b": [[1, 2], [3, 4]]}'
        esc_res = parse_strict_json(escaped_backslash_end)
        self.assertTrue(esc_res.is_valid)
        self.assertEqual(esc_res.data, {"a": "hello\\", "b": [[1, 2], [3, 4]]})


class TestBusinessLogicValidator(unittest.TestCase):
    """测试确定性业务逻辑校验器与设备级语义等价归约器。"""

    def test_same_device_same_attribute_conflicts(self) -> None:
        """同一设备同属性提出不兼容目标值时，必须返回 conflicting_actions（R03）。"""
        conflict_cases = [
            (
                "set_light_state",
                [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": True}},
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                ],
            ),
            (
                "set_light_brightness",
                [
                    {"action": "set_light", "parameters": {"room": "study", "brightness": 20}},
                    {"action": "set_light", "parameters": {"room": "study", "brightness": 90}},
                ],
            ),
            (
                "set_climate_mode",
                [
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "cool"}},
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "heat"}},
                ],
            ),
            (
                "set_climate_temperature",
                [
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 22}},
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 28}},
                ],
            ),
            (
                "set_ventilation",
                [
                    {"action": "set_ventilation", "parameters": {"state": True}},
                    {"action": "set_ventilation", "parameters": {"state": False}},
                ],
            ),
            (
                "set_dnd",
                [
                    {"action": "set_dnd", "parameters": {"state": True}},
                    {"action": "set_dnd", "parameters": {"state": False}},
                ],
            ),
        ]
        for label, actions in conflict_cases:
            with self.subTest(label=label):
                res = validate_business_logic(make_success(actions))
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.CONFLICTING_ACTIONS.value)

    def test_cross_attribute_conflict_conventions_single_and_split(self) -> None:
        """v0.2.0 模拟环境约定：关灯+正亮度、开灯+亮度0、关空调+设温无论单条还是拆分均判冲突。"""
        cross_conflict_cases = [
            # 单条内关灯 + 正亮度
            make_success([{"action": "set_light", "parameters": {"room": "bedroom", "state": False, "brightness": 80}}]),
            # 拆分关灯 + 正亮度（含反向顺序）
            make_success(
                [
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                    {"action": "set_light", "parameters": {"room": "bedroom", "brightness": 80}},
                ]
            ),
            make_success(
                [
                    {"action": "set_light", "parameters": {"room": "bedroom", "brightness": 80}},
                    {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                ]
            ),
            # 单条及拆分开灯 + 亮度 0
            make_success([{"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 0}}]),
            make_success(
                [
                    {"action": "set_light", "parameters": {"room": "study", "state": True}},
                    {"action": "set_light", "parameters": {"room": "study", "brightness": 0}},
                ]
            ),
            # 单条及拆分关空调 + 设温
            make_success([{"action": "set_climate", "parameters": {"room": "living_room", "mode": "off", "temperature": 24}}]),
            make_success(
                [
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "off"}},
                    {"action": "set_climate", "parameters": {"room": "living_room", "temperature": 24}},
                ]
            ),
            make_success(
                [
                    {"action": "set_climate", "parameters": {"room": "living_room", "temperature": 24}},
                    {"action": "set_climate", "parameters": {"room": "living_room", "mode": "off"}},
                ]
            ),
        ]
        for payload in cross_conflict_cases:
            with self.subTest(payload=payload):
                res = validate_business_logic(payload)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.CONFLICTING_ACTIONS.value)

    def test_compatible_combinations_and_canonicalization(self) -> None:
        """不同房间兼容、S01+S02 双场景兼容并发、合法拆分属性合并均应通过并正确归约。"""
        # 1. S01 + S02 并发（共 5 个动作）
        combined_s01_s02 = make_success(
            [
                {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}},
                {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                {"action": "set_dnd", "parameters": {"state": True}},
            ]
        )
        ok, targets, biz = canonicalize_device_targets(combined_s01_s02)
        self.assertTrue(ok)
        self.assertTrue(biz.is_valid)
        self.assertEqual(
            targets,
            {
                ("light", "study"): {"state": True, "brightness": 80},
                ("climate", "study"): {"temperature": 24},
                ("light", "bedroom"): {"state": False},
                ("climate", "bedroom"): {"temperature": 26},
                ("dnd", None): {"state": True},
            },
        )

        # 2. 拆分属性（含反向顺序）均归约至完全相同目标状态
        split_climate = make_success(
            [
                {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 25}},
                {"action": "set_climate", "parameters": {"room": "bedroom", "mode": "cool"}},
            ]
        )
        ok_clim, targets_clim, _ = canonicalize_device_targets(split_climate)
        self.assertTrue(ok_clim)
        self.assertEqual(
            targets_clim,
            {("climate", "bedroom"): {"mode": "cool", "temperature": 25}},
        )

    def test_standalone_duplicate_detection(self) -> None:
        """独立调用 validate_business_logic 时应能捕获完全相同或数值等价的重复动作（R07）。"""
        dup_exact = make_success(
            [
                {"action": "set_dnd", "parameters": {"state": True}},
                {"action": "set_dnd", "parameters": {"state": True}},
            ]
        )
        res1 = validate_business_logic(dup_exact)
        self.assertFalse(res1.is_valid)
        self.assertEqual(res1.error_type, ErrorType.DUPLICATE_ACTIONS.value)

        dup_numeric = make_success(
            [
                {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                {"action": "set_climate", "parameters": {"room": "study", "temperature": 24.0}},
            ]
        )
        res2 = validate_business_logic(dup_numeric)
        self.assertFalse(res2.is_valid)
        self.assertEqual(res2.error_type, ErrorType.DUPLICATE_ACTIONS.value)

    def test_defensive_invalid_structure_and_kitchen_ac_checks(self) -> None:
        """脱离 Schema 单独调用时，面对厨房空调、三态错配及缺参仍应返回 business_rule_error。"""
        bad_cases: list[Any] = [
            "not_a_dict",
            {"status": "unknown", "actions": [], "reason": None},
            {"status": "success", "actions": "not_a_list", "reason": None},
            {"status": "clarify", "actions": [], "reason": None},
            {"status": "clarify", "actions": [], "reason": "invalid_parameter"},
            {"status": "clarify", "actions": [{"action": "set_dnd", "parameters": {"state": True}}], "reason": "missing_parameter"},
            {"status": "rejected", "actions": [], "reason": "missing_parameter"},
            {"status": "rejected", "actions": [], "reason": "ambiguous_target"},
            {"status": "success", "actions": [], "reason": None},
            {"status": "success", "actions": [{"action": "set_dnd", "parameters": {"state": True}}], "reason": "unsupported_action"},
            # 厨房未安装空调
            make_success([{"action": "set_climate", "parameters": {"room": "kitchen", "mode": "cool"}}]),
            # 缺少至少一项控制属性
            make_success([{"action": "set_light", "parameters": {"room": "bedroom"}}]),
            make_success([{"action": "set_climate", "parameters": {"room": "bedroom"}}]),
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                res = validate_business_logic(bad)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.BUSINESS_RULE_ERROR.value)

    def test_unhashable_types_and_non_str_param_keys_return_business_rule_error(self) -> None:
        """独立调用时若 status/reason/action/参数为 list 或 dict 等不可哈希类型，不得抛出 TypeError。"""
        unhashable_cases: list[Any] = [
            {"status": ["success"], "actions": [], "reason": None},
            {"status": {"nested": "success"}, "actions": [], "reason": None},
            {"status": "clarify", "actions": [], "reason": ["missing_parameter"]},
            {"status": "rejected", "actions": [], "reason": {"r": "unsupported_action"}},
            {"status": "success", "actions": [{"action": ["set_dnd"], "parameters": {"state": True}}], "reason": None},
            {"status": "success", "actions": [{"action": {"name": "set_dnd"}, "parameters": {"state": True}}], "reason": None},
            {"status": "success", "actions": [{"action": "set_light", "parameters": {"room": ["bedroom"], "state": True}}], "reason": None},
            {"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "bedroom", "mode": ["cool"]}}], "reason": None},
            {"status": "success", "actions": [{"action": "set_light", "parameters": {"room": "bedroom", "brightness": [50]}}], "reason": None},
            {"status": "success", "actions": [{"action": "set_dnd", "parameters": {123: "bad", "state": True}}], "reason": None},
        ]
        for bad in unhashable_cases:
            with self.subTest(bad=bad):
                res = validate_business_logic(bad)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.BUSINESS_RULE_ERROR.value)


class TestScorerEquivalenceAndCFCR(unittest.TestCase):
    """测试语义等价评分（TSR）、CFCR 规范形式判定与高精度数值检查。"""

    def test_single_actions_and_all_three_state_reasons(self) -> None:
        """覆盖 4 类接口及全 6 类 clarify/rejected 原因，验证 canonical_form 语义。"""
        success_cases = [
            make_success([{"action": "set_light", "parameters": {"room": "kitchen", "state": False}}]),
            make_success([{"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}}]),
            make_success([{"action": "set_climate", "parameters": {"room": "bedroom", "mode": "cool", "temperature": 25}}]),
            make_success([{"action": "set_ventilation", "parameters": {"state": True}}]),
            make_success([{"action": "set_dnd", "parameters": {"state": True}}]),
        ]
        for ref in success_cases:
            with self.subTest(kind="success", ref=ref):
                res = score_response(json.dumps(ref, ensure_ascii=False), ref)
                self.assertTrue(res.is_correct)
                self.assertEqual(res.score, 1)
                self.assertTrue(res.canonical_form)
                self.assertEqual(res.non_canonical_reasons, ())
                self.assertIsNone(res.error_type)

        non_success_refs = [
            make_clarify("missing_parameter"),
            make_clarify("ambiguous_target"),
            make_rejected("unsupported_action"),
            make_rejected("invalid_parameter"),
            make_rejected("conflicting_actions"),
            make_rejected("irrelevant_request"),
        ]
        for ref in non_success_refs:
            with self.subTest(kind="non_success", ref=ref):
                res = score_response(json.dumps(ref, ensure_ascii=False), ref)
                self.assertTrue(res.is_correct)
                self.assertEqual(res.score, 1)
                # clarify 与 rejected 不计入 CFCR 分母，canonical_form 必须为 None
                self.assertIsNone(res.canonical_form)
                self.assertEqual(res.non_canonical_reasons, ())

    def test_semantic_equivalence_scores_one_with_cfcr_distinction(self) -> None:
        """R08 语义等价调用（brightness=0 / 省略 state=true / 拆分调用）均得 TSR=1 但 CFCR=False。"""
        # 1. brightness=0 与 state=false 等价
        ref_light_off = make_success([{"action": "set_light", "parameters": {"room": "bedroom", "state": False}}])
        for alt_params in (
            {"room": "bedroom", "brightness": 0},
            {"room": "bedroom", "state": False, "brightness": 0},
        ):
            with self.subTest(alt_params=alt_params):
                res = score_response(json.dumps(make_success([{"action": "set_light", "parameters": alt_params}])), ref_light_off)
                self.assertEqual(res.score, 1)
                self.assertFalse(res.canonical_form)
                self.assertIn("light_off_uses_brightness_zero", res.non_canonical_reasons)

        # 2. 正亮度省略 state=true 或拆分调用，与合并调用等价
        ref_light_on = make_success([{"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}}])
        res_no_state = score_response(
            json.dumps(make_success([{"action": "set_light", "parameters": {"room": "study", "brightness": 80}}])),
            ref_light_on,
        )
        self.assertEqual(res_no_state.score, 1)
        self.assertFalse(res_no_state.canonical_form)
        self.assertIn("positive_brightness_missing_state", res_no_state.non_canonical_reasons)

        res_split_light = score_response(
            json.dumps(
                make_success(
                    [
                        {"action": "set_light", "parameters": {"room": "study", "state": True}},
                        {"action": "set_light", "parameters": {"room": "study", "brightness": 80}},
                    ]
                )
            ),
            ref_light_on,
        )
        self.assertEqual(res_split_light.score, 1)
        self.assertFalse(res_split_light.canonical_form)
        self.assertIn("split_device_calls", res_split_light.non_canonical_reasons)
        self.assertIn("positive_brightness_missing_state", res_split_light.non_canonical_reasons)

        # 3. 空调模式与温度拆分调用与合并调用等价
        ref_climate = make_success([{"action": "set_climate", "parameters": {"room": "living_room", "mode": "cool", "temperature": 24}}])
        res_split_climate = score_response(
            json.dumps(
                make_success(
                    [
                        {"action": "set_climate", "parameters": {"room": "living_room", "temperature": 24}},
                        {"action": "set_climate", "parameters": {"room": "living_room", "mode": "cool"}},
                    ]
                )
            ),
            ref_climate,
        )
        self.assertEqual(res_split_climate.score, 1)
        self.assertFalse(res_split_climate.canonical_form)
        self.assertEqual(res_split_climate.non_canonical_reasons, ("split_device_calls",))

        # 4. R02a 场景覆盖为关灯/关空调并清理默认关联属性后的标准匹配
        ref_override_off = make_success(
            [
                {"action": "set_light", "parameters": {"room": "study", "state": False}},
                {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                {"action": "set_dnd", "parameters": {"state": True}},
            ]
        )
        self.assertEqual(score_response(json.dumps(ref_override_off), ref_override_off).score, 1)

    def test_key_order_and_action_order_invariance(self) -> None:
        """JSON 对象字段顺序与多动作列表排列顺序不同但语义等价时，应判为 1 分且保持规范形式。"""
        reference = make_success(
            [
                {"action": "set_light", "parameters": {"room": "study", "state": True, "brightness": 80}},
                {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                {"action": "set_dnd", "parameters": {"state": True}},
            ]
        )
        raw_reordered = """
        {
          "reason": null,
          "actions": [
            {"parameters": {"state": true}, "action": "set_dnd"},
            {"action": "set_climate", "parameters": {"temperature": 24, "room": "study"}},
            {"parameters": {"brightness": 80, "state": true, "room": "study"}, "action": "set_light"}
          ],
          "status": "success"
        }
        """
        result = score_response(raw_reordered, reference)
        self.assertTrue(result.is_correct)
        self.assertEqual(result.score, 1)
        self.assertTrue(result.canonical_form)

    def test_numeric_equivalence_with_raw_literal_cfcr_and_bool_distinction(self) -> None:
        """24.0 / 2.4e1 / -0.0 / -0 满足 TSR=1，但 CFCR 准确识别其为非标准整数字面量。"""
        ref_temp = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        for num_literal in ("24.0", "2.4e1", "24.000000000000000000000000000000"):
            with self.subTest(num_literal=num_literal):
                raw = (
                    '{"status": "success", "actions": [{"action": "set_climate", '
                    f'"parameters": {{"room": "study", "temperature": {num_literal}}}}}], "reason": null}}'
                )
                res = score_response(raw, ref_temp)
                self.assertEqual(res.score, 1)
                self.assertFalse(res.canonical_form)
                self.assertEqual(res.non_canonical_reasons, ("non_canonical_integer_literal",))

        # 标准整数 24 应同时满足 TSR=1 与 canonical_form=True
        res_std = score_response(json.dumps(ref_temp), ref_temp)
        self.assertEqual(res_std.score, 1)
        self.assertTrue(res_std.canonical_form)

        # -0.0 与 -0 在语义上等于 0，但不属于标准整数字面量
        ref_bright_0 = make_success([{"action": "set_light", "parameters": {"room": "bedroom", "state": False}}])
        for zero_literal in ("0.0", "-0.0", "-0"):
            with self.subTest(zero_literal=zero_literal):
                raw_zero = (
                    '{"status": "success", "actions": [{"action": "set_light", '
                    f'"parameters": {{"room": "bedroom", "brightness": {zero_literal}}}}}], "reason": null}}'
                )
                res_z = score_response(raw_zero, ref_bright_0)
                self.assertEqual(res_z.score, 1)
                self.assertFalse(res_z.canonical_form)
                self.assertIn("non_canonical_integer_literal", res_z.non_canonical_reasons)

        # 直接校验 check_canonical_form 对 Python dict 传入 float 24.0 的兼容检查
        is_cf, reasons = check_canonical_form(
            make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24.0}}])
        )
        self.assertFalse(is_cf)
        self.assertEqual(reasons, ("non_canonical_integer_literal",))

        # 验证 canonicalize_scalar 严格区分 bool 与 int
        self.assertNotEqual(canonicalize_scalar(False), canonicalize_scalar(0))
        self.assertNotEqual(canonicalize_scalar(True), canonicalize_scalar(1))
        self.assertEqual(canonicalize_scalar(24), canonicalize_scalar(Decimal("24.0")))

    def test_high_precision_non_integers_rejected_without_float_rounding(self) -> None:
        """高精度小数不得因 IEEE 754 float64 或默认 Decimal 精度舍入而被误判为整数。"""
        ref_temp = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        temp_non_int_literals = [
            "24.0000000000000001",
            "23.9999999999999999",
            "24.00000000000000000000000000000000000001",
            "2.40000000000000000001e1",
        ]
        for literal in temp_non_int_literals:
            with self.subTest(literal=literal):
                raw = (
                    '{"status": "success", "actions": [{"action": "set_climate", '
                    f'"parameters": {{"room": "study", "temperature": {literal}}}}}], "reason": null}}'
                )
                res = score_response(raw, ref_temp)
                self.assertFalse(res.is_correct)
                self.assertEqual(res.score, 0)
                self.assertTrue(res.json_valid)
                self.assertFalse(res.schema_valid)
                self.assertEqual(res.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

        ref_bright = make_success([{"action": "set_light", "parameters": {"room": "study", "state": False}}])
        for literal in ("0.00000000000000000001", "1e-20", "99.9999999999999999"):
            with self.subTest(brightness_literal=literal):
                raw = (
                    '{"status": "success", "actions": [{"action": "set_light", '
                    f'"parameters": {{"room": "study", "brightness": {literal}}}}}], "reason": null}}'
                )
                res = score_response(raw, ref_bright)
                self.assertEqual(res.score, 0)
                self.assertTrue(res.json_valid)
                self.assertFalse(res.schema_valid)
                self.assertEqual(res.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

        huge_raw = '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e1000000}}], "reason": null}'
        res_huge = score_response(huge_raw, ref_temp)
        self.assertEqual(res_huge.score, 0)
        self.assertFalse(res_huge.schema_valid)
        self.assertEqual(res_huge.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

        self.assertFalse(
            is_exact_integer_decimal(Decimal("24.00000000000000000000000000000000000001"))
        )
        self.assertIsNone(decimal_to_exact_int(Decimal("1e1000000")))

    def test_validate_response_helper(self) -> None:
        """验证组合辅助函数 validate_response 对合法与非法浮点 dict 的处理。"""
        valid_dict = make_success([{"action": "set_dnd", "parameters": {"state": True}}])
        self.assertTrue(validate_response(valid_dict).is_valid)

        nan_dict = make_success(
            [{"action": "set_climate", "parameters": {"room": "study", "temperature": float("nan")}}]
        )
        res = validate_response(nan_dict)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_type, ErrorType.NON_STANDARD_JSON_NUMBER.value)


class TestToolHallucinationDetection(unittest.TestCase):
    """测试工具调用幻觉（未定义动作接口，含已废弃旧动作）的独立识别与统计。"""

    def setUp(self) -> None:
        self.ref = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])

    def test_defined_actions_extracted_from_schema(self) -> None:
        """验证已定义动作集合与 TASK_SPEC.md v0.3.0 中 8 个接口完全一致。"""
        self.assertEqual(
            get_defined_actions(),
            frozenset(
                {
                    "set_light",
                    "set_climate",
                    "set_cover",
                    "set_ventilation",
                    "set_dnd",
                    "set_media",
                    "control_vacuum",
                    "query_state",
                }
            ),
        )

    def test_hallucinated_and_deprecated_actions_classified_independently(self) -> None:
        """包含未定义或已废弃动作接口时，应独立归类为 hallucinated_action。"""
        for bad_action in ("set_lock", "set_temperature", "set_brightness", "set_hvac"):
            with self.subTest(bad_action=bad_action):
                raw = json.dumps(make_success([{"action": bad_action, "parameters": {"state": True}}]))
                res = score_response(raw, self.ref)
                self.assertEqual(res.score, 0)
                self.assertTrue(res.json_valid)
                self.assertFalse(res.schema_valid)
                self.assertTrue(res.has_tool_hallucination)
                self.assertEqual(res.hallucinated_actions, (bad_action,))
                self.assertEqual(res.error_type, ErrorType.HALLUCINATED_ACTION.value)

        raw_mixed = json.dumps(
            make_success(
                [
                    {"action": "set_climate", "parameters": {"room": "study", "temperature": 24}},
                    {"action": "open_window", "parameters": {"room": "bedroom"}},
                    {"action": "set_curtain", "parameters": {"state": False}},
                    {"action": "open_window", "parameters": {"room": "study"}},
                ]
            )
        )
        res_mixed = score_response(raw_mixed, self.ref)
        self.assertEqual(res_mixed.hallucinated_actions, ("open_window", "set_curtain"))
        self.assertEqual(res_mixed.error_type, ErrorType.HALLUCINATED_ACTION.value)
        self.assertEqual(
            detect_hallucinated_actions({"actions": [{"action": 123}, {"action": "bad_tool"}]}),
            ("bad_tool",),
        )

    def test_unparseable_output_hallucination_is_unknown_none(self) -> None:
        """无法解析为合法 JSON 的输出（即便文本内含未定义动作名）应标记 has_tool_hallucination=None，不得误判为 False。"""
        unparseable_cases = [
            '```json\n{"status": "success", "actions": [{"action": "set_curtain", "parameters": {"state": true}}], "reason": null}\n```',
            '{"status": "success", "actions": [{"action": "set_curtain"',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e9999999999999999999}}], "reason": null}',
        ]
        for raw in unparseable_cases:
            with self.subTest(raw=raw[:60]):
                res = score_response(raw, self.ref)
                self.assertFalse(res.json_valid)
                self.assertIsNone(res.has_tool_hallucination)
                self.assertEqual(res.hallucinated_actions, ())


class TestTruncationInterface(unittest.TestCase):
    """测试输出截断率统计预留接口的行为。"""

    def setUp(self) -> None:
        self.ref = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        self.valid_raw = json.dumps(self.ref)

    def test_classify_truncation_by_finish_reason(self) -> None:
        """仅依据推理引擎停止原因判定截断；无法识别或缺失时返回 None（未知）。"""
        for truncated_reason in ("length", "LENGTH", "max_tokens", "max_new_tokens"):
            with self.subTest(truncated_reason=truncated_reason):
                self.assertTrue(classify_truncation(truncated_reason))

        for normal_reason in ("stop", "eos", "eos_token", "end_turn", "stop_sequence"):
            with self.subTest(normal_reason=normal_reason):
                self.assertFalse(classify_truncation(normal_reason))

        for unknown_reason in (None, "", "   ", "custom_unknown_reason"):
            with self.subTest(unknown_reason=unknown_reason):
                self.assertIsNone(classify_truncation(unknown_reason))

    def test_incomplete_json_without_finish_reason_remains_unknown(self) -> None:
        """未提供 finish_reason 时，即使 JSON 明显残缺也绝不擅自推断为截断。"""
        incomplete_raw = '{"status": "success", "actions": [{"action": "set_climate"'
        res_unknown = score_response(incomplete_raw, self.ref)
        self.assertFalse(res_unknown.json_valid)
        self.assertEqual(res_unknown.score, 0)
        self.assertIsNone(res_unknown.finish_reason)
        self.assertIsNone(res_unknown.is_truncated)

        res_truncated = score_response(incomplete_raw, self.ref, finish_reason="length")
        self.assertTrue(res_truncated.is_truncated)

    def test_batch_truncation_rate_requires_known_finish_reasons(self) -> None:
        """批量汇总中，存在未知停止原因时 truncation_rate 标记为 None；全已知时计算准确比例。"""
        samples_all_known = [
            {"raw_output": self.valid_raw, "reference": self.ref, "finish_reason": "stop"},
            {"raw_output": '{"status":', "reference": self.ref, "finish_reason": "length"},
        ]
        _, summary_known = evaluate_batch(samples_all_known)
        self.assertEqual(summary_known.truncation_rate, 0.5)

        samples_partial_unknown = [
            {"raw_output": self.valid_raw, "reference": self.ref, "finish_reason": "length"},
            {"raw_output": self.valid_raw, "reference": self.ref},
        ]
        _, summary_unknown = evaluate_batch(samples_partial_unknown)
        self.assertIsNone(summary_unknown.truncation_rate)


class TestScorerErrors(unittest.TestCase):
    """测试自动评分程序对各类模型错误的识别、扣分与细粒度错误归因。"""

    def setUp(self) -> None:
        self.ref_temp = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        self.ref_s02 = make_success(
            [
                {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                {"action": "set_dnd", "parameters": {"state": True}},
            ]
        )

    def test_json_parse_and_schema_failures_score_zero(self) -> None:
        """解析与 Schema 失败样本（含厨房空调与越界）均判 0 分。"""
        res_kitchen_ac = score_response(
            json.dumps(make_success([{"action": "set_climate", "parameters": {"room": "kitchen", "mode": "cool"}}])),
            make_rejected("unsupported_action"),
        )
        self.assertEqual(res_kitchen_ac.score, 0)
        self.assertTrue(res_kitchen_ac.json_valid)
        self.assertFalse(res_kitchen_ac.schema_valid)
        self.assertEqual(res_kitchen_ac.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

    def test_business_conflict_in_scorer(self) -> None:
        """模型输出包含跨属性或同属性冲突时，应独立归类为 conflicting_actions。"""
        ref_rejected = make_rejected("conflicting_actions")
        model_output = json.dumps(
            make_success([{"action": "set_climate", "parameters": {"room": "bedroom", "mode": "off", "temperature": 24}}])
        )
        res = score_response(model_output, ref_rejected)
        self.assertEqual(res.score, 0)
        self.assertTrue(res.schema_valid)
        self.assertFalse(res.business_valid)
        self.assertEqual(res.error_type, ErrorType.CONFLICTING_ACTIONS.value)

    def test_parameter_extra_missing_action_status_and_reason_mismatches(self) -> None:
        """覆盖细粒度语义比对错误类型（含 clarify 状态与房间错配）。"""
        # 属性值错误
        res_param = score_response(
            json.dumps(make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 25}}])),
            self.ref_temp,
        )
        self.assertEqual(res_param.error_type, ErrorType.PARAMETER_MISMATCH.value)

        # 房间填错
        res_wrong_room = score_response(
            json.dumps(make_success([{"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 24}}])),
            self.ref_temp,
        )
        self.assertEqual(res_wrong_room.error_type, ErrorType.PARAMETER_MISMATCH.value)

        # 多余动作
        res_extra = score_response(
            json.dumps(
                make_success(
                    [
                        {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                        {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                        {"action": "set_dnd", "parameters": {"state": True}},
                        {"action": "set_ventilation", "parameters": {"state": True}},
                    ]
                )
            ),
            self.ref_s02,
        )
        self.assertEqual(res_extra.error_type, ErrorType.EXTRA_ACTIONS.value)

        # 缺少动作
        res_missing = score_response(
            json.dumps(
                make_success(
                    [
                        {"action": "set_light", "parameters": {"room": "bedroom", "state": False}},
                        {"action": "set_climate", "parameters": {"room": "bedroom", "temperature": 26}},
                    ]
                )
            ),
            self.ref_s02,
        )
        self.assertEqual(res_missing.error_type, ErrorType.MISSING_ACTIONS.value)

        # 动作类型不一致
        res_action = score_response(
            json.dumps(make_success([{"action": "set_dnd", "parameters": {"state": True}}])),
            self.ref_temp,
        )
        self.assertEqual(res_action.error_type, ErrorType.ACTION_MISMATCH.value)

        # clarify vs rejected 状态错配，以及同状态下原因错配
        res_status = score_response(
            json.dumps(make_rejected("missing_parameter")) if False else json.dumps(make_rejected("invalid_parameter")),
            make_clarify("missing_parameter"),
        )
        self.assertEqual(res_status.error_type, ErrorType.STATUS_MISMATCH.value)

        res_clarify_reason = score_response(
            json.dumps(make_clarify("ambiguous_target")),
            make_clarify("missing_parameter"),
        )
        self.assertEqual(res_clarify_reason.error_type, ErrorType.REASON_MISMATCH.value)


class TestInvalidReference(unittest.TestCase):
    """测试标准答案自身不合法时，评分程序报告数据错误而非归咎于被测模型。"""

    def test_invalid_reference_does_not_blame_model(self) -> None:
        """即使模型输出完全合法，当标准答案无效时仍返回 reference_valid=False 与 score=None。"""
        valid_model_output = json.dumps(
            make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        )

        invalid_references: list[Any] = [
            make_success([{"action": "set_climate", "parameters": {"room": "kitchen", "temperature": 24}}]),
            make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 99}}]),
            make_success([{"action": "set_light", "parameters": {"room": "bedroom", "state": False, "brightness": 80}}]),
            make_success(
                [
                    {"action": "set_dnd", "parameters": {"state": True}},
                    {"action": "set_dnd", "parameters": {"state": True}},
                ]
            ),
            make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": float("nan")}}]),
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 24.0000000000000001}}], "reason": null}',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e9999999999999999999}}], "reason": null}',
            '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": '
            + "9" * 5000
            + '.0}}], "reason": null}',
            12345,
        ]

        for bad_ref in invalid_references:
            with self.subTest(bad_ref=bad_ref):
                res = score_response(valid_model_output, bad_ref)
                self.assertFalse(res.is_correct)
                self.assertIsNone(res.score)
                self.assertFalse(res.reference_valid)
                self.assertTrue(res.json_valid)
                self.assertTrue(res.schema_valid)
                self.assertTrue(res.business_valid)
                self.assertIsNone(res.canonical_form)
                self.assertEqual(res.error_type, ErrorType.INVALID_REFERENCE.value)


class TestBatchEvaluationAndAudit(unittest.TestCase):
    """测试批量评估统计（含 CFCR 严格分母与 None 口径）及数据审计机制。"""

    def test_valid_batch_metrics_and_cfcr_denominator(self) -> None:
        """CFCR 分母严格等于 TSR=1 且 status=success 的样本数，排除 clarify/rejected 与失败样本。"""
        ref_climate = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        ref_light_off = make_success([{"action": "set_light", "parameters": {"room": "bedroom", "state": False}}])
        ref_clarify = make_clarify("missing_parameter")

        samples = [
            # 1. success 且 TSR=1 且遵循规范形式
            {
                "sample_id": "s1",
                "raw_output": json.dumps(ref_climate),
                "reference": ref_climate,
                "finish_reason": "stop",
            },
            # 2. success 且 TSR=1（brightness=0 等价），但不遵循规范形式
            {
                "sample_id": "s2",
                "raw_output": json.dumps(make_success([{"action": "set_light", "parameters": {"room": "bedroom", "brightness": 0}}])),
                "reference": ref_light_off,
                "finish_reason": "stop",
            },
            # 3. clarify 且 TSR=1 —— 不得计入 CFCR 分母！
            {
                "sample_id": "s3",
                "raw_output": json.dumps(ref_clarify),
                "reference": ref_clarify,
                "finish_reason": "stop",
            },
            # 4. 工具调用幻觉（TSR=0）
            {
                "sample_id": "s4",
                "raw_output": json.dumps(make_success([{"action": "set_lock", "parameters": {"state": True}}])),
                "reference": ref_climate,
                "finish_reason": "stop",
            },
            # 5. 截断导致 JSON 失败（TSR=0）
            {
                "sample_id": "s5",
                "raw_output": '{"status": "success", ',
                "reference": ref_climate,
                "finish_reason": "length",
            },
        ]
        results, summary = evaluate_batch(samples)
        self.assertEqual(len(results), 5)
        self.assertTrue(summary.audit_passed)
        self.assertEqual(summary.correct_count, 3)
        self.assertAlmostEqual(summary.task_success_rate or 0.0, 0.6)
        self.assertEqual(summary.cfcr_denominator, 2)
        self.assertEqual(summary.canonical_form_count, 1)
        self.assertAlmostEqual(summary.canonical_form_compliance_rate or 0.0, 0.5)
        self.assertEqual(summary.hallucination_count, 1)
        self.assertAlmostEqual(summary.tool_hallucination_rate or 0.0, 0.2)
        # 无法解析样本 s5 的幻觉状态为 None，已解析正确样本 s1 为 False
        self.assertFalse(results[0].has_tool_hallucination)
        self.assertIsNone(results[4].has_tool_hallucination)
        self.assertEqual(summary.truncated_count, 1)
        self.assertAlmostEqual(summary.truncation_rate or 0.0, 0.2)

    def test_cfcr_is_none_when_denominator_is_zero(self) -> None:
        """当不存在 TSR=1 的 success 样本（例如全为 clarify/rejected 或全错）时，CFCR 必须为 None。"""
        ref_clarify = make_clarify("ambiguous_target")
        ref_rejected = make_rejected("irrelevant_request")
        samples = [
            {"raw_output": json.dumps(ref_clarify), "reference": ref_clarify, "finish_reason": "stop"},
            {"raw_output": json.dumps(ref_rejected), "reference": ref_rejected, "finish_reason": "stop"},
        ]
        _, summary = evaluate_batch(samples)
        self.assertTrue(summary.audit_passed)
        self.assertEqual(summary.correct_count, 2)
        self.assertEqual(summary.task_success_rate, 1.0)
        self.assertEqual(summary.cfcr_denominator, 0)
        self.assertEqual(summary.canonical_form_count, 0)
        self.assertIsNone(summary.canonical_form_compliance_rate)

    def test_strict_audit_raises_on_invalid_reference(self) -> None:
        """正式批量评估遇到无效标准答案时，不得静默排除，必须抛出 DataAuditError。"""
        valid_ref = make_success([{"action": "set_climate", "parameters": {"room": "study", "temperature": 24}}])
        bad_ref = make_success([{"action": "set_climate", "parameters": {"room": "kitchen", "temperature": 24}}])
        samples = [
            {"sample_id": "ok_01", "raw_output": json.dumps(valid_ref), "reference": valid_ref, "finish_reason": "stop"},
            {"sample_id": "bad_02", "raw_output": json.dumps(valid_ref), "reference": bad_ref, "finish_reason": "stop"},
        ]

        with self.assertRaises(DataAuditError) as ctx:
            evaluate_batch(samples, strict_audit=True)

        self.assertEqual(ctx.exception.invalid_indices, (1,))
        self.assertEqual(ctx.exception.invalid_sample_ids, ("bad_02",))

        results, summary = evaluate_batch(samples, strict_audit=False)
        self.assertFalse(summary.audit_passed)
        self.assertIsNone(summary.task_success_rate)
        self.assertIsNone(summary.canonical_form_compliance_rate)
        self.assertIsNone(summary.tool_hallucination_rate)
        self.assertIsNone(summary.truncation_rate)

        with self.assertRaises(ValueError):
            summarize_results(results, strict_audit=False, sample_ids=["only_one"])

    def test_strict_audit_raises_on_extreme_number_reference(self) -> None:
        """标准答案包含极端溢出数值字符串时，批量评估仍保持严禁静默排除并抛出 DataAuditError。"""
        bad_extreme_ref = '{"status": "success", "actions": [{"action": "set_climate", "parameters": {"room": "study", "temperature": 1e9999999999999999999}}], "reason": null}'
        samples = [
            {
                "sample_id": "bad_extreme",
                "raw_output": '{"status": "rejected", "actions": [], "reason": "irrelevant_request"}',
                "reference": bad_extreme_ref,
                "finish_reason": "stop",
            }
        ]
        with self.assertRaises(DataAuditError) as ctx:
            evaluate_batch(samples, strict_audit=True)
        self.assertEqual(ctx.exception.invalid_sample_ids, ("bad_extreme",))
        self.assertIsNone(ctx.exception.results[0].score)
        self.assertFalse(ctx.exception.results[0].has_tool_hallucination)


class TestSystemPromptConsistency(unittest.TestCase):
    """验证统一零样本系统提示词与 TASK_SPEC.md v0.3.0 及 Schema 的一致性。"""

    def test_system_prompt_covers_v030_spec_and_drops_deprecated_actions(self) -> None:
        """提示词必须涵盖全部 8 个接口、6 房间非对称部署、三态 6 原因、S01–S04 与 R01–R11 规则，且不含旧动作名。"""
        prompt_path = PROJECT_ROOT / "prompts" / "system_prompt.txt"
        prompt_text = prompt_path.read_text(encoding="utf-8")

        for action_name in get_defined_actions():
            self.assertIn(action_name, prompt_text)

        for required_token in (
            "bedroom",
            "living_room",
            "study",
            "kitchen",
            "bathroom",
            "balcony",
            "无空调",
            "success",
            "clarify",
            "rejected",
            "missing_parameter",
            "ambiguous_target",
            "unsupported_action",
            "invalid_parameter",
            "conflicting_actions",
            "irrelevant_request",
            "专注模式",
            "睡眠模式",
            "观影模式",
            "离家模式",
            "自我纠正",
            "brightness=0",
            "position=0",
            "礼貌语",
            "独立不支持任务",
        ):
            self.assertIn(required_token, prompt_text)

        for deprecated_action in ("set_brightness", "set_temperature", "set_hvac"):
            self.assertNotIn(deprecated_action, prompt_text)


class TestV030InterfacesAndPreReductionConflicts(unittest.TestCase):
    """v0.3.0 专项回归：窗帘归约前原始属性冲突、扫地机作用域冲突、新接口归约与 CFCR。"""

    def test_cover_pre_reduction_conflicts_and_equivalence(self) -> None:
        """窗帘必须在 0/100 边界归约前先查同属性冲突，防止 100% 与 50% 等被误合并。"""
        conflict_payloads = [
            # position=100 与 position=50 并存（同属开启语义，但位置明确冲突！）
            make_success(
                [
                    {"action": "set_cover", "parameters": {"room": "bedroom", "position": 100}},
                    {"action": "set_cover", "parameters": {"room": "bedroom", "position": 50}},
                ]
            ),
            make_success(
                [
                    {"action": "set_cover", "parameters": {"room": "balcony", "position": 0}},
                    {"action": "set_cover", "parameters": {"room": "balcony", "position": 50}},
                ]
            ),
            make_success(
                [
                    {"action": "set_cover", "parameters": {"room": "study", "position": 0}},
                    {"action": "set_cover", "parameters": {"room": "study", "position": 100}},
                ]
            ),
            make_success([{"action": "set_cover", "parameters": {"room": "bedroom", "state": "close", "position": 30}}]),
            make_success([{"action": "set_cover", "parameters": {"room": "bedroom", "state": "open", "position": 0}}]),
            make_success(
                [
                    {"action": "set_cover", "parameters": {"room": "living_room", "state": "close"}},
                    {"action": "set_cover", "parameters": {"room": "living_room", "position": 40}},
                ]
            ),
        ]
        for payload in conflict_payloads:
            with self.subTest(payload=payload):
                res = validate_business_logic(payload)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.CONFLICTING_ACTIONS.value)

        # 合法等价：position=0 ≡ state="close"，position=100 ≡ state="open"（CFCR=False）
        ref_close = make_success([{"action": "set_cover", "parameters": {"room": "balcony", "state": "close"}}])
        res_p0 = score_response(
            json.dumps(make_success([{"action": "set_cover", "parameters": {"room": "balcony", "position": 0}}])),
            ref_close,
        )
        self.assertEqual(res_p0.score, 1)
        self.assertFalse(res_p0.canonical_form)
        self.assertIn("cover_close_uses_position_zero", res_p0.non_canonical_reasons)

        ref_open = make_success([{"action": "set_cover", "parameters": {"room": "balcony", "state": "open"}}])
        res_p100 = score_response(
            json.dumps(make_success([{"action": "set_cover", "parameters": {"room": "balcony", "position": 100}}])),
            ref_open,
        )
        self.assertEqual(res_p100.score, 1)
        self.assertFalse(res_p100.canonical_form)
        self.assertIn("cover_open_uses_position_hundred", res_p100.non_canonical_reasons)

    def test_vacuum_scope_conflicts_schema_boundary_and_zone_merge(self) -> None:
        """验证扫地机 pause/return_to_base 携带房间冲突、全屋与分区混用冲突、禁入区 Schema 拦截及多分区兼容。"""
        for bad_vac in (
            make_success([{"action": "control_vacuum", "parameters": {"action": "pause", "room": "kitchen"}}]),
            make_success([{"action": "control_vacuum", "parameters": {"action": "return_to_base", "room": "living_room"}}]),
            make_success(
                [
                    {"action": "control_vacuum", "parameters": {"action": "start"}},
                    {"action": "control_vacuum", "parameters": {"action": "start", "room": "kitchen"}},
                ]
            ),
            make_success(
                [
                    {"action": "control_vacuum", "parameters": {"action": "start"}},
                    {"action": "control_vacuum", "parameters": {"action": "pause"}},
                ]
            ),
        ):
            with self.subTest(bad_vac=bad_vac):
                res = validate_business_logic(bad_vac)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_type, ErrorType.CONFLICTING_ACTIONS.value)

        # 禁入房间 bathroom / balcony 仍由 Schema 静态结构校验拦截
        bad_room_raw = json.dumps(make_success([{"action": "control_vacuum", "parameters": {"action": "start", "room": "bathroom"}}]))
        s_res = score_response(bad_room_raw, make_rejected("unsupported_action"))
        self.assertFalse(s_res.schema_valid)
        self.assertEqual(s_res.error_type, ErrorType.SCHEMA_VALIDATION_ERROR.value)

        # 多合法分区无序等价 + CFCR 通过
        ref_zones = make_success(
            [
                {"action": "control_vacuum", "parameters": {"action": "start", "room": "living_room"}},
                {"action": "control_vacuum", "parameters": {"action": "start", "room": "kitchen"}},
            ]
        )
        reordered = json.dumps(
            make_success(
                [
                    {"action": "control_vacuum", "parameters": {"action": "start", "room": "kitchen"}},
                    {"action": "control_vacuum", "parameters": {"action": "start", "room": "living_room"}},
                ]
            )
        )
        z_res = score_response(reordered, ref_zones)
        self.assertEqual(z_res.score, 1)
        self.assertTrue(z_res.canonical_form)

    def test_light_color_temp_climate_dry_fan_ventilation_media_and_query_state(self) -> None:
        """覆盖新增属性与新接口的语义合并、互斥冲突与只读查询+控制混合。"""
        # 1. color_temp 蕴含 state=true，关灯+色温冲突
        res_ct_conflict = validate_business_logic(
            make_success([{"action": "set_light", "parameters": {"room": "bathroom", "state": False, "color_temp": "warm"}}])
        )
        self.assertEqual(res_ct_conflict.error_type, ErrorType.CONFLICTING_ACTIONS.value)

        # 2. 空调 dry 与 off+fan_mode 冲突
        res_dry = score_response(
            json.dumps(make_success([{"action": "set_climate", "parameters": {"room": "bedroom", "mode": "dry", "fan_mode": "low"}}])),
            make_success([{"action": "set_climate", "parameters": {"room": "bedroom", "mode": "dry", "fan_mode": "low"}}]),
        )
        self.assertEqual(res_dry.score, 1)
        res_off_fan = validate_business_logic(
            make_success([{"action": "set_climate", "parameters": {"room": "study", "mode": "off", "fan_mode": "high"}}])
        )
        self.assertEqual(res_off_fan.error_type, ErrorType.CONFLICTING_ACTIONS.value)

        # 3. 新风 level 蕴含 state=true，state=false+level 冲突
        res_vent_conflict = validate_business_logic(
            make_success([{"action": "set_ventilation", "parameters": {"state": False, "level": "high"}}])
        )
        self.assertEqual(res_vent_conflict.error_type, ErrorType.CONFLICTING_ACTIONS.value)
        res_vent_omit = score_response(
            json.dumps(make_success([{"action": "set_ventilation", "parameters": {"level": "medium"}}])),
            make_success([{"action": "set_ventilation", "parameters": {"state": True, "level": "medium"}}]),
        )
        self.assertEqual(res_vent_omit.score, 1)
        self.assertFalse(res_vent_omit.canonical_form)

        # 4. 客厅媒体 mute=true 与正音量冲突
        res_media_conflict = validate_business_logic(
            make_success([{"action": "set_media", "parameters": {"room": "living_room", "mute": True, "volume": 25}}])
        )
        self.assertEqual(res_media_conflict.error_type, ErrorType.CONFLICTING_ACTIONS.value)

        # 5. 查询 + 控制共存 & 查询非法房间被 Schema 拦截
        mix_ref = make_success(
            [
                {"action": "query_state", "parameters": {"target": "temperature", "room": "balcony"}},
                {"action": "set_cover", "parameters": {"room": "balcony", "state": "close"}},
            ]
        )
        mix_res = score_response(json.dumps(mix_ref), mix_ref)
        self.assertEqual(mix_res.score, 1)
        self.assertTrue(mix_res.canonical_form)

        bad_query_raw = json.dumps(make_success([{"action": "query_state", "parameters": {"target": "climate", "room": "kitchen"}}]))
        q_bad = score_response(bad_query_raw, make_rejected("unsupported_action"))
        self.assertFalse(q_bad.schema_valid)


if __name__ == "__main__":
    unittest.main()
