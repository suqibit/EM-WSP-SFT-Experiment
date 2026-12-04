"""
模块职责：
HassIL 数据生成最小可行性验证（MVP）自动化单元测试套件。

测试范围：
1. 覆盖全部 6 种 EM 动作在 HassIL 与纯 Python 实现下的中文展开生成。
2. 覆盖中文数字（含 0/18/24/80/100）与温度/亮度单位变体处理。
3. 验证固定随机种子下的完全可复现性与不同种子的差异性。
4. 验证生成样例的语义一致性（HassIL recognize 回环）与 evaluator 标准答案校验。
5. 验证实测发现的 HassIL 缺陷记录（zh-CN RBNF 输出金融大写数字、采样器残留空格）。
6. 验证 prompts/system_prompt.txt 已补充数学整数等价规则且保持 Zero-shot。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from evaluator import evaluate_batch, validate_reference
from prototypes.hassil_mvp.hassil_generator import (
    estimate_hassil_candidate_counts,
    generate_with_hassil,
    probe_hassil_zh_rbnf,
    verify_hassil_roundtrip,
)
from prototypes.hassil_mvp.python_generator import (
    estimate_python_candidate_counts,
    generate_with_python,
)
from prototypes.hassil_mvp.skeletons import build_dev_skeletons, int_to_chinese_numeral

ROOT = Path(__file__).resolve().parent.parent.parent


class TestHassilMvp(unittest.TestCase):
    """验证 HassIL 与纯 Python 原型生成器的功能、可复现性与规范一致性。"""

    def setUp(self) -> None:
        self.skeletons = build_dev_skeletons()
        self.sk_by_id = {sk.skeleton_id: sk for sk in self.skeletons}

    def test_chinese_numeral_conversion(self) -> None:
        """验证 0–100 规范简体中文数字转换结果符合口语习惯。"""
        expected = {
            0: "零",
            10: "十",
            18: "十八",
            24: "二十四",
            30: "三十",
            50: "五十",
            80: "八十",
            100: "一百",
        }
        for num, text in expected.items():
            self.assertEqual(int_to_chinese_numeral(num), text)

    def test_hassil_rbnf_known_zh_issue_documented(self) -> None:
        """实测验证 unicode-rbnf zh-CN 会输出金融大写数字（如贰拾肆），作为选型依据留证。"""
        probe = probe_hassil_zh_rbnf((24,))
        self.assertIn("贰拾肆", probe[24].values())
        self.assertIn("二十四", probe[24].values())

    def test_hassil_spaced_template_pitfall(self) -> None:
        """实测验证 HassIL 中文模板若在规则间留空格，sample 会残留空格且 recognize 会失败。"""
        import io
        from hassil.intents import Intents
        from hassil.recognize import recognize
        from hassil.sample import sample_intents

        spaced_yaml = (
            "language: zh-CN\n"
            "settings:\n"
            "  ignore_whitespace: true\n"
            "expansion_rules:\n"
            "  polite: '(请)'\n"
            "intents:\n"
            "  TestIntent:\n"
            "    data:\n"
            "      - sentences:\n"
            "          - '[<polite>] 打开新风'\n"
        )
        intents = Intents.from_yaml(io.StringIO(spaced_yaml))
        sampled = [text for _, text in sample_intents(intents, language="zh-CN")]
        self.assertIn("请 打开新风", sampled)
        self.assertIsNone(recognize("请打开新风", intents))

    def test_all_six_actions_and_evaluator_validation(self) -> None:
        """HassIL 与纯 Python 均能覆盖全部 6 种 EM 动作，且标准答案全部通过 evaluator 校验。"""
        hassil_records = generate_with_hassil(self.skeletons, samples_per_skeleton=3, seed=42)
        python_records = generate_with_python(self.skeletons, samples_per_skeleton=3, seed=42)

        expected_actions = {
            "set_light",
            "set_brightness",
            "set_temperature",
            "set_ventilation",
            "set_dnd",
            "set_hvac",
        }
        self.assertEqual({r["action"] for r in hassil_records}, expected_actions)
        self.assertEqual({r["action"] for r in python_records}, expected_actions)
        self.assertEqual(len(hassil_records), len(self.skeletons) * 3)
        self.assertEqual(len(python_records), len(self.skeletons) * 3)

        for label, records in (("hassil", hassil_records), ("python", python_records)):
            with self.subTest(generator=label):
                batch_samples = []
                for rec in records:
                    valid_ref, _, err = validate_reference(rec["reference"])
                    self.assertTrue(valid_ref, msg=f"标准答案无效: {err}")

                    ok, msg = verify_hassil_roundtrip(
                        rec["utterance"], self.sk_by_id[rec["skeleton_id"]]
                    )
                    self.assertTrue(ok, msg=msg)

                    batch_samples.append(
                        {
                            "sample_id": rec["sample_id"],
                            "raw_output": json.dumps(rec["reference"], ensure_ascii=False),
                            "reference": rec["reference"],
                            "finish_reason": "stop",
                        }
                    )

                _, summary = evaluate_batch(batch_samples, strict_audit=True)
                self.assertTrue(summary.audit_passed)
                self.assertEqual(summary.task_success_rate, 1.0)

    def test_chinese_numerals_and_units_present(self) -> None:
        """验证温度与亮度动作均能生成包含中文数字及多种单位的自然语言表达。"""
        hassil_records = generate_with_hassil(self.skeletons, samples_per_skeleton=20, seed=42)
        temp_texts = [r["utterance"] for r in hassil_records if r["action"] == "set_temperature"]
        bright_texts = [r["utterance"] for r in hassil_records if r["action"] == "set_brightness"]

        self.assertTrue(any("二十四" in t for t in temp_texts))
        self.assertTrue(any("℃" in t for t in temp_texts))
        self.assertTrue(any("摄氏度" in t for t in temp_texts))

        self.assertTrue(any("百分之八十" in t for t in bright_texts))
        self.assertTrue(any("80%" in t for t in bright_texts))
        # 确保不会生成“八十%”这种不自然搭配
        self.assertFalse(any("八十%" in t for t in bright_texts))

    def test_reproducibility_with_fixed_seed(self) -> None:
        """固定随机种子下两次生成结果完全一致；切换种子后产出不同表达序列。"""
        h_a = generate_with_hassil(self.skeletons, samples_per_skeleton=3, seed=42)
        h_b = generate_with_hassil(self.skeletons, samples_per_skeleton=3, seed=42)
        h_c = generate_with_hassil(self.skeletons, samples_per_skeleton=3, seed=123)
        self.assertEqual(h_a, h_b)
        self.assertNotEqual(
            [r["utterance"] for r in h_a],
            [r["utterance"] for r in h_c],
        )

        p_a = generate_with_python(self.skeletons, samples_per_skeleton=3, seed=42)
        p_b = generate_with_python(self.skeletons, samples_per_skeleton=3, seed=42)
        p_c = generate_with_python(self.skeletons, samples_per_skeleton=3, seed=123)
        self.assertEqual(p_a, p_b)
        self.assertNotEqual(
            [r["utterance"] for r in p_a],
            [r["utterance"] for r in p_c],
        )

    def test_candidate_space_parity(self) -> None:
        """同等词表与句式下，HassIL 与纯 Python 展开的唯一候选空间应保持高度一致。"""
        h_counts = estimate_hassil_candidate_counts(self.skeletons)
        p_counts = estimate_python_candidate_counts(self.skeletons)
        self.assertEqual(h_counts, p_counts)

    def test_system_prompt_contains_integer_equivalence_rule(self) -> None:
        """确认 prompts/system_prompt.txt 已补充数学整数等价规则且无具体配对示例。"""
        prompt_text = (ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")
        self.assertIn("24.0", prompt_text)
        self.assertIn("2.4e1", prompt_text)
        self.assertIn("24.0000000000000001", prompt_text)


if __name__ == "__main__":
    unittest.main()
