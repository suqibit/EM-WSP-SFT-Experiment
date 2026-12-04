"""验证 OHF-Voice 资源提取、EM 适配边界、来源追踪和对照统计。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from data_engineering.candidate_models import validate_candidate_contract
from data_engineering.ohf_voice import OHF_SOURCE, generate_ohf_comparison, load_catalog
from data_engineering.ohf_voice_extract import compile_catalog
from data_engineering.run_ohf_voice_mvp import compare_metrics, delexicalize
from data_engineering.run_template_mvp import load_dev_skeletons, serialize_candidates_jsonl
from data_engineering.skeleton_generator import generate_dev_skeletons


class TestOhfVoice(unittest.TestCase):
    """预期依据任务规范与仓库开发骨架手写，独立于 OHF-Voice 展开规则。"""

    @classmethod
    def setUpClass(cls) -> None:
        """载入固定开发骨架，按节点索引 B 组候选供边界测试使用。"""
        cls.skeletons = load_dev_skeletons()
        cls.result = generate_ohf_comparison(cls.skeletons)
        cls.by_node = defaultdict(list)
        for row in cls.result.with_ohf:
            cls.by_node[row.taxonomy_node_id].append(row)

    @unittest.skipUnless(
        importlib.util.find_spec("yaml") and importlib.util.find_spec("hassil"),
        "重建测试需要可选的 PyYAML 和 HassIL",
    )
    def test_resource_rebuild_matches_pinned_catalog(self) -> None:
        """使用实际 YAML 文件、官方 HassIL 语法和哈希重建本地资源目录。"""
        compiled = compile_catalog()
        self.assertEqual(compiled, load_catalog())
        self.assertEqual(compiled["lights"], ["灯", "灯光"])
        self.assertEqual(compiled["temperature_units"], ["度", "摄氏度"])
        self.assertEqual(len(compiled["patterns"]), 12)

    def test_equal_budget_and_baseline_bytes(self) -> None:
        """两组同一骨架采用相同预算，分别核验历史快照与当前生成版本的字节。"""
        a, b = self.result.baseline, self.result.with_ohf
        self.assertEqual(Counter(row.skeleton_id for row in a), Counter(row.skeleton_id for row in b))
        self.assertEqual(len(a), 168)
        frozen = Path(__file__).resolve().parents[1] / "prototypes/template_mvp/dev_candidates_seed42.jsonl"
        # 私有历史快照可选；下方始终验证公开生成器的输出摘要。
        if frozen.is_file():
            self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                             "41222db5e3555e5dcfa4ede5c508d73d4507f97e65e0c4c9a2332e73e3908af3")
        self.assertEqual(hashlib.sha256(serialize_candidates_jsonl(a)).hexdigest(),
                         "c05fa91d24b697a068707d67c20690accc793a5526e58874597542671707532d")
        # 这批固定开发样本的词面没有变；只换回旧版身份，仍应复现首次返工的完整字节摘要。
        historical = []
        for row in a:
            identity = [row.data_source, "0.3.1", row.skeleton_id, row.seed, row.user_text]
            digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
            historical.append(replace(row, generator_version="0.3.1", candidate_id="cand_" + digest))
        self.assertEqual(hashlib.sha256(serialize_candidates_jsonl(historical)).hexdigest(),
                         "5745ca4537448726d9d09b5fb0fdb3ad7976766f43dcccf7d94bc7ed6614fda1")

    def test_ohf_light_with_local_playback_keeps_verified_attribution(self) -> None:
        """同一句里只有灯光子句采用上游句式；媒体仍按本地语义生成自然中文。"""
        skeletons = generate_dev_skeletons(seed=123, samples_per_node=49, node_ids=("L2.combo.two_device_cross_domain",))
        sk = next(s for s in skeletons if s.skeleton_id.endswith("_049"))
        self.assertEqual([c["action"] for c in sk.raw_intent["clauses"]], ["set_light", "set_media"])
        self.assertEqual(sk.raw_intent["clauses"][1]["parameters"]["playback"], "play")
        result = generate_ohf_comparison([sk])
        for candidate in result.with_ohf:
            self.assertEqual(candidate.data_source, OHF_SOURCE)
            self.assertRegex(candidate.user_text, r"阳台.*灯.*客厅电视.*播")
            self.assertNotIn("play", candidate.user_text)
            self.assertEqual(candidate.canonical_reference, sk.canonical_reference)
            self.assertEqual(candidate.license["identifier"], "CC-BY-4.0")
            self.assertRegex(candidate.license["source_ref"], r"/blob/9f6cbcea1d9ec1afe7f9fae40cb132620cea0817/.*#L\d+")

    def test_source_links_answer_and_review(self) -> None:
        """每条候选保留 EM 真值，OHF 词面附加固定版本、来源文件及许可记录。"""
        original = {row.candidate_id: row for row in self.result.baseline}
        skeletons = {s.skeleton_id: s for s in self.skeletons}
        for row in self.result.with_ohf:
            with self.subTest(candidate_id=row.candidate_id):
                ok, errors = validate_candidate_contract(row.to_dict(), skeleton=skeletons[row.skeleton_id])
                self.assertTrue(ok, errors)
                self.assertEqual(row.review_meta["status"], "pending_review")
                if row.data_source == OHF_SOURCE:
                    reference = row.license["source_ref"]
                    self.assertIn("/blob/9f6cbcea1d9ec1afe7f9fae40cb132620cea0817/", reference)
                    self.assertIn("sentences/zh-CN/", reference)
                    self.assertIn("#L", reference)
                    self.assertIn("rules/zh-CN/", reference)
                    self.assertNotIn("/tests/", reference)
                    self.assertEqual(row.license["identifier"], "CC-BY-4.0")
                    self.assertEqual(row.license["status"], "pending_review")
                    self.assertNotIn(row.candidate_id, original)
                else:
                    self.assertEqual(row, original[row.candidate_id])

    def test_fixed_seed_and_stable_ids(self) -> None:
        """用相同骨架及种子复跑得到相同字节，改种子可选取不同的上游词面。"""
        same = generate_ohf_comparison(self.skeletons, seed=42)
        other = generate_ohf_comparison(self.skeletons, seed=123)
        self.assertEqual(serialize_candidates_jsonl(same.with_ohf), serialize_candidates_jsonl(self.result.with_ohf))
        self.assertEqual(len({row.candidate_id for row in same.with_ohf}), 168)
        self.assertNotEqual({row.user_text for row in same.with_ohf}, {row.user_text for row in other.with_ohf})

    def test_absolute_brightness_and_temperature_preserve_user_values(self) -> None:
        """亮度零仍是数值请求，中文数字约束与仅设温的省略模式要求得到保留。"""
        for row in self.by_node["L1.light.brightness_boundary_zero"]:
            self.assertEqual(row.data_source, OHF_SOURCE)
            self.assertRegex(row.user_text, r"阳台灯(?:光)?的亮度.*0%")
            self.assertNotRegex(row.user_text, r"关")
            self.assertEqual(row.canonical_reference["actions"], [
                {"action": "set_light", "parameters": {"room": "balcony", "state": False}},
            ])
        for row in self.by_node["L1.format.chinese_numeral_units"]:
            self.assertIn("四十二", row.user_text)
        for row in self.by_node["L1.climate.temp_only"]:
            self.assertRegex(row.user_text, r"客厅(?:的)?空调.*25(?:摄氏)?度")
            self.assertNotRegex(row.user_text, r"制冷|制热|关闭")
            self.assertEqual(row.canonical_reference["actions"], [
                {"action": "set_climate", "parameters": {"room": "living_room", "temperature": 25}},
            ])

    def test_preserves_missing_ambiguous_invalid_and_unsupported_conditions(self) -> None:
        """上游终端区域推断无法进入 EM，异常房间和越界值均保留。"""
        for row in self.by_node["L3.clarify.missing_room"]:
            self.assertNotRegex(row.user_text, r"这边|这里|卧室|客厅|书房|厨房|卫生间|阳台")
            self.assertEqual(row.canonical_reference, {"status": "clarify", "actions": [], "reason": "missing_parameter"})
        for row in self.by_node["L3.clarify.ambiguous_static_ref"]:
            self.assertRegex(row.user_text, r"(?:这边|那个|这里).*灯")
            self.assertEqual(row.canonical_reference["reason"], "ambiguous_target")
        for row in self.by_node["L3.priority.invalid_over_missing_and_ambiguous"]:
            self.assertRegex(row.user_text, r"空调.*12(?:摄氏)?度")
            self.assertEqual(row.canonical_reference, {"status": "rejected", "actions": [], "reason": "invalid_parameter"})
        for row in self.by_node["L3.reject.unsupported_kitchen_ac"]:
            self.assertRegex(row.user_text, r"厨房(?:的)?空调.*制热")
            self.assertEqual(row.canonical_reference["reason"], "unsupported_action")

    def test_preserves_correction_and_independent_unsupported_request(self) -> None:
        """改口前后顺序及混合句中的独立要求不会被局部替换吞掉。"""
        for row in self.by_node["L2.self_corr.retract_invalid_param"]:
            self.assertRegex(row.user_text, r"客厅电视音量.*130.*(?:不对|说错了).*客厅电视音量.*63")
        for row in self.by_node["L3.reject.mixed_valid_and_unsupported_task"]:
            self.assertRegex(row.user_text, r"(?:查查天气|天气怎么样).*卧室(?:的)?空调.*28")
            self.assertEqual(row.canonical_reference["reason"], "unsupported_action")

    def test_unmapped_stays_python_template_and_reason_is_reported(self) -> None:
        """时序、场景跳过和完整空调模式保持自研来源，并在映射缺口中记录。"""
        nodes = (
            "L3.reject.unsupported_sequential_order",
            "L2.scene.r02b_skip_dnd",
            "L1.climate.mode_and_temp",
        )
        for node in nodes:
            rows = self.by_node[node]
            self.assertTrue(all(row.data_source == "python_template" for row in rows))
            self.assertTrue(self.result.unmapped[rows[0].skeleton_id])

    def test_formal_split_is_rejected(self) -> None:
        """新入口沿用 dev_mvp 隔离，不为正式切分生成候选。"""
        for split in ("train", "val", "test"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "dev_mvp"):
                generate_ohf_comparison([replace(self.skeletons[0], split=split)])

    def test_metrics_ignore_slots_and_detect_label_conflicts(self) -> None:
        """数值、房间和设备变化不增加去槽位句式，同文异答按文本计数。"""
        self.assertEqual(
            delexicalize("把客厅空调调到23摄氏度。"),
            delexicalize("把书房空调调到二十六度。"),
        )
        self.assertEqual(
            delexicalize("麻烦你，将客厅的灯打开。", structural=True),
            delexicalize("把厨房灯光开启。", structural=True),
        )
        a = self.result.baseline[0]
        b = replace(self.result.baseline[2], user_text=a.user_text)
        metrics = compare_metrics([a, a], [b])
        self.assertEqual(metrics["a_python"]["exact_repeat_rate"], 0.5)
        self.assertEqual(metrics["conflicting_texts_across_arms"], [a.user_text])

    def test_preserved_historical_branch_ohf_regressions(self) -> None:
        """
        独立定点回归测试：保留因 seed=42 基线轮换而被替换的历史 OHF 词面保真断言
        （中文百分比亮度、灯具模糊指代、模糊灯具越界优先级、空调越界自纠、灯具+笑话混合拒答）。
        """
        pool = generate_dev_skeletons(seed=42, samples_per_node=15)
        targets = (
            ("L1.format.chinese_numeral_units", "light_chinese_brightness"),
            ("L3.clarify.ambiguous_static_ref", "ambiguous_light"),
            ("L3.priority.invalid_over_missing_and_ambiguous", "invalid_light_over_ambiguous"),
            ("L2.self_corr.retract_invalid_param", "climate_temp"),
        )
        picked = {}
        for sk in pool:
            key = (
                sk.taxonomy_node_id,
                sk.nl_generation_constraints.get("surface_hints", {}).get("sub_variant", ""),
            )
            if key in targets and key not in picked:
                picked[key] = sk
        self.assertEqual(set(picked.keys()), set(targets))

        res = generate_ohf_comparison([picked[t] for t in targets], seed=42)
        self.assertEqual(res.baseline_gaps, {})
        sk_key_by_id = {picked[t].skeleton_id: t for t in targets}
        by_key = {}
        for row in res.with_ohf:
            by_key.setdefault(sk_key_by_id[row.skeleton_id], []).append(row)

        for row in by_key[("L1.format.chinese_numeral_units", "light_chinese_brightness")]:
            self.assertRegex(row.user_text, r"百分之[一二三四五六七八九十]+")
            self.assertNotIn("%", row.user_text)
        for row in by_key[("L3.clarify.ambiguous_static_ref", "ambiguous_light")]:
            self.assertRegex(row.user_text, r"(?:这边|这里|那个).*灯")
            self.assertEqual(row.canonical_reference["reason"], "ambiguous_target")
        for row in by_key[("L3.priority.invalid_over_missing_and_ambiguous", "invalid_light_over_ambiguous")]:
            self.assertRegex(row.user_text, r"(?:这边|这里|那个).*灯.*亮度.*(?:1\d\d|-\d+)%")
            self.assertEqual(row.canonical_reference, {"status": "rejected", "actions": [], "reason": "invalid_parameter"})
        for row in by_key[("L2.self_corr.retract_invalid_param", "climate_temp")]:
            self.assertRegex(row.user_text, r"空调.*(?:3[1-9]|4\d|1[0-7])(?:摄氏)?度.*(?:不对|说错了|改成|换成).*空调.*(?:1[89]|2\d|30)(?:摄氏)?度")
            self.assertEqual(row.canonical_reference["status"], "success")
