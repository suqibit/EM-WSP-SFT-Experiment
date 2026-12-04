"""用已保存的开发骨架及独立手写预期，测试候选契约、词面语义和导出隔离。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from data_engineering import run_template_mvp
from data_engineering.candidate_models import CorpusCandidate, validate_candidate_contract
from data_engineering.run_template_mvp import (
    load_dev_skeletons,
    serialize_candidates_jsonl,
    summarize_coverage,
)
from data_engineering.skeleton_generator import generate_dev_skeletons
from data_engineering.template_generator import _render_clause, generate_template_candidates


def _action(name: str, **parameters: object) -> dict:
    """便于在测试中手写完整动作预期。"""
    return {"action": name, "parameters": parameters}


def _success(*actions: dict) -> dict:
    """构造手写预期中的成功响应。"""
    return {"status": "success", "actions": list(actions), "reason": None}


def _error(status: str, reason: str) -> dict:
    """构造手写预期中的拒绝或澄清响应。"""
    return {"status": status, "actions": [], "reason": reason}


class TestTemplateCandidates(unittest.TestCase):
    """测试预期来自任务规范和已保存的骨架词义，独立于模板字典。"""

    @classmethod
    def setUpClass(cls) -> None:
        """载入种子 42 的仓库开发样本，按叶节点索引候选。"""
        cls.skeletons = load_dev_skeletons()
        cls.candidates, cls.gaps = generate_template_candidates(cls.skeletons, seed=42)
        cls.by_node: dict[str, list[CorpusCandidate]] = defaultdict(list)
        for row in cls.candidates:
            cls.by_node[row.taxonomy_node_id].append(row)

    def assert_candidate_case(
        self, node: str, text_pattern: str, expected: dict, *, forbidden: str | None = None
    ) -> None:
        """对一个节点的每种候选核对词面条件及完整预期答案。"""
        self.assertIn(node, self.by_node)
        for row in self.by_node[node]:
            with self.subTest(node=node, user_text=row.user_text):
                self.assertRegex(row.user_text, text_pattern)
                if forbidden:
                    self.assertNotRegex(row.user_text, forbidden)
                self.assertEqual(row.canonical_reference, expected)

    def test_all_candidates_round_trip_and_keep_pending_review(self) -> None:
        """核验候选记录的 JSON 往返、稳定标识、原答案与默认待审核状态。"""
        skeletons = {sk.skeleton_id: sk for sk in self.skeletons}
        self.assertEqual(len({row.candidate_id for row in self.candidates}), len(self.candidates))
        for line in serialize_candidates_jsonl(self.candidates).splitlines():
            data = json.loads(line)
            skeleton = skeletons[data["skeleton_id"]]
            self.assertEqual(CorpusCandidate.from_dict(data, skeleton=skeleton).to_dict(), data)
            self.assertEqual(data["canonical_reference"], skeleton.canonical_reference)
            self.assertIsNot(data["canonical_reference"], skeleton.canonical_reference)
            self.assertEqual(data["split"], "dev_mvp")
            self.assertEqual(data["data_source"], "python_template")
            self.assertEqual(data["seed"], 42)
            self.assertTrue(data["generator_version"])
            self.assertEqual(data["license"]["status"], "pending_review")
            self.assertIsNone(data["license"]["identifier"])
            self.assertEqual(data["review_meta"], {
                "status": "pending_review", "double_critic_passed": None, "dedup_checked": None,
                "human_reviewed": None, "notes": [],
            })

    def test_contract_rejects_malformed_or_detached_record(self) -> None:
        """非法字段和虽合法但与对应骨架不符的答案均被识别。"""
        row = self.candidates[0]
        skeleton = self.skeletons[0]
        for field, value in (
            ("candidate_id", ""), ("skeleton_id", "different_skeleton"), ("user_text", " "),
            ("canonical_reference", _success(_action("set_light", room="bedroom", state=True))),
            ("taxonomy_node_id", "L1.missing"), ("combo_group", "different_group"),
            ("intent_structure_group", "different_structure"), ("split", "train"),
            ("style_tier", "S2_colloquial"), ("seed", True), ("review_meta", {"status": "passed"}),
            ("license", {"identifier": None, "status": "pending_review"}),
        ):
            with self.subTest(field=field):
                data = row.to_dict()
                data[field] = value
                ok, errors = validate_candidate_contract(data, skeleton=skeleton)
                self.assertFalse(ok)
                self.assertTrue(errors)
        data = row.to_dict()
        del data["generator_version"]
        with self.assertRaisesRegex(ValueError, "generator_version"):
            CorpusCandidate.from_dict(data)

    def test_rejects_tampered_truth_before_rendering(self) -> None:
        """模板入口复用原骨架审计，拒绝被替换过的真值。"""
        altered = replace(self.skeletons[0], canonical_reference=_error("rejected", "unsupported_action"))
        with self.assertRaisesRegex(ValueError, "canonical_reference"):
            generate_template_candidates([altered])

    def test_seeding_and_mutation_isolation(self) -> None:
        """固定种子生成同样字节。改种子的 ID 和顺序变化不提供新文本。"""
        same, gaps = generate_template_candidates(self.skeletons, seed=42)
        other, _ = generate_template_candidates(self.skeletons, seed=123)
        self.assertEqual(self.gaps, gaps)
        self.assertEqual(serialize_candidates_jsonl(self.candidates), serialize_candidates_jsonl(same))
        self.assertNotEqual([row.user_text for row in same], [row.user_text for row in other])
        self.assertEqual(
            {(row.skeleton_id, row.user_text) for row in same},
            {(row.skeleton_id, row.user_text) for row in other},
        )
        self.assertTrue({row.candidate_id for row in same}.isdisjoint(row.candidate_id for row in other))
        baseline = self.skeletons[0].canonical_reference
        same[0].canonical_reference["actions"][0]["parameters"]["room"] = "study"
        same[0].review_meta["notes"].append("仅修改此候选")
        self.assertEqual(baseline, _success(_action("set_light", room="bathroom", state=False)))
        self.assertEqual(same[1].canonical_reference, baseline)
        self.assertEqual(same[1].review_meta["notes"], [])

    def test_original_parameters_and_chinese_units(self) -> None:
        """保留亮度零的表述、中文温度单位，以及仅设温时省略模式。"""
        self.assert_candidate_case(
            "L1.light.brightness_boundary_zero", r"阳台灯.*亮度.*0%",
            _success(_action("set_light", room="balcony", state=False)),
            forbidden=r"关掉|关闭",
        )
        self.assert_candidate_case(
            "L1.format.chinese_numeral_units", r"客厅电视音量.*四十二",
            _success(_action("set_media", room="living_room", volume=42)),
            forbidden=r"制冷|制热|开启|打开",
        )
        self.assert_candidate_case(
            "L1.climate.temp_only", r"客厅空调.*25度",
            _success(_action("set_climate", room="living_room", temperature=25)),
            forbidden=r"制冷|制热|开启|打开",
        )

    def test_correction_preserves_retracted_and_final_clauses(self) -> None:
        """改口前后的目标、越界值和最终无效值均应出现在原顺序中。"""
        self.assert_candidate_case(
            "L2.self_corr.retract_invalid_param",
            r"客厅电视音量.*130.*(?:不对|说错了).*客厅电视音量.*63",
            _success(_action("set_media", room="living_room", volume=63)),
        )
        self.assert_candidate_case(
            "L2.self_corr.retract_unsupported_target",
            r"卫生间空调.*25度.*(?:不对|说错了).*书房空调.*制冷.*25度",
            _success(_action("set_climate", room="study", mode="cool", temperature=25)),
        )
        self.assert_candidate_case(
            "L2.self_corr.partial_retract_clause",
            r"卧室窗帘.*书房空调.*制冷.*21度.*(?:等等|不对).*书房空调.*(?:取消|不用管了)",
            _success(
                _action("set_cover", room="bedroom", state="close"),
            ),
        )
        self.assert_candidate_case(
            "L3.reject.self_corr_final_invalid",
            r"卧室空调.*25度.*(?:不对|说错了).*卧室空调.*35度",
            _error("rejected", "invalid_parameter"),
        )

    def test_scene_override_skip_and_conflict_have_distinct_wording(self) -> None:
        """按手写预期对照显式关勿扰、跳过勿扰、场景并列冲突和默认属性清理。"""
        focus_actions = (
            _action("set_light", room="study", state=True, brightness=80, color_temp="cool"),
            _action("set_climate", room="study", temperature=24),
        )
        movie_actions = (
            _action("set_light", room="living_room", state=True, brightness=20, color_temp="warm"),
            _action("set_cover", room="living_room", state="close"),
        )
        self.assert_candidate_case(
            "L2.scene.r02a_override_global_opposite",
            r"观影模式.*(?:不过|但是).*(?:关掉勿扰模式|勿扰模式关掉)",
            _success(*movie_actions, _action("set_dnd", state=False)),
            forbidden=r"别开|不用开",
        )
        self.assert_candidate_case(
            "L2.scene.r02b_skip_dnd", r"专注模式.*(?:不过|但).*(?:别开|不用开)勿扰模式",
            _success(*focus_actions), forbidden=r"关掉|关闭",
        )
        self.assert_candidate_case(
            "L2.scene.r02a_override_light_off_clear", r"专注模式.*(?:不过|但是).*(?:关掉书房灯|书房灯关掉)",
            _success(
                _action("set_light", room="study", state=False),
                _action("set_climate", room="study", temperature=24),
                _action("set_dnd", state=True),
            ),
            forbidden=r"80%|24度",
        )
        self.assert_candidate_case(
            "L3.reject.conflict_scene_parallel", r"专注模式.*同时.*书房灯",
            _error("rejected", "conflicting_actions"),
            forbidden=r"不过|但是|不对|说错|改成",
        )

    def test_missing_ambiguous_invalid_and_multi_error_are_preserved(self) -> None:
        """检查空槽和模糊指代，核对一条指令中同时出现的多个缺陷。"""
        self.assert_candidate_case(
            "L3.clarify.missing_room", r"空调.*温度.*29度", _error("clarify", "missing_parameter"),
            forbidden=r"卧室|客厅|书房|厨房|卫生间|阳台|那个|这边",
        )
        self.assert_candidate_case(
            "L3.clarify.missing_value_or_bare_ac_on", r"(?:客厅空调打开|打开客厅空调)",
            _error("clarify", "missing_parameter"), forbidden=r"[0-9%]|制冷|制热|度",
        )
        self.assert_candidate_case(
            "L3.clarify.ambiguous_static_ref", r"(?:那个|这边|这里).*灯",
            _error("clarify", "ambiguous_target"), forbidden=r"刚才|之前|原来",
        )
        self.assert_candidate_case(
            "L3.reject.unsupported_kitchen_ac", r"厨房空调.*制热",
            _error("rejected", "unsupported_action"),
        )
        self.assert_candidate_case(
            "L3.reject.unsupported_unknown_attr", r"阳台灯.*同时.*阳台灯.*RGB",
            _error("rejected", "unsupported_action"),
            forbidden=r"[0-9]|暖白|彩色",
        )
        self.assert_candidate_case(
            "L3.priority.invalid_over_missing_and_ambiguous", r"空调.*温度.*12度",
            _error("rejected", "invalid_parameter"), forbidden=r"卧室|客厅|书房|厨房",
        )
        self.assert_candidate_case(
            "L3.priority.conflicting_over_missing", r"(?:关掉书房空调|把书房空调关掉).*温度.*24度.*(?:打开那个灯|把这边的灯打开)",
            _error("rejected", "conflicting_actions"), forbidden=r"不对|说错|改成|不过|但是",
        )
        self.assert_candidate_case(
            "L3.priority.missing_over_ambiguous", r"客厅空调.*[，](?:打开那个灯|把这边的灯打开)",
            _error("clarify", "missing_parameter"), forbidden=r"度|制冷|制热|刚才",
        )
        self.assert_candidate_case(
            "L3.priority.unsupported_over_invalid_and_self_corr",
            r"卫生间空调.*25度.*客厅空调.*22度.*(?:不对|说错).*客厅空调.*36度",
            _error("rejected", "unsupported_action"),
        )

    def test_politeness_standalone_unsupported_request_and_irrelevance(self) -> None:
        """分别验证问候修饰、独立任务的原子拒绝和纯无关请求。"""
        self.assert_candidate_case(
            "L2.nl.polite_with_control", r"^(?:我手头正忙着|我这会儿腾不开手).*客厅空调",
            _success(_action("set_climate", room="living_room", mode="heat", temperature=19)),
        )
        self.assert_candidate_case(
            "L3.reject.mixed_valid_and_unsupported_task",
            r"(?:查查天气|天气怎么样).*卧室空调.*28度",
            _error("rejected", "unsupported_action"),
        )
        self.assert_candidate_case(
            "L3.reject.irrelevant_pure", r"^你好呀?。$",
            _error("rejected", "irrelevant_request"), forbidden=r"灯|空调|新风|勿扰",
        )

    def test_all_development_nodes_have_candidates(self) -> None:
        """全部 84 个开发骨架节点均有候选且无模板覆盖缺口。"""
        report = summarize_coverage(self.skeletons, self.candidates, self.gaps)
        self.assertEqual(report["input_skeletons"], 84)
        self.assertEqual(report["covered_skeletons"], 84)
        self.assertEqual(report["missing_nodes"], [])
        self.assertEqual(self.gaps, {})
        self.assertEqual(len(report["by_winning_reason_skeletons"]), 6)

    def test_natural_wording_preserves_invalid_slots_and_unsupported_targets(self) -> None:
        """合法播放、非法枚举和未知房间开关都有中文词面，非法目标仍然明确。"""
        constraints = {"style_tier": "S2_colloquial", "surface_hints": {}, "required_markers": []}
        cases = (
            ("set_media", {"room": "living_room", "playback": "play", "volume": 37}, None, r"播放.*37"),
            ("set_light", {"room": "garage", "state": "open"}, "unknown_room", r"(?:打开车库灯|车库灯打开)"),
            ("set_cover", {"room": "entryway", "state": True}, "unknown_room", r"(?:打开玄关窗帘|玄关窗帘打开)"),
            ("set_climate", {"room": "second_bedroom", "state": "open"}, "unknown_room", r"(?:打开次卧空调|次卧空调打开)"),
            ("set_climate", {"room": "study", "mode": "fan_only"}, None, r"书房空调.*单独送风"),
            ("set_climate", {"room": "study", "mode": "eco_auto"}, None, r"书房空调.*自动节能"),
            ("set_climate", {"room": "study", "fan_mode": "quiet_max"}, None, r"书房空调.*超级静音"),
            ("set_light", {"room": "bedroom", "color_temp": "daylight_5000k"}, None, r"卧室灯.*五千开尔文"),
            ("set_ventilation", {"level": "silent_ultra"}, None, r"新风.*超静音"),
            ("query_state", {"target": "outdoor_pm25"}, None, r"(?:监测系统|传感器).*室外.*细颗粒物"),
            ("query_state", {"target": "outdoor_temperature"}, None, r"(?:监测系统|传感器).*室外气温"),
            ("query_state", {"target": "weather"}, None, r"(?:监测系统|传感器).*室外天气"),
        )
        for action, params, ref, expected in cases:
            clause = {"kind": "action", "action": action, "parameters": params, "room_ref_type": ref}
            for variant in (0, 1):
                with self.subTest(action=action, params=params, variant=variant):
                    text = _render_clause(clause, constraints, variant)
                    self.assertRegex(text, expected)
                    self.assertNotRegex(text, r"[a-zA-Z_]")

    def test_expanded_media_forms_keep_the_original_play_and_volume_clauses(self) -> None:
        """仅返工增加候选；同一目标的播放与音量两项均保留，且不会添加电视开机。"""
        skeletons = generate_dev_skeletons(seed=123, samples_per_node=8, node_ids=("L2.nl.split_new_device_attrs",))
        skeleton = next(s for s in skeletons if s.nl_generation_constraints["surface_hints"]["sub_variant"] == "media_play_vol")
        volume = skeleton.raw_intent["clauses"][1]["parameters"]["volume"]
        normal, gaps = generate_template_candidates([skeleton])
        expanded, expanded_gaps = generate_template_candidates([skeleton], include_repair_forms=True)
        self.assertFalse(gaps or expanded_gaps)
        self.assertEqual(len(normal), 2)
        self.assertGreater(len({c.user_text for c in expanded}), 12)
        self.assertEqual([r.candidate_id for r in expanded[:2]], [r.candidate_id for r in normal])
        for candidate in expanded:
            self.assertEqual(candidate.canonical_reference, skeleton.canonical_reference)
            self.assertRegex(candidate.user_text, rf"客厅.*播.*，.*(?:声|音量).*{volume}")
            self.assertNotRegex(candidate.user_text, r"开机|开电视|打开.*电视|play|暂停")

    def test_second_revision_keeps_scope_contrasts_and_grounded_domain(self) -> None:
        """检查辨析、缺房间、静态房间指代及家居点歌在默认与扩展表达中均保真。"""
        nodes = ("L2.nl.similar_api_disambig", "L3.clarify.mixed_valid_and_missing",
                 "L3.priority.missing_over_ambiguous", "L3.reject.unsupported_security_or_media_content")
        skeletons = generate_dev_skeletons(seed=123, samples_per_node=12, node_ids=nodes)
        covered = set()
        for sk in skeletons:
            case = sk.nl_generation_constraints["surface_hints"].get("sub_variant")
            source = sk.raw_intent["clauses"]
            if case not in {"cover_vs_light", "cover_plus_missing_light", "missing_cover_over_ambiguous_query", "play_song_request"}:
                continue
            key = (case, source[0].get("action", "defect"))
            if key in covered:
                continue
            covered.add(key)
            default, gaps = generate_template_candidates([sk])
            proposals, extra_gaps = generate_template_candidates([sk], include_repair_forms=True)
            self.assertFalse(gaps or extra_gaps)
            self.assertEqual(len(default), 2)
            self.assertEqual(proposals[:2], default)
            self.assertGreaterEqual(len({c.user_text for c in proposals}), 5)
            for row in proposals:
                text = row.user_text
                with self.subTest(case=key, user_text=text):
                    self.assertEqual((row.canonical_reference, row.data_source, row.generator_version),
                                     (sk.canonical_reference, "python_template", "0.3.2"))
                    if case == "cover_vs_light":
                        self.assertRegex(text, r"灯|照明")
                        self.assertRegex(text, r"窗帘|遮光")
                        self.assertRegex(text, r"\d+%|百分之")
                    elif case == "cover_plus_missing_light":
                        self.assertRegex(text, r"帘.*灯")
                        self.assertRegex(text, r"没想好|没定|没决定|得想想|没选好|没拿定|得先想一想")
                        self.assertNotRegex(text[text.index("灯"):], r"客厅|卧室|阳台|书房|那边|那个")
                    elif case == "missing_cover_over_ambiguous_query":
                        self.assertRegex(text, r"窗帘|帘子")
                        self.assertRegex(text, r"指.*(?:房间|屋).*(?:室温|温度|几度|多少度|气温)")
                        self.assertNotRegex(text, r"开度|拉开|关上|开到")
                    else:
                        self.assertIn("电视", text)
                        self.assertIn("歌", text)
                        self.assertRegex(text, r"点|选一首")
        self.assertEqual(covered, {("cover_vs_light", "set_light"), ("cover_vs_light", "set_cover"),
                                   ("cover_plus_missing_light", "set_cover"), ("missing_cover_over_ambiguous_query", "set_cover"),
                                   ("play_song_request", "defect")})

    def test_sequential_request_retains_explicit_wait_and_atomic_rejection(self) -> None:
        """人工核对顺序、等待条件与空动作拒绝答案。"""
        rows = self.by_node["L3.reject.unsupported_sequential_order"]
        self.assertEqual({row.user_text for row in rows}, {
            "先启动扫地机去扫地，等前面动作生效完成后，再关掉卫生间灯。",
            "先帮我让扫地机开始清扫，确认执行完之后再去把卫生间灯关掉。",
        })
        for row in rows:
            self.assertEqual(row.canonical_reference, _error("rejected", "unsupported_action"))

    def test_sequential_template_uses_raw_state_and_requires_dependency_links(self) -> None:
        """替换前后动作可改变词面，破坏 temporal_sequence 依赖则继续报告缺口。"""
        from data_engineering.rule_engine import resolve_raw_intent
        from data_engineering.template_generator import _TemplateGap, _render_text

        skeleton = next(
            sk for sk in self.skeletons if sk.taxonomy_node_id == "L3.reject.unsupported_sequential_order"
        )
        raw = skeleton.to_dict()["raw_intent"]
        first, second, dependency = raw["clauses"]
        first["parameters"] = {"room": "bedroom", "state": False} if first["action"] == "set_light" else {"action": "dock"}
        second["parameters"] = {"room": "kitchen", "state": True}
        res = resolve_raw_intent(raw)
        raw["error_triggers"] = {
            "has_errors": True,
            "clause_defects": list(res.resolved_error_triggers),
            "winning_reason": res.canonical_reference["reason"],
        }
        edited = replace(
            skeleton,
            raw_intent=raw,
            applied_rules=list(res.applied_rules),
            canonical_reference=res.canonical_reference,
            combo_group=res.combo_group,
            intent_structure_group=res.intent_structure_group,
        )
        rows, gaps = generate_template_candidates([edited])
        self.assertEqual(gaps, {})
        self.assertEqual(len(rows), 2)
        self.assertTrue(all("厨房灯" in row.user_text for row in rows))
        dependency["defect_code"] = "broken_link"
        with self.assertRaises(_TemplateGap):
            _render_text(raw, skeleton.nl_generation_constraints, 0)

    def test_mvp_rejects_formal_split_at_generation_cli_and_serialization(self) -> None:
        """模板入口、导出函数和命令行均不接受正式切分。"""
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "dev_mvp"):
                    generate_template_candidates([replace(self.skeletons[0], split=split)])
                with self.assertRaisesRegex(ValueError, "dev_mvp"):
                    serialize_candidates_jsonl([replace(self.candidates[0], split=split)])
                with patch("sys.argv", ["run_template_mvp", "--split", split]), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        run_template_mvp.main()
                self.assertEqual(error.exception.code, 2)

    def test_cli_writes_only_new_development_artifact(self) -> None:
        """验证正常入口的实际 JSONL，以及重复执行时原文件保持原样。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            with (
                patch.object(run_template_mvp, "_OUTPUT_DIR", output_dir),
                patch("sys.argv", ["run_template_mvp", "--write"]),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                run_template_mvp.main()
                output = output_dir / "dev_candidates_seed42.jsonl"
                payload = output.read_bytes()
                self.assertEqual(payload, serialize_candidates_jsonl(self.candidates))
                with self.assertRaises(SystemExit) as error:
                    run_template_mvp.main()
                self.assertEqual(error.exception.code, 1)
                self.assertEqual(output.read_bytes(), payload)

    def test_preserved_historical_branch_semantic_regressions(self) -> None:
        """
        独立定点回归测试：保留因 seed=42 单样本基线轮换而被替换的关键历史分支语义断言。
        """
        pool = generate_dev_skeletons(seed=42, samples_per_node=15)
        picked: dict[tuple[str, str], object] = {}
        targets = (
            ("L1.format.chinese_numeral_units", "light_chinese_brightness"),
            ("L2.self_corr.retract_invalid_param", "climate_temp"),
            ("L2.scene.r02b_skip_dnd", "s02"),
            ("L3.clarify.missing_room", "light_missing_room"),
            ("L3.clarify.missing_value_or_bare_ac_on", "light_no_value"),
            ("L3.clarify.ambiguous_static_ref", "ambiguous_light"),
            ("L3.priority.invalid_over_missing_and_ambiguous", "invalid_light_over_ambiguous"),
            ("L3.priority.conflicting_over_missing", "dnd_conflict_over_missing_light"),
            ("L3.reject.irrelevant_pure", "write_poem"),
        )
        for sk in pool:
            key = (
                sk.taxonomy_node_id,
                sk.nl_generation_constraints.get("surface_hints", {}).get("sub_variant", ""),
            )
            if key in targets and key not in picked:
                picked[key] = sk
        self.assertEqual(set(picked.keys()), set(targets))

        selected_skeletons = [picked[t] for t in targets]
        candidates, gaps = generate_template_candidates(selected_skeletons, seed=42)
        self.assertEqual(gaps, {})
        by_key: dict[tuple[str, str], list[CorpusCandidate]] = {}
        sk_key_by_id = {picked[t].skeleton_id: t for t in targets}
        for row in candidates:
            by_key.setdefault(sk_key_by_id[row.skeleton_id], []).append(row)

        checks = [
            (
                ("L1.format.chinese_numeral_units", "light_chinese_brightness"),
                r"灯.*百分之[一二三四五六七八九十]+",
                r"%",
                "success",
                None,
            ),
            (
                ("L2.self_corr.retract_invalid_param", "climate_temp"),
                r"空调.*(?:3[1-9]|4\d|1[0-7])度.*(?:不对|说错了).*空调.*(?:1[89]|2\d|30)度",
                None,
                "success",
                None,
            ),
            (
                ("L2.scene.r02b_skip_dnd", "s02"),
                r"睡眠模式.*(?:别开|不用开)勿扰模式",
                r"关掉|关闭",
                "success",
                None,
            ),
            (
                ("L3.clarify.missing_room", "light_missing_room"),
                r"灯",
                r"卧室|客厅|书房|厨房|卫生间|阳台|那个|这边",
                "clarify",
                "missing_parameter",
            ),
            (
                ("L3.clarify.missing_value_or_bare_ac_on", "light_no_value"),
                r"灯.*亮度",
                r"[0-9%]|调亮|调暗",
                "clarify",
                "missing_parameter",
            ),
            (
                ("L3.clarify.ambiguous_static_ref", "ambiguous_light"),
                r"(?:那个|这边|这里).*灯",
                r"刚才|之前|原来",
                "clarify",
                "ambiguous_target",
            ),
            (
                ("L3.priority.invalid_over_missing_and_ambiguous", "invalid_light_over_ambiguous"),
                r"(?:那个|这边|这里).*灯.*亮度.*(?:1\d\d|-\d+)%",
                r"卧室|客厅|书房|厨房|卫生间|阳台",
                "rejected",
                "invalid_parameter",
            ),
            (
                ("L3.priority.conflicting_over_missing", "dnd_conflict_over_missing_light"),
                r"勿扰模式.*勿扰模式.*(?:打开灯|把灯打开)",
                r"不对|说错|改成",
                "rejected",
                "conflicting_actions",
            ),
            (
                ("L3.reject.irrelevant_pure", "write_poem"),
                r"写一?首诗",
                r"灯|空调|新风|勿扰",
                "rejected",
                "irrelevant_request",
            ),
        ]
        for key, pattern, forbidden, exp_status, exp_reason in checks:
            rows = by_key[key]
            self.assertEqual(len(rows), 2)
            for row in rows:
                with self.subTest(case=key, user_text=row.user_text):
                    self.assertRegex(row.user_text, pattern)
                    if forbidden is not None:
                        self.assertNotRegex(row.user_text, forbidden)
                    self.assertEqual(row.canonical_reference["status"], exp_status)
                    self.assertEqual(row.canonical_reference["reason"], exp_reason)
