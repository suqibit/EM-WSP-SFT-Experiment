"""DeepSeek V4.1 Flash 训练侧语料生成模块单元测试（全程使用模拟传输，不调用真实 API）。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from data_engineering.deepseek_teacher import (
    DEEPSEEK_DATA_SOURCE,
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_MODEL,
    DeepSeekGenerationConfig,
    _build_chat_payload,
    check_explicit_values,
    generate_deepseek_candidates,
    load_leakage_guard,
)
from data_engineering.skeleton_generator import generate_dev_skeletons, generate_split_skeletons
from data_engineering.production_pipeline import hash_normalized_text
from data_engineering.template_generator import generate_template_candidates


class TestDeepSeekTeacher(unittest.TestCase):
    """验证测试集隔离、契约校验、失败重试、断点续作、Token 与费用记录。"""

    def test_semantic_repair_keeps_returned_options_and_locked_intent(self) -> None:
        """返工回执保留原始响应并绑定实际请求，候选库只保留校验通过的原话。"""
        sk = generate_dev_skeletons(seed=42, samples_per_node=1, node_ids=("L2.nl.polite_with_control",))[0]
        before = sk.to_dict()
        proposals = [row.user_text for row in generate_template_candidates([sk])[0]]
        raw_content = json.dumps({"user_texts": [*proposals, "执行 set_light。"]}, ensure_ascii=False, indent=2) + "\n"
        requests = []
        self.assertEqual(sk.raw_intent["clauses"][0]["text_role"], "motivation_context")

        def respond(url, headers, payload, timeout):
            requests.append(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            return {
                "id": "mocked-response-01", "model": "mocked-provider-model",
                "choices": [{"message": {"content": raw_content, "reasoning_content": "模拟的未公开推理"}}],
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = generate_deepseek_candidates(
                [sk], output_dir=root, transport=respond,
                config=DeepSeekGenerationConfig(semantic_repair=True, proposals_per_request=len(proposals) + 1, max_retries=1),
            )
            self.assertEqual(result["completed_total"], 1)
            self.assertEqual(len(requests), 1)
            self.assertIn("逐项复核", requests[0])
            self.assertIn("生活背景", requests[0])
            self.assertNotIn("canonical_reference", requests[0])
            receipt = json.loads((root / "semantic_repair_responses.jsonl").read_bytes())
            self.assertEqual(receipt, {
                "skeleton_id": sk.skeleton_id,
                "response_id": "mocked-response-01",
                "response_model": "mocked-provider-model",
                "request_sha256": hashlib.sha256(requests[0].encode("utf-8")).hexdigest(),
                "content": raw_content,
            })
            options = json.loads((root / "semantic_repair_proposals.jsonl").read_bytes())
            self.assertEqual([row["user_text"] for row in options], proposals)
            self.assertEqual({row["skeleton_id"] for row in options}, {receipt["skeleton_id"]})
            self.assertEqual(json.loads((root / "deepseek_candidates.jsonl").read_bytes()), options[0])
            self.assertEqual(sk.to_dict(), before)

    def test_semantic_repair_checks_follow_raw_device_parameters(self) -> None:
        """播放、风档与清扫区域各有专属返工提示，标准答案的内容不得影响出站请求。"""
        cases = (
            ("L1.media.control_and_volume", "playback_and_volume", "当前媒体"),
            ("L1.climate.fan_mode_and_dry", "fan_mode_only", "具体档位"),
            ("L1.vacuum.control_and_zone", "zone_start", "清扫的区域"),
        )
        config = DeepSeekGenerationConfig(semantic_repair=True)
        for node, variant, expected_hint in cases:
            with self.subTest(node=node):
                samples = generate_dev_skeletons(seed=42, samples_per_node=4, node_ids=(node,))
                sk = next(row for row in samples if row.nl_generation_constraints["surface_hints"]["sub_variant"] == variant)
                payload = _build_chat_payload(sk, config)
                local_only = replace(sk, canonical_reference={"只限本地校验": "测试答案不可出站"})
                self.assertEqual(payload, _build_chat_payload(local_only, config))
                user_text = payload["messages"][1]["content"]
                task, _ = json.JSONDecoder().raw_decode(user_text.split("\n", 1)[1])
                self.assertNotIn("canonical_reference", task)
                self.assertEqual(task["raw_intent"], sk.raw_intent)
                hints = "".join(task["nl_generation_constraints"]["逐项复核"])
                self.assertIn(expected_hint, hints)
                for _, _, other_hint in cases:
                    if other_hint != expected_hint:
                        self.assertNotIn(other_hint, hints)

    def test_exact_spoken_parameters(self) -> None:
        """区分百分比、成数与小数，忽略场景默认参数，保留中文数字专项约束。"""
        original = generate_dev_skeletons(seed=42, samples_per_node=1, node_ids=("L1.dnd.toggle",))[0]
        def check(value, text, chinese=False):
            sk = replace(original, raw_intent={
                "clauses": [{"parameters": {"position": value}}],
                "scene_modifications": [{"default_before_mod": {"brightness": 80}}],
            }, nl_generation_constraints={"required_markers": ["chinese_numeral"] if chinese else []})
            check_explicit_values(sk, text)

        for value, text in ((2, "开到百分之二"), (20, "开两成"), (25, "拉到两成五"),
                            (25, "开两成半"), (-5, "设成负百分之五"), (98, "开到９８％")):
            check(value, text)
        for value, text in ((2, "开两成"), (100, "开到百分之二十"), (2, "开到2.5%"),
                            (97, "亮度调最高"), (1, "帮我开一下")):
            with self.assertRaises(ValueError):
                check(value, text)
        check(25, "调到二十五度", chinese=True)
        with self.assertRaises(ValueError):
            check(25, "调到25度", chinese=True)

    def test_timer_repair_requires_a_household_action(self) -> None:
        """同一回包中只有表达家庭照明延时控制的候选可进入本次定时返工银行。"""
        skeletons = generate_dev_skeletons(seed=42, samples_per_node=4,
                                           node_ids=("L3.reject.unsupported_history_or_relative",))
        sk = next(sk for sk in skeletons if sk.raw_intent["clauses"][0]["defect_code"] == "timer")
        command = "请把灯设成半小时后自动关闭。"

        def respond(url, headers, payload, timeout):
            self.assertIn("延时控制", payload["messages"][1]["content"])
            return {"choices": [{"message": {"content": json.dumps({"user_texts": ["请设一个计时器。", command]})}}]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = generate_deepseek_candidates(
                [sk], output_dir=root, transport=respond,
                config=DeepSeekGenerationConfig(semantic_repair=True, proposals_per_request=2, max_retries=1),
            )
            self.assertEqual(result["completed_total"], 1)
            bank = json.loads((root / "semantic_repair_proposals.jsonl").read_bytes())
            self.assertEqual([row["user_text"] for row in bank], [command])

    def test_rewrite_keeps_first_valid_option_and_counts_one_call(self) -> None:
        """同一请求的候选依次过筛，只收一条；重复表述和内部名称不能入库。"""
        sk = generate_dev_skeletons(seed=42, samples_per_node=1, node_ids=("L1.dnd.toggle",))[0]
        verb = "开启" if sk.raw_intent["clauses"][0]["parameters"]["state"] else "关闭"
        duplicate = verb + "勿扰模式"
        valid = "家里的免打扰功能麻烦" + verb + "一下。"

        def response(url, headers, payload, timeout):
            prompt = payload["messages"][1]["content"]
            self.assertIn("user_texts", prompt)
            self.assertNotIn("canonical_reference", prompt)
            self.assertNotIn(duplicate, prompt)
            return {"choices": [{"message": {"content": json.dumps(
                {"user_texts": [duplicate, "执行 set_dnd。", valid, "另一种说法"]}
            )}}], "usage": {"total_tokens": 123}}

        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_deepseek_candidates(
                [sk], output_dir=Path(tmpdir), transport=response,
                config=DeepSeekGenerationConfig(rewrite_round=2, proposals_per_request=4, max_retries=1),
                forbidden_text_hashes=frozenset({hash_normalized_text(duplicate)}),
            )
            self.assertEqual(result["completed_total"], 1)
            self.assertEqual(result["usage_summary"]["api_calls"], 1)
            self.assertEqual(result["usage_summary"]["total_tokens"], 123)
            self.assertFalse((Path(tmpdir) / "semantic_repair_responses.jsonl").exists())
            self.assertFalse((Path(tmpdir) / "semantic_repair_proposals.jsonl").exists())
            candidate = json.loads(Path(result["candidates_path"]).read_text(encoding="utf-8"))
            self.assertEqual(candidate["user_text"], valid)
            self.assertEqual(candidate["canonical_reference"], sk.canonical_reference)

    def test_empty_surface_core_is_also_isolated_across_splits(self) -> None:
        """验证与训练问候语即使表面不同，也可能共用同一个空核心指纹。"""
        val = generate_split_skeletons(seed=77, split="val", samples_per_node=1, node_ids=("L3.reject.irrelevant_pure",))
        train = generate_split_skeletons(seed=88, split="train", samples_per_node=1, node_ids=("L3.reject.irrelevant_pure",))
        existing, _ = generate_template_candidates(val, allow_formal_splits=True)
        def respond(*args):
            return {"choices": [{"message": {"content": '{"user_texts":["你好呀。","早上好。"]}'}}]}
        with tempfile.TemporaryDirectory() as tmpdir:
            res = generate_deepseek_candidates(train, output_dir=Path(tmpdir),
                config=DeepSeekGenerationConfig(proposals_per_request=2, max_retries=1),
                forbidden_reference_candidates=[replace(existing[0], user_text="你好。")], transport=respond)
            self.assertEqual(res["completed_total"], 1)
            self.assertEqual(json.loads(Path(res["candidates_path"]).read_bytes())["user_text"], "早上好。")

    def test_rejects_test_split_and_requires_api_key_without_mock_transport(self) -> None:
        """严禁向教师模型传入 split='test' 骨架，且真实调用前必须存在 DEEPSEEK_API_KEY。"""
        test_sks = generate_split_skeletons(
            seed=1234, split="test", samples_per_node=1, node_ids=("L1.dnd.toggle",)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "严禁接收 split='test'"):
                generate_deepseek_candidates(test_sks, output_dir=Path(tmpdir))

        dev_sks = generate_dev_skeletons(
            seed=42, samples_per_node=1, node_ids=("L1.dnd.toggle",)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                    generate_deepseek_candidates(dev_sks, output_dir=Path(tmpdir))

    def test_retry_resume_token_usage_cost_and_no_reference_leak_in_prompt(self) -> None:
        """验证不发送标准答案、失败重试、断点续作跳过已完成项、Token 累加与未设单价不虚构费用。"""
        sks = generate_dev_skeletons(
            seed=42,
            samples_per_node=1,
            node_ids=("L1.dnd.toggle", "L1.ventilation.toggle", "L1.light.state_only"),
        )
        call_log: list[dict] = []
        attempts_by_sid: dict[str, int] = {}

        def fake_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
            self.assertEqual(url, f"{DEFAULT_DEEPSEEK_BASE_URL}/v1/chat/completions")
            self.assertEqual(payload["model"], DEFAULT_DEEPSEEK_MODEL)
            user_content = payload["messages"][1]["content"]
            # 严禁向教师模型发送 canonical_reference
            self.assertNotIn("canonical_reference", user_content)
            call_log.append(payload)

            # 识别当前 skeleton_id
            sid = next(sk.skeleton_id for sk in sks if sk.skeleton_id in user_content)
            attempts_by_sid[sid] = attempts_by_sid.get(sid, 0) + 1
            if sid == sks[0].skeleton_id and attempts_by_sid[sid] == 1:
                raise RuntimeError("模拟瞬时 503 网络错误")
            if sid == sks[1].skeleton_id and attempts_by_sid[sid] == 1:
                # 首次返回非 JSON 触发重试
                return {
                    "choices": [{"message": {"content": "not json"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
                }
            texts = {
                sks[0].skeleton_id: "把勿扰功能先打开一下。",
                sks[1].skeleton_id: "帮我把家里的全屋新风启动起来。",
                sks[2].skeleton_id: "请把卧室里面的照明灯熄灭。",
            }
            return {
                "choices": [{"message": {"content": json.dumps({"user_text": texts[sid]}, ensure_ascii=False)}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_cache_hit_tokens": 40,
                    "prompt_cache_miss_tokens": 60,
                },
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            cfg = DeepSeekGenerationConfig(max_retries=3, retry_backoff_seconds=0.0)
            # 第一次运行：前 2 条，验证重试与未设单价时 estimated_cost 为 None
            res1 = generate_deepseek_candidates(
                sks[:2],
                output_dir=out_dir,
                config=cfg,
                transport=fake_transport,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(res1["completed_total"], 2)
            self.assertEqual(res1["newly_generated"], 2)
            self.assertEqual(res1["failed_count"], 0)
            self.assertEqual(res1["usage_summary"]["api_calls"], 4)  # 2次重试 + 2次成功
            self.assertEqual(res1["usage_summary"]["total_tokens"], 295)  # 0 + 120 + 55 + 120
            self.assertIsNone(res1["usage_summary"]["estimated_cost"])
            self.assertEqual(res1["usage_summary"]["pricing_note"], "unpriced_unit_rates_not_set")

            # 第二次运行（断点续作）：传入全部 3 条并显式提供单价，前 2 条必须跳过，仅调用第 3 条
            calls_before = len(call_log)
            cfg_priced = DeepSeekGenerationConfig(
                max_retries=3,
                retry_backoff_seconds=0.0,
                input_price_per_1m=1.0,
                output_price_per_1m=2.0,
                cache_hit_price_per_1m=0.2,
            )
            res2 = generate_deepseek_candidates(
                sks,
                output_dir=out_dir,
                config=cfg_priced,
                transport=fake_transport,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(len(call_log) - calls_before, 1)
            self.assertEqual(res2["skipped_existing"], 2)
            self.assertEqual(res2["newly_generated"], 1)
            self.assertEqual(res2["completed_total"], 3)
            self.assertEqual(res2["usage_summary"]["total_tokens"], 415)
            self.assertIsNotNone(res2["usage_summary"]["estimated_cost"])
            self.assertEqual(res2["usage_summary"]["currency"], "CNY")

            saved_rows = [
                json.loads(line)
                for line in (out_dir / "deepseek_candidates.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(saved_rows), 3)
            saved_by_sid = {row["skeleton_id"]: row for row in saved_rows}
            for sk in sks:
                row = saved_by_sid[sk.skeleton_id]
                self.assertEqual(row["data_source"], DEEPSEEK_DATA_SOURCE)
                self.assertEqual(row["canonical_reference"], sk.canonical_reference)

    def test_near_duplicate_triggers_retry_and_blocks_leakage(self) -> None:
        """若教师模型生成与跨切分黑名单或已生成项近似重复的文本，必须拒绝并触发重试。"""
        sks = generate_dev_skeletons(
            seed=42, samples_per_node=1, node_ids=("L1.dnd.toggle",)
        )
        attempt_counter = {"n": 0}

        def dup_then_ok(url: str, headers: dict, payload: dict, timeout: float) -> dict:
            attempt_counter["n"] += 1
            text = "打开勿扰模式。" if attempt_counter["n"] == 1 else "把全屋静音免打扰状态开启。"
            return {
                "choices": [{"message": {"content": json.dumps({"user_text": text}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
            }

        from data_engineering.production_pipeline import hash_normalized_text

        with tempfile.TemporaryDirectory() as tmpdir:
            res = generate_deepseek_candidates(
                sks,
                output_dir=Path(tmpdir),
                config=DeepSeekGenerationConfig(max_retries=2, retry_backoff_seconds=0.0),
                forbidden_text_hashes=frozenset({hash_normalized_text("打开勿扰模式")}),
                transport=dup_then_ok,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(res["completed_total"], 1)
            self.assertEqual(attempt_counter["n"], 2)

    def test_load_leakage_guard_and_reject_holdout_combo_group(self) -> None:
        """验证 public_leakage_guard.json 解析及 holdout 组合组前置拦截。"""
        sks = generate_dev_skeletons(
            seed=42, samples_per_node=1, node_ids=("L2.combo.two_device_cross_domain",)
        )
        combo = sks[0].combo_group
        self.assertIsNotNone(combo)
        with tempfile.TemporaryDirectory() as tmpdir:
            guard_path = Path(tmpdir) / "public_leakage_guard.json"
            guard_path.write_text(
                json.dumps(
                    {
                        "forbidden_normalized_text_hashes": ["abc123"],
                        "forbidden_surface_core_hashes": ["def456"],
                        "holdout_combo_groups": [combo],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            forb_norm, forb_core, holdout_combos, guard_sha = load_leakage_guard(guard_path)
            self.assertEqual(forb_norm, frozenset({"abc123"}))
            self.assertEqual(forb_core, frozenset({"def456"}))
            self.assertIn(combo, holdout_combos)
            self.assertEqual(len(guard_sha), 64)

            with self.assertRaisesRegex(ValueError, "留出组合组"):
                generate_deepseek_candidates(
                    sks,
                    output_dir=Path(tmpdir) / "out",
                    forbidden_combo_groups=holdout_combos,
                    transport=lambda *_: {},
                )

    def test_budget_and_token_caps_stop_cleanly_and_resume(self) -> None:
        """验证串行请求达到用量阈值后停止派发，并可断点续作。"""
        sks = generate_dev_skeletons(
            seed=42,
            samples_per_node=1,
            node_ids=("L1.dnd.toggle", "L1.ventilation.toggle", "L1.light.state_only"),
        )
        # 校验 max_budget 未配单价时拦截
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "input_price_per_1m"):
                generate_deepseek_candidates(
                    sks[:1],
                    output_dir=Path(tmpdir),
                    config=DeepSeekGenerationConfig(max_budget=1.0),
                    transport=lambda *_: {},
                )

        def fake_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
            user_content = payload["messages"][1]["content"]
            sid = next(sk.skeleton_id for sk in sks if sk.skeleton_id in user_content)
            texts = {
                sks[0].skeleton_id: "请开启免打扰模式。",
                sks[1].skeleton_id: "帮我打开新风换气。",
                sks[2].skeleton_id: "把卧室灯关掉。",
            }
            return {
                "choices": [{"message": {"content": json.dumps({"user_text": texts[sid]}, ensure_ascii=False)}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 100,
                },
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            # max_total_tokens=150，max_workers=1：第 1 条用完 150 token 后触顶停机，第 2/3 条跳过
            res1 = generate_deepseek_candidates(
                sks,
                output_dir=out_dir,
                config=DeepSeekGenerationConfig(
                    max_workers=1,
                    retry_backoff_seconds=0.0,
                    max_total_tokens=150,
                ),
                transport=fake_transport,
                sleep_fn=lambda _: None,
            )
            self.assertTrue(res1["stopped_by_budget_cap"])
            self.assertIn("max_total_tokens", res1["budget_stop_reason"])
            self.assertEqual(res1["completed_total"], 1)
            self.assertEqual(res1["skipped_due_to_budget_count"], 2)
            self.assertEqual(res1["failed_count"], 0)

            # 放宽 token 上限但设定极小 max_budget（1 条费用 = 100*10/1e6 + 50*20/1e6 = 0.002 CNY）
            # 累计第 2 条后费用达 0.004 >= max_budget=0.004，停机保留第 3 条
            res2 = generate_deepseek_candidates(
                sks,
                output_dir=out_dir,
                config=DeepSeekGenerationConfig(
                    max_workers=1,
                    retry_backoff_seconds=0.0,
                    input_price_per_1m=10.0,
                    output_price_per_1m=20.0,
                    max_budget=0.004,
                ),
                transport=fake_transport,
                sleep_fn=lambda _: None,
            )
            self.assertTrue(res2["stopped_by_budget_cap"])
            self.assertIn("max_budget", res2["budget_stop_reason"])
            self.assertEqual(res2["completed_total"], 2)
            self.assertEqual(res2["skipped_due_to_budget_count"], 1)

            # 第三次续作放开预算，完成第 3 条
            res3 = generate_deepseek_candidates(
                sks,
                output_dir=out_dir,
                config=DeepSeekGenerationConfig(
                    max_workers=1,
                    retry_backoff_seconds=0.0,
                    input_price_per_1m=10.0,
                    output_price_per_1m=20.0,
                    max_budget=1.0,
                ),
                transport=fake_transport,
                sleep_fn=lambda _: None,
            )
            self.assertFalse(res3["stopped_by_budget_cap"])
            self.assertEqual(res3["completed_total"], 3)
            self.assertEqual(res3["newly_generated"], 1)


if __name__ == "__main__":
    unittest.main()
