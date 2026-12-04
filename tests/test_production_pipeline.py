"""正式数据生产入口、离线手工分批外部命题与双阶段测试锁的验证测试（不生成正式数据集、不调用外部模型）。"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from data_engineering.deepseek_teacher import DeepSeekGenerationConfig, generate_deepseek_candidates
from data_engineering.models import SemanticSkeleton
from data_engineering.ohf_voice import generate_ohf_comparison
from data_engineering.production_pipeline import (
    DEFAULT_TEST_CATEGORY_QUOTAS,
    DEFAULT_TRAIN_CATEGORY_QUOTAS,
    DEFAULT_VAL_CATEGORY_QUOTAS,
    PROTOCOL_VERSION,
    BlindReviewDecision,
    ModelFreezeRecord,
    PrivateTestLockManifest,
    PublicLeakageGuardManifest,
    _HIGH_FREEDOM_NODE_IDS,
    _NearDupIndex,
    _audit_single_split,
    audit_split_isolation,
    build_and_lock_test_split,
    build_train_val_skeleton_plan,
    build_train_val_splits,
    compute_recommended_finite_node_caps,
    export_blind_review_sheet,
    export_next_proposition_batch,
    finalize_test_lock_after_blind_review,
    finalize_train_val_splits,
    find_near_duplicate_pairs,
    get_proposition_workspace_status,
    hash_normalized_text,
    import_proposition_batch,
    init_external_test_workspace,
    is_near_duplicate_pair,
    seal_external_test_workspace,
    skeleton_semantic_fingerprint,
    verify_lock_for_formal_evaluation,
    verify_manifest_trusted_hash,
)
from data_engineering.skeleton_generator import generate_dev_skeletons, generate_split_skeletons
from data_engineering.template_generator import generate_template_candidates

# 仅使用独立小规模开发配额验证完整流程（保证能容纳全部 84 个叶节点）
_DEV_TEST_QUOTAS = {
    "basic": 18,
    "nl_generalization": 14,
    "domain_composition": 22,
    "robustness": 30,
}
_DEV_TRAIN_QUOTAS = {
    "basic": 18,
    "nl_generalization": 14,
    "domain_composition": 22,
    "robustness": 30,
}
_DEV_VAL_QUOTAS = {
    "basic": 18,
    "nl_generalization": 14,
    "domain_composition": 22,
    "robustness": 30,
}
# 偶数小配额（共 24 条 = Astra 12 条 + Carbon 12 条），用于验证离线分批手工命题流程
_DEV_EXT_EVEN_QUOTAS = {
    "basic": 6,
    "nl_generalization": 6,
    "domain_composition": 6,
    "robustness": 6,
}


def _hex64(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _simulate_external_user_text(
    task_row: dict,
    plan_sk_map: dict[str, SemanticSkeleton],
    *,
    variant_salt: int = 0,
) -> str:
    """仅在测试中依据模板词面 + 唯一区分标记模拟外部人工命题输出，绝不调用真实 API。"""
    sk = plan_sk_map[task_row["skeleton_id"]]
    cands, gaps = generate_template_candidates(
        [sk], seed=900 + variant_salt, allow_formal_splits=True
    )
    if gaps or not cands:
        raise AssertionError(f"模拟文本构造失败：{gaps}")
    tag = "A线测试请" if task_row["proposition_source"] == "astra" else "C线补充麻烦"
    idx_hint = task_row["skeleton_id"].split("_")[-1]
    base = cands[0].user_text.rstrip("。")
    return f"【{tag}{idx_hint}】{base}。"


class TestProductionPipeline(unittest.TestCase):
    """验证 REV-03/04/05、离线小批量外部命题与候选锁->盲审->最终验收锁全链路。"""

    def test_test_first_workflow_holdout_isolation_and_public_guard_hides_secrets(self) -> None:
        """
        REV-05 + 测试集先行：
        1. test 写入 test_isolated/，train/val 写入 train_val/；
        2. train_val/ 下的 public_leakage_guard.json 与 train_val_manifest.json 不得暴露
           test_seed、test_skeleton_ids、test_text_hashes、语义指纹或测试原文；
        3. holdout_combo_groups 100% 留出在 test，0% 出现在 train/val。
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_bundle = build_and_lock_test_split(
                test_seed=101,
                nl_seed=42,
                category_quotas=_DEV_TEST_QUOTAS,
                pool_samples_per_node=8,
                source_mode="ohf_plus_template",
                output_dir=root,
            )
            lock_path = Path(test_bundle.written_files["test_lock_manifest"])
            sha_path = Path(test_bundle.written_files["test_lock_sha256"])
            self.assertEqual(lock_path.parent.name, "test_isolated")

            tv_bundle = build_train_val_splits(
                lock_path,
                trusted_lock_sha256=sha_path,
                train_seed=202,
                val_seed=303,
                nl_seed=42,
                train_quotas=_DEV_TRAIN_QUOTAS,
                val_quotas=_DEV_VAL_QUOTAS,
                pool_samples_per_node=10,
                source_mode="ohf_plus_template",
                output_dir=root,
            )
            self.assertTrue(tv_bundle.isolation_audit["passed"])
            self.assertEqual(tv_bundle.isolation_audit["high_freedom_semantic_overlap"], {
                "test_train": 0, "test_val": 0, "train_val": 0
            })
            self.assertGreater(tv_bundle.manifest["val"]["reserved_node_count"], 0)
            self.assertEqual(tv_bundle.isolation_audit["near_duplicate_pair_counts"], {
                "test_train": 0, "test_val": 0, "train_val": 0,
            })

            guard_path = Path(tv_bundle.written_files["public_leakage_guard"])
            tv_manifest_path = Path(tv_bundle.written_files["train_val_manifest"])
            self.assertEqual(guard_path.parent.name, "train_val")
            guard_raw = guard_path.read_text(encoding="utf-8")
            tv_manifest_raw = tv_manifest_path.read_text(encoding="utf-8")

            PublicLeakageGuardManifest.from_dict(json.loads(guard_raw))
            for forbidden_substr in (
                "test_seed",
                "test_skeleton_ids",
                "test_text_hashes",
                "test_semantic_fingerprints",
                test_bundle.manifest.manifest_sha256,
                test_bundle.manifest.candidates_sha256,
                test_bundle.skeletons[0].skeleton_id,
                test_bundle.candidates[0].user_text,
            ):
                self.assertNotIn(forbidden_substr, guard_raw)
                self.assertNotIn(forbidden_substr, tv_manifest_raw)

            holdout = set(test_bundle.manifest.holdout_combo_groups)
            self.assertTrue(holdout.issubset({sk.combo_group for sk in test_bundle.skeletons}))
            self.assertEqual(holdout & {sk.combo_group for sk in tv_bundle.train_skeletons}, set())
            self.assertEqual(holdout & {sk.combo_group for sk in tv_bundle.val_skeletons}, set())

    def test_teacher_skeleton_plan_reserves_validation_and_exports_only_public_records(self) -> None:
        """教师骨架入口须核验测试锁，预留验证题型并安全导出可重复的计划。"""
        test_bundle = build_and_lock_test_split(
            test_seed=101, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8,
        )
        options = {
            "train_seed": 202,
            "val_seed": 303,
            "train_quotas": _DEV_TRAIN_QUOTAS,
            "val_quotas": _DEV_VAL_QUOTAS,
            "pool_samples_per_node": 10,
        }
        with self.assertRaisesRegex(ValueError, "可信 SHA-256 不一致"):
            build_train_val_skeleton_plan(
                test_bundle.manifest, trusted_lock_sha256="0" * 64, **options,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_train_val_skeleton_plan(
                test_bundle.manifest, trusted_lock_sha256=test_bundle.manifest.manifest_sha256,
                output_dir=Path(tmpdir), **options,
            )
            self.assertTrue(plan.isolation_audit["passed"])
            self.assertEqual(plan.isolation_audit["reserved_val_node_count"], 84)
            self.assertEqual(Counter(sk.category for sk in plan.train_skeletons), _DEV_TRAIN_QUOTAS)
            self.assertEqual(Counter(sk.category for sk in plan.val_skeletons), _DEV_VAL_QUOTAS)
            self.assertEqual(len({sk.taxonomy_node_id for sk in plan.val_skeletons}), 84)
            self.assertEqual(plan.isolation_audit["high_freedom_semantic_overlap"], {
                "test_train": 0, "test_val": 0, "train_val": 0,
            })
            files = {name: Path(path) for name, path in plan.written_files.items()}
            self.assertEqual(set(files), {
                "train_skeletons", "val_skeletons", "public_leakage_guard", "train_val_plan_manifest",
            })
            self.assertTrue(all(path.parent.name == "train_val_plan" for path in files.values()))
            for split in ("train", "val"):
                lines = files[f"{split}_skeletons"].read_text(encoding="utf-8").splitlines()
                self.assertTrue(all(json.loads(line)["split"] == split for line in lines))
            exported = "".join(path.read_text(encoding="utf-8") for path in files.values())
            for private in (
                "test_seed", "test_skeleton_ids", "test_text_hashes",
                test_bundle.manifest.manifest_sha256, test_bundle.skeletons[0].skeleton_id,
                test_bundle.candidates[0].user_text,
            ):
                self.assertNotIn(private, exported)

            replay = build_train_val_skeleton_plan(
                test_bundle.manifest, trusted_lock_sha256=test_bundle.manifest.manifest_sha256,
                output_dir=Path(tmpdir), **options,
            )
            self.assertEqual(replay, plan)

    def test_external_test_plan_keeps_explicit_finite_node_cap_on_resume(self) -> None:
        """命题工作区尊重有限节点配额，恢复时拒绝改动已写入的配置。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            options = {"workspace_dir": root, "category_quotas": _DEV_EXT_EVEN_QUOTAS, "pool_samples_per_node": 6}
            initial = init_external_test_workspace(**options, finite_node_cap=1)
            plan_path = root / "test_isolated" / "proposition_workspace" / "shard_plan_private.json"
            plan_bytes = plan_path.read_bytes()
            finite_counts = Counter(
                row["taxonomy_node_id"] for row in json.loads(plan_bytes)["skeletons"]
                if row["taxonomy_node_id"] not in _HIGH_FREEDOM_NODE_IDS
            )
            self.assertTrue(finite_counts)
            self.assertEqual(max(finite_counts.values()), 1)
            self.assertEqual(init_external_test_workspace(**options), initial)
            with self.assertRaisesRegex(ValueError, "初始化参数"):
                init_external_test_workspace(**options, finite_node_cap=2)
            self.assertEqual(plan_path.read_bytes(), plan_bytes)

    def test_finalize_mixed_teacher_candidates_against_locked_test(self) -> None:
        """用模拟教师回复验证三源合并、隔离审计与不可覆盖导出。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_bundle = build_and_lock_test_split(
                test_seed=101, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8, output_dir=root,
            )
            plan = build_train_val_skeleton_plan(
                test_bundle.manifest, trusted_lock_sha256=test_bundle.manifest.manifest_sha256,
                train_seed=202, val_seed=303, train_quotas=_DEV_TRAIN_QUOTAS,
                val_quotas=_DEV_VAL_QUOTAS, pool_samples_per_node=10, output_dir=root,
            )
            skeletons = [*plan.train_skeletons, *plan.val_skeletons]
            teacher_skeletons = [plan.train_skeletons[0], plan.val_skeletons[0]]
            teacher_ids = {row.skeleton_id for row in teacher_skeletons}
            offline_skeletons = [row for row in skeletons if row.skeleton_id not in teacher_ids]
            template_candidates, gaps = generate_template_candidates(skeletons, allow_formal_splits=True)
            self.assertEqual(gaps, {})
            selected = {row.skeleton_id: row for row in template_candidates}
            ohf_candidate = next(
                row for row in generate_ohf_comparison(offline_skeletons, allow_formal_splits=True).with_ohf
                if row.data_source == "ohf_voice_derived"
            )
            selected[ohf_candidate.skeleton_id] = ohf_candidate

            def rehearsal_text(row):
                marker = hashlib.sha256(row.skeleton_id.encode("utf-8")).hexdigest()[:20]
                return f"演练编号{marker}，{row.user_text}"

            def mock_transport(url, headers, payload, timeout):
                prompt = payload["messages"][1]["content"]
                self.assertNotIn("canonical_reference", prompt)
                sid = next(sid for sid in teacher_ids if sid in prompt)
                return {
                    "choices": [{"message": {"content": json.dumps({"user_text": rehearsal_text(selected[sid])})}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }

            teacher_dir = root / "teacher"
            teacher_result = generate_deepseek_candidates(
                teacher_skeletons, output_dir=teacher_dir,
                config=DeepSeekGenerationConfig(max_workers=1), transport=mock_transport,
            )
            self.assertEqual(teacher_result["completed_total"], 2)
            teacher_path = teacher_dir / "deepseek_candidates.jsonl"
            offline_path = root / "offline_candidates.jsonl"
            offline_rows = [
                {**selected[sk.skeleton_id].to_dict(), "user_text": rehearsal_text(selected[sk.skeleton_id])}
                for sk in offline_skeletons
            ]

            def write_fixture(rows):
                offline_path.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
                )

            plan_dir = root / "train_val_plan"
            output = root / "export"
            test_candidates_path = Path(test_bundle.written_files["test_candidates"])
            options = {
                "trusted_lock_sha256": test_bundle.manifest.manifest_sha256,
                "skeleton_plan_dir": plan_dir,
                "candidate_paths": [teacher_path, offline_path],
                "isolated_test_candidates": test_candidates_path,
                "output_dir": output,
            }
            first = offline_rows[0]
            alternate_reference = next(
                row.canonical_reference for row in test_bundle.skeletons
                if row.canonical_reference != first["canonical_reference"]
            )
            invalid_inputs = [
                ("缺少 1 条", offline_rows[1:]),
                ("同一骨架收到多条候选", [*offline_rows, first]),
                ("候选 ID 重复", [first, {**offline_rows[1], "candidate_id": first["candidate_id"]}, *offline_rows[2:]]),
                ("无对应计划骨架", [{**first, "skeleton_id": "unknown"}, *offline_rows[1:]]),
                ("canonical_reference 与对应骨架不一致", [
                    {**first, "canonical_reference": alternate_reference}, *offline_rows[1:],
                ]),
                ("候选数据来源不在", [{**first, "data_source": "external_proposition_astra"}, *offline_rows[1:]]),
                ("test 与 train 存在", [
                    {**first, "user_text": f"请问，{test_bundle.candidates[0].user_text}"}, *offline_rows[1:],
                ]),
            ]
            for message, rows in invalid_inputs:
                with self.subTest(message=message):
                    write_fixture(rows)
                    with self.assertRaisesRegex(ValueError, message):
                        finalize_train_val_splits(test_bundle.manifest, **options)
                    self.assertFalse(output.exists())

            write_fixture(offline_rows)
            published = finalize_train_val_splits(test_bundle.manifest, **options)
            sources = Counter(row.data_source for row in [*published.train_candidates, *published.val_candidates])
            self.assertEqual(sources, {"deepseek_v4_1_flash": 2, "ohf_voice_derived": 1, "python_template": 165})
            self.assertEqual(published.isolation_audit["near_duplicate_pair_counts"], {
                "test_train": 0, "test_val": 0, "train_val": 0,
            })
            self.assertEqual(len(published.train_candidates), 84)
            self.assertEqual(len(published.val_candidates), 84)
            self.assertTrue(all(
                row.license["status"] == "pending_review"
                for row in [*published.train_candidates, *published.val_candidates]
                if row.data_source in {"deepseek_v4_1_flash", "ohf_voice_derived"}
            ))
            exported = {Path(file): Path(file).read_bytes() for file in published.written_files.values()}
            for private in ("test_seed", "test_skeleton_ids", test_bundle.manifest.manifest_sha256):
                self.assertTrue(all(private.encode("utf-8") not in content for content in exported.values()))
            write_fixture(reversed(offline_rows))
            replay = finalize_train_val_splits(test_bundle.manifest, **options)
            self.assertEqual(replay, published)
            write_fixture([{**first, "user_text": f"请帮我，{first['user_text']}"}, *offline_rows[1:]])
            with self.assertRaisesRegex(FileExistsError, "已有导出文件"):
                finalize_train_val_splits(test_bundle.manifest, **options)
            self.assertEqual({path: path.read_bytes() for path in exported}, exported)

            candidates_bytes = test_candidates_path.read_bytes()
            test_candidates_path.write_bytes(candidates_bytes + b"\n")
            with self.assertRaisesRegex(ValueError, "test_candidates.jsonl 的 SHA-256"):
                finalize_train_val_splits(test_bundle.manifest, **options)
            test_candidates_path.write_bytes(candidates_bytes)
            train_skeletons_path = plan_dir / "train_skeletons.jsonl"
            train_skeletons_path.write_bytes(train_skeletons_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "train_skeletons.jsonl 的 SHA-256"):
                finalize_train_val_splits(test_bundle.manifest, **options)

    def test_reproducibility_and_source_metadata_tracking(self) -> None:
        """相同种子输出逐字节与 SHA-256 一致，不同种子产生独立采样并完整追踪来源。"""
        t1 = build_and_lock_test_split(
            test_seed=701, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        t2 = build_and_lock_test_split(
            test_seed=701, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        t_other = build_and_lock_test_split(
            test_seed=709, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        self.assertEqual(t1.manifest.manifest_sha256, t2.manifest.manifest_sha256)
        self.assertEqual(t1.manifest.candidates_sha256, t2.manifest.candidates_sha256)
        self.assertNotEqual(t1.manifest.manifest_sha256, t_other.manifest.manifest_sha256)

        tv1 = build_train_val_splits(
            t1.manifest,
            trusted_lock_sha256=t1.manifest.manifest_sha256,
            isolated_test_candidates=t1.candidates,
            train_seed=702,
            val_seed=703,
            nl_seed=42,
            train_quotas=_DEV_TRAIN_QUOTAS,
            val_quotas=_DEV_VAL_QUOTAS,
            pool_samples_per_node=10,
        )
        tv2 = build_train_val_splits(
            t2.manifest,
            trusted_lock_sha256=t2.manifest.manifest_sha256,
            isolated_test_candidates=t2.candidates,
            train_seed=702,
            val_seed=703,
            nl_seed=42,
            train_quotas=_DEV_TRAIN_QUOTAS,
            val_quotas=_DEV_VAL_QUOTAS,
            pool_samples_per_node=10,
        )
        self.assertEqual(
            tv1.manifest["train"]["candidates_sha256"],
            tv2.manifest["train"]["candidates_sha256"],
        )
        self.assertEqual(
            tv1.manifest["val"]["candidates_sha256"],
            tv2.manifest["val"]["candidates_sha256"],
        )

    def test_rev03_forbids_seed_reuse_and_detects_cross_split_cloned_content(self) -> None:
        """
        REV-03 回归：
        1. 禁止 test / train / val 复用随机种子；
        2. 仅更改 skeleton_id 与 split='train' 克隆测试骨架，仍被无前缀语义指纹与
           重叠率检查拦截。
        """
        t = build_and_lock_test_split(
            test_seed=801, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        for bad_train, bad_val in ((801, 803), (802, 801), (802, 802)):
            with self.subTest(train_seed=bad_train, val_seed=bad_val):
                with self.assertRaisesRegex(ValueError, "不同"):
                    build_train_val_splits(
                        t.manifest,
                        trusted_lock_sha256=t.manifest.manifest_sha256,
                        train_seed=bad_train,
                        val_seed=bad_val,
                        train_quotas=_DEV_TRAIN_QUOTAS,
                        val_quotas=_DEV_VAL_QUOTAS,
                    )

        tv = build_train_val_splits(
            t.manifest,
            trusted_lock_sha256=t.manifest.manifest_sha256,
            isolated_test_candidates=t.candidates,
            train_seed=802,
            val_seed=803,
            nl_seed=42,
            train_quotas=_DEV_TRAIN_QUOTAS,
            val_quotas=_DEV_VAL_QUOTAS,
            pool_samples_per_node=10,
        )

        # 故障注入：用同种子重新生成 train 骨架（高自由度与低自由度原始意图 100% 相同）并配新词面
        cloned_pool = generate_split_skeletons(seed=801, split="train", samples_per_node=1)
        holdout = set(t.manifest.holdout_combo_groups)
        non_holdout_cloned = [sk for sk in cloned_pool if sk.combo_group not in holdout]
        cloned_cands, gaps = generate_template_candidates(
            non_holdout_cloned, seed=999, allow_formal_splits=True
        )
        self.assertEqual(gaps, {})
        one_cand_per_sk = []
        seen = set()
        for c in cloned_cands:
            if c.skeleton_id not in seen:
                seen.add(c.skeleton_id)
                one_cand_per_sk.append(replace(c, user_text=f"克隆表达{len(one_cand_per_sk)}：{c.user_text}"))

        res_cloned = audit_split_isolation(
            t.manifest,
            non_holdout_cloned,
            one_cand_per_sk,
            tv.val_skeletons,
            tv.val_candidates,
            trusted_lock_sha256=t.manifest.manifest_sha256,
            test_candidates=t.candidates,
        )
        self.assertFalse(res_cloned["passed"])
        self.assertGreater(res_cloned["high_freedom_semantic_overlap"]["test_train"], 0)
        self.assertTrue(any("高自由度叶节点原始意图语义重叠" in v for v in res_cloned["violations"]))

    def test_rev04_enforces_strict_one_to_one_bijection_and_unique_ids(self) -> None:
        """
        REV-04 回归：
        1. 重复第 1 条候选并删除最后 1 条候选（总数仍等于骨架数）必须触发 1:1 双射失败；
        2. 重复 skeleton_id、重复 candidate_id 与来源配额不匹配均须拦截。
        """
        t = build_and_lock_test_split(
            test_seed=911, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        # 复现知雨指出的故障注入：重复首条候选（仅改 candidate_id），删去末条，保持总数 56 不变
        dup_first = replace(t.candidates[0], candidate_id="cand_" + _hex64("dup_first"))
        skewed_cands = [t.candidates[0], dup_first, *t.candidates[1:-1]]
        self.assertEqual(len(skewed_cands), len(t.skeletons))
        with self.assertRaisesRegex(ValueError, "1:1 双射"):
            _audit_single_split(t.skeletons, skewed_cands, expected_split="test")

        # 重复 candidate_id
        same_cid = [t.candidates[0], t.candidates[0], *t.candidates[1:-1]]
        with self.assertRaisesRegex(ValueError, "重复 candidate_id"):
            _audit_single_split(t.skeletons, same_cid, expected_split="test")

        # 重复 skeleton_id
        dup_sks = [t.skeletons[0], t.skeletons[0], *t.skeletons[1:-1]]
        with self.assertRaisesRegex(ValueError, "重复 skeleton_id"):
            _audit_single_split(dup_sks, t.candidates, expected_split="test")

        # 来源配额不符
        with self.assertRaisesRegex(ValueError, "数据来源配额不符"):
            _audit_single_split(
                t.skeletons,
                t.candidates,
                expected_split="test",
                expected_source_quotas={"external_proposition_astra": 42, "external_proposition_carbon": 42},
            )

    def test_rev05_trusted_hash_verification_and_strict_manifest_schema(self) -> None:
        """
        REV-05 回归：
        1. 篡改清单后即使重算内部 manifest_sha256，与独立可信 trusted_sha256 比对时仍须拒绝；
        2. 拒绝 bool 伪装 int、错误协议版本、缺/多字段及长度/分布不一致。
        """
        t = build_and_lock_test_split(
            test_seed=921, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        trusted_sha = t.manifest.manifest_sha256

        # 篡改后同时重算内部 manifest_sha256
        recomputed = copy.deepcopy(t.manifest.to_dict())
        recomputed["test_seed"] = 999999
        body = {k: v for k, v in recomputed.items() if k != "manifest_sha256"}
        recomputed["manifest_sha256"] = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        # 单纯内部结构校验能通过，但依据独立可信摘要核验必须失败！
        PrivateTestLockManifest.from_dict(recomputed)
        with self.assertRaisesRegex(ValueError, "独立可信 SHA-256 不一致"):
            verify_manifest_trusted_hash(recomputed, trusted_sha)

        # 类型与字段边界检查
        for mut_fn in (
            lambda d: d.update({"test_seed": True}),
            lambda d: d.update({"protocol_version": "v0.1.0"}),
            lambda d: d.update({"extra_field": 1}),
            lambda d: d.update({"sample_count": 999}),
        ):
            bad = copy.deepcopy(t.manifest.to_dict())
            mut_fn(bad)
            with self.assertRaises(ValueError):
                PrivateTestLockManifest.from_dict(bad)

    def test_offline_small_batch_external_proposition_resume_and_seal(self) -> None:
        """
        验证离线手工小批量外部命题接入全流程（默认每批 10 条、500 条分片配额检查、
        小配额断点导出/导入/续作/统一封存及错片/遗漏/篡改真值/近似重复负向拦截）。
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # 1. 验证默认 1000 条正式配额 & 默认 batch_size=10 与 batch_size=25 可配置
            self.assertEqual(PROTOCOL_VERSION, "v0.3.0")
            self.assertEqual(sum(DEFAULT_TRAIN_CATEGORY_QUOTAS.values()), 10000)
            self.assertEqual(sum(DEFAULT_VAL_CATEGORY_QUOTAS.values()), 1000)
            self.assertEqual(sum(DEFAULT_TEST_CATEGORY_QUOTAS.values()), 1000)

            formal_ws = root / "formal_layout_check"
            formal_status = init_external_test_workspace(
                workspace_dir=formal_ws,
                test_seed=731099,
                category_quotas=DEFAULT_TEST_CATEGORY_QUOTAS,
            )
            self.assertEqual(formal_status["batch_size"], 10)
            self.assertEqual(formal_status["total_target"], 1000)
            for src in ("astra", "carbon"):
                self.assertEqual(formal_status["by_source"][src]["target"], 500)
                self.assertEqual(formal_status["by_source"][src]["batch_count"], 50)
                self.assertEqual(
                    formal_status["by_source"][src]["per_category_target"],
                    {"basic": 125, "nl_generalization": 125, "domain_composition": 125, "robustness": 125},
                )
            formal_ws_25 = root / "formal_layout_check_25"
            formal_status_25 = init_external_test_workspace(
                workspace_dir=formal_ws_25,
                test_seed=731099,
                category_quotas=DEFAULT_TEST_CATEGORY_QUOTAS,
                batch_size=25,
            )
            self.assertEqual(formal_status_25["batch_size"], 25)
            self.assertEqual(formal_status_25["by_source"]["astra"]["batch_count"], 20)
            self.assertEqual(formal_status_25["by_source"]["carbon"]["batch_count"], 20)
            first_export = export_next_proposition_batch(formal_ws, source="astra")
            self.assertIsNotNone(first_export)
            assert first_export is not None
            self.assertEqual(first_export["item_count"], 10)
            exported_lines = [
                json.loads(line)
                for line in Path(first_export["tasks_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(exported_lines), 10)
            self.assertTrue(all("canonical_reference" not in row for row in exported_lines))

            # 2. 用 24 条小规模开发配额（Astra 12 + Carbon 12，每批 4 条共 6 批）端到端验证导出/导入/断点续作/封存
            ws = root / "dev_batch_ws"
            st0 = init_external_test_workspace(
                workspace_dir=ws,
                test_seed=3001,
                category_quotas=_DEV_EXT_EVEN_QUOTAS,
                batch_size=4,
                pool_samples_per_node=5,
            )
            plan_sha = st0["trusted_plan_sha256"]
            plan_json = json.loads(
                (ws / "test_isolated" / "proposition_workspace" / "shard_plan_private.json").read_text(encoding="utf-8")
            )
            plan_sk_map = {
                item["skeleton_id"]: SemanticSkeleton.from_dict(item)
                for item in plan_json["skeletons"]
            }

            # 导出并先导入第 1 批 astra
            b_a1 = export_next_proposition_batch(ws, source="astra", trusted_plan_sha256=plan_sha)
            assert b_a1 is not None
            a1_rows = [
                json.loads(line)
                for line in Path(b_a1["tasks_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            valid_a1 = [
                {
                    "skeleton_id": r["skeleton_id"],
                    "proposition_source": "astra",
                    "user_text": _simulate_external_user_text(r, plan_sk_map),
                }
                for r in a1_rows
            ]

            # 负向校验 1：尚未全部导入时拒绝封存
            with self.assertRaisesRegex(ValueError, "未完成导入"):
                seal_external_test_workspace(ws, trusted_plan_sha256=plan_sha)

            # 负向校验 2：分片来源错配、缺条、篡改 canonical_reference、批内近似重复均原子回滚
            bad_wrong_src = [{**valid_a1[0], "proposition_source": "carbon"}, *valid_a1[1:]]
            with self.assertRaisesRegex(ValueError, "命题来源错配"):
                import_proposition_batch(ws, batch_id=b_a1["batch_id"], rows_or_path=bad_wrong_src)

            with self.assertRaisesRegex(ValueError, "条数不符"):
                import_proposition_batch(ws, batch_id=b_a1["batch_id"], rows_or_path=valid_a1[:-1])

            bad_override_ref = [
                {**valid_a1[0], "canonical_reference": {"status": "rejected", "actions": [], "reason": "irrelevant_request"}},
                *valid_a1[1:],
            ]
            with self.assertRaisesRegex(ValueError, "不得修改或覆盖规则引擎标准答案"):
                import_proposition_batch(ws, batch_id=b_a1["batch_id"], rows_or_path=bad_override_ref)

            near_dup_pair = [
                valid_a1[0],
                {**valid_a1[1], "user_text": f"请问，{valid_a1[0]['user_text']}"},
                *valid_a1[2:],
            ]
            with self.assertRaisesRegex(ValueError, "近似重复"):
                import_proposition_batch(ws, batch_id=b_a1["batch_id"], rows_or_path=near_dup_pair)

            # 确认失败后未写入任何脏数据
            self.assertEqual(
                get_proposition_workspace_status(ws, trusted_plan_sha256=plan_sha)["imported_total"], 0
            )

            # 正常导入第 1 批 astra
            st_after_a1 = import_proposition_batch(
                ws, batch_id=b_a1["batch_id"], rows_or_path=valid_a1, trusted_plan_sha256=plan_sha
            )
            self.assertEqual(st_after_a1["imported_total"], 4)
            self.assertEqual(st_after_a1["by_source"]["astra"]["next_pending_batch"], "astra_batch_002")

            # 模拟中断后恢复：重调 init_external_test_workspace 保持已导入进度且从下一未完成批次继续
            st_resumed = init_external_test_workspace(
                workspace_dir=ws,
                test_seed=3001,
                category_quotas=_DEV_EXT_EVEN_QUOTAS,
                batch_size=4,
                pool_samples_per_node=5,
            )
            self.assertEqual(st_resumed["imported_total"], 4)
            self.assertEqual(st_resumed["by_source"]["astra"]["next_pending_batch"], "astra_batch_002")

            # 导入跨批次重复文本应被拦截
            b_c1 = export_next_proposition_batch(ws, source="carbon", trusted_plan_sha256=plan_sha)
            assert b_c1 is not None
            c1_rows = [
                json.loads(line)
                for line in Path(b_c1["tasks_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            valid_c1 = [
                {
                    "skeleton_id": r["skeleton_id"],
                    "proposition_source": "carbon",
                    "user_text": _simulate_external_user_text(r, plan_sk_map, variant_salt=1),
                }
                for r in c1_rows
            ]
            cross_dup = [{**valid_c1[0], "user_text": valid_a1[0]["user_text"]}, *valid_c1[1:]]
            with self.assertRaisesRegex(ValueError, "与已导入批次存在重复或近似重复"):
                import_proposition_batch(ws, batch_id=b_c1["batch_id"], rows_or_path=cross_dup)

            # 完成剩余所有批次导出与导入
            import_proposition_batch(
                ws, batch_id=b_c1["batch_id"], rows_or_path=valid_c1, trusted_plan_sha256=plan_sha
            )
            for src in ("astra", "carbon"):
                while True:
                    nxt = export_next_proposition_batch(ws, source=src, trusted_plan_sha256=plan_sha)
                    if nxt is None:
                        break
                    t_rows = [
                        json.loads(line)
                        for line in Path(nxt["tasks_path"]).read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    import_rows = [
                        {
                            "skeleton_id": r["skeleton_id"],
                            "proposition_source": src,
                            "user_text": _simulate_external_user_text(r, plan_sk_map, variant_salt=2),
                        }
                        for r in t_rows
                    ]
                    import_proposition_batch(
                        ws, batch_id=nxt["batch_id"], rows_or_path=import_rows, trusted_plan_sha256=plan_sha
                    )

            sealed = seal_external_test_workspace(ws, trusted_plan_sha256=plan_sha)
            self.assertEqual(sealed.manifest.lock_stage, "candidate")
            self.assertEqual(sealed.manifest.review_origin, "unreviewed_candidate")
            self.assertFalse(sealed.manifest.formal_evaluation_eligible)
            self.assertEqual(
                sealed.manifest.source_distribution,
                {"external_proposition_astra": 12, "external_proposition_carbon": 12},
            )

            # 已封存批次不得替换题面，重复封存须保持原有记录。
            private_dir = ws / "test_isolated" / "proposition_workspace"
            accepted_path = private_dir / "accepted_propositions.jsonl"
            progress_path = private_dir / "progress.json"
            before_records = (accepted_path.read_bytes(), progress_path.read_bytes())
            sealed_bytes = {Path(path): Path(path).read_bytes() for path in sealed.written_files.values()}
            updated_rows = [
                {**valid_a1[0], "user_text": f"麻烦协助，{valid_a1[0]['user_text']}"},
                *valid_a1[1:],
            ]
            with self.assertRaisesRegex(ValueError, "候选测试集已封存"):
                import_proposition_batch(
                    ws, batch_id=b_a1["batch_id"], rows_or_path=updated_rows, trusted_plan_sha256=plan_sha
                )
            self.assertEqual((accepted_path.read_bytes(), progress_path.read_bytes()), before_records)
            self.assertEqual(seal_external_test_workspace(ws, trusted_plan_sha256=plan_sha).manifest, sealed.manifest)

            # 即使已导入记录被绕过入口改写，封存流程也拒绝替换原有证据。
            modified = [json.loads(line) for line in before_records[0].splitlines()]
            for record in modified:
                if record["skeleton_id"] == updated_rows[0]["skeleton_id"]:
                    record["user_text"] = updated_rows[0]["user_text"]
                    break
            accepted_path.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in modified),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "封存文件.*拒绝覆盖"):
                seal_external_test_workspace(ws, trusted_plan_sha256=plan_sha)
            self.assertEqual({path: path.read_bytes() for path in sealed_bytes}, sealed_bytes)

    def test_candidate_to_freeze_blind_review_and_final_lock_lifecycle(self) -> None:
        """
        验证 PROTOCOL §9.2 & §9.3：
        1. candidate 锁可解锁 train/val，但不能直接通过 formal 评估门禁；
        2. 模型冻结后盲审表严格隐藏命题来源（data_source / license / seed）；
        3. 支持 approve / revise_text / 配额保持型 replace 并重跑隔离与近似重复审计；
        4. simulated_dev 模拟盲审默认被正式评估门禁拒绝，绝不冒充 formal_human 真实人工验收。
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cand_bundle = build_and_lock_test_split(
                test_seed=511,
                nl_seed=42,
                category_quotas=_DEV_TEST_QUOTAS,
                pool_samples_per_node=8,
                output_dir=root,
            )
            cand_sha = cand_bundle.manifest.manifest_sha256

            # candidate 阶段禁止用于最终评估
            with self.assertRaisesRegex(ValueError, "final_accepted"):
                verify_lock_for_formal_evaluation(cand_bundle.manifest, trusted_lock_sha256=cand_sha)

            # candidate 锁可在模型特化前解锁 train/val
            tv_bundle = build_train_val_splits(
                Path(cand_bundle.written_files["test_lock_manifest"]),
                trusted_lock_sha256=Path(cand_bundle.written_files["test_lock_sha256"]),
                train_seed=512,
                val_seed=513,
                nl_seed=42,
                train_quotas=_DEV_TRAIN_QUOTAS,
                val_quotas=_DEV_VAL_QUOTAS,
                pool_samples_per_node=10,
                output_dir=root,
            )

            sim_freeze = ModelFreezeRecord(
                freeze_mode="simulated_dev",
                group_a_sha256=_hex64("sim_a"),
                group_b_sha256=_hex64("sim_b"),
                baseline_config_sha256=_hex64("sim_base"),
                scorer_sha256=_hex64("scorer_locked"),
            )
            blind_sheet = export_blind_review_sheet(
                cand_bundle.skeletons,
                cand_bundle.candidates,
                cand_bundle.manifest,
                trusted_candidate_lock_sha256=cand_sha,
                model_freeze=sim_freeze,
            )
            self.assertEqual(len(blind_sheet), len(cand_bundle.candidates))
            for item in blind_sheet:
                self.assertNotIn("data_source", item)
                self.assertNotIn("license", item)
                self.assertNotIn("seed", item)

            # 找一条非 holdout 的 basic 测试样本演示 revise_text 与配额内 replace
            holdout_set = set(cand_bundle.manifest.holdout_combo_groups)
            revise_target = next(sk for sk in cand_bundle.skeletons if sk.category == "nl_generalization")
            replace_target = next(
                sk
                for sk in cand_bundle.skeletons
                if sk.category == "basic" and sk.combo_group not in holdout_set
            )
            # 构造同类别无重复替换骨架
            alt_pool = generate_split_skeletons(seed=955, split="test", samples_per_node=3)
            replacement_sk = next(
                sk
                for sk in alt_pool
                if sk.taxonomy_node_id == replace_target.taxonomy_node_id
                and skeleton_semantic_fingerprint(sk) != skeleton_semantic_fingerprint(replace_target)
            )
            replacement_cands, _ = generate_template_candidates(
                [replacement_sk], seed=77, allow_formal_splits=True
            )
            replacement_text = f"复核替换样本：{replacement_cands[0].user_text}"

            def _build_decisions(revised_text: str, rep_text: str) -> list[BlindReviewDecision]:
                out = []
                for sk in cand_bundle.skeletons:
                    if sk.skeleton_id == revise_target.skeleton_id:
                        out.append(
                            BlindReviewDecision(
                                skeleton_id=sk.skeleton_id,
                                action="revise_text",
                                reviewer_id="human_reviewer_dev",
                                reason="消除口语歧义并保持原真值不变",
                                revised_user_text=revised_text,
                            )
                        )
                    elif sk.skeleton_id == replace_target.skeleton_id:
                        out.append(
                            BlindReviewDecision(
                                skeleton_id=sk.skeleton_id,
                                action="replace",
                                reviewer_id="human_reviewer_dev",
                                reason="原样本表述生硬，按类别配额替换为同节点独立样本",
                                replacement_skeleton=replacement_sk,
                                replacement_user_text=rep_text,
                            )
                        )
                    else:
                        out.append(
                            BlindReviewDecision(
                                skeleton_id=sk.skeleton_id,
                                action="approve",
                                reviewer_id="human_reviewer_dev",
                            )
                        )
                return out

            revised_ok = f"盲审修订表达：{cand_bundle.candidates[cand_bundle.skeletons.index(revise_target)].user_text}"

            # 负向校验 A：simulated_dev 冻结不可伪装签发 formal_human 终审锁
            with self.assertRaisesRegex(ValueError, "formal 冻结"):
                finalize_test_lock_after_blind_review(
                    candidate_skeletons=cand_bundle.skeletons,
                    candidate_records=cand_bundle.candidates,
                    candidate_lock=cand_bundle.manifest,
                    trusted_candidate_lock_sha256=cand_sha,
                    model_freeze=sim_freeze,
                    decisions=_build_decisions(revised_ok, replacement_text),
                    review_mode="formal_human",
                )

            # 负向校验 B：修订后的文本若与训练集近似重复，盲审重审计必须拦截！
            leaking_edit_text = f"请问，{tv_bundle.train_candidates[0].user_text}"
            with self.assertRaisesRegex(ValueError, "跨切分隔离审计失败"):
                finalize_test_lock_after_blind_review(
                    candidate_skeletons=cand_bundle.skeletons,
                    candidate_records=cand_bundle.candidates,
                    candidate_lock=cand_bundle.manifest,
                    trusted_candidate_lock_sha256=cand_sha,
                    model_freeze=sim_freeze,
                    decisions=_build_decisions(leaking_edit_text, replacement_text),
                    review_mode="simulated_dev",
                    train_skeletons=tv_bundle.train_skeletons,
                    train_candidates=tv_bundle.train_candidates,
                    val_skeletons=tv_bundle.val_skeletons,
                    val_candidates=tv_bundle.val_candidates,
                )

            # 负向校验 C：替换破坏类别配额必须拦截
            wrong_cat_rep = next(sk for sk in alt_pool if sk.category == "robustness")
            bad_cat_decisions = _build_decisions(revised_ok, replacement_text)
            for idx, dec in enumerate(bad_cat_decisions):
                if dec.action == "replace":
                    bad_cat_decisions[idx] = replace(dec, replacement_skeleton=wrong_cat_rep)
            with self.assertRaisesRegex(ValueError, "分层配额保持约束"):
                finalize_test_lock_after_blind_review(
                    candidate_skeletons=cand_bundle.skeletons,
                    candidate_records=cand_bundle.candidates,
                    candidate_lock=cand_bundle.manifest,
                    trusted_candidate_lock_sha256=cand_sha,
                    model_freeze=sim_freeze,
                    decisions=bad_cat_decisions,
                    review_mode="simulated_dev",
                )

            # 正常模拟开发验收流程签发最终测试锁
            sim_final = finalize_test_lock_after_blind_review(
                candidate_skeletons=cand_bundle.skeletons,
                candidate_records=cand_bundle.candidates,
                candidate_lock=cand_bundle.manifest,
                trusted_candidate_lock_sha256=cand_sha,
                model_freeze=sim_freeze,
                decisions=_build_decisions(revised_ok, replacement_text),
                review_mode="simulated_dev",
                train_skeletons=tv_bundle.train_skeletons,
                train_candidates=tv_bundle.train_candidates,
                val_skeletons=tv_bundle.val_skeletons,
                val_candidates=tv_bundle.val_candidates,
                output_dir=root,
            )
            self.assertEqual(sim_final.manifest.lock_stage, "final_accepted")
            self.assertEqual(sim_final.manifest.review_origin, "simulated_dev")
            self.assertFalse(sim_final.manifest.formal_evaluation_eligible)
            self.assertEqual(sim_final.manifest.parent_candidate_lock_sha256, cand_sha)
            self.assertTrue(
                all(c.review_meta["human_reviewed"] is False for c in sim_final.candidates)
            )

            # simulated_dev 锁默认被正式评估门禁拒绝（不得冒充真实人工验收）
            with self.assertRaisesRegex(ValueError, "拒绝非真实人工验收"):
                verify_lock_for_formal_evaluation(
                    sim_final.manifest,
                    trusted_lock_sha256=sim_final.manifest.manifest_sha256,
                )
            verify_lock_for_formal_evaluation(
                sim_final.manifest,
                trusted_lock_sha256=sim_final.manifest.manifest_sha256,
                allow_simulated_dev=True,
            )

            # 仅当 freeze_mode="formal" 且 review_mode="formal_human" 时才允许正式评估
            formal_freeze = replace(sim_freeze, freeze_mode="formal")
            formal_final = finalize_test_lock_after_blind_review(
                candidate_skeletons=cand_bundle.skeletons,
                candidate_records=cand_bundle.candidates,
                candidate_lock=cand_bundle.manifest,
                trusted_candidate_lock_sha256=cand_sha,
                model_freeze=formal_freeze,
                decisions=_build_decisions(revised_ok, replacement_text),
                review_mode="formal_human",
                train_skeletons=tv_bundle.train_skeletons,
                train_candidates=tv_bundle.train_candidates,
                val_skeletons=tv_bundle.val_skeletons,
                val_candidates=tv_bundle.val_candidates,
            )
            self.assertTrue(formal_final.manifest.formal_evaluation_eligible)
            self.assertTrue(
                all(c.review_meta["human_reviewed"] is True for c in formal_final.candidates)
            )
            verify_lock_for_formal_evaluation(
                formal_final.manifest,
                trusted_lock_sha256=formal_final.manifest.manifest_sha256,
            )

    def test_mvp_entrypoints_still_reject_formal_splits_by_default(self) -> None:
        """确认原开发入口默认仍严格拒绝正式切分，且近似重复检测对礼貌修饰生效。"""
        with self.assertRaises(ValueError):
            generate_dev_skeletons(seed=42, split="test")
        t = build_and_lock_test_split(
            test_seed=401, nl_seed=42, category_quotas=_DEV_TEST_QUOTAS, pool_samples_per_node=8
        )
        with self.assertRaisesRegex(ValueError, "dev_mvp"):
            generate_template_candidates(t.skeletons[:1])

        dup_ok, dup_reason = is_near_duplicate_pair(
            "请帮我把客厅的灯打开一下！",
            {"status": "success", "actions": [], "reason": None},
            "把客厅灯打开。",
            {"status": "success", "actions": [], "reason": None},
        )
        self.assertTrue(dup_ok)
        self.assertEqual(dup_reason, "surface_core_equivalent")

    def test_finite_node_caps_and_lossless_near_dup_index_equivalence(self) -> None:
        """验证有限状态节点上限计算及无损 2/3-gram 倒排加速与暴力两两比对严格等价。"""
        caps = compute_recommended_finite_node_caps(DEFAULT_TRAIN_CATEGORY_QUOTAS)
        self.assertIn("L1.dnd.toggle", caps)
        self.assertNotIn("L2.combo.two_device_cross_domain", caps)
        self.assertGreater(caps["L1.dnd.toggle"], 0)

        sks = generate_dev_skeletons(seed=777, samples_per_node=2)[:90]
        cands, gaps = generate_template_candidates(sks, seed=777)
        self.assertEqual(gaps, {})
        # 添加长句近似复制边角样例（len >= 18，单字符编辑，不同标准答案）
        long_a = replace(
            cands[0],
            candidate_id="cand_long_a",
            user_text="麻烦把书房空调温度设到二十四度顺便关上窗帘好吗。",
            canonical_reference={"status": "success", "actions": [{"action": "set_dnd", "parameters": {"state": True}}], "reason": None},
        )
        long_b = replace(
            cands[1],
            candidate_id="cand_long_b",
            user_text="麻烦把书房空调温度设到二十五度顺便关上窗帘好吗。",
            canonical_reference={"status": "success", "actions": [{"action": "set_dnd", "parameters": {"state": False}}], "reason": None},
        )
        sample_cands = [*cands[:80], long_a, long_b]

        idx = _NearDupIndex(threshold=0.82)
        kept_fast = []
        for cand in sample_cands:
            is_d_fast, _, _ = idx.matches(cand)
            is_d_bf = any(
                is_near_duplicate_pair(
                    cand.user_text, cand.canonical_reference, k.user_text, k.canonical_reference, threshold=0.82
                )[0]
                for k in kept_fast
            )
            self.assertEqual(is_d_fast, is_d_bf, msg=f"单集比对差异：{cand.user_text}")
            if not is_d_fast:
                idx.add(cand)
                kept_fast.append(cand)
        self.assertNotIn(long_b, kept_fast)

        half = len(sample_cands) // 2
        hits_fast = {(p["candidate_id_a"], p["candidate_id_b"]) for p in find_near_duplicate_pairs(sample_cands[:half], sample_cands[half:], threshold=0.82)}
        hits_bf = {
            (a.candidate_id, b.candidate_id)
            for a in sample_cands[:half]
            for b in sample_cands[half:]
            if is_near_duplicate_pair(a.user_text, a.canonical_reference, b.user_text, b.canonical_reference, threshold=0.82)[0]
        }
        self.assertEqual(hits_fast, hits_bf)

    def test_near_dup_reference_buckets_preserve_numeric_equality(self) -> None:
        """同一个温度用整数或小数写法时，各去重入口应一致。"""
        skeleton = generate_dev_skeletons(seed=777, samples_per_node=1)[0]
        candidates, _ = generate_template_candidates([skeleton], seed=777)
        parameters = {"room": "living_room", "temperature": 24}
        action = {"action": "set_climate", "parameters": parameters}
        reference = {"status": "success", "actions": [action], "reason": None}
        first = replace(
            candidates[0],
            candidate_id="cand_integer",
            user_text="把客厅温度设为二十四度",
            canonical_reference=reference,
        )
        second = replace(
            first,
            candidate_id="cand_decimal",
            user_text="把客厅温度调为二十四度",
            canonical_reference={
                **reference,
                "actions": [{**action, "parameters": {**parameters, "temperature": 24.0}}],
            },
        )
        self.assertTrue(is_near_duplicate_pair(
            first.user_text, first.canonical_reference, second.user_text, second.canonical_reference,
        )[0])
        index = _NearDupIndex()
        index.add(first)
        self.assertEqual(index.matches(second)[2], first)
        comparisons = (find_near_duplicate_pairs([first, second]), find_near_duplicate_pairs([first], [second]))
        for pairs in comparisons:
            self.assertEqual(
                [(pair["candidate_id_a"], pair["candidate_id_b"]) for pair in pairs],
                [(first.candidate_id, second.candidate_id)],
            )


if __name__ == "__main__":
    unittest.main()
