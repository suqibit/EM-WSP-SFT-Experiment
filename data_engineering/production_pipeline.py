"""
正式数据生产入口、离线分批外部命题工作流与双阶段测试锁机制（遵循 PROTOCOL.md v0.3.0 §6–§9）。

核心机制（最小必要实现）：
1. 测试集先行：先生成并封存独立候选卷，再基于独立保存的可信哈希构建训练与验证集。
   本次最终验收按 §9.3 的修订沿用经程序检查及独立模型审核的原卷，全体模型冻结后统一评估。
2. REV-03（防种子复用与内容/结构指纹去重）：严禁 test / train / val 复用随机种子；
   增加不依赖 split 前缀的语义指纹 `skeleton_semantic_fingerprint`、文本核心归约与
   近似重复检测 `is_near_duplicate_pair` / `find_near_duplicate_pairs`，区分有限状态节点的
   合理同分布类别重叠与直接重复/高自由度骨架抄袭。
3. REV-04（严密一对一双射与来源配额校验）：强制校验骨架与候选数量一致、ID 各自唯一、
   `skeleton_id` 严格 1:1 双射、组内零重复/零近似重复、来源总配额及各来源分层配额一致。
4. REV-05（双层清单隔离与外部可信哈希核验）：
   - `PrivateTestLockManifest`（仅存放于独立隔离目录 `test_isolated/`）保存完整私有审计清单；
   - `PublicLeakageGuardManifest`（仅写入 `train_val/public_leakage_guard.json`）仅向训练/验证
     环境暴露最小非敏感信息（协议版本、切分名、锁定阶段、样本数、组合留出组与自身摘要），
     绝不向 A/B 操作者暴露 `test_seed`、`nl_seed`、`test_skeleton_ids`、`test_text_hashes`
     或语义指纹等可辅助重建测试答案的信息。
   - 清单内嵌 `manifest_sha256` 仅作为内部结构校验和，不构成防篡改或访问控制；外部版本与
     完整性核验必须通过 `verify_manifest_trusted_hash()` 与独立保存的可信摘要（`.sha256`）比对。
5. 离线手工小批量外部命题接入（默认每批 10 条，支持配置为 25 条，断点续作，不调用 API 或自动化浏览器）：
   - 1000 条正式测试骨架按四类配额各半划分（Astra 500 条：`125/125/125/125`，Carbon 500 条：`125/125/125/125`），
     导出的每批任务文件不含 `canonical_reference`，仅由外部模型产出 `user_text`；
   - 导入时严格绑定规则引擎真值，校验分片归属、批次骨架 ID 一一对应、来源与遗漏/重复/近似重复；
   - 全部批次导入完成后统一审计并封存为候选测试锁。
6. 既有逐题人工盲审及模拟路径保留供追溯，独立模型审核原样定卷使用单独的来源标记：
   - 仅支持盲审剥离 `data_source` / `license` / `seed`；替换样本严格保持类别配额、来源配额与
     `holdout_combo_groups` 覆盖不变；编辑/替换后强制重跑契约、语义覆盖、组内/跨切分近似重复及
     `evaluator` 严格审计；
   - 开发阶段允许使用 `simulated_dev` 模拟冻结与模拟盲审，但显式标记 `review_origin="simulated_dev"`、
     `formal_evaluation_eligible=False` 与 `human_reviewed=False`，默认被正式评估门禁拒绝，
     不得冒充真实人工验收。
"""

from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Mapping, Sequence

from evaluator import evaluate_batch

from data_engineering.candidate_models import (
    CorpusCandidate,
    default_candidate_review_meta,
    validate_candidate_contract,
)
from data_engineering.models import (
    VALID_CATEGORIES,
    SemanticSkeleton,
    validate_skeleton_contract,
)
from data_engineering.skeleton_generator import (
    audit_taxonomy_semantic_coverage,
    generate_split_skeletons,
)
from data_engineering.taxonomy import CAPABILITY_TAXONOMY, get_taxonomy_map
from data_engineering.template_generator import generate_template_candidates

PROTOCOL_VERSION = "v0.3.0"

# PROTOCOL.md v0.3.0 §6 & §8.2 正式规模配额（四类均衡各占 25%，仅作默认配置定义）
DEFAULT_TEST_CATEGORY_QUOTAS: dict[str, int] = {
    "basic": 250,
    "nl_generalization": 250,
    "domain_composition": 250,
    "robustness": 250,
}
DEFAULT_TRAIN_CATEGORY_QUOTAS: dict[str, int] = {
    "basic": 2500,
    "nl_generalization": 2500,
    "domain_composition": 2500,
    "robustness": 2500,
}
DEFAULT_VAL_CATEGORY_QUOTAS: dict[str, int] = {
    "basic": 250,
    "nl_generalization": 250,
    "domain_composition": 250,
    "robustness": 250,
}
_DEFAULT_SKELETON_POOL_PER_NODE = 400

PROPOSITION_SOURCES: tuple[str, ...] = ("astra", "carbon")
EXTERNAL_SOURCE_BY_SHARD: dict[str, str] = {
    "astra": "external_proposition_astra",
    "carbon": "external_proposition_carbon",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PUNCT_AND_SPACE_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()【】\[\]]+")
_LEADING_POLITE_RE = re.compile(r"^(?:你好|您好|请问|麻烦你|麻烦|帮我|帮忙|请)+")
_TRAILING_PARTICLE_RE = re.compile(r"(?:一下|吧|呀|呢|啊|啦)+$")
_ROOM_DE_DEVICE_RE = re.compile(r"(?<=[室厅房厨间台])的(?=[灯空窗电])")

_HOLDOUT_NODE_IDS: frozenset[str] = frozenset(
    node.node_id for node in CAPABILITY_TAXONOMY if node.holdout_eligible
)
_SUPPORTED_SOURCE_MODES: tuple[str, ...] = ("python_template", "ohf_plus_template")
_TRAIN_VAL_DATA_SOURCES = frozenset({"python_template", "ohf_voice_derived", "deepseek_v4_1_flash"})

# 实测 84 节点 × 400 样本下独立 raw_intent 基数 >= 50 的 30 个高自由度叶节点（跨切分严禁相同 raw_intent）；
# 其余 54 个为有限/有界状态节点（1..39 独立 raw_intent），同分布下原始意图合理重叠，但表面文本及近似重复仍严禁跨切分泄漏。
_HIGH_FREEDOM_NODE_IDS: frozenset[str] = frozenset(
    {
        # basic (7)
        "L1.light.brightness_standard",
        "L1.format.chinese_numeral_units",
        "L1.light.color_temp",
        "L1.media.control_and_volume",
        "L1.cover.state_and_position",
        "L1.climate.fan_mode_and_dry",
        "L1.climate.mode_and_temp",
        # nl_generalization (9)
        "L2.self_corr.retract_invalid_param",
        "L2.self_corr.param_fix_valid",
        "L2.nl.split_same_device_attrs",
        "L2.nl.split_new_device_attrs",
        "L2.self_corr.cross_interface_switch",
        "L2.nl.similar_api_disambig",
        "L2.nl.polite_with_control",
        "L2.self_corr.partial_retract_clause",
        "L2.self_corr.retract_unsupported_target",
        # domain_composition (9)
        "L2.combo.three_device_cross_domain",
        "L2.combo.four_device_complex",
        "L2.combo.two_device_cross_domain",
        "L2.combo.query_plus_control",
        "L2.combo.same_domain_multi_room",
        "L2.scene.r02a_override_light_bright_replace",
        "L2.combo.duplicate_merge",
        "L2.scene.r02a_override_cover_or_color",
        "L2.scene.r02a_override_value",
        # robustness (5)
        "L3.reject.conflict_cross_attr",
        "L3.reject.conflict_new_cross_attr",
        "L3.reject.mixed_valid_and_unsupported_task",
        "L3.reject.mixed_valid_and_unsupported_device",
        "L3.reject.invalid_out_of_range_or_enum",
    }
)


def compute_recommended_finite_node_caps(
    category_quotas: Mapping[str, int],
    *,
    finite_max_per_node: int | None = None,
) -> dict[str, int]:
    """为有限状态叶节点计算按类别配额比例的采样上限，避免极小枚举空间节点挤占配额或推高跨切分语义重叠率。"""
    nodes_by_cat: dict[str, list[Any]] = defaultdict(list)
    for node in CAPABILITY_TAXONOMY:
        nodes_by_cat[node.category].append(node)

    caps: dict[str, int] = {}
    for cat, q in category_quotas.items():
        nodes = nodes_by_cat.get(cat, [])
        if not nodes:
            continue
        hf_nodes = [n for n in nodes if n.node_id in _HIGH_FREEDOM_NODE_IDS]
        fin_nodes = [n for n in nodes if n.node_id not in _HIGH_FREEDOM_NODE_IDS]
        if not fin_nodes:
            continue
        avg_per_node = max(1, q // len(nodes))
        cap = finite_max_per_node if finite_max_per_node is not None else avg_per_node
        if not hf_nodes:
            cap = max(cap, (q + len(fin_nodes) - 1) // len(fin_nodes))
        for n in fin_nodes:
            caps[n.node_id] = max(1, cap)
    return caps

_LOCK_STAGES: tuple[str, ...] = ("candidate", "final_accepted")
_REVIEW_ORIGINS: tuple[str, ...] = ("unreviewed_candidate", "simulated_dev", "formal_human", "independent_model_review")
_FREEZE_MODES: tuple[str, ...] = ("simulated_dev", "formal")


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _serialize_records_jsonl(records: Sequence[Mapping[str, Any]]) -> bytes:
    """确定性序列化记录列表为 UTF-8 JSONL 字节串。"""
    lines = [json.dumps(item, ensure_ascii=False, allow_nan=False) for item in records]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _read_trusted_hash(trusted_sha256: str | Path) -> str:
    if isinstance(trusted_sha256, Path):
        raw = trusted_sha256.read_text(encoding="utf-8").strip()
        token = raw.split()[0] if raw else ""
    elif isinstance(trusted_sha256, str):
        token = trusted_sha256.strip()
    else:
        raise ValueError(f"trusted_sha256 必须为 64 位十六进制字符串或路径，收到 {type(trusted_sha256)!r}")
    if not _is_sha256_hex(token):
        raise ValueError(f"trusted_sha256 格式非法：{token!r}")
    return token


def _validate_category_quotas(quotas: Mapping[str, int], split_name: str) -> dict[str, int]:
    if not isinstance(quotas, Mapping) or set(quotas.keys()) != set(VALID_CATEGORIES):
        raise ValueError(
            f"{split_name} 配额键必须恰好覆盖 {VALID_CATEGORIES}，收到 {sorted(quotas.keys()) if isinstance(quotas, Mapping) else type(quotas)!r}"
        )
    cleaned: dict[str, int] = {}
    for cat in VALID_CATEGORIES:
        val = quotas[cat]
        if type(val) is not int or val < 1:
            raise ValueError(f"{split_name} 类别 {cat!r} 配额必须为正整数，收到 {val!r}")
        cleaned[cat] = val
    return cleaned


def _validate_int_dist(dist: Any, name: str, *, positive_only: bool = True) -> dict[str, int]:
    if not isinstance(dist, Mapping) or not dist:
        raise ValueError(f"{name} 必须为非空字典")
    out: dict[str, int] = {}
    for k, v in dist.items():
        if not _is_non_empty_str(k) or type(v) is not int:
            raise ValueError(f"{name} 包含非法键值 ({k!r}, {v!r})")
        if positive_only and v <= 0:
            raise ValueError(f"{name}[{k!r}] 必须为正整数，收到 {v}")
        if not positive_only and v < 0:
            raise ValueError(f"{name}[{k!r}] 不能为负数，收到 {v}")
        out[str(k)] = v
    return out


# ---------------------------------------------------------------------------
# 文本规范化、近似重复检测与不依赖 split 前缀的骨架语义指纹（REV-03 & PROTOCOL §9.2）
# ---------------------------------------------------------------------------

def normalize_text_for_dedup(text: str) -> str:
    """标准化中文句面文本（去空白与常见标点并小写），用于跨切分重复检测。"""
    return _PUNCT_AND_SPACE_RE.sub("", text.strip().lower())


def normalize_text_surface_core(text: str) -> str:
    """提取去除常见礼貌前缀、句尾语气助词及「房间+的+设备」可省助词的句面核心。"""
    norm = normalize_text_for_dedup(text)
    norm = _LEADING_POLITE_RE.sub("", norm)
    norm = _TRAILING_PARTICLE_RE.sub("", norm)
    norm = _ROOM_DE_DEVICE_RE.sub("", norm)
    return norm


def hash_normalized_text(text: str) -> str:
    """计算标准化文本的 SHA-256 指纹。"""
    return hashlib.sha256(normalize_text_for_dedup(text).encode("utf-8")).hexdigest()


def hash_surface_core_text(text: str) -> str:
    """计算句面核心表达的 SHA-256 指纹。"""
    return hashlib.sha256(normalize_text_surface_core(text).encode("utf-8")).hexdigest()


def _char_ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        sa, sb = set(a), set(b)
    else:
        sa = {a[i : i + n] for i in range(len(a) - n + 1)}
        sb = {b[i : i + n] for i in range(len(b) - n + 1)}
    union = sa | sb
    return (len(sa & sb) / len(union)) if union else 0.0


def is_near_duplicate_pair(
    text_a: str,
    ref_a: Mapping[str, Any],
    text_b: str,
    ref_b: Mapping[str, Any],
    *,
    threshold: float = 0.82,
) -> tuple[bool, str]:
    """
    依据 PROTOCOL §9.2 检测两条候选是否构成直接重复或近似重复：
    1. 标准化文本完全一致；
    2. 去除礼貌词/语气助词后核心句面等价；
    3. 相同标准答案下字符 2-gram Jaccard 或序列编辑相似度 >= threshold；
    4. 长句（核心长度 >= 18）即使跨参考答案仍出现 >= 0.92 高重合复制。
    """
    na = normalize_text_for_dedup(text_a)
    nb = normalize_text_for_dedup(text_b)
    if na == nb:
        return True, "exact_normalized"

    ca = normalize_text_surface_core(text_a)
    cb = normalize_text_surface_core(text_b)
    if ca and ca == cb:
        return True, "surface_core_equivalent"

    seq_ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    if ref_a == ref_b:
        jaccard = _char_ngram_jaccard(na, nb, 2)
        if max(jaccard, seq_ratio) >= threshold:
            return True, f"same_reference_high_similarity(sim={max(jaccard, seq_ratio):.3f})"

    if min(len(na), len(nb)) >= 18 and seq_ratio >= 0.92:
        return True, f"long_text_near_identical(sim={seq_ratio:.3f})"

    return False, ""


class _NearDupIndex:
    """近似重复快速索引：精确哈希、同参考答案预计算 2-gram 分桶与无损不重叠 3-gram 倒排索引，结果与逐对扫描严格一致。"""

    def __init__(self, *, threshold: float = 0.82) -> None:
        self.threshold = threshold
        self.exact_hashes: set[str] = set()
        self.core_hashes: set[str] = set()
        self.by_ref: dict[Hashable, list[tuple[str, frozenset[str], CorpusCandidate]]] = defaultdict(list)
        self.long_items: list[tuple[str, CorpusCandidate]] = []
        self.long_trigram_index: dict[str, list[int]] = defaultdict(list)

    @staticmethod
    def _ref_key(value: Any) -> Hashable:
        # 分桶须与成对比较的 Python 相等语义一致，例如 24 与 24.0。
        if isinstance(value, Mapping):
            return ("object", tuple(sorted((k, _NearDupIndex._ref_key(v)) for k, v in value.items())))
        if isinstance(value, list):
            return ("array", tuple(_NearDupIndex._ref_key(item) for item in value))
        return value

    @staticmethod
    def _bigrams(text: str) -> frozenset[str]:
        if len(text) < 2:
            return frozenset((text,)) if text else frozenset()
        return frozenset(text[i : i + 2] for i in range(len(text) - 1))

    def add(self, cand: CorpusCandidate) -> None:
        na = normalize_text_for_dedup(cand.user_text)
        self.exact_hashes.add(hash_normalized_text(cand.user_text))
        self.core_hashes.add(hash_surface_core_text(cand.user_text))
        self.by_ref[self._ref_key(cand.canonical_reference)].append((na, self._bigrams(na), cand))
        if len(na) >= 18:
            item_idx = len(self.long_items)
            self.long_items.append((na, cand))
            for tg in {na[i : i + 3] for i in range(len(na) - 2)}:
                self.long_trigram_index[tg].append(item_idx)

    def matches(self, cand: CorpusCandidate) -> tuple[bool, str, CorpusCandidate | None]:
        na = normalize_text_for_dedup(cand.user_text)
        if hash_normalized_text(cand.user_text) in self.exact_hashes:
            return True, "exact_normalized", None
        ca = normalize_text_surface_core(cand.user_text)
        if ca and hash_surface_core_text(cand.user_text) in self.core_hashes:
            return True, "surface_core_equivalent", None

        rk = self._ref_key(cand.canonical_reference)
        ref_bucket = self.by_ref.get(rk)
        if ref_bucket:
            len_a = len(na)
            bg_a = self._bigrams(na)
            len_bg_a = len(bg_a)
            thr = self.threshold
            for nb, bg_b, other in ref_bucket:
                len_b = len(nb)
                min_len = len_a if len_a < len_b else len_b
                seq_upper = (2 * min_len / (len_a + len_b)) if (len_a + len_b) else 0.0
                len_bg_b = len(bg_b)
                max_bg = len_bg_a if len_bg_a > len_bg_b else len_bg_b
                jac_upper = ((len_bg_a if len_bg_a < len_bg_b else len_bg_b) / max_bg) if max_bg else 0.0
                if seq_upper < thr and jac_upper < thr:
                    continue
                inter = len(bg_a & bg_b)
                if len_a >= 12 and thr >= 0.80 and inter == 0:
                    continue
                union = len_bg_a + len_bg_b - inter
                jaccard = (inter / union) if union else 0.0
                if jaccard >= thr:
                    return True, f"same_reference_high_similarity(sim={jaccard:.3f})", other
                if seq_upper >= thr:
                    seq_ratio = difflib.SequenceMatcher(None, na, nb).ratio()
                    if seq_ratio >= thr:
                        return True, f"same_reference_high_similarity(sim={seq_ratio:.3f})", other

        if len(na) >= 18 and self.long_items:
            disjoint_tgs = [na[i : i + 3] for i in range(0, len(na) - 2, 3)]
            max_nb = int((2.0 / 0.92 - 1.0) * len(na)) + 1
            min_hits = max(1, len(disjoint_tgs) - int(0.08 * (len(na) + max_nb)) - 1)
            hit_counts: Counter[int] = Counter()
            for tg in disjoint_tgs:
                for item_idx in self.long_trigram_index.get(tg, ()):
                    hit_counts[item_idx] += 1
            for item_idx in sorted(k for k, cnt in hit_counts.items() if cnt >= min_hits):
                nb, other = self.long_items[item_idx]
                min_len = min(len(na), len(nb))
                if (2 * min_len / (len(na) + len(nb))) < 0.92:
                    continue
                seq_ratio = difflib.SequenceMatcher(None, na, nb).ratio()
                if seq_ratio >= 0.92:
                    return True, f"long_text_near_identical(sim={seq_ratio:.3f})", other

        return False, "", None


def find_near_duplicate_pairs(
    candidates_a: Sequence[CorpusCandidate],
    candidates_b: Sequence[CorpusCandidate] | None = None,
    *,
    threshold: float = 0.82,
) -> list[dict[str, Any]]:
    """
    查找单个候选集合内部（candidates_b 为 None）或两个候选集合之间的全部重复/近似重复对。
    """
    hits: list[dict[str, Any]] = []
    if candidates_b is None:
        by_norm: dict[str, CorpusCandidate] = {}
        by_core: dict[str, CorpusCandidate] = {}
        idx = _NearDupIndex(threshold=threshold)
        for cb in candidates_a:
            na = normalize_text_for_dedup(cb.user_text)
            ca = normalize_text_surface_core(cb.user_text)
            if na in by_norm:
                prev = by_norm[na]
                hits.append({
                    "candidate_id_a": prev.candidate_id,
                    "candidate_id_b": cb.candidate_id,
                    "skeleton_id_a": prev.skeleton_id,
                    "skeleton_id_b": cb.skeleton_id,
                    "reason": "exact_normalized",
                })
                continue
            if ca and ca in by_core:
                prev = by_core[ca]
                hits.append({
                    "candidate_id_a": prev.candidate_id,
                    "candidate_id_b": cb.candidate_id,
                    "skeleton_id_a": prev.skeleton_id,
                    "skeleton_id_b": cb.skeleton_id,
                    "reason": "surface_core_equivalent",
                })
                continue
            matched, reason, prev = idx.matches(cb)
            if matched and prev is not None:
                hits.append({
                    "candidate_id_a": prev.candidate_id,
                    "candidate_id_b": cb.candidate_id,
                    "skeleton_id_a": prev.skeleton_id,
                    "skeleton_id_b": cb.skeleton_id,
                    "reason": reason,
                })
                continue
            by_norm[na] = cb
            if ca:
                by_core[ca] = cb
            idx.add(cb)
        return hits

    by_norm_b: dict[str, list[CorpusCandidate]] = defaultdict(list)
    by_core_b: dict[str, list[CorpusCandidate]] = defaultdict(list)
    by_ref_b: dict[Hashable, list[tuple[str, frozenset[str], CorpusCandidate]]] = defaultdict(list)
    long_b: list[tuple[str, CorpusCandidate]] = []
    long_b_trigram_index: dict[str, list[int]] = defaultdict(list)
    for cb in candidates_b:
        nb = normalize_text_for_dedup(cb.user_text)
        by_norm_b[nb].append(cb)
        core_b = normalize_text_surface_core(cb.user_text)
        if core_b:
            by_core_b[core_b].append(cb)
        by_ref_b[_NearDupIndex._ref_key(cb.canonical_reference)].append(
            (nb, _NearDupIndex._bigrams(nb), cb)
        )
        if len(nb) >= 18:
            b_idx = len(long_b)
            long_b.append((nb, cb))
            for tg in {nb[i : i + 3] for i in range(len(nb) - 2)}:
                long_b_trigram_index[tg].append(b_idx)

    seen_pairs: set[tuple[str, str]] = set()
    for ca in candidates_a:
        na = normalize_text_for_dedup(ca.user_text)
        core_a = normalize_text_surface_core(ca.user_text)
        cand_pool: list[CorpusCandidate] = []
        cand_pool.extend(by_norm_b.get(na, ()))
        if core_a:
            cand_pool.extend(by_core_b.get(core_a, ()))
        ref_b_bucket = by_ref_b.get(_NearDupIndex._ref_key(ca.canonical_reference))
        if ref_b_bucket:
            len_a = len(na)
            bg_a = _NearDupIndex._bigrams(na)
            len_bg_a = len(bg_a)
            for nb, bg_b, cb in ref_b_bucket:
                len_b = len(nb)
                min_len = len_a if len_a < len_b else len_b
                seq_upper = (2 * min_len / (len_a + len_b)) if (len_a + len_b) else 0.0
                len_bg_b = len(bg_b)
                max_bg = len_bg_a if len_bg_a > len_bg_b else len_bg_b
                jac_upper = ((len_bg_a if len_bg_a < len_bg_b else len_bg_b) / max_bg) if max_bg else 0.0
                if seq_upper < threshold and jac_upper < threshold:
                    continue
                if len_a >= 12 and threshold >= 0.80 and bg_a.isdisjoint(bg_b):
                    continue
                cand_pool.append(cb)
        if len(na) >= 18 and long_b:
            disjoint_tgs = [na[i : i + 3] for i in range(0, len(na) - 2, 3)]
            max_nb = int((2.0 / 0.92 - 1.0) * len(na)) + 1
            min_hits = max(1, len(disjoint_tgs) - int(0.08 * (len(na) + max_nb)) - 1)
            b_hit_counts: Counter[int] = Counter()
            for tg in disjoint_tgs:
                for b_idx in long_b_trigram_index.get(tg, ()):
                    b_hit_counts[b_idx] += 1
            for b_idx in sorted(k for k, cnt in b_hit_counts.items() if cnt >= min_hits):
                nb, cb = long_b[b_idx]
                if (2 * min(len(na), len(nb)) / (len(na) + len(nb))) >= 0.92:
                    cand_pool.append(cb)
        for cb in cand_pool:
            pair_key = (ca.candidate_id, cb.candidate_id)
            if pair_key in seen_pairs:
                continue
            is_dup, reason = is_near_duplicate_pair(
                ca.user_text,
                ca.canonical_reference,
                cb.user_text,
                cb.canonical_reference,
                threshold=threshold,
            )
            if is_dup:
                seen_pairs.add(pair_key)
                hits.append({
                    "candidate_id_a": ca.candidate_id,
                    "candidate_id_b": cb.candidate_id,
                    "skeleton_id_a": ca.skeleton_id,
                    "skeleton_id_b": cb.skeleton_id,
                    "reason": reason,
                })
    return hits


def skeleton_semantic_fingerprint(sk: SemanticSkeleton) -> str:
    """
    计算不依赖 split 前缀与 skeleton_id 的骨架内容级语义指纹（REV-03）。

    包含叶节点 ID、完整 raw_intent（子句、场景修改、自纠与缺陷）及规范标准答案，
    用于识别跨切分“仅改 skeleton_id/split 前缀但实质为同一原始意图”的复制/种子复用。
    """
    payload = {
        "taxonomy_node_id": sk.taxonomy_node_id,
        "raw_intent": sk.raw_intent,
        "canonical_reference": sk.canonical_reference,
    }
    return _canonical_json_sha256(payload)


# ---------------------------------------------------------------------------
# 双层锁定清单（私有完整审计清单 vs 最小非敏感防泄漏清单，REV-05）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PublicLeakageGuardManifest:
    """
    面向训练/验证环境的最小非敏感防泄漏清单。

    安全设计（REV-05）：
    仅包含协议版本、锁定阶段、样本总数、组合留出组列表与自身结构摘要，
    严禁包含 `test_seed`、`nl_seed`、`test_skeleton_ids`、`test_text_hashes`
    或任何可协助 A/B 操作者重建或反查测试题及答案的信息。
    """

    protocol_version: str
    split: str
    lock_stage: str
    sample_count: int
    holdout_combo_groups: tuple[str, ...]
    guard_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "split": self.split,
            "lock_stage": self.lock_stage,
            "sample_count": self.sample_count,
            "holdout_combo_groups": list(self.holdout_combo_groups),
            "guard_sha256": self.guard_sha256,
        }

    @classmethod
    def build(
        cls,
        *,
        lock_stage: str,
        sample_count: int,
        holdout_combo_groups: Sequence[str],
    ) -> PublicLeakageGuardManifest:
        body = {
            "protocol_version": PROTOCOL_VERSION,
            "split": "test",
            "lock_stage": lock_stage,
            "sample_count": sample_count,
            "holdout_combo_groups": sorted(set(holdout_combo_groups)),
        }
        return cls.from_dict({**body, "guard_sha256": _canonical_json_sha256(body)})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PublicLeakageGuardManifest:
        expected_keys = {
            "protocol_version",
            "split",
            "lock_stage",
            "sample_count",
            "holdout_combo_groups",
            "guard_sha256",
        }
        if not isinstance(data, Mapping) or set(data.keys()) != expected_keys:
            raise ValueError("public_leakage_guard 字段集合不合法（可能缺字段、多余或泄露敏感字段）")
        if data["protocol_version"] != PROTOCOL_VERSION:
            raise ValueError(f"public_leakage_guard 协议版本不匹配：{data['protocol_version']!r}")
        if data["split"] != "test":
            raise ValueError(f"public_leakage_guard split 必须为 'test'，收到 {data['split']!r}")
        if data["lock_stage"] not in _LOCK_STAGES:
            raise ValueError(f"public_leakage_guard lock_stage 非法：{data['lock_stage']!r}")
        if type(data["sample_count"]) is not int or data["sample_count"] < 1:
            raise ValueError(f"public_leakage_guard sample_count 非法：{data['sample_count']!r}")
        groups = data["holdout_combo_groups"]
        if (
            not isinstance(groups, list)
            or not groups
            or not all(_is_non_empty_str(g) for g in groups)
            or len(set(groups)) != len(groups)
        ):
            raise ValueError("public_leakage_guard holdout_combo_groups 必须为非空唯一字符串列表")
        body = {k: v for k, v in data.items() if k != "guard_sha256"}
        expected_hash = _canonical_json_sha256(body)
        if not _is_sha256_hex(data["guard_sha256"]) or data["guard_sha256"] != expected_hash:
            raise ValueError("public_leakage_guard 内部结构校验和不一致")
        return cls(
            protocol_version=PROTOCOL_VERSION,
            split="test",
            lock_stage=str(data["lock_stage"]),
            sample_count=int(data["sample_count"]),
            holdout_combo_groups=tuple(groups),
            guard_sha256=expected_hash,
        )


@dataclass(frozen=True)
class PrivateTestLockManifest:
    """
    隔离目录 `test_isolated/` 内保存的完整私有测试集锁定清单（不向 A/B 训练环境分发）。

    说明（REV-05）：
    `manifest_sha256` 仅为内部规范化字段结构校验和，不构成防篡改或访问控制；
    实际版本与完整性校验须结合独立保存的可信摘要执行 `verify_manifest_trusted_hash()`。
    """

    protocol_version: str
    split: str
    lock_stage: str
    review_origin: str
    formal_evaluation_eligible: bool
    test_seed: int
    nl_seed: int | None
    source_mode: str
    category_quotas: dict[str, int]
    sample_count: int
    holdout_combo_groups: tuple[str, ...]
    test_skeleton_ids: tuple[str, ...]
    test_semantic_fingerprints: tuple[str, ...]
    test_high_freedom_semantic_fingerprints: tuple[str, ...]
    test_text_hashes: tuple[str, ...]
    test_surface_core_hashes: tuple[str, ...]
    skeletons_sha256: str
    candidates_sha256: str
    source_distribution: dict[str, int]
    license_status_distribution: dict[str, int]
    category_distribution: dict[str, int]
    semantic_audit_passed: bool
    evaluator_audit_passed: bool
    parent_candidate_lock_sha256: str | None
    blind_review_summary: dict[str, Any] | None
    public_guard_sha256: str
    manifest_sha256: str

    def to_public_guard(self) -> PublicLeakageGuardManifest:
        """导出最小非敏感防泄漏清单供 train/val 环境使用。"""
        guard = PublicLeakageGuardManifest.build(
            lock_stage=self.lock_stage,
            sample_count=self.sample_count,
            holdout_combo_groups=self.holdout_combo_groups,
        )
        if guard.guard_sha256 != self.public_guard_sha256:
            raise ValueError("私有清单与公共防泄漏清单摘要不一致")
        return guard

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "split": self.split,
            "lock_stage": self.lock_stage,
            "review_origin": self.review_origin,
            "formal_evaluation_eligible": self.formal_evaluation_eligible,
            "test_seed": self.test_seed,
            "nl_seed": self.nl_seed,
            "source_mode": self.source_mode,
            "category_quotas": dict(self.category_quotas),
            "sample_count": self.sample_count,
            "holdout_combo_groups": list(self.holdout_combo_groups),
            "test_skeleton_ids": list(self.test_skeleton_ids),
            "test_semantic_fingerprints": list(self.test_semantic_fingerprints),
            "test_high_freedom_semantic_fingerprints": list(
                self.test_high_freedom_semantic_fingerprints
            ),
            "test_text_hashes": list(self.test_text_hashes),
            "test_surface_core_hashes": list(self.test_surface_core_hashes),
            "skeletons_sha256": self.skeletons_sha256,
            "candidates_sha256": self.candidates_sha256,
            "source_distribution": dict(self.source_distribution),
            "license_status_distribution": dict(self.license_status_distribution),
            "category_distribution": dict(self.category_distribution),
            "semantic_audit_passed": self.semantic_audit_passed,
            "evaluator_audit_passed": self.evaluator_audit_passed,
            "parent_candidate_lock_sha256": self.parent_candidate_lock_sha256,
            "blind_review_summary": (
                dict(self.blind_review_summary) if self.blind_review_summary is not None else None
            ),
            "public_guard_sha256": self.public_guard_sha256,
            "manifest_sha256": self.manifest_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrivateTestLockManifest:
        expected_keys = {
            "protocol_version",
            "split",
            "lock_stage",
            "review_origin",
            "formal_evaluation_eligible",
            "test_seed",
            "nl_seed",
            "source_mode",
            "category_quotas",
            "sample_count",
            "holdout_combo_groups",
            "test_skeleton_ids",
            "test_semantic_fingerprints",
            "test_high_freedom_semantic_fingerprints",
            "test_text_hashes",
            "test_surface_core_hashes",
            "skeletons_sha256",
            "candidates_sha256",
            "source_distribution",
            "license_status_distribution",
            "category_distribution",
            "semantic_audit_passed",
            "evaluator_audit_passed",
            "parent_candidate_lock_sha256",
            "blind_review_summary",
            "public_guard_sha256",
            "manifest_sha256",
        }
        if not isinstance(data, Mapping) or set(data.keys()) != expected_keys:
            missing = sorted(expected_keys - set(data.keys())) if isinstance(data, Mapping) else []
            extra = sorted(set(data.keys()) - expected_keys) if isinstance(data, Mapping) else []
            raise ValueError(
                f"private_test_lock_manifest 字段集合不合法: missing={missing}, extra={extra}"
            )

        if data["protocol_version"] != PROTOCOL_VERSION:
            raise ValueError(
                f"private_test_lock_manifest 协议版本不匹配：{data['protocol_version']!r}"
            )
        if data["split"] != "test":
            raise ValueError(f"private_test_lock_manifest split 必须为 'test'，收到 {data['split']!r}")
        stage = data["lock_stage"]
        if stage not in _LOCK_STAGES:
            raise ValueError(f"lock_stage 非法：{stage!r}")
        origin = data["review_origin"]
        if origin not in _REVIEW_ORIGINS:
            raise ValueError(f"review_origin 非法：{origin!r}")
        if type(data["formal_evaluation_eligible"]) is not bool:
            raise ValueError("formal_evaluation_eligible 必须为布尔型")
        expected_eligible = stage == "final_accepted" and origin in ("formal_human", "independent_model_review")
        if data["formal_evaluation_eligible"] is not expected_eligible:
            raise ValueError(
                f"formal_evaluation_eligible={data['formal_evaluation_eligible']!r} "
                f"与 (lock_stage={stage!r}, review_origin={origin!r}) 矛盾"
            )
        if stage == "candidate" and origin != "unreviewed_candidate":
            raise ValueError("candidate 阶段测试锁的 review_origin 必须为 'unreviewed_candidate'")
        if stage == "final_accepted" and origin == "unreviewed_candidate":
            raise ValueError("最终验收锁必须记录实际审核来源")

        if type(data["test_seed"]) is not int:
            raise ValueError(f"test_seed 必须为整型，收到 {type(data['test_seed'])!r}")
        if data["nl_seed"] is not None and type(data["nl_seed"]) is not int:
            raise ValueError(f"nl_seed 必须为 None 或整型，收到 {type(data['nl_seed'])!r}")
        if not _is_non_empty_str(data["source_mode"]):
            raise ValueError("source_mode 必须为非空字符串")

        quotas = _validate_category_quotas(data["category_quotas"], "test_lock.category_quotas")
        sample_count = data["sample_count"]
        if type(sample_count) is not int or sample_count < 1:
            raise ValueError(f"sample_count 必须为正整数，收到 {sample_count!r}")
        if sum(quotas.values()) != sample_count:
            raise ValueError(
                f"category_quotas 总和({sum(quotas.values())})与 sample_count({sample_count})不一致"
            )

        holdout_groups = data["holdout_combo_groups"]
        if (
            not isinstance(holdout_groups, list)
            or not holdout_groups
            or not all(_is_non_empty_str(g) for g in holdout_groups)
            or len(set(holdout_groups)) != len(holdout_groups)
        ):
            raise ValueError("holdout_combo_groups 必须为非空唯一字符串列表")

        sk_ids = data["test_skeleton_ids"]
        if (
            not isinstance(sk_ids, list)
            or len(sk_ids) != sample_count
            or not all(_is_non_empty_str(s) for s in sk_ids)
            or len(set(sk_ids)) != sample_count
        ):
            raise ValueError("test_skeleton_ids 必须与 sample_count 等长且全部唯一")

        sem_fps = data["test_semantic_fingerprints"]
        if (
            not isinstance(sem_fps, list)
            or len(sem_fps) != sample_count
            or not all(_is_sha256_hex(h) for h in sem_fps)
        ):
            raise ValueError("test_semantic_fingerprints 必须与 sample_count 等长且全为 64 位 SHA-256")

        hf_fps = data["test_high_freedom_semantic_fingerprints"]
        if (
            not isinstance(hf_fps, list)
            or not all(_is_sha256_hex(h) for h in hf_fps)
            or len(set(hf_fps)) != len(hf_fps)
            or not set(hf_fps).issubset(set(sem_fps))
        ):
            raise ValueError("test_high_freedom_semantic_fingerprints 必须唯一且为 sem_fps 子集")

        text_hashes = data["test_text_hashes"]
        if (
            not isinstance(text_hashes, list)
            or len(text_hashes) != sample_count
            or not all(_is_sha256_hex(h) for h in text_hashes)
            or len(set(text_hashes)) != sample_count
        ):
            raise ValueError("test_text_hashes 必须与 sample_count 等长、唯一且全为 64 位 SHA-256")

        core_hashes = data["test_surface_core_hashes"]
        if (
            not isinstance(core_hashes, list)
            or not core_hashes
            or not all(_is_sha256_hex(h) for h in core_hashes)
            or len(set(core_hashes)) != len(core_hashes)
        ):
            raise ValueError("test_surface_core_hashes 必须为非空唯一 64 位 SHA-256 列表")

        for hash_field in ("skeletons_sha256", "candidates_sha256", "public_guard_sha256", "manifest_sha256"):
            if not _is_sha256_hex(data[hash_field]):
                raise ValueError(f"{hash_field} 必须为 64 位十六进制 SHA-256")

        source_dist = _validate_int_dist(data["source_distribution"], "source_distribution")
        if sum(source_dist.values()) != sample_count:
            raise ValueError("source_distribution 总数必须等于 sample_count")
        lic_dist = _validate_int_dist(data["license_status_distribution"], "license_status_distribution")
        if sum(lic_dist.values()) != sample_count:
            raise ValueError("license_status_distribution 总数必须等于 sample_count")
        cat_dist = _validate_int_dist(data["category_distribution"], "category_distribution")
        if cat_dist != quotas:
            raise ValueError("category_distribution 必须与 category_quotas 完全一致")

        if type(data["semantic_audit_passed"]) is not bool or type(data["evaluator_audit_passed"]) is not bool:
            raise ValueError("semantic_audit_passed 与 evaluator_audit_passed 必须为严格布尔型")
        if not data["semantic_audit_passed"] or not data["evaluator_audit_passed"]:
            raise ValueError("未通过语义审计或评估器严格审计的测试集不可用作锁定清单")

        parent_sha = data["parent_candidate_lock_sha256"]
        review_summary = data["blind_review_summary"]
        if stage == "candidate":
            if parent_sha is not None or review_summary is not None:
                raise ValueError("candidate 阶段锁定清单不得携带 parent_candidate_lock_sha256 或 blind_review_summary")
        else:
            if not _is_sha256_hex(parent_sha):
                raise ValueError("final_accepted 阶段必须提供合法的 parent_candidate_lock_sha256")
            if not isinstance(review_summary, Mapping):
                raise ValueError("final_accepted 阶段必须提供盲审汇总 blind_review_summary")
            if origin == "independent_model_review":
                # 负责人此次授权仅适用于该份已审核、逐字节沿用的 v0.3.0 原卷。
                if not (
                    parent_sha == "7f33dba728c5ec2d3bf49d18b0d1285e4bcd4ede1543247f1d71380ab10d4baf"
                    and data["candidates_sha256"] == "5c936bd9687eac808384acd5afc80634edbc9dfdf1ac97d09470120ee9d584cf"
                    and data["skeletons_sha256"] == "6e505977ae34f27967877d58ae57e636c795b0bce1a068dbc5114982227d1804"
                    and sample_count == review_summary.get("reviewed_rows") == 1000
                    and review_summary.get("automated_audit_passed") is True
                    and review_summary.get("human_reviewed") is False
                    and review_summary.get("unchanged_from_candidate") is True
                    and _is_sha256_hex(review_summary.get("candidate_seal_receipt_sha256"))
                ):
                    raise ValueError("原样定卷的授权范围或审核回执不匹配")

        expected_guard = PublicLeakageGuardManifest.build(
            lock_stage=stage,
            sample_count=sample_count,
            holdout_combo_groups=holdout_groups,
        )
        if data["public_guard_sha256"] != expected_guard.guard_sha256:
            raise ValueError("public_guard_sha256 与公共防泄漏摘要不一致")

        body = {k: v for k, v in data.items() if k != "manifest_sha256"}
        expected_hash = _canonical_json_sha256(body)
        if data["manifest_sha256"] != expected_hash:
            raise ValueError("private_test_lock_manifest 内部结构校验和不一致，清单可能已损坏")

        return cls(
            protocol_version=PROTOCOL_VERSION,
            split="test",
            lock_stage=str(stage),
            review_origin=str(origin),
            formal_evaluation_eligible=bool(data["formal_evaluation_eligible"]),
            test_seed=int(data["test_seed"]),
            nl_seed=data["nl_seed"],
            source_mode=str(data["source_mode"]),
            category_quotas=quotas,
            sample_count=sample_count,
            holdout_combo_groups=tuple(holdout_groups),
            test_skeleton_ids=tuple(sk_ids),
            test_semantic_fingerprints=tuple(sem_fps),
            test_high_freedom_semantic_fingerprints=tuple(hf_fps),
            test_text_hashes=tuple(text_hashes),
            test_surface_core_hashes=tuple(core_hashes),
            skeletons_sha256=str(data["skeletons_sha256"]),
            candidates_sha256=str(data["candidates_sha256"]),
            source_distribution=source_dist,
            license_status_distribution=lic_dist,
            category_distribution=cat_dist,
            semantic_audit_passed=True,
            evaluator_audit_passed=True,
            parent_candidate_lock_sha256=parent_sha,
            blind_review_summary=dict(review_summary) if review_summary is not None else None,
            public_guard_sha256=expected_guard.guard_sha256,
            manifest_sha256=expected_hash,
        )


TestLockManifest = PrivateTestLockManifest


def verify_manifest_trusted_hash(
    manifest_or_path: PrivateTestLockManifest | Mapping[str, Any] | Path,
    trusted_sha256: str | Path,
) -> PrivateTestLockManifest:
    """
    依据独立保存的可信 SHA-256 摘要验证测试锁清单版本与完整性（REV-05）。

    即使攻击者修改清单字段并同时重算内部 `manifest_sha256`，此处仍会因与独立
    `trusted_sha256` 不符而拒绝。
    """
    expected_sha = _read_trusted_hash(trusted_sha256)
    if isinstance(manifest_or_path, Path):
        data = json.loads(manifest_or_path.read_text(encoding="utf-8"))
        lock = PrivateTestLockManifest.from_dict(data)
    elif isinstance(manifest_or_path, PrivateTestLockManifest):
        lock = PrivateTestLockManifest.from_dict(manifest_or_path.to_dict())
    elif isinstance(manifest_or_path, Mapping):
        lock = PrivateTestLockManifest.from_dict(manifest_or_path)
    else:
        raise ValueError(f"不支持的测试锁输入类型：{type(manifest_or_path)!r}")

    if lock.manifest_sha256 != expected_sha:
        raise ValueError(
            f"测试锁与独立可信 SHA-256 不一致：expected={expected_sha}, actual={lock.manifest_sha256}"
        )
    return lock


@dataclass(frozen=True)
class TestLockBundle:
    skeletons: list[SemanticSkeleton]
    candidates: list[CorpusCandidate]
    manifest: PrivateTestLockManifest
    public_guard: PublicLeakageGuardManifest
    semantic_audit: dict[str, Any]
    written_files: dict[str, str]


@dataclass(frozen=True)
class TrainValBundle:
    train_skeletons: list[SemanticSkeleton]
    train_candidates: list[CorpusCandidate]
    val_skeletons: list[SemanticSkeleton]
    val_candidates: list[CorpusCandidate]
    public_guard: PublicLeakageGuardManifest
    manifest: dict[str, Any]
    isolation_audit: dict[str, Any]
    written_files: dict[str, str]


@dataclass(frozen=True)
class TrainValSkeletonPlan:
    """供教师模型使用的骨架计划及其结构隔离审计。"""

    train_skeletons: list[SemanticSkeleton]
    val_skeletons: list[SemanticSkeleton]
    public_guard: PublicLeakageGuardManifest
    isolation_audit: dict[str, Any]
    written_files: dict[str, str]


@dataclass(frozen=True)
class ModelFreezeRecord:
    """PROTOCOL §9.3 模型冻结记录：人工盲审与最终验收前必须先锁定模型与评分程序摘要。"""

    freeze_mode: str
    group_a_sha256: str
    group_b_sha256: str
    baseline_config_sha256: str
    scorer_sha256: str

    def validate(self) -> None:
        if self.freeze_mode not in _FREEZE_MODES:
            raise ValueError(f"freeze_mode 非法：{self.freeze_mode!r}，允许={_FREEZE_MODES}")
        for name, digest in (
            ("group_a_sha256", self.group_a_sha256),
            ("group_b_sha256", self.group_b_sha256),
            ("baseline_config_sha256", self.baseline_config_sha256),
            ("scorer_sha256", self.scorer_sha256),
        ):
            if not _is_sha256_hex(digest):
                raise ValueError(f"ModelFreezeRecord.{name} 必须为 64 位十六进制 SHA-256，收到 {digest!r}")


@dataclass(frozen=True)
class BlindReviewDecision:
    """单条测试题盲审处置意见：批准（approve）、微调词面（revise_text）或配额内替换（replace）。"""

    skeleton_id: str
    action: str
    reviewer_id: str
    reason: str = ""
    revised_user_text: str | None = None
    replacement_skeleton: SemanticSkeleton | None = None
    replacement_user_text: str | None = None
    replacement_license: Mapping[str, Any] | None = None


# ---------------------------------------------------------------------------
# 组合留出与分层防泄漏抽样
# ---------------------------------------------------------------------------

def select_holdout_combo_groups(
    candidate_skeletons: Sequence[SemanticSkeleton],
    *,
    seed: int,
    holdout_ratio: float = 0.5,
    explicit_groups: Sequence[str] | None = None,
    max_groups: int | None = None,
) -> tuple[str, ...]:
    """从 holdout_eligible 节点中确定性选出测试集专属组合留出分组。"""
    eligible_groups = sorted(
        {
            sk.combo_group
            for sk in candidate_skeletons
            if sk.taxonomy_node_id in _HOLDOUT_NODE_IDS
        }
    )
    if not eligible_groups:
        raise ValueError("候选骨架池中不存在 holdout_eligible 节点的 combo_group")
    if explicit_groups is not None:
        chosen = sorted(set(explicit_groups))
        unknown = sorted(set(chosen) - set(eligible_groups))
        if unknown:
            raise ValueError(f"指定的 holdout_combo_groups 不在候选池内：{unknown}")
        if not chosen:
            raise ValueError("explicit_groups 不能为空")
        return tuple(chosen)
    if not (0.0 < holdout_ratio < 1.0):
        raise ValueError(f"holdout_ratio 必须在 (0, 1) 区间内，收到 {holdout_ratio}")
    shuffled = list(eligible_groups)
    random.Random(f"holdout_groups:{seed}").shuffle(shuffled)
    count = max(1, int(round(len(shuffled) * holdout_ratio)))
    if len(shuffled) >= 2 and count >= len(shuffled):
        count = len(shuffled) - 1
    if max_groups is not None:
        count = min(count, max(1, max_groups))
    return tuple(sorted(shuffled[:count]))


def _sample_stratified_pairs(
    pool: Sequence[SemanticSkeleton],
    category_quotas: Mapping[str, int],
    *,
    seed: int,
    nl_seed: int,
    source_mode: str,
    forbidden_combo_groups: frozenset[str] = frozenset(),
    required_combo_groups: frozenset[str] = frozenset(),
    forbidden_skeleton_ids: frozenset[str] = frozenset(),
    forbidden_text_hashes: frozenset[str] = frozenset(),
    forbidden_surface_core_hashes: frozenset[str] = frozenset(),
    forbidden_high_freedom_fps: frozenset[str] = frozenset(),
    seen_all_semantic_fps: frozenset[str] = frozenset(),
    forbidden_reference_candidates: Sequence[CorpusCandidate] = (),
    near_dup_threshold: float = 0.82,
    node_caps: Mapping[str, int] | None = None,
    reserve_one_per_node: bool = False,
) -> tuple[list[SemanticSkeleton], list[CorpusCandidate]]:
    """
    先排除组合留出组、高自由度语义指纹重叠与精确/近似重复文本，再按四类分层均衡抽样。

    两轮优先级设计（REV-03）：
    - 第一轮优先挑选 `seen_all_semantic_fps` 未出现过的新原始意图骨架（最大限度降低重叠）；
    - 第二轮仅允许非高自由度有限状态节点复用 `raw_intent`（同分布合理类别重叠），
      高自由度节点的相同 `raw_intent` 及跨切分精确/近似重复文本始终严格排除。
    预留模式每个可用节点最多取一条，剩余配额留给后续完整抽样。
    """
    if source_mode not in _SUPPORTED_SOURCE_MODES:
        raise ValueError(f"不支持的 source_mode={source_mode!r}，允许={_SUPPORTED_SOURCE_MODES}")

    eligible_skeletons: list[SemanticSkeleton] = []
    for sk in pool:
        if sk.combo_group in forbidden_combo_groups or sk.skeleton_id in forbidden_skeleton_ids:
            continue
        fp = skeleton_semantic_fingerprint(sk)
        if sk.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS and fp in forbidden_high_freedom_fps:
            continue
        eligible_skeletons.append(sk)

    if source_mode == "python_template":
        all_candidates, gaps = generate_template_candidates(
            eligible_skeletons, seed=nl_seed, allow_formal_splits=True
        )
        if gaps:
            raise ValueError(f"模板生成存在未覆盖骨架缺口：{gaps}")
    else:
        from data_engineering.ohf_voice import generate_ohf_comparison

        cmp_res = generate_ohf_comparison(
            eligible_skeletons, seed=nl_seed, allow_formal_splits=True
        )
        if cmp_res.baseline_gaps:
            raise ValueError(f"模板基线存在未覆盖骨架缺口：{cmp_res.baseline_gaps}")
        all_candidates = cmp_res.with_ohf

    forbidden_idx = _NearDupIndex(threshold=near_dup_threshold)
    for ref_cand in forbidden_reference_candidates:
        forbidden_idx.add(ref_cand)

    cands_by_sk: dict[str, list[CorpusCandidate]] = defaultdict(list)
    for cand in all_candidates:
        if hash_normalized_text(cand.user_text) in forbidden_text_hashes:
            continue
        if hash_surface_core_text(cand.user_text) in forbidden_surface_core_hashes:
            continue
        if forbidden_idx.matches(cand)[0]:
            continue
        cands_by_sk[cand.skeleton_id].append(cand)

    eligible_with_cands = [sk for sk in eligible_skeletons if cands_by_sk.get(sk.skeleton_id)]
    rng = random.Random(f"stratified_sample:{seed}")
    by_cat_node: dict[str, dict[str, list[SemanticSkeleton]]] = {
        cat: defaultdict(list) for cat in VALID_CATEGORIES
    }
    for sk in eligible_with_cands:
        by_cat_node[sk.category][sk.taxonomy_node_id].append(sk)
    for cat in VALID_CATEGORIES:
        for node_rows in by_cat_node[cat].values():
            rng.shuffle(node_rows)

    selected_pairs: list[tuple[SemanticSkeleton, CorpusCandidate]] = []
    selected_ids: set[str] = set()
    used_idx = _NearDupIndex(threshold=near_dup_threshold)
    used_sem_fps: set[str] = set(seen_all_semantic_fps)
    cat_counts: Counter[str] = Counter()
    node_counts: Counter[str] = Counter()

    def _pick_non_dup_candidate(sk: SemanticSkeleton) -> CorpusCandidate | None:
        for cand in cands_by_sk.get(sk.skeleton_id, []):
            if used_idx.matches(cand)[0]:
                continue
            return cand
        return None

    def _record_pair(sk: SemanticSkeleton, cand: CorpusCandidate) -> None:
        selected_pairs.append((sk, cand))
        selected_ids.add(sk.skeleton_id)
        used_idx.add(cand)
        used_sem_fps.add(skeleton_semantic_fingerprint(sk))
        cat_counts[sk.category] += 1
        node_counts[sk.taxonomy_node_id] += 1

    # 1. 优先保证必需的组合留出分组（test 阶段）
    if required_combo_groups:
        by_group: dict[str, list[SemanticSkeleton]] = defaultdict(list)
        for sk in eligible_with_cands:
            if sk.combo_group in required_combo_groups:
                by_group[sk.combo_group].append(sk)
        for grp in sorted(required_combo_groups):
            candidates_for_grp = by_group.get(grp, [])
            if not candidates_for_grp:
                raise ValueError(f"候选池中缺少可用且无文本冲突的必需留出组合组：{grp}")
            chosen_pair = None
            for sk in candidates_for_grp:
                if (
                    sk.skeleton_id not in selected_ids
                    and cat_counts[sk.category] < category_quotas[sk.category]
                ):
                    cand = _pick_non_dup_candidate(sk)
                    if cand is not None:
                        chosen_pair = (sk, cand)
                        break
            if chosen_pair is None:
                raise ValueError(f"类别配额或去重空间不足以容纳必需留出组合组：{grp}")
            _record_pair(*chosen_pair)

    # 2. 两轮分层抽样：第一轮优先新语义指纹，第二轮仅允许非高自由度节点在同分布下补充
    for cat in VALID_CATEGORIES:
        target = category_quotas[cat]
        node_ids = sorted(by_cat_node[cat].keys())
        rng.shuffle(node_ids)
        for novel_fp_only in (True, False):
            cursors = {nid: 0 for nid in node_ids}
            while cat_counts[cat] < target:
                progressed = False
                for nid in node_ids:
                    if cat_counts[cat] >= target:
                        break
                    if reserve_one_per_node and node_counts[nid]:
                        continue
                    if node_caps is not None and nid in node_caps and node_counts[nid] >= node_caps[nid]:
                        continue
                    rows = by_cat_node[cat][nid]
                    while cursors[nid] < len(rows):
                        sk = rows[cursors[nid]]
                        cursors[nid] += 1
                        if sk.skeleton_id in selected_ids:
                            continue
                        fp = skeleton_semantic_fingerprint(sk)
                        if novel_fp_only and fp in used_sem_fps:
                            continue
                        cand = _pick_non_dup_candidate(sk)
                        if cand is not None:
                            _record_pair(sk, cand)
                            progressed = True
                            break
                if not progressed:
                    break
        if cat_counts[cat] < target and not reserve_one_per_node:
            raise ValueError(
                f"类别 {cat!r} 可用无泄漏样本不足：目标={target}，实际仅抽到 {cat_counts[cat]}"
            )

    selected_pairs.sort(
        key=lambda pair: (pair[0].category, pair[0].taxonomy_node_id, pair[0].skeleton_id)
    )
    return [p[0] for p in selected_pairs], [p[1] for p in selected_pairs]


# ---------------------------------------------------------------------------
# 单切分强一致性审计（REV-04）
# ---------------------------------------------------------------------------

def _audit_single_split(
    skeletons: Sequence[SemanticSkeleton],
    candidates: Sequence[CorpusCandidate],
    *,
    expected_split: str,
    require_full_branch_coverage: bool = False,
    expected_source_quotas: Mapping[str, int] | None = None,
    expected_per_source_category_quotas: Mapping[str, Mapping[str, int]] | None = None,
    near_dup_threshold: float = 0.82,
) -> tuple[dict[str, Any], bool]:
    """
    对单一切分执行严格审计（REV-04）：
    1. 骨架与候选数量非空且严格相等；
    2. `skeleton_id` 各自唯一、`candidate_id` 各自唯一、`skeleton_id` 严格 1:1 双射；
    3. 切分标签纯度、骨架 §7.4 契约与候选逐字段关联校验；
    4. 组内标准化文本唯一与零近似重复校验；
    5. 可选来源总配额及各来源分层配额校验；
    6. 84 节点分类语义覆盖审计与 `evaluator.evaluate_batch(strict_audit=True)` 核验。
    """
    if not skeletons:
        raise ValueError(f"{expected_split} 骨架集合不能为空")
    if len(skeletons) != len(candidates):
        raise ValueError(
            f"{expected_split} 骨架数({len(skeletons)})与候选数({len(candidates)})不一致"
        )

    sk_by_id: dict[str, SemanticSkeleton] = {}
    batch_inputs: list[dict[str, Any]] = []
    for sk in skeletons:
        if sk.split != expected_split:
            raise ValueError(f"切分污染：预期 {expected_split!r}，收到骨架 split={sk.split!r}")
        if sk.skeleton_id in sk_by_id:
            raise ValueError(f"{expected_split} 存在重复 skeleton_id：{sk.skeleton_id}")
        ok, errs = validate_skeleton_contract(sk.to_dict())
        if not ok:
            raise ValueError(f"骨架 {sk.skeleton_id} 契约校验失败：{errs}")
        sk_by_id[sk.skeleton_id] = sk
        batch_inputs.append(
            {
                "sample_id": sk.skeleton_id,
                "raw_output": json.dumps(sk.canonical_reference, ensure_ascii=False),
                "reference": sk.canonical_reference,
                "finish_reason": "stop",
            }
        )

    seen_cand_ids: set[str] = set()
    cand_sk_counts: Counter[str] = Counter()
    for cand in candidates:
        if cand.split != expected_split:
            raise ValueError(f"切分污染：预期 {expected_split!r}，收到候选 split={cand.split!r}")
        if cand.candidate_id in seen_cand_ids:
            raise ValueError(f"{expected_split} 存在重复 candidate_id：{cand.candidate_id}")
        seen_cand_ids.add(cand.candidate_id)

        sk = sk_by_id.get(cand.skeleton_id)
        if sk is None:
            raise ValueError(f"候选 {cand.candidate_id} 找不到对应骨架 {cand.skeleton_id}")
        cand_sk_counts[cand.skeleton_id] += 1
        ok, errs = validate_candidate_contract(cand.to_dict(), skeleton=sk)
        if not ok:
            raise ValueError(f"候选 {cand.candidate_id} 契约校验失败：{errs}")

    # 严格 1:1 双射校验：杜绝“重复首条 + 删除末条”保持总数不变的遗漏漏洞（REV-04）
    missing_sks = sorted(set(sk_by_id.keys()) - set(cand_sk_counts.keys()))
    multi_bound = sorted(sid for sid, cnt in cand_sk_counts.items() if cnt != 1)
    if missing_sks or multi_bound:
        raise ValueError(
            f"{expected_split} 骨架与候选未形成 1:1 双射：缺失候选的骨架={missing_sks[:5]}，"
            f"一对多绑定骨架={multi_bound[:5]}"
        )

    # 组内唯一文本与近似重复拦截
    text_hash_counts = Counter(hash_normalized_text(c.user_text) for c in candidates)
    dup_text_hashes = [h for h, cnt in text_hash_counts.items() if cnt > 1]
    if dup_text_hashes:
        raise ValueError(f"{expected_split} 组内存在 {len(dup_text_hashes)} 组重复标准化文本")
    near_dups = find_near_duplicate_pairs(candidates, threshold=near_dup_threshold)
    if near_dups:
        raise ValueError(f"{expected_split} 组内发现近似重复候选对：{near_dups[:3]}")

    # 来源配额核验（REV-04）
    if expected_source_quotas is not None:
        actual_source_dist = dict(Counter(c.data_source for c in candidates))
        if actual_source_dist != dict(expected_source_quotas):
            raise ValueError(
                f"{expected_split} 数据来源配额不符：expected={dict(expected_source_quotas)}, "
                f"actual={actual_source_dist}"
            )
    if expected_per_source_category_quotas is not None:
        for src, exp_cats in expected_per_source_category_quotas.items():
            actual_cats = dict(Counter(c.category for c in candidates if c.data_source == src))
            if actual_cats != dict(exp_cats):
                raise ValueError(
                    f"{expected_split} 来源 {src!r} 类别配额不符：expected={dict(exp_cats)}, actual={actual_cats}"
                )

    # 分类语义覆盖审计
    covered_nodes = {sk.taxonomy_node_id for sk in skeletons}
    all_nodes = set(get_taxonomy_map().keys())
    if covered_nodes == all_nodes:
        sem_audit = audit_taxonomy_semantic_coverage(
            skeletons, require_full_branch_coverage=require_full_branch_coverage
        )
        if not sem_audit["passed"]:
            raise ValueError(
                f"{expected_split} 未通过分类语义覆盖审计：{sem_audit['violations'][:5]}"
            )
    else:
        raw_audit = audit_taxonomy_semantic_coverage(
            skeletons, require_full_branch_coverage=False
        )
        non_missing_violations = [
            v for v in raw_audit["violations"] if not v.endswith(": 缺少骨架样本")
        ]
        sem_audit = {
            **raw_audit,
            "passed": len(non_missing_violations) == 0,
            "violation_count": len(non_missing_violations),
            "violations": non_missing_violations,
        }
        if not sem_audit["passed"]:
            raise ValueError(
                f"{expected_split} 未通过单样本语义覆盖审计：{non_missing_violations[:5]}"
            )

    _, batch_summary = evaluate_batch(batch_inputs, strict_audit=True)
    eval_ok = (
        batch_summary.audit_passed
        and batch_summary.task_success_rate == 1.0
        and (
            batch_summary.canonical_form_compliance_rate == 1.0
            or batch_summary.cfcr_denominator == 0
        )
    )
    if not eval_ok:
        raise ValueError(f"{expected_split} 未通过 evaluator 严格审计：{batch_summary}")
    return sem_audit, eval_ok


def _build_private_manifest_and_guard(
    *,
    skeletons: Sequence[SemanticSkeleton],
    candidates: Sequence[CorpusCandidate],
    test_seed: int,
    nl_seed: int | None,
    source_mode: str,
    category_quotas: Mapping[str, int],
    holdout_groups: Sequence[str],
    lock_stage: str = "candidate",
    review_origin: str = "unreviewed_candidate",
    parent_candidate_lock_sha256: str | None = None,
    blind_review_summary: Mapping[str, Any] | None = None,
) -> tuple[PrivateTestLockManifest, PublicLeakageGuardManifest, bytes, bytes]:
    sk_bytes = _serialize_records_jsonl([sk.to_dict() for sk in skeletons])
    cand_bytes = _serialize_records_jsonl([c.to_dict() for c in candidates])

    sem_fps = [skeleton_semantic_fingerprint(sk) for sk in skeletons]
    hf_fps = sorted(
        {
            skeleton_semantic_fingerprint(sk)
            for sk in skeletons
            if sk.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS
        }
    )
    text_hashes = [hash_normalized_text(c.user_text) for c in candidates]
    core_hashes = sorted({hash_surface_core_text(c.user_text) for c in candidates})
    source_dist = dict(sorted(Counter(c.data_source for c in candidates).items()))
    license_dist = dict(sorted(Counter(c.license["status"] for c in candidates).items()))
    cat_dist = dict(sorted(Counter(c.category for c in candidates).items()))

    public_guard = PublicLeakageGuardManifest.build(
        lock_stage=lock_stage,
        sample_count=len(candidates),
        holdout_combo_groups=holdout_groups,
    )
    eligible = lock_stage == "final_accepted" and review_origin == "formal_human"

    body = {
        "protocol_version": PROTOCOL_VERSION,
        "split": "test",
        "lock_stage": lock_stage,
        "review_origin": review_origin,
        "formal_evaluation_eligible": eligible,
        "test_seed": test_seed,
        "nl_seed": nl_seed,
        "source_mode": source_mode,
        "category_quotas": dict(category_quotas),
        "sample_count": len(candidates),
        "holdout_combo_groups": sorted(set(holdout_groups)),
        "test_skeleton_ids": [sk.skeleton_id for sk in skeletons],
        "test_semantic_fingerprints": sem_fps,
        "test_high_freedom_semantic_fingerprints": hf_fps,
        "test_text_hashes": text_hashes,
        "test_surface_core_hashes": core_hashes,
        "skeletons_sha256": _sha256_bytes(sk_bytes),
        "candidates_sha256": _sha256_bytes(cand_bytes),
        "source_distribution": source_dist,
        "license_status_distribution": license_dist,
        "category_distribution": cat_dist,
        "semantic_audit_passed": True,
        "evaluator_audit_passed": True,
        "parent_candidate_lock_sha256": parent_candidate_lock_sha256,
        "blind_review_summary": dict(blind_review_summary) if blind_review_summary is not None else None,
        "public_guard_sha256": public_guard.guard_sha256,
    }
    manifest = PrivateTestLockManifest.from_dict(
        {**body, "manifest_sha256": _canonical_json_sha256(body)}
    )
    return manifest, public_guard, sk_bytes, cand_bytes


def _write_test_isolated_artifacts(
    output_dir: Path,
    *,
    sk_bytes: bytes,
    cand_bytes: bytes,
    manifest: PrivateTestLockManifest,
    public_guard: PublicLeakageGuardManifest,
    prefix: str = "",
) -> dict[str, str]:
    iso_dir = Path(output_dir) / "test_isolated"
    iso_dir.mkdir(parents=True, exist_ok=True)
    sk_path = iso_dir / f"{prefix}test_skeletons.jsonl"
    cand_path = iso_dir / f"{prefix}test_candidates.jsonl"
    lock_name = f"private_{prefix}test_lock_manifest.json"
    sha_name = f"private_{prefix}test_lock_manifest.sha256"
    lock_path = iso_dir / lock_name
    sha_path = iso_dir / sha_name
    guard_path = iso_dir / f"{prefix}public_leakage_guard.json"

    # 封存清单最后写出，重复封存只能复用内容相同的既有文件。
    payloads = {
        sk_path: sk_bytes,
        cand_path: cand_bytes,
        sha_path: (manifest.manifest_sha256 + "\n").encode("utf-8"),
        guard_path: (json.dumps(public_guard.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        lock_path: (json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }

    def require_matching_file(path: Path, payload: bytes) -> None:
        actual = path.read_bytes()
        if path == sha_path:
            actual = actual.replace(b"\r\n", b"\n")
        if actual != payload:
            raise ValueError(f"既有封存文件与本次封存内容不一致，拒绝覆盖：{path.name}")

    for path, payload in payloads.items():
        if path.exists():
            require_matching_file(path, payload)
    for path, payload in payloads.items():
        try:
            with path.open("xb") as handle:
                handle.write(payload)
        except FileExistsError:
            require_matching_file(path, payload)
    return {
        f"{prefix}test_skeletons": str(sk_path),
        f"{prefix}test_candidates": str(cand_path),
        f"{prefix}test_lock_manifest": str(lock_path),
        f"{prefix}test_lock_sha256": str(sha_path),
        f"{prefix}public_leakage_guard": str(guard_path),
    }


def build_and_lock_test_split(
    *,
    test_seed: int = 731099,
    nl_seed: int = 42,
    category_quotas: Mapping[str, int] = DEFAULT_TEST_CATEGORY_QUOTAS,
    pool_samples_per_node: int | None = None,
    holdout_ratio: float = 0.5,
    explicit_holdout_groups: Sequence[str] | None = None,
    source_mode: str = "ohf_plus_template",
    near_dup_threshold: float = 0.82,
    output_dir: Path | None = None,
) -> TestLockBundle:
    """
    开发流程快速验证用测试集构建入口（内部使用模板/OHF 候选）。
    正式 1000 条 Astra+Carbon 离线人工分批命题请使用 `init_external_test_workspace` ->
    `export_next_proposition_batch` -> `import_proposition_batch` -> `seal_external_test_workspace`。
    """
    if type(test_seed) is not int or type(nl_seed) is not int:
        raise ValueError("test_seed 与 nl_seed 必须为严格整型")
    quotas = _validate_category_quotas(category_quotas, "test")
    if pool_samples_per_node is None:
        max_cat = max(quotas.values())
        pool_samples_per_node = max(5, (max_cat // 14) + 5)

    pool = generate_split_skeletons(
        seed=test_seed, split="test", samples_per_node=pool_samples_per_node
    )
    holdout_groups = select_holdout_combo_groups(
        pool,
        seed=test_seed,
        holdout_ratio=holdout_ratio,
        explicit_groups=explicit_holdout_groups,
        max_groups=max(1, quotas["domain_composition"] // 2),
    )
    skeletons, candidates = _sample_stratified_pairs(
        pool,
        quotas,
        seed=test_seed,
        nl_seed=nl_seed,
        source_mode=source_mode,
        required_combo_groups=frozenset(holdout_groups),
        near_dup_threshold=near_dup_threshold,
    )
    sem_audit, _ = _audit_single_split(
        skeletons,
        candidates,
        expected_split="test",
        require_full_branch_coverage=False,
        near_dup_threshold=near_dup_threshold,
    )
    manifest, public_guard, sk_bytes, cand_bytes = _build_private_manifest_and_guard(
        skeletons=skeletons,
        candidates=candidates,
        test_seed=test_seed,
        nl_seed=nl_seed,
        source_mode=source_mode,
        category_quotas=quotas,
        holdout_groups=holdout_groups,
        lock_stage="candidate",
        review_origin="unreviewed_candidate",
    )

    written: dict[str, str] = {}
    if output_dir is not None:
        written = _write_test_isolated_artifacts(
            Path(output_dir),
            sk_bytes=sk_bytes,
            cand_bytes=cand_bytes,
            manifest=manifest,
            public_guard=public_guard,
        )

    return TestLockBundle(
        skeletons=skeletons,
        candidates=candidates,
        manifest=manifest,
        public_guard=public_guard,
        semantic_audit=sem_audit,
        written_files=written,
    )


# ---------------------------------------------------------------------------
# 离线小批量手工外部命题工作流（默认每批 10 条，断点续作，不引入 API 或浏览器自动化）
# ---------------------------------------------------------------------------

def _workspace_paths(workspace_dir: Path) -> dict[str, Path]:
    ws = Path(workspace_dir) / "test_isolated" / "proposition_workspace"
    return {
        "root": ws,
        "batches": ws / "batches",
        "plan": ws / "shard_plan_private.json",
        "plan_sha": ws / "shard_plan_private.sha256",
        "progress": ws / "progress.json",
        "accepted": ws / "accepted_propositions.jsonl",
        "candidate_lock": ws.parent / "private_test_lock_manifest.json",
    }


def _load_verified_proposition_plan(
    workspace_dir: Path,
    *,
    trusted_plan_sha256: str | Path | None = None,
) -> tuple[dict[str, Any], str]:
    paths = _workspace_paths(workspace_dir)
    if not paths["plan"].exists():
        raise FileNotFoundError(f"尚未初始化外部命题工作区：{paths['plan']}")
    raw_bytes = paths["plan"].read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    sha_source: str | Path = (
        trusted_plan_sha256 if trusted_plan_sha256 is not None else paths["plan_sha"]
    )
    if isinstance(sha_source, Path) and not sha_source.exists():
        raise FileNotFoundError(f"缺少分片计划可信摘要文件：{sha_source}")
    expected_sha = _read_trusted_hash(sha_source)
    if actual_sha != expected_sha:
        raise ValueError(
            f"分片计划与可信 SHA-256 不一致：expected={expected_sha}, actual={actual_sha}"
        )
    plan = json.loads(raw_bytes.decode("utf-8"))
    if plan.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"分片计划协议版本不匹配：{plan.get('protocol_version')!r}")
    return plan, actual_sha


def _load_accepted_candidates_map(
    accepted_path: Path, sk_map: Mapping[str, SemanticSkeleton]
) -> dict[str, CorpusCandidate]:
    accepted: dict[str, CorpusCandidate] = {}
    if not accepted_path.exists():
        return accepted
    for line in accepted_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        sk_id = raw.get("skeleton_id")
        sk = sk_map.get(sk_id)
        if sk is None:
            raise ValueError(f"已导入记录包含未知 skeleton_id={sk_id!r}")
        cand = CorpusCandidate.from_dict(raw, skeleton=sk)
        if cand.skeleton_id in accepted:
            raise ValueError(f"已导入记录存在重复 skeleton_id={cand.skeleton_id}")
        accepted[cand.skeleton_id] = cand
    return accepted


def get_proposition_workspace_status(
    workspace_dir: Path,
    *,
    trusted_plan_sha256: str | Path | None = None,
) -> dict[str, Any]:
    """查询离线手工外部命题工作区进度（不依赖内存状态，可直接断点续作）。"""
    paths = _workspace_paths(workspace_dir)
    plan, plan_sha = _load_verified_proposition_plan(
        workspace_dir, trusted_plan_sha256=trusted_plan_sha256
    )
    progress = json.loads(paths["progress"].read_text(encoding="utf-8"))
    sk_map = {
        item["skeleton_id"]: SemanticSkeleton.from_dict(item)
        for item in plan["skeletons"]
    }
    accepted = _load_accepted_candidates_map(paths["accepted"], sk_map)

    by_source: dict[str, Any] = {}
    for src in PROPOSITION_SOURCES:
        src_batches = [b for b in plan["batches"] if b["source"] == src]
        target_count = sum(len(b["skeleton_ids"]) for b in src_batches)
        imported_count = sum(
            1
            for b in src_batches
            for sid in b["skeleton_ids"]
            if sid in accepted
        )
        next_pending = next(
            (
                b["batch_id"]
                for b in src_batches
                if progress["batches"][b["batch_id"]]["status"] != "imported"
            ),
            None,
        )
        by_source[src] = {
            "target": target_count,
            "imported": imported_count,
            "remaining": target_count - imported_count,
            "batch_count": len(src_batches),
            "next_pending_batch": next_pending,
            "per_category_target": dict(plan["per_source_category_quotas"][src]),
        }

    total_target = len(sk_map)
    imported_total = len(accepted)
    all_imported = (
        imported_total == total_target
        and all(info["status"] == "imported" for info in progress["batches"].values())
    )
    return {
        "workspace_dir": str(paths["root"]),
        "trusted_plan_sha256": plan_sha,
        "batch_size": plan["batch_size"],
        "total_target": total_target,
        "imported_total": imported_total,
        "remaining_total": total_target - imported_total,
        "by_source": by_source,
        "batches": progress["batches"],
        "ready_to_seal": all_imported,
    }


def _sample_stratified_skeletons_only(
    pool: Sequence[SemanticSkeleton],
    category_quotas: Mapping[str, int],
    *,
    seed: int,
    required_combo_groups: frozenset[str] = frozenset(),
    forbidden_combo_groups: frozenset[str] = frozenset(),
    forbidden_skeleton_ids: frozenset[str] = frozenset(),
    forbidden_high_freedom_fps: frozenset[str] = frozenset(),
    seen_all_semantic_fps: frozenset[str] = frozenset(),
    node_caps: Mapping[str, int] | None = None,
    reserve_one_per_node: bool = False,
) -> list[SemanticSkeleton]:
    """对语义骨架分层抽样，预留模式每个可用节点最多取一条，补齐配额由后续抽样执行。"""
    rng = random.Random(f"external_stratified:{seed}")
    by_cat_node: dict[str, dict[str, list[SemanticSkeleton]]] = {
        cat: defaultdict(list) for cat in VALID_CATEGORIES
    }
    eligible_pool: list[SemanticSkeleton] = []
    for sk in pool:
        if sk.combo_group in forbidden_combo_groups or sk.skeleton_id in forbidden_skeleton_ids:
            continue
        fp = skeleton_semantic_fingerprint(sk)
        if sk.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS and fp in forbidden_high_freedom_fps:
            continue
        eligible_pool.append(sk)
        by_cat_node[sk.category][sk.taxonomy_node_id].append(sk)
    for cat in VALID_CATEGORIES:
        for rows in by_cat_node[cat].values():
            rng.shuffle(rows)

    selected: list[SemanticSkeleton] = []
    selected_ids: set[str] = set()
    used_fps: set[str] = set(seen_all_semantic_fps)
    cat_counts: Counter[str] = Counter()
    node_counts: Counter[str] = Counter()

    if required_combo_groups:
        by_group: dict[str, list[SemanticSkeleton]] = defaultdict(list)
        for sk in eligible_pool:
            if sk.combo_group in required_combo_groups:
                by_group[sk.combo_group].append(sk)
        for grp in sorted(required_combo_groups):
            chosen = next(
                (
                    sk
                    for sk in by_group.get(grp, [])
                    if sk.skeleton_id not in selected_ids
                    and cat_counts[sk.category] < category_quotas[sk.category]
                    and (node_caps is None or node_counts[sk.taxonomy_node_id] < node_caps.get(sk.taxonomy_node_id, len(pool)))
                ),
                None,
            )
            if chosen is None:
                raise ValueError(f"类别配额不足以容纳必需留出组合组：{grp}")
            selected.append(chosen)
            selected_ids.add(chosen.skeleton_id)
            used_fps.add(skeleton_semantic_fingerprint(chosen))
            cat_counts[chosen.category] += 1
            node_counts[chosen.taxonomy_node_id] += 1

    for cat in VALID_CATEGORIES:
        target = category_quotas[cat]
        node_ids = sorted(by_cat_node[cat].keys())
        rng.shuffle(node_ids)
        for novel_fp_only in (True, False):
            cursors = {nid: 0 for nid in node_ids}
            while cat_counts[cat] < target:
                progressed = False
                for nid in node_ids:
                    if cat_counts[cat] >= target:
                        break
                    if reserve_one_per_node and node_counts[nid]:
                        continue
                    if node_caps is not None and nid in node_caps and node_counts[nid] >= node_caps[nid]:
                        continue
                    rows = by_cat_node[cat][nid]
                    while cursors[nid] < len(rows):
                        sk = rows[cursors[nid]]
                        cursors[nid] += 1
                        if sk.skeleton_id in selected_ids:
                            continue
                        fp = skeleton_semantic_fingerprint(sk)
                        if novel_fp_only and fp in used_fps:
                            continue
                        selected.append(sk)
                        selected_ids.add(sk.skeleton_id)
                        used_fps.add(fp)
                        cat_counts[cat] += 1
                        node_counts[nid] += 1
                        progressed = True
                        break
                if not progressed:
                    break
        if cat_counts[cat] < target and not reserve_one_per_node:
            raise ValueError(f"类别 {cat!r} 骨架池数量不足：目标={target}，实际={cat_counts[cat]}")

    return sorted(selected, key=lambda s: (s.category, s.taxonomy_node_id, s.skeleton_id))


def init_external_test_workspace(
    *,
    workspace_dir: Path,
    test_seed: int = 731099,
    category_quotas: Mapping[str, int] = DEFAULT_TEST_CATEGORY_QUOTAS,
    batch_size: int = 10,
    pool_samples_per_node: int | None = None,
    finite_node_cap: int | None = None,
    holdout_ratio: float = 0.5,
    explicit_holdout_groups: Sequence[str] | None = None,
    prior_skeletons: Sequence[SemanticSkeleton] = (),
) -> dict[str, Any]:
    """
    初始化（或安全恢复）离线手工分批外部命题工作区。

    特性：
    - 默认 `batch_size=10`（支持配置为 `25` 等任意正整数）；
    - 默认正式配额 1000 条时，Astra 与 Carbon 各分片 500 条，各类别严格 `125/125/125/125`；
    - 可显式设置有限状态节点上限，设置后默认从每节点 400 条骨架中抽样；
    - 若工作区已存在且参数一致，则校验 `shard_plan_private.sha256` 后直接返回当前断点进度，
      不覆盖已导入的批次记录；若参数不一致则报错拦截。
    """
    if type(test_seed) is not int:
        raise ValueError(f"test_seed 必须为严格整型，收到 {test_seed!r}")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size 必须为正整数，收到 {batch_size!r}")
    if finite_node_cap is not None and (type(finite_node_cap) is not int or finite_node_cap < 1):
        raise ValueError(f"有限状态节点上限必须为正整数，收到 {finite_node_cap!r}")

    quotas = _validate_category_quotas(category_quotas, "external_test")
    for cat, q in quotas.items():
        if q % 2 != 0:
            raise ValueError(
                f"外部双模型均分命题要求类别 {cat!r} 配额为偶数，收到 {q}"
            )

    # 追试在已有材料之后命题。把潜在暴露的骨架版本绑定到新计划，续作时核对。
    prior_sha = _sha256_bytes(_serialize_records_jsonl(
        sk.to_dict() for sk in prior_skeletons
    )) if prior_skeletons else None
    paths = _workspace_paths(workspace_dir)
    if paths["plan"].exists():
        existing_plan, _ = _load_verified_proposition_plan(workspace_dir)
        pool_size_changed = (
            pool_samples_per_node is not None
            and "pool_samples_per_node" in existing_plan
            and pool_samples_per_node != existing_plan["pool_samples_per_node"]
        )
        cap_changed = finite_node_cap is not None and finite_node_cap != existing_plan.get("finite_node_cap")
        if (
            existing_plan["test_seed"] != test_seed
            or existing_plan["category_quotas"] != quotas
            or existing_plan.get("prior_skeletons_sha256") != prior_sha
            or existing_plan["batch_size"] != batch_size
            or pool_size_changed
            or cap_changed
        ):
            raise ValueError(
                "已存在外部命题工作区且初始化参数与当前调用不一致，拒绝覆盖既有进度"
            )
        return get_proposition_workspace_status(workspace_dir)

    if paths["candidate_lock"].exists():
        raise ValueError("候选测试集已封存，请在独立的新目录初始化命题工作区")

    if pool_samples_per_node is None:
        pool_samples_per_node = (
            _DEFAULT_SKELETON_POOL_PER_NODE if finite_node_cap is not None
            else max(5, (max(quotas.values()) // 14) + 6)
        )

    pool = generate_split_skeletons(
        seed=test_seed, split="test", samples_per_node=pool_samples_per_node
    )
    prior_fps = frozenset(skeleton_semantic_fingerprint(sk) for sk in prior_skeletons)
    prior_ids = {sk.skeleton_id for sk in prior_skeletons}
    prior_groups = {sk.combo_group for sk in prior_skeletons}
    if prior_skeletons:
        pool = [sk for sk in pool if sk.skeleton_id not in prior_ids and
                (sk.taxonomy_node_id not in _HIGH_FREEDOM_NODE_IDS or
                 skeleton_semantic_fingerprint(sk) not in prior_fps)]
    holdout_groups = select_holdout_combo_groups(
        [sk for sk in pool if sk.combo_group not in prior_groups] if prior_skeletons else pool,
        seed=test_seed,
        holdout_ratio=holdout_ratio,
        explicit_groups=explicit_holdout_groups,
        max_groups=max(1, quotas["domain_composition"] // 2),
    )
    skeletons = _sample_stratified_skeletons_only(
        pool,
        quotas,
        seed=test_seed,
        required_combo_groups=frozenset(holdout_groups),
        seen_all_semantic_fps=prior_fps,
        node_caps=(
            compute_recommended_finite_node_caps(quotas, finite_max_per_node=finite_node_cap)
            if finite_node_cap is not None else None
        ),
    )

    per_source_cat = {
        src: {cat: quotas[cat] // 2 for cat in VALID_CATEGORIES}
        for src in PROPOSITION_SOURCES
    }
    by_source_skeletons: dict[str, list[SemanticSkeleton]] = {"astra": [], "carbon": []}
    for cat in VALID_CATEGORIES:
        cat_rows = [sk for sk in skeletons if sk.category == cat]
        shuffled = list(cat_rows)
        random.Random(f"shard_split:{test_seed}:{cat}").shuffle(shuffled)
        half = len(shuffled) // 2
        by_source_skeletons["astra"].extend(shuffled[:half])
        by_source_skeletons["carbon"].extend(shuffled[half:])

    # 确定性批内与批次切分顺序
    for src in PROPOSITION_SOURCES:
        by_source_skeletons[src].sort(key=lambda s: (s.category, s.taxonomy_node_id, s.skeleton_id))

    batches: list[dict[str, Any]] = []
    progress_batches: dict[str, dict[str, Any]] = {}
    for src in PROPOSITION_SOURCES:
        rows = by_source_skeletons[src]
        for idx, start in enumerate(range(0, len(rows), batch_size), start=1):
            chunk = rows[start : start + batch_size]
            batch_id = f"{src}_batch_{idx:03d}"
            batches.append(
                {
                    "batch_id": batch_id,
                    "source": src,
                    "data_source": EXTERNAL_SOURCE_BY_SHARD[src],
                    "skeleton_ids": [sk.skeleton_id for sk in chunk],
                    "category_counts": dict(sorted(Counter(sk.category for sk in chunk).items())),
                }
            )
            progress_batches[batch_id] = {
                "source": src,
                "expected_count": len(chunk),
                "imported_count": 0,
                "status": "pending",
            }

    plan_payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "split": "test",
        "test_seed": test_seed,
        "batch_size": batch_size,
        "category_quotas": quotas,
        "pool_samples_per_node": pool_samples_per_node,
        "finite_node_cap": finite_node_cap,
        "per_source_category_quotas": per_source_cat,
        "holdout_combo_groups": list(holdout_groups),
        "skeletons": [sk.to_dict() for sk in skeletons],
        "batches": batches,
    }
    if prior_sha:
        plan_payload["prior_skeletons_sha256"] = prior_sha
    plan_bytes = (json.dumps(plan_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    plan_sha = _sha256_bytes(plan_bytes)

    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["batches"].mkdir(parents=True, exist_ok=True)
    paths["plan"].write_bytes(plan_bytes)
    paths["plan_sha"].write_text(plan_sha + "\n", encoding="utf-8")
    paths["accepted"].write_bytes(b"")
    paths["progress"].write_bytes(
        (json.dumps({"batches": progress_batches}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    return get_proposition_workspace_status(workspace_dir, trusted_plan_sha256=plan_sha)


def export_next_proposition_batch(
    workspace_dir: Path,
    *,
    source: str,
    batch_id: str | None = None,
    trusted_plan_sha256: str | Path | None = None,
) -> dict[str, Any] | None:
    """
    导出指定命题方（astra / carbon）的下一批手工离线命题任务（不含 canonical_reference）。
    若该命题方全部批次均已完成导入，返回 None。
    """
    if source not in PROPOSITION_SOURCES:
        raise ValueError(f"source 必须为 {PROPOSITION_SOURCES}，收到 {source!r}")
    paths = _workspace_paths(workspace_dir)
    plan, _ = _load_verified_proposition_plan(
        workspace_dir, trusted_plan_sha256=trusted_plan_sha256
    )
    progress = json.loads(paths["progress"].read_text(encoding="utf-8"))

    target_batch = None
    if batch_id is not None:
        for b in plan["batches"]:
            if b["batch_id"] == batch_id:
                if b["source"] != source:
                    raise ValueError(f"批次 {batch_id!r} 属于 {b['source']!r}，不属于 {source!r}")
                target_batch = b
                break
        if target_batch is None:
            raise ValueError(f"未知 batch_id：{batch_id!r}")
    else:
        for b in plan["batches"]:
            if b["source"] == source and progress["batches"][b["batch_id"]]["status"] != "imported":
                target_batch = b
                break

    if target_batch is None:
        return None

    sk_map = {item["skeleton_id"]: item for item in plan["skeletons"]}
    task_records: list[dict[str, Any]] = []
    for sid in target_batch["skeleton_ids"]:
        sk = sk_map[sid]
        # 严禁向外部命题包导出 canonical_reference，保持逻辑真值仅由规则引擎控制
        task_records.append(
            {
                "batch_id": target_batch["batch_id"],
                "proposition_source": source,
                "skeleton_id": sk["skeleton_id"],
                "category": sk["category"],
                "taxonomy_node_id": sk["taxonomy_node_id"],
                "style_tier": sk["style_tier"],
                "raw_intent": sk["raw_intent"],
                "nl_generation_constraints": sk["nl_generation_constraints"],
            }
        )

    tasks_path = paths["batches"] / f"{target_batch['batch_id']}_tasks.jsonl"
    prompt_path = paths["batches"] / f"{target_batch['batch_id']}_prompt.md"
    tasks_path.write_bytes(_serialize_records_jsonl(task_records))

    prompt_text = (
        f"# 离线手工命题批次任务：{target_batch['batch_id']}（命题方：{source}）\n\n"
        f"- 样本条数：{len(task_records)} 条\n"
        "- 请严格依据每条记录的 `raw_intent` 与 `nl_generation_constraints` 生成自然中文指令 `user_text`。\n"
        "- 不得增删子句语义、不得补全缺失槽位或把模糊指代具体化、不得自行更改场景或错误条件。\n"
        "- 输出每条 JSON 行格式（放入导入文件）：\n"
        f'  `{{"skeleton_id": "...", "proposition_source": "{source}", "user_text": "..."}}`\n'
    )
    prompt_path.write_text(prompt_text, encoding="utf-8")

    cur_status = progress["batches"][target_batch["batch_id"]]["status"]
    if cur_status == "pending":
        progress["batches"][target_batch["batch_id"]]["status"] = "exported"
        paths["progress"].write_bytes(
            (json.dumps(progress, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )

    return {
        "batch_id": target_batch["batch_id"],
        "source": source,
        "item_count": len(task_records),
        "skeleton_ids": list(target_batch["skeleton_ids"]),
        "tasks_path": str(tasks_path),
        "prompt_path": str(prompt_path),
    }


def import_proposition_batch(
    workspace_dir: Path,
    *,
    batch_id: str,
    rows_or_path: Sequence[Mapping[str, Any]] | Path,
    trusted_plan_sha256: str | Path | None = None,
    near_dup_threshold: float = 0.82,
) -> dict[str, Any]:
    """
    封存前导入单批命题结果，并校验完整性、真值绑定、命题来源与跨批次重复。
    校验通过后写入导入记录，封存后禁止重新导入。
    """
    paths = _workspace_paths(workspace_dir)
    plan, plan_sha = _load_verified_proposition_plan(
        workspace_dir, trusted_plan_sha256=trusted_plan_sha256
    )
    if paths["candidate_lock"].exists():
        raise ValueError("候选测试集已封存，禁止重新导入命题批次")
    batch_meta = next((b for b in plan["batches"] if b["batch_id"] == batch_id), None)
    if batch_meta is None:
        raise ValueError(f"未知 batch_id：{batch_id!r}")

    if isinstance(rows_or_path, Path):
        rows: list[Mapping[str, Any]] = [
            json.loads(line)
            for line in rows_or_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        rows = list(rows_or_path)

    expected_ids = list(batch_meta["skeleton_ids"])
    if len(rows) != len(expected_ids):
        raise ValueError(
            f"批次 {batch_id!r} 条数不符：expected={len(expected_ids)}, actual={len(rows)}"
        )

    seen_row_ids: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("导入行必须为 JSON 对象")
        sid = row.get("skeleton_id")
        if not _is_non_empty_str(sid):
            raise ValueError("导入行缺少有效 skeleton_id")
        seen_row_ids.append(str(sid))

    if len(set(seen_row_ids)) != len(seen_row_ids):
        raise ValueError(f"批次 {batch_id!r} 导入存在重复 skeleton_id")
    if set(seen_row_ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(seen_row_ids))
        extra = sorted(set(seen_row_ids) - set(expected_ids))
        raise ValueError(
            f"批次 {batch_id!r} skeleton_id 集合不匹配：遗漏={missing}，多余或错配分片={extra}"
        )

    sk_map = {
        item["skeleton_id"]: SemanticSkeleton.from_dict(item)
        for item in plan["skeletons"]
    }
    expected_source = batch_meta["source"]
    expected_data_source = EXTERNAL_SOURCE_BY_SHARD[expected_source]

    batch_candidates: list[CorpusCandidate] = []
    for row in rows:
        sid = str(row["skeleton_id"])
        sk = sk_map[sid]
        if row.get("proposition_source") != expected_source:
            raise ValueError(
                f"骨架 {sid} 命题来源错配：expected={expected_source!r}, actual={row.get('proposition_source')!r}"
            )
        user_text = row.get("user_text")
        if not _is_non_empty_str(user_text):
            raise ValueError(f"骨架 {sid} 的 user_text 必须为非空字符串")
        if "canonical_reference" in row and row["canonical_reference"] != sk.canonical_reference:
            raise ValueError(f"骨架 {sid} 外部命题不得修改或覆盖规则引擎标准答案")

        lic = row.get("license")
        if lic is None:
            license_dict = {
                "status": "pending_review",
                "identifier": None,
                "source_ref": f"offline_manual_subscription:{expected_source}:{batch_id}",
            }
        elif isinstance(lic, Mapping):
            license_dict = dict(lic)
        else:
            raise ValueError(f"骨架 {sid} license 字段必须为对象")

        review_meta = default_candidate_review_meta()
        review_meta["notes"] = [
            f"离线小批量手工命题导入（分片={expected_source}, 批次={batch_id}），已绑定规则引擎标准答案。"
        ]
        identity = [
            expected_data_source,
            batch_id,
            plan_sha,
            sid,
            str(user_text),
        ]
        cand_id = "cand_" + hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        cand = CorpusCandidate.from_dict(
            {
                "candidate_id": cand_id,
                "skeleton_id": sid,
                "user_text": str(user_text),
                "canonical_reference": sk.canonical_reference,
                "taxonomy_node_id": sk.taxonomy_node_id,
                "category": sk.category,
                "style_tier": sk.style_tier,
                "combo_group": sk.combo_group,
                "intent_structure_group": sk.intent_structure_group,
                "split": "test",
                "data_source": expected_data_source,
                "license": license_dict,
                "generator_version": f"offline_manual_{expected_source}_v1",
                "seed": None,
                "review_meta": review_meta,
            },
            skeleton=sk,
        )
        batch_candidates.append(cand)

    # 批次内唯一性与近似重复检查
    intra_dups = find_near_duplicate_pairs(batch_candidates, threshold=near_dup_threshold)
    if intra_dups:
        raise ValueError(f"批次 {batch_id!r} 内部存在重复或近似重复文本：{intra_dups[:3]}")

    # 与其他已导入批次之间的文本去重与近似重复检查
    existing_map = _load_accepted_candidates_map(paths["accepted"], sk_map)
    other_accepted = [
        cand for sid, cand in existing_map.items() if sid not in set(expected_ids)
    ]
    cross_batch_dups = find_near_duplicate_pairs(
        batch_candidates, other_accepted, threshold=near_dup_threshold
    )
    if cross_batch_dups:
        raise ValueError(
            f"批次 {batch_id!r} 与已导入批次存在重复或近似重复文本：{cross_batch_dups[:3]}"
        )

    # 写入导入记录前再次确认候选测试集尚未封存。
    if paths["candidate_lock"].exists():
        raise ValueError("候选测试集已封存，禁止重新导入命题批次")
    merged_map = {**existing_map, **{c.skeleton_id: c for c in batch_candidates}}
    ordered_records = [
        merged_map[item["skeleton_id"]].to_dict()
        for item in plan["skeletons"]
        if item["skeleton_id"] in merged_map
    ]
    paths["accepted"].write_bytes(_serialize_records_jsonl(ordered_records))

    progress = json.loads(paths["progress"].read_text(encoding="utf-8"))
    progress["batches"][batch_id]["imported_count"] = len(batch_candidates)
    progress["batches"][batch_id]["status"] = "imported"
    paths["progress"].write_bytes(
        (json.dumps(progress, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    return get_proposition_workspace_status(workspace_dir, trusted_plan_sha256=plan_sha)


def seal_external_test_workspace(
    workspace_dir: Path,
    *,
    trusted_plan_sha256: str | Path,
    near_dup_threshold: float = 0.82,
) -> TestLockBundle:
    """
    在离线命题批次全部导入后审计并封存为候选测试锁。
    缺漏任意批次或骨架时拒绝封存，只允许重复封存内容一致的记录。
    """
    paths = _workspace_paths(workspace_dir)
    plan, _ = _load_verified_proposition_plan(
        workspace_dir, trusted_plan_sha256=trusted_plan_sha256
    )
    progress = json.loads(paths["progress"].read_text(encoding="utf-8"))
    not_done = [
        bid for bid, info in progress["batches"].items() if info["status"] != "imported"
    ]
    if not_done:
        raise ValueError(f"尚有 {len(not_done)} 个命题批次未完成导入，禁止封存：{not_done[:5]}")

    skeletons = [SemanticSkeleton.from_dict(item) for item in plan["skeletons"]]
    sk_map = {sk.skeleton_id: sk for sk in skeletons}
    accepted_map = _load_accepted_candidates_map(paths["accepted"], sk_map)
    if set(accepted_map.keys()) != set(sk_map.keys()):
        missing = sorted(set(sk_map.keys()) - set(accepted_map.keys()))
        raise ValueError(f"已导入候选与计划骨架不一致，缺少：{missing[:5]}")

    candidates = [accepted_map[sk.skeleton_id] for sk in skeletons]
    expected_source_quotas = {
        EXTERNAL_SOURCE_BY_SHARD[src]: sum(cats.values())
        for src, cats in plan["per_source_category_quotas"].items()
    }
    expected_per_source_cats = {
        EXTERNAL_SOURCE_BY_SHARD[src]: cats
        for src, cats in plan["per_source_category_quotas"].items()
    }
    sem_audit, _ = _audit_single_split(
        skeletons,
        candidates,
        expected_split="test",
        require_full_branch_coverage=False,
        expected_source_quotas=expected_source_quotas,
        expected_per_source_category_quotas=expected_per_source_cats,
        near_dup_threshold=near_dup_threshold,
    )

    manifest, public_guard, sk_bytes, cand_bytes = _build_private_manifest_and_guard(
        skeletons=skeletons,
        candidates=candidates,
        test_seed=int(plan["test_seed"]),
        nl_seed=None,
        source_mode="external_offline_astra_carbon",
        category_quotas=plan["category_quotas"],
        holdout_groups=plan["holdout_combo_groups"],
        lock_stage="candidate",
        review_origin="unreviewed_candidate",
    )
    written = _write_test_isolated_artifacts(
        Path(workspace_dir),
        sk_bytes=sk_bytes,
        cand_bytes=cand_bytes,
        manifest=manifest,
        public_guard=public_guard,
    )
    return TestLockBundle(
        skeletons=skeletons,
        candidates=candidates,
        manifest=manifest,
        public_guard=public_guard,
        semantic_audit=sem_audit,
        written_files=written,
    )


# ---------------------------------------------------------------------------
# 跨切分防泄漏审计与二阶段 train/val 构建（REV-03/04/05）
# ---------------------------------------------------------------------------

def _audit_skeleton_split_isolation(
    lock: PrivateTestLockManifest,
    train_skeletons: Sequence[SemanticSkeleton],
    val_skeletons: Sequence[SemanticSkeleton],
    *,
    max_in_dist_semantic_overlap_ratio: float,
    train_seed: int | None,
    val_seed: int | None,
) -> dict[str, Any]:
    """检查训练和验证骨架的种子、留出组合及跨切分语义隔离。"""
    violations: list[str] = []

    if train_seed is not None and val_seed is not None:
        if len({lock.test_seed, train_seed, val_seed}) != 3:
            violations.append(
                f"test/train/val 不得复用随机种子：test={lock.test_seed}, train={train_seed}, val={val_seed}"
            )
    elif train_seed is not None and train_seed == lock.test_seed:
        violations.append(f"train_seed({train_seed}) 与 test_seed({lock.test_seed}) 不得相同")
    elif val_seed is not None and val_seed == lock.test_seed:
        violations.append(f"val_seed({val_seed}) 与 test_seed({lock.test_seed}) 不得相同")

    holdout_set = set(lock.holdout_combo_groups)
    test_sk_ids = set(lock.test_skeleton_ids)
    test_sem_fps = set(lock.test_semantic_fingerprints)
    test_hf_fps = set(lock.test_high_freedom_semantic_fingerprints)

    train_sk_ids = {sk.skeleton_id for sk in train_skeletons}
    val_sk_ids = {sk.skeleton_id for sk in val_skeletons}
    train_combos = {sk.combo_group for sk in train_skeletons}
    val_combos = {sk.combo_group for sk in val_skeletons}

    if holdout_set & train_combos:
        violations.append(f"组合留出泄漏至 train：{sorted(holdout_set & train_combos)}")
    if holdout_set & val_combos:
        violations.append(f"组合留出泄漏至 val：{sorted(holdout_set & val_combos)}")

    if test_sk_ids & train_sk_ids:
        violations.append("test 与 train 存在重复 skeleton_id")
    if test_sk_ids & val_sk_ids:
        violations.append("test 与 val 存在重复 skeleton_id")
    if train_sk_ids & val_sk_ids:
        violations.append("train 与 val 存在重复 skeleton_id")

    # 不依赖 split 前缀的语义指纹重叠分析（REV-03）
    train_fps = {skeleton_semantic_fingerprint(sk) for sk in train_skeletons}
    val_fps = {skeleton_semantic_fingerprint(sk) for sk in val_skeletons}
    train_hf_fps = {
        skeleton_semantic_fingerprint(sk)
        for sk in train_skeletons
        if sk.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS
    }
    val_hf_fps = {
        skeleton_semantic_fingerprint(sk)
        for sk in val_skeletons
        if sk.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS
    }

    hf_tt = len(test_hf_fps & train_hf_fps)
    hf_tv = len(test_hf_fps & val_hf_fps)
    hf_tr_val = len(train_hf_fps & val_hf_fps)
    if hf_tt:
        violations.append(f"test 与 train 存在 {hf_tt} 个高自由度叶节点原始意图语义重叠")
    if hf_tv:
        violations.append(f"test 与 val 存在 {hf_tv} 个高自由度叶节点原始意图语义重叠")
    if hf_tr_val:
        violations.append(f"train 与 val 存在 {hf_tr_val} 个高自由度叶节点原始意图语义重叠")

    in_dist_tt = len((test_sem_fps & train_fps) - test_hf_fps)
    in_dist_tv = len((test_sem_fps & val_fps) - test_hf_fps)
    in_dist_tr_val = len((train_fps & val_fps) - train_hf_fps)

    tt_ratio = len(test_sem_fps & train_fps) / max(1, min(len(test_sem_fps), len(train_fps)))
    tv_ratio = len(test_sem_fps & val_fps) / max(1, min(len(test_sem_fps), len(val_fps)))
    tr_val_ratio = len(train_fps & val_fps) / max(1, min(len(train_fps), len(val_fps)))
    if tt_ratio > max_in_dist_semantic_overlap_ratio:
        violations.append(
            f"test 与 train 总体语义指纹重叠率过高({tt_ratio:.3f} > {max_in_dist_semantic_overlap_ratio})"
        )
    if tv_ratio > max_in_dist_semantic_overlap_ratio:
        violations.append(
            f"test 与 val 总体语义指纹重叠率过高({tv_ratio:.3f} > {max_in_dist_semantic_overlap_ratio})"
        )
    if tr_val_ratio > max_in_dist_semantic_overlap_ratio:
        violations.append(
            f"train 与 val 总体语义指纹重叠率过高({tr_val_ratio:.3f} > {max_in_dist_semantic_overlap_ratio})"
        )

    return {
        "passed": not violations,
        "violation_count": len(violations),
        "violations": violations,
        "holdout_combo_group_count": len(holdout_set),
        "high_freedom_semantic_overlap": {
            "test_train": hf_tt,
            "test_val": hf_tv,
            "train_val": hf_tr_val,
        },
        "in_dist_low_card_semantic_overlap": {
            "test_train": in_dist_tt,
            "test_val": in_dist_tv,
            "train_val": in_dist_tr_val,
        },
        "semantic_overlap_ratios": {
            "test_train": round(tt_ratio, 4),
            "test_val": round(tv_ratio, 4),
            "train_val": round(tr_val_ratio, 4),
        },
    }


def audit_split_isolation(
    private_test_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    train_skeletons: Sequence[SemanticSkeleton],
    train_candidates: Sequence[CorpusCandidate],
    val_skeletons: Sequence[SemanticSkeleton],
    val_candidates: Sequence[CorpusCandidate],
    *,
    trusted_lock_sha256: str | Path,
    test_candidates: Sequence[CorpusCandidate] | None = None,
    max_in_dist_semantic_overlap_ratio: float = 0.35,
    near_dup_threshold: float = 0.82,
    train_seed: int | None = None,
    val_seed: int | None = None,
) -> dict[str, Any]:
    """
    执行基于可信测试锁的跨切分隔离、内容指纹与近似重复独立审计：
    1. 校验 `trusted_lock_sha256`；
    2. 检查随机种子不复用（若传入 train_seed/val_seed）；
    3. 检查组合留出组 0 泄漏、`skeleton_id` 0 重叠；
    4. 检查高自由度叶节点语义指纹 0 重叠，并统计有限状态低自由度节点的合理同分布意图重叠比例；
    5. 检查精确标准化文本、核心句面文本及成对近似重复文本（含 test/train/val 两两之间）均为 0；
    6. 执行 `train` 与 `val` 单切分 1:1 双射、唯一性与契约纯度检查。
    """
    lock = verify_manifest_trusted_hash(private_test_lock, trusted_lock_sha256)
    skeleton_audit = _audit_skeleton_split_isolation(
        lock,
        train_skeletons,
        val_skeletons,
        max_in_dist_semantic_overlap_ratio=max_in_dist_semantic_overlap_ratio,
        train_seed=train_seed,
        val_seed=val_seed,
    )
    violations = list(skeleton_audit["violations"])

    # 校验 train 与 val 各自的 1:1 双射及切分纯度
    for split_name, sks, cands in (
        ("train", train_skeletons, train_candidates),
        ("val", val_skeletons, val_candidates),
    ):
        try:
            _audit_single_split(
                sks,
                cands,
                expected_split=split_name,
                near_dup_threshold=near_dup_threshold,
            )
        except ValueError as err:
            violations.append(str(err))

    test_text_hashes = set(lock.test_text_hashes)
    test_core_hashes = set(lock.test_surface_core_hashes)

    # 精确文本、句面核心及成对近似重复检查
    train_hashes = {hash_normalized_text(c.user_text) for c in train_candidates}
    val_hashes = {hash_normalized_text(c.user_text) for c in val_candidates}
    train_core = {hash_surface_core_text(c.user_text) for c in train_candidates}
    val_core = {hash_surface_core_text(c.user_text) for c in val_candidates}

    tt_text = len(test_text_hashes & train_hashes)
    tv_text = len(test_text_hashes & val_hashes)
    tr_val_text = len(train_hashes & val_hashes)
    if tt_text:
        violations.append(f"test 与 train 存在 {tt_text} 条标准化文本重叠")
    if tv_text:
        violations.append(f"test 与 val 存在 {tv_text} 条标准化文本重叠")
    if tr_val_text:
        violations.append(f"train 与 val 存在 {tr_val_text} 条标准化文本重叠")

    tt_core = len(test_core_hashes & train_core)
    tv_core = len(test_core_hashes & val_core)
    tr_val_core = len(train_core & val_core)
    if tt_core:
        violations.append(f"test 与 train 存在 {tt_core} 条句面核心近似重复")
    if tv_core:
        violations.append(f"test 与 val 存在 {tv_core} 条句面核心近似重复")
    if tr_val_core:
        violations.append(f"train 与 val 存在 {tr_val_core} 条句面核心近似重复")

    tv_near = find_near_duplicate_pairs(
        train_candidates, val_candidates, threshold=near_dup_threshold
    )
    if tv_near:
        violations.append(f"train 与 val 存在 {len(tv_near)} 对近似重复候选：{tv_near[:3]}")

    test_train_near: list[dict[str, Any]] = []
    test_val_near: list[dict[str, Any]] = []
    if test_candidates is not None:
        if _sha256_bytes(_serialize_records_jsonl([c.to_dict() for c in test_candidates])) != lock.candidates_sha256:
            violations.append("传入的 test_candidates 与测试锁 candidates_sha256 不一致")
        test_train_near = find_near_duplicate_pairs(
            test_candidates, train_candidates, threshold=near_dup_threshold
        )
        test_val_near = find_near_duplicate_pairs(
            test_candidates, val_candidates, threshold=near_dup_threshold
        )
        if test_train_near:
            violations.append(
                f"test 与 train 存在 {len(test_train_near)} 对近似重复候选：{test_train_near[:3]}"
            )
        if test_val_near:
            violations.append(
                f"test 与 val 存在 {len(test_val_near)} 对近似重复候选：{test_val_near[:3]}"
            )

    return {
        **skeleton_audit,
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "train_test_text_overlap": tt_text,
        "val_test_text_overlap": tv_text,
        "train_val_text_overlap": tr_val_text,
        "surface_core_overlap": {
            "test_train": tt_core,
            "test_val": tv_core,
            "train_val": tr_val_core,
        },
        "near_duplicate_pair_counts": {
            "train_val": len(tv_near),
            "test_train": len(test_train_near),
            "test_val": len(test_val_near),
        },
    }


def _require_distinct_train_val_seeds(
    lock: PrivateTestLockManifest, train_seed: int, val_seed: int,
) -> None:
    if type(train_seed) is not int or type(val_seed) is not int:
        raise ValueError("train_seed 与 val_seed 必须为严格整型")
    if len({lock.test_seed, train_seed, val_seed}) != 3:
        raise ValueError(
            f"test_seed({lock.test_seed})、train_seed({train_seed}) 与 val_seed({val_seed}) 必须两两不同（REV-03）"
        )


def _semantic_fingerprint_sets(
    skeletons: Sequence[SemanticSkeleton],
) -> tuple[frozenset[str], frozenset[str]]:
    all_fps: set[str] = set()
    high_fps: set[str] = set()
    for skeleton in skeletons:
        fingerprint = skeleton_semantic_fingerprint(skeleton)
        all_fps.add(fingerprint)
        if skeleton.taxonomy_node_id in _HIGH_FREEDOM_NODE_IDS:
            high_fps.add(fingerprint)
    return frozenset(all_fps), frozenset(high_fps)


def _write_export_files(
    paths: Mapping[str, tuple[Path, bytes]], *, preserve_existing: bool,
) -> dict[str, str]:
    """发布数据文件，从内容一致的已有导出安全续作。"""
    if preserve_existing:
        for path, payload in paths.values():
            if path.exists() and path.read_bytes() != payload:
                raise FileExistsError(f"已有导出文件与本次结果不一致：{path}")
    for path, payload in paths.values():
        if not preserve_existing:
            path.write_bytes(payload)
            continue
        try:
            with path.open("xb") as handle:
                handle.write(payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise
    return {name: str(path) for name, (path, _) in paths.items()}


def build_train_val_skeleton_plan(
    private_test_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    *,
    trusted_lock_sha256: str | Path,
    train_seed: int = 202602,
    val_seed: int = 202603,
    train_quotas: Mapping[str, int] = DEFAULT_TRAIN_CATEGORY_QUOTAS,
    val_quotas: Mapping[str, int] = DEFAULT_VAL_CATEGORY_QUOTAS,
    pool_samples_per_node: int = _DEFAULT_SKELETON_POOL_PER_NODE,
    max_in_dist_semantic_overlap_ratio: float = 0.35,
    output_dir: Path | None = None,
) -> TrainValSkeletonPlan:
    """基于已封存测试集规划教师模型所需的训练与验证骨架，文本另行生成和审计。"""
    lock = verify_manifest_trusted_hash(private_test_lock, trusted_lock_sha256)
    _require_distinct_train_val_seeds(lock, train_seed, val_seed)
    t_quotas = _validate_category_quotas(train_quotas, "train")
    v_quotas = _validate_category_quotas(val_quotas, "val")
    holdout = frozenset(lock.holdout_combo_groups)
    test_ids = frozenset(lock.test_skeleton_ids)
    test_all = frozenset(lock.test_semantic_fingerprints)
    test_high = frozenset(lock.test_high_freedom_semantic_fingerprints)

    # 先为验证集能覆盖的题型各保留一条，再抽取训练骨架。
    val_pool = generate_split_skeletons(seed=val_seed, split="val", samples_per_node=pool_samples_per_node)
    val_caps = compute_recommended_finite_node_caps(v_quotas)
    reserved = _sample_stratified_skeletons_only(
        val_pool, v_quotas, seed=val_seed, forbidden_combo_groups=holdout,
        forbidden_skeleton_ids=test_ids, forbidden_high_freedom_fps=test_high,
        seen_all_semantic_fps=test_all, node_caps=val_caps, reserve_one_per_node=True,
    )
    reserved_ids = frozenset(row.skeleton_id for row in reserved)
    reserved_all, reserved_high = _semantic_fingerprint_sets(reserved)
    train_pool = generate_split_skeletons(seed=train_seed, split="train", samples_per_node=pool_samples_per_node)
    train = _sample_stratified_skeletons_only(
        train_pool, t_quotas, seed=train_seed, forbidden_combo_groups=holdout,
        forbidden_skeleton_ids=test_ids | reserved_ids, forbidden_high_freedom_fps=test_high | reserved_high,
        seen_all_semantic_fps=test_all | reserved_all,
        node_caps=compute_recommended_finite_node_caps(t_quotas),
    )
    train_all, train_high = _semantic_fingerprint_sets(train)
    reserved_cat_counts = Counter(row.category for row in reserved)
    reserved_node_counts = Counter(row.taxonomy_node_id for row in reserved)
    remaining_val = _sample_stratified_skeletons_only(
        val_pool, {cat: target - reserved_cat_counts[cat] for cat, target in v_quotas.items()},
        seed=val_seed, forbidden_combo_groups=holdout,
        forbidden_skeleton_ids=test_ids | reserved_ids | frozenset(row.skeleton_id for row in train),
        forbidden_high_freedom_fps=test_high | train_high, seen_all_semantic_fps=test_all | train_all | reserved_all,
        node_caps={node: cap - reserved_node_counts[node] for node, cap in val_caps.items()},
    )
    val = sorted([*reserved, *remaining_val], key=lambda row: (row.category, row.taxonomy_node_id, row.skeleton_id))
    audit = _audit_skeleton_split_isolation(
        lock, train, val, max_in_dist_semantic_overlap_ratio=max_in_dist_semantic_overlap_ratio,
        train_seed=train_seed, val_seed=val_seed,
    )
    if not audit["passed"]:
        raise ValueError(f"骨架跨切分隔离审计失败：{audit['violations']}")
    audit["reserved_val_node_count"] = len(reserved_node_counts)

    public_guard = lock.to_public_guard()
    written: dict[str, str] = {}
    if output_dir is not None:
        # 仅导出训练和验证骨架、公开防泄漏清单及骨架审计结果。
        directory = Path(output_dir) / "train_val_plan"
        train_bytes = _serialize_records_jsonl([row.to_dict() for row in train])
        val_bytes = _serialize_records_jsonl([row.to_dict() for row in val])
        payloads = {
            "train_skeletons": train_bytes,
            "val_skeletons": val_bytes,
            "public_leakage_guard": (
                json.dumps(public_guard.to_dict(), ensure_ascii=False, indent=2) + "\n"
            ).encode("utf-8"),
            "train_val_plan_manifest": (json.dumps({
                "protocol_version": PROTOCOL_VERSION,
                "public_guard_sha256": public_guard.guard_sha256,
                "train_seed": train_seed,
                "val_seed": val_seed,
                "pool_samples_per_node": pool_samples_per_node,
                "train_quotas": t_quotas,
                "val_quotas": v_quotas,
                "train_skeletons_sha256": _sha256_bytes(train_bytes),
                "val_skeletons_sha256": _sha256_bytes(val_bytes),
                "skeleton_isolation_audit": audit,
            }, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        }
        directory.mkdir(parents=True, exist_ok=True)
        paths = {
            name: (directory / f"{name}{'.jsonl' if name.endswith('_skeletons') else '.json'}", payload)
            for name, payload in payloads.items()
        }
        written = _write_export_files(paths, preserve_existing=True)
    return TrainValSkeletonPlan(train, val, public_guard, audit, written)


def _read_hashed_records(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    payload = path.read_bytes()
    if _sha256_bytes(payload) != expected_sha256:
        raise ValueError(f"{path.name} 的 SHA-256 与锁定记录不一致")
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def _export_train_val_bundle(
    train_skeletons: list[SemanticSkeleton],
    train_candidates: list[CorpusCandidate],
    val_skeletons: list[SemanticSkeleton],
    val_candidates: list[CorpusCandidate],
    *,
    public_guard: PublicLeakageGuardManifest,
    isolation_audit: dict[str, Any],
    train_metadata: Mapping[str, Any],
    val_metadata: Mapping[str, Any],
    output_dir: Path | None,
    preserve_existing: bool,
) -> TrainValBundle:
    """导出已经通过审计的训练和验证集及公开防泄漏清单。"""
    train_sk_bytes = _serialize_records_jsonl([row.to_dict() for row in train_skeletons])
    train_cand_bytes = _serialize_records_jsonl([row.to_dict() for row in train_candidates])
    val_sk_bytes = _serialize_records_jsonl([row.to_dict() for row in val_skeletons])
    val_cand_bytes = _serialize_records_jsonl([row.to_dict() for row in val_candidates])

    def describe_split(
        candidates: list[CorpusCandidate],
        metadata: Mapping[str, Any],
        skeleton_bytes: bytes,
        candidate_bytes: bytes,
    ) -> dict[str, Any]:
        return {
            **metadata,
            "sample_count": len(candidates),
            "skeletons_sha256": _sha256_bytes(skeleton_bytes),
            "candidates_sha256": _sha256_bytes(candidate_bytes),
            "source_distribution": dict(sorted(Counter(row.data_source for row in candidates).items())),
            "license_status_distribution": dict(sorted(Counter(row.license["status"] for row in candidates).items())),
            "category_distribution": dict(sorted(Counter(row.category for row in candidates).items())),
            "text_review_status_distribution": dict(sorted(Counter(row.review_meta["status"] for row in candidates).items())),
            "semantic_audit_scope": "skeleton",
            "semantic_audit_passed": True,
            "evaluator_audit_passed": True,
        }

    # 公开产物只记录汇总审计结果，私有测试锁及其样本留在隔离区。
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "public_guard_sha256": public_guard.guard_sha256,
        "test_lock_stage": public_guard.lock_stage,
        "excluded_holdout_combo_groups": list(public_guard.holdout_combo_groups),
        "train": describe_split(train_candidates, train_metadata, train_sk_bytes, train_cand_bytes),
        "val": describe_split(val_candidates, val_metadata, val_sk_bytes, val_cand_bytes),
        "isolation_audit": isolation_audit,
    }
    written: dict[str, str] = {}
    if output_dir is not None:
        directory = Path(output_dir) / "train_val"
        directory.mkdir(parents=True, exist_ok=True)
        files = {
            "train_skeletons": (directory / "train_skeletons.jsonl", train_sk_bytes),
            "train_candidates": (directory / "train_candidates.jsonl", train_cand_bytes),
            "val_skeletons": (directory / "val_skeletons.jsonl", val_sk_bytes),
            "val_candidates": (directory / "val_candidates.jsonl", val_cand_bytes),
            "public_leakage_guard": (
                directory / "public_leakage_guard.json",
                (json.dumps(public_guard.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            ),
            "train_val_manifest": (
                directory / "train_val_manifest.json",
                (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            ),
        }
        written = _write_export_files(files, preserve_existing=preserve_existing)
    return TrainValBundle(
        train_skeletons=train_skeletons,
        train_candidates=train_candidates,
        val_skeletons=val_skeletons,
        val_candidates=val_candidates,
        public_guard=public_guard,
        manifest=manifest,
        isolation_audit=isolation_audit,
        written_files=written,
    )


def finalize_train_val_splits(
    private_test_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    *,
    trusted_lock_sha256: str | Path,
    skeleton_plan_dir: Path,
    candidate_paths: Sequence[Path],
    isolated_test_candidates: Path,
    output_dir: Path | None = None,
) -> TrainValBundle:
    """在隔离环境汇合已选候选，按骨架计划筛查三种切分的重复并导出。"""
    lock = verify_manifest_trusted_hash(private_test_lock, trusted_lock_sha256)
    directory = Path(skeleton_plan_dir)
    plan = json.loads((directory / "train_val_plan_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("骨架计划的协议版本不匹配")
    public_guard = PublicLeakageGuardManifest.from_dict(json.loads(
        (directory / "public_leakage_guard.json").read_text(encoding="utf-8")
    ))
    if public_guard != lock.to_public_guard() or plan.get("public_guard_sha256") != public_guard.guard_sha256:
        raise ValueError("骨架计划和公开防泄漏清单与测试锁不一致")
    train_seed, val_seed = plan.get("train_seed"), plan.get("val_seed")
    _require_distinct_train_val_seeds(lock, train_seed, val_seed)
    test_candidates = [
        CorpusCandidate.from_dict(row)
        for row in _read_hashed_records(Path(isolated_test_candidates), lock.candidates_sha256)
    ]

    skeletons: dict[str, list[SemanticSkeleton]] = {}
    by_skeleton: dict[str, SemanticSkeleton] = {}
    for split in ("train", "val"):
        quotas = _validate_category_quotas(plan.get(f"{split}_quotas"), split)
        rows = _read_hashed_records(directory / f"{split}_skeletons.jsonl", plan.get(f"{split}_skeletons_sha256"))
        skeletons[split] = [SemanticSkeleton.from_dict(row) for row in rows]
        if Counter(row.category for row in skeletons[split]) != quotas:
            raise ValueError(f"{split} 骨架类别配额与计划不一致")
        for row in skeletons[split]:
            if row.split != split or row.skeleton_id in by_skeleton:
                raise ValueError(f"{split} 骨架计划存在切分错配或重复骨架")
            by_skeleton[row.skeleton_id] = row

    candidates_by_skeleton: dict[str, CorpusCandidate] = {}
    candidate_ids: set[str] = set()
    for path in candidate_paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    skeleton_id = raw.get("skeleton_id") if isinstance(raw, dict) else None
                    if not isinstance(skeleton_id, str) or skeleton_id not in by_skeleton:
                        raise ValueError("候选无对应计划骨架")
                    if skeleton_id in candidates_by_skeleton:
                        raise ValueError(f"同一骨架收到多条候选：{skeleton_id}")
                    candidate = CorpusCandidate.from_dict(raw, skeleton=by_skeleton[skeleton_id])
                    if candidate.data_source not in _TRAIN_VAL_DATA_SOURCES:
                        raise ValueError(f"候选数据来源不在训练与验证语料约定范围：{candidate.data_source}")
                    if candidate.candidate_id in candidate_ids:
                        raise ValueError(f"候选 ID 重复：{candidate.candidate_id}")
                except ValueError as exc:
                    raise ValueError(f"{Path(path).name} 第 {line_number} 行：{exc}") from exc
                candidate_ids.add(candidate.candidate_id)
                candidates_by_skeleton[skeleton_id] = candidate

    missing = [skeleton_id for skeleton_id in by_skeleton if skeleton_id not in candidates_by_skeleton]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 条计划骨架的候选，示例：{missing[:5]}")
    candidates = {
        split: [candidates_by_skeleton[row.skeleton_id] for row in skeletons[split]]
        for split in ("train", "val")
    }
    audit = audit_split_isolation(
        lock, skeletons["train"], candidates["train"], skeletons["val"], candidates["val"],
        trusted_lock_sha256=trusted_lock_sha256, test_candidates=test_candidates,
        train_seed=train_seed, val_seed=val_seed,
    )
    if not audit["passed"]:
        raise ValueError(f"训练与验证语料隔离审计失败：{audit['violations']}")
    return _export_train_val_bundle(
        skeletons["train"], candidates["train"], skeletons["val"], candidates["val"],
        public_guard=public_guard,
        isolation_audit=audit,
        train_metadata={"seed": train_seed, "nl_seed": None, "source_mode": "mixed_candidates"},
        val_metadata={"seed": val_seed, "nl_seed": None, "source_mode": "mixed_candidates"},
        output_dir=output_dir,
        preserve_existing=True,
    )


def build_train_val_splits(
    private_test_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    *,
    trusted_lock_sha256: str | Path,
    isolated_test_candidates: Sequence[CorpusCandidate] | None = None,
    train_seed: int = 202602,
    val_seed: int = 202603,
    nl_seed: int = 42,
    train_quotas: Mapping[str, int] = DEFAULT_TRAIN_CATEGORY_QUOTAS,
    val_quotas: Mapping[str, int] = DEFAULT_VAL_CATEGORY_QUOTAS,
    pool_samples_per_node: int | None = None,
    source_mode: str = "ohf_plus_template",
    near_dup_threshold: float = 0.82,
    max_in_dist_semantic_overlap_ratio: float = 0.35,
    output_dir: Path | None = None,
) -> TrainValBundle:
    """
    阶段二：基于经独立可信哈希验证的测试锁，生成物理隔离的 train 与 val。

    安全保证（REV-03/05）：
    - 强制 `test_seed`、`train_seed` 与 `val_seed` 两两互不相同；
    - 向 `output_dir/train_val/` 仅写入最小非敏感 `public_leakage_guard.json` 与
      `train_val_manifest.json`（含 `public_guard_sha256`），绝不泄露 `test_seed`、
      `test_skeleton_ids`、`test_text_hashes` 或测试原文。
    """
    lock = verify_manifest_trusted_hash(private_test_lock, trusted_lock_sha256)
    t_quotas = _validate_category_quotas(train_quotas, "train")
    v_quotas = _validate_category_quotas(val_quotas, "val")

    _require_distinct_train_val_seeds(lock, train_seed, val_seed)
    if type(nl_seed) is not int:
        raise ValueError("nl_seed 必须为严格整型")

    if isolated_test_candidates is None and isinstance(private_test_lock, Path):
        sibling_cands = private_test_lock.parent / "test_candidates.jsonl"
        if sibling_cands.exists():
            isolated_test_candidates = [
                CorpusCandidate.from_dict(json.loads(line))
                for line in sibling_cands.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    if pool_samples_per_node is None:
        max_need = max(max(t_quotas.values()), max(v_quotas.values()))
        pool_samples_per_node = max(10, (max_need // 10) + 12)

    holdout_forbidden = frozenset(lock.holdout_combo_groups)
    test_id_forbidden = frozenset(lock.test_skeleton_ids)
    test_text_forbidden = frozenset(lock.test_text_hashes)
    test_core_forbidden = frozenset(lock.test_surface_core_hashes)
    test_hf_fps = frozenset(lock.test_high_freedom_semantic_fingerprints)
    test_all_fps = frozenset(lock.test_semantic_fingerprints)
    ref_test_cands = list(isolated_test_candidates) if isolated_test_candidates is not None else []

    # 模板路径同时预留骨架和已校验的中文表达，训练抽样避开两者的跨切分冲突。
    val_pool = generate_split_skeletons(
        seed=val_seed, split="val", samples_per_node=pool_samples_per_node
    )
    reserved_skeletons, reserved_candidates = _sample_stratified_pairs(
        val_pool,
        v_quotas,
        seed=val_seed,
        nl_seed=nl_seed + 1,
        source_mode=source_mode,
        forbidden_combo_groups=holdout_forbidden,
        forbidden_skeleton_ids=test_id_forbidden,
        forbidden_text_hashes=test_text_forbidden,
        forbidden_surface_core_hashes=test_core_forbidden,
        forbidden_high_freedom_fps=test_hf_fps,
        seen_all_semantic_fps=test_all_fps,
        forbidden_reference_candidates=ref_test_cands,
        near_dup_threshold=near_dup_threshold,
        reserve_one_per_node=True,
    )
    reserved_ids = frozenset(sk.skeleton_id for sk in reserved_skeletons)
    reserved_text_hashes = frozenset(hash_normalized_text(c.user_text) for c in reserved_candidates)
    reserved_core_hashes = frozenset(hash_surface_core_text(c.user_text) for c in reserved_candidates)
    reserved_all_fps, reserved_hf_fps = _semantic_fingerprint_sets(reserved_skeletons)

    train_pool = generate_split_skeletons(
        seed=train_seed, split="train", samples_per_node=pool_samples_per_node
    )
    train_skeletons, train_candidates = _sample_stratified_pairs(
        train_pool,
        t_quotas,
        seed=train_seed,
        nl_seed=nl_seed,
        source_mode=source_mode,
        forbidden_combo_groups=holdout_forbidden,
        forbidden_skeleton_ids=test_id_forbidden | reserved_ids,
        forbidden_text_hashes=test_text_forbidden | reserved_text_hashes,
        forbidden_surface_core_hashes=test_core_forbidden | reserved_core_hashes,
        forbidden_high_freedom_fps=test_hf_fps | reserved_hf_fps,
        seen_all_semantic_fps=test_all_fps | reserved_all_fps,
        forbidden_reference_candidates=[*ref_test_cands, *reserved_candidates],
        near_dup_threshold=near_dup_threshold,
    )
    _audit_single_split(
        train_skeletons,
        train_candidates,
        expected_split="train",
        near_dup_threshold=near_dup_threshold,
    )

    train_text_hashes = frozenset(hash_normalized_text(c.user_text) for c in train_candidates)
    train_core_hashes = frozenset(hash_surface_core_text(c.user_text) for c in train_candidates)
    train_all_fps, train_hf_fps = _semantic_fingerprint_sets(train_skeletons)
    reserved_counts = Counter(sk.category for sk in reserved_skeletons)
    remaining_skeletons, remaining_candidates = _sample_stratified_pairs(
        val_pool,
        {cat: quota - reserved_counts[cat] for cat, quota in v_quotas.items()},
        seed=val_seed,
        nl_seed=nl_seed + 1,
        source_mode=source_mode,
        forbidden_combo_groups=holdout_forbidden,
        forbidden_skeleton_ids=test_id_forbidden | reserved_ids | frozenset(sk.skeleton_id for sk in train_skeletons),
        forbidden_text_hashes=test_text_forbidden | train_text_hashes | reserved_text_hashes,
        forbidden_surface_core_hashes=test_core_forbidden | train_core_hashes | reserved_core_hashes,
        forbidden_high_freedom_fps=test_hf_fps | train_hf_fps,
        seen_all_semantic_fps=test_all_fps | train_all_fps | reserved_all_fps,
        forbidden_reference_candidates=[*ref_test_cands, *train_candidates, *reserved_candidates],
        near_dup_threshold=near_dup_threshold,
    )
    val_pairs = sorted(
        zip([*reserved_skeletons, *remaining_skeletons], [*reserved_candidates, *remaining_candidates], strict=True),
        key=lambda pair: (pair[0].category, pair[0].taxonomy_node_id, pair[0].skeleton_id),
    )
    val_skeletons = [row for row, _ in val_pairs]
    val_candidates = [row for _, row in val_pairs]
    _audit_single_split(
        val_skeletons,
        val_candidates,
        expected_split="val",
        near_dup_threshold=near_dup_threshold,
    )

    iso_audit = audit_split_isolation(
        lock,
        train_skeletons,
        train_candidates,
        val_skeletons,
        val_candidates,
        trusted_lock_sha256=trusted_lock_sha256,
        test_candidates=isolated_test_candidates,
        max_in_dist_semantic_overlap_ratio=max_in_dist_semantic_overlap_ratio,
        near_dup_threshold=near_dup_threshold,
        train_seed=train_seed,
        val_seed=val_seed,
    )
    if not iso_audit["passed"]:
        raise ValueError(f"跨切分隔离审计失败：{iso_audit['violations']}")

    return _export_train_val_bundle(
        train_skeletons, train_candidates, val_skeletons, val_candidates,
        public_guard=lock.to_public_guard(),
        isolation_audit=iso_audit,
        train_metadata={"seed": train_seed, "nl_seed": nl_seed, "source_mode": source_mode},
        val_metadata={
            "seed": val_seed,
            "nl_seed": nl_seed + 1,
            "source_mode": source_mode,
            "reserved_node_count": len(reserved_skeletons),
        },
        output_dir=output_dir,
        preserve_existing=False,
    )


# ---------------------------------------------------------------------------
# 候选测试锁 -> 模型冻结 -> 隐藏来源盲审替换 -> 最终验收锁生命周期（PROTOCOL §9.3）
# ---------------------------------------------------------------------------

def export_blind_review_sheet(
    skeletons: Sequence[SemanticSkeleton],
    candidates: Sequence[CorpusCandidate],
    candidate_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    *,
    trusted_candidate_lock_sha256: str | Path,
    model_freeze: ModelFreezeRecord,
) -> list[dict[str, Any]]:
    """
    在模型冻结确认后导出盲审表：严格隐藏 data_source、license、generator_version、seed
    等命题来源信息，也不包含任何被测模型在测试集上的输出。
    """
    model_freeze.validate()
    lock = verify_manifest_trusted_hash(candidate_lock, trusted_candidate_lock_sha256)
    if lock.lock_stage != "candidate":
        raise ValueError(f"仅允许从 candidate 阶段测试锁导出盲审表，收到 {lock.lock_stage!r}")

    sk_bytes = _serialize_records_jsonl([sk.to_dict() for sk in skeletons])
    cand_bytes = _serialize_records_jsonl([c.to_dict() for c in candidates])
    if _sha256_bytes(sk_bytes) != lock.skeletons_sha256 or _sha256_bytes(cand_bytes) != lock.candidates_sha256:
        raise ValueError("待盲审样本与候选测试锁记录的文件哈希不一致")

    sk_map = {sk.skeleton_id: sk for sk in skeletons}
    sheet: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates, start=1):
        sk = sk_map[cand.skeleton_id]
        sheet.append(
            {
                "blind_index": idx,
                "skeleton_id": sk.skeleton_id,
                "category": sk.category,
                "taxonomy_node_id": sk.taxonomy_node_id,
                "style_tier": sk.style_tier,
                "raw_intent": sk.raw_intent,
                "canonical_reference": sk.canonical_reference,
                "user_text": cand.user_text,
            }
        )
    return sheet


def finalize_test_lock_after_blind_review(
    *,
    candidate_skeletons: Sequence[SemanticSkeleton],
    candidate_records: Sequence[CorpusCandidate],
    candidate_lock: PrivateTestLockManifest | Mapping[str, Any] | Path,
    trusted_candidate_lock_sha256: str | Path,
    model_freeze: ModelFreezeRecord,
    decisions: Sequence[BlindReviewDecision],
    review_mode: str = "simulated_dev",
    train_skeletons: Sequence[SemanticSkeleton] = (),
    train_candidates: Sequence[CorpusCandidate] = (),
    val_skeletons: Sequence[SemanticSkeleton] = (),
    val_candidates: Sequence[CorpusCandidate] = (),
    near_dup_threshold: float = 0.82,
    output_dir: Path | None = None,
) -> TestLockBundle:
    """
    完成人工盲审（或开发阶段模拟盲审）、剔除/修订/配额内替换并重跑全部审计后，
    签发最终验收测试锁（lock_stage="final_accepted"）。

    安全限制：
    - `review_mode="simulated_dev"` 仅用于开发流程验证，强制写入 `review_origin="simulated_dev"`、
      `formal_evaluation_eligible=False` 与 `human_reviewed=False`，绝不冒充真实人工验收；
    - 仅当 `model_freeze.freeze_mode == "formal"` 且 `review_mode == "formal_human"` 时，
      才签发允许用于正式评估的最终验收锁（`formal_evaluation_eligible=True`）。
    """
    model_freeze.validate()
    if review_mode not in ("simulated_dev", "formal_human"):
        raise ValueError(f"review_mode 非法：{review_mode!r}，允许=('simulated_dev', 'formal_human')")
    if review_mode == "formal_human" and model_freeze.freeze_mode != "formal":
        raise ValueError("formal_human 最终验收要求模型与评分程序先完成 formal 冻结")

    lock = verify_manifest_trusted_hash(candidate_lock, trusted_candidate_lock_sha256)
    if lock.lock_stage != "candidate":
        raise ValueError(f"仅可基于 candidate 测试锁升级为最终验收锁，收到 {lock.lock_stage!r}")

    sk_bytes_in = _serialize_records_jsonl([sk.to_dict() for sk in candidate_skeletons])
    cand_bytes_in = _serialize_records_jsonl([c.to_dict() for c in candidate_records])
    if _sha256_bytes(sk_bytes_in) != lock.skeletons_sha256 or _sha256_bytes(cand_bytes_in) != lock.candidates_sha256:
        raise ValueError("候选测试样本内容与候选测试锁记录的文件哈希不匹配")

    if len(decisions) != len(candidate_skeletons):
        raise ValueError(
            f"盲审决策数({len(decisions)})必须与候选测试集总数({len(candidate_skeletons)})严格相等"
        )
    decision_by_id: dict[str, BlindReviewDecision] = {}
    for dec in decisions:
        if dec.skeleton_id in decision_by_id:
            raise ValueError(f"存在重复的盲审决策 skeleton_id：{dec.skeleton_id}")
        if not _is_non_empty_str(dec.reviewer_id):
            raise ValueError(f"骨架 {dec.skeleton_id} 缺少审核人标识 reviewer_id")
        if dec.action not in ("approve", "revise_text", "replace"):
            raise ValueError(f"不支持的盲审动作：{dec.action!r}")
        if dec.action in ("revise_text", "replace") and not _is_non_empty_str(dec.reason):
            raise ValueError(f"骨架 {dec.skeleton_id} 执行 {dec.action!r} 时必须填写修改/替换原因（PROTOCOL §9.3）")
        decision_by_id[dec.skeleton_id] = dec

    cand_by_sk_id = {c.skeleton_id: c for c in candidate_records}
    if set(decision_by_id.keys()) != set(cand_by_sk_id.keys()):
        missing = sorted(set(cand_by_sk_id.keys()) - set(decision_by_id.keys()))
        extra = sorted(set(decision_by_id.keys()) - set(cand_by_sk_id.keys()))
        raise ValueError(f"盲审决策骨架集合不匹配：缺失={missing}，多余={extra}")

    is_formal_human = review_mode == "formal_human"
    final_review_status = "approved_final_test" if is_formal_human else "simulated_blind_reviewed"

    final_skeletons: list[SemanticSkeleton] = []
    final_candidates: list[CorpusCandidate] = []
    mod_log: list[dict[str, Any]] = []
    approved_count = 0
    revised_count = 0
    replaced_count = 0

    for old_sk in candidate_skeletons:
        old_cand = cand_by_sk_id[old_sk.skeleton_id]
        dec = decision_by_id[old_sk.skeleton_id]

        if dec.action == "approve":
            approved_count += 1
            new_sk = old_sk
            rev_meta = dict(old_cand.review_meta)
            rev_meta["status"] = final_review_status
            rev_meta["human_reviewed"] = is_formal_human
            rev_meta["dedup_checked"] = True
            notes = list(rev_meta.get("notes", []))
            if not is_formal_human:
                notes.append("[SIMULATED_DEV_BLIND_REVIEW] 仅用于开发流程验证，非真实人工验收。")
            rev_meta["notes"] = notes
            new_cand_dict = old_cand.to_dict()
            new_cand_dict["review_meta"] = rev_meta
            final_skeletons.append(new_sk)
            final_candidates.append(CorpusCandidate.from_dict(new_cand_dict, skeleton=new_sk))

        elif dec.action == "revise_text":
            if not _is_non_empty_str(dec.revised_user_text):
                raise ValueError(f"骨架 {old_sk.skeleton_id} revise_text 缺少 revised_user_text")
            revised_count += 1
            new_sk = old_sk
            rev_meta = dict(old_cand.review_meta)
            rev_meta["status"] = final_review_status
            rev_meta["human_reviewed"] = is_formal_human
            rev_meta["dedup_checked"] = True
            notes = list(rev_meta.get("notes", []))
            notes.append(f"盲审修订[{review_mode}]: {dec.reason}")
            rev_meta["notes"] = notes

            new_cand_id = "cand_" + _sha256_bytes(
                json.dumps(
                    [old_cand.data_source, "blind_revised", old_sk.skeleton_id, dec.revised_user_text],
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            new_cand_dict = old_cand.to_dict()
            new_cand_dict["candidate_id"] = new_cand_id
            new_cand_dict["user_text"] = str(dec.revised_user_text)
            new_cand_dict["review_meta"] = rev_meta
            final_skeletons.append(new_sk)
            final_candidates.append(CorpusCandidate.from_dict(new_cand_dict, skeleton=new_sk))
            mod_log.append(
                {
                    "action": "revise_text",
                    "skeleton_id": old_sk.skeleton_id,
                    "reviewer_id": dec.reviewer_id,
                    "reason": dec.reason,
                }
            )

        else:  # replace
            if dec.replacement_skeleton is None or not _is_non_empty_str(dec.replacement_user_text):
                raise ValueError(f"骨架 {old_sk.skeleton_id} replace 缺少 replacement_skeleton 或 replacement_user_text")
            rep_sk = dec.replacement_skeleton
            if rep_sk.split != "test":
                raise ValueError(f"替换骨架 {rep_sk.skeleton_id} 的 split 必须为 'test'，收到 {rep_sk.split!r}")
            if rep_sk.category != old_sk.category:
                raise ValueError(
                    f"替换骨架 {rep_sk.skeleton_id} 违背分层配额保持约束："
                    f"原类别={old_sk.category!r}，替换类别={rep_sk.category!r}"
                )
            replaced_count += 1
            rev_meta = dict(old_cand.review_meta)
            rev_meta["status"] = final_review_status
            rev_meta["human_reviewed"] = is_formal_human
            rev_meta["dedup_checked"] = True
            notes = list(rev_meta.get("notes", []))
            notes.append(f"盲审替换[{review_mode}] 原={old_sk.skeleton_id}: {dec.reason}")
            rev_meta["notes"] = notes

            lic_dict = dict(dec.replacement_license) if dec.replacement_license is not None else dict(old_cand.license)
            new_cand_id = "cand_" + _sha256_bytes(
                json.dumps(
                    [old_cand.data_source, "blind_replaced", rep_sk.skeleton_id, dec.replacement_user_text],
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            new_cand = CorpusCandidate.from_dict(
                {
                    "candidate_id": new_cand_id,
                    "skeleton_id": rep_sk.skeleton_id,
                    "user_text": str(dec.replacement_user_text),
                    "canonical_reference": rep_sk.canonical_reference,
                    "taxonomy_node_id": rep_sk.taxonomy_node_id,
                    "category": rep_sk.category,
                    "style_tier": rep_sk.style_tier,
                    "combo_group": rep_sk.combo_group,
                    "intent_structure_group": rep_sk.intent_structure_group,
                    "split": "test",
                    "data_source": old_cand.data_source,
                    "license": lic_dict,
                    "generator_version": old_cand.generator_version,
                    "seed": old_cand.seed,
                    "review_meta": rev_meta,
                },
                skeleton=rep_sk,
            )
            final_skeletons.append(rep_sk)
            final_candidates.append(new_cand)
            mod_log.append(
                {
                    "action": "replace",
                    "old_skeleton_id": old_sk.skeleton_id,
                    "new_skeleton_id": rep_sk.skeleton_id,
                    "reviewer_id": dec.reviewer_id,
                    "reason": dec.reason,
                }
            )

    # 替换后必须维持原组合留出覆盖且严格维持类别配额与来源配额
    final_combos = {sk.combo_group for sk in final_skeletons}
    missing_holdout = sorted(set(lock.holdout_combo_groups) - final_combos)
    if missing_holdout:
        raise ValueError(f"盲审替换破坏了组合留出覆盖，缺失留出组：{missing_holdout}")

    expected_per_source_cats: dict[str, dict[str, int]] = {}
    for src in lock.source_distribution:
        expected_per_source_cats[src] = dict(
            Counter(c.category for c in candidate_records if c.data_source == src)
        )

    sem_audit, _ = _audit_single_split(
        final_skeletons,
        final_candidates,
        expected_split="test",
        require_full_branch_coverage=False,
        expected_source_quotas=lock.source_distribution,
        expected_per_source_category_quotas=expected_per_source_cats,
        near_dup_threshold=near_dup_threshold,
    )

    blind_summary = {
        "freeze_mode": model_freeze.freeze_mode,
        "review_mode": review_mode,
        "approved_count": approved_count,
        "revised_count": revised_count,
        "replaced_count": replaced_count,
        "modification_log": mod_log,
    }
    final_lock, public_guard, sk_bytes, cand_bytes = _build_private_manifest_and_guard(
        skeletons=final_skeletons,
        candidates=final_candidates,
        test_seed=lock.test_seed,
        nl_seed=lock.nl_seed,
        source_mode=lock.source_mode,
        category_quotas=lock.category_quotas,
        holdout_groups=lock.holdout_combo_groups,
        lock_stage="final_accepted",
        review_origin=review_mode,
        parent_candidate_lock_sha256=lock.manifest_sha256,
        blind_review_summary=blind_summary,
    )

    # 若提供了已构建的 train/val，则必须对更新后的最终测试集重跑完整跨切分隔离与近似重复审计
    if train_skeletons or val_skeletons:
        iso_res = audit_split_isolation(
            final_lock,
            train_skeletons,
            train_candidates,
            val_skeletons,
            val_candidates,
            trusted_lock_sha256=final_lock.manifest_sha256,
            test_candidates=final_candidates,
            near_dup_threshold=near_dup_threshold,
        )
        if not iso_res["passed"]:
            raise ValueError(f"盲审后重新执行跨切分隔离审计失败：{iso_res['violations']}")

    written: dict[str, str] = {}
    if output_dir is not None:
        written = _write_test_isolated_artifacts(
            Path(output_dir),
            sk_bytes=sk_bytes,
            cand_bytes=cand_bytes,
            manifest=final_lock,
            public_guard=public_guard,
            prefix="final_",
        )

    return TestLockBundle(
        skeletons=final_skeletons,
        candidates=final_candidates,
        manifest=final_lock,
        public_guard=public_guard,
        semantic_audit=sem_audit,
        written_files=written,
    )


def verify_lock_for_formal_evaluation(
    lock_or_path: PrivateTestLockManifest | Mapping[str, Any] | Path,
    *,
    trusted_lock_sha256: str | Path,
    allow_simulated_dev: bool = False,
) -> PrivateTestLockManifest:
    """
    正式评估门禁：核验最终验收测试锁。
    - 拒绝尚未完成盲审与冻结的 candidate 阶段测试锁；
    - 默认拒绝 `simulated_dev` 模拟盲审测试锁，防止模拟流程冒充真实人工验收。
    """
    lock = verify_manifest_trusted_hash(lock_or_path, trusted_lock_sha256)
    if lock.lock_stage != "final_accepted":
        raise ValueError(
            f"正式评估仅接受 final_accepted 阶段测试锁，收到 lock_stage={lock.lock_stage!r}"
        )
    if not allow_simulated_dev and not lock.formal_evaluation_eligible:
        raise ValueError(
            f"拒绝非真实人工验收的模拟测试锁用于正式评估：review_origin={lock.review_origin!r}, "
            f"formal_evaluation_eligible={lock.formal_evaluation_eligible}"
        )
    return lock
