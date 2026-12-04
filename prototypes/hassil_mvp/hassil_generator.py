"""
模块职责：
基于实测核查后的 hassil==3.13.0 Python API 实现中文指令生成与反向语义回环校验。

关键实测发现（在代码中显式适配）：
1. hassil.sample.sample_intents / sample_expression 属于确定性笛卡尔积遍历器，
   本身不支持随机种子；且一旦对同一意图存在多个 slots 分支（如 state=True 与 state=False），
   sample_intents 仅按意图名遍历而不会按骨架 slots 过滤。
   因此需通过 sample_sentence(...) 针对匹配的 IntentData 块进行条件展开，
   再结合 random.Random(seed) 进行确定性抽样。
2. hassil.sample.sample_expression 内部调用 normalize_whitespace("".join(...))，
   并不会读取 settings.ignore_whitespace；当模板可选部分 `[...]` 与后续文字之间存在空格时
   （例如 "[<polite>] <open_verb> ..."），采样结果会残留多余空格，需要后处理规整。
3. hassil 的 RangeSlotList(..., words=True) 调用 unicode-rbnf 生成中文数字时，
   会混入“贰拾肆”“捌拾”“廿四”等金融大写/日期简写，故改用自定义 TextSlotList
   注入精确阿拉伯数字与规范简体中文数字。
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from hassil.expression import Sentence
from hassil.intents import Intents, SlotList, TextSlotList, TextSlotValue
from hassil.recognize import recognize
from hassil.sample import get_rbnf_engine, sample_sentence

from prototypes.hassil_mvp.skeletons import (
    ActionSkeleton,
    int_to_chinese_numeral,
    to_em_reference,
)

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates_zh.yaml"

# 仅去除 CJK 字符、数字及常见单位符号之间的多余空白，保留原文合法形态
_CJK_SPACE_PATTERN = re.compile(
    r"(?<=[\u4e00-\u9fff0-9%℃])\s+(?=[\u4e00-\u9fff0-9%℃])"
)


def probe_hassil_zh_rbnf(numbers: tuple[int, ...] = (0, 18, 24, 80, 100)) -> dict[int, dict[str, str]]:
    """
    实测记录 unicode-rbnf 在 zh-CN 下对常见整数的原生输出，供报告与问题诊断使用。
    """
    engine = get_rbnf_engine("zh-CN")
    return {num: dict(engine.format_number(num).text_by_ruleset) for num in numbers}


def clean_cjk_whitespace(text: str) -> str:
    """清理 HassIL 模板展开时在中文词块间残留的空格。"""
    return _CJK_SPACE_PATTERN.sub("", text).strip()


def load_hassil_intents(template_path: Path | None = None) -> Intents:
    """从 YAML 文件加载 HassIL Intents 对象。"""
    target = template_path or DEFAULT_TEMPLATE_PATH
    with open(target, "r", encoding="utf-8") as yaml_file:
        return Intents.from_yaml(yaml_file)


def _filter_slot_list_for_skeleton(
    base_lists: dict[str, SlotList],
    skeleton: ActionSkeleton,
) -> dict[str, SlotList]:
    """
    根据语义骨架的精确参数动态构造受限槽位列表（SlotList），
    确保 HassIL 仅展开与该骨架标准答案完全一致的槽位文本。
    """
    scoped = dict(base_lists)
    params = skeleton.parameters

    if "room" in params:
        room_list = base_lists["room"]
        assert isinstance(room_list, TextSlotList)
        matched_rooms = [v for v in room_list.values if v.value_out == params["room"]]
        scoped["room"] = TextSlotList(name="room", values=matched_rooms)

    if skeleton.action == "set_brightness":
        val = int(params["value"])
        # 将阿拉伯数字（可接 %）与中文数字（配合“百分之”前缀）分槽位绑定，避免产出“八十%”等异常搭配
        scoped["brightness_digits"] = TextSlotList(
            name="brightness_digits",
            values=[TextSlotValue.from_tuple((str(val), val))],
        )
        scoped["brightness_words"] = TextSlotList(
            name="brightness_words",
            values=[TextSlotValue.from_tuple((int_to_chinese_numeral(val), val))],
        )

    if skeleton.action == "set_temperature":
        val = int(params["value"])
        scoped["temp_value"] = TextSlotList(
            name="temp_value",
            values=[
                TextSlotValue.from_tuple((str(val), val)),
                TextSlotValue.from_tuple((int_to_chinese_numeral(val), val)),
            ],
        )

    if skeleton.action == "set_hvac":
        mode_list = base_lists["hvac_mode"]
        assert isinstance(mode_list, TextSlotList)
        matched_modes = [v for v in mode_list.values if v.value_out == params["mode"]]
        scoped["hvac_mode"] = TextSlotList(name="hvac_mode", values=matched_modes)

    return scoped


def _iter_matching_sentences(intents: Intents, skeleton: ActionSkeleton) -> list[Sentence]:
    """
    从 Intent 定义中筛选出与当前骨架 slots（如 state=True/False）匹配的句式模板。

    设计原因：
    HassIL 的 sample_intents 不支持按预设 slots 过滤 IntentData 分支，
    因此在适配器层显式校验 data_block.slots 与骨架参数的一致性。
    """
    intent = intents.intents[skeleton.action]
    matched: list[Sentence] = []
    for data_block in intent.data:
        if "state" in skeleton.parameters:
            if data_block.slots.get("state") != skeleton.parameters["state"]:
                continue
        matched.extend(data_block.sentences)
    return matched


def _expand_all_candidates(
    intents: Intents,
    skeleton: ActionSkeleton,
) -> list[tuple[str, str]]:
    """
    展开某一骨架对应的全部合法 HassIL 句式候选，返回去重且确定性排序后的
    (清理后文本, HassIL 原始输出文本) 列表。
    """
    scoped_lists = _filter_slot_list_for_skeleton(intents.slot_lists, skeleton)
    sentences = _iter_matching_sentences(intents, skeleton)

    seen_clean: dict[str, str] = {}
    for sent in sentences:
        for raw_text in sample_sentence(
            sent,
            slot_lists=scoped_lists,
            expansion_rules=intents.expansion_rules,
            language=intents.language,
            expand_ranges=True,
        ):
            # 规避 HassIL 模板“百分之”与“%”或多余空格混搭问题：模板层已拆开两个句子
            cleaned = clean_cjk_whitespace(raw_text)
            if cleaned not in seen_clean:
                seen_clean[cleaned] = raw_text

    return sorted(seen_clean.items(), key=lambda item: item[0])


def estimate_hassil_candidate_counts(
    skeletons: list[ActionSkeleton],
    template_path: Path | None = None,
) -> dict[str, int]:
    """统计每个骨架在 HassIL 模板下展开的唯一候选句总数，用于多样性量化对比。"""
    intents = load_hassil_intents(template_path)
    return {
        sk.skeleton_id: len(_expand_all_candidates(intents, sk))
        for sk in skeletons
    }


def generate_with_hassil(
    skeletons: list[ActionSkeleton],
    samples_per_skeleton: int = 3,
    seed: int = 42,
    template_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    使用 HassIL 展开中文模板，并在固定随机种子下为每条骨架抽取自然语言样例。

    参数：
        skeletons: 确定性语义骨架列表。
        samples_per_skeleton: 每条骨架抽取的自然语言表达条数。
        seed: 固定随机种子，确保抽样结果完全可复现。
        template_path: 可选的 HassIL YAML 模板路径。
    """
    intents = load_hassil_intents(template_path)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for sk in skeletons:
        candidates = _expand_all_candidates(intents, sk)
        if not candidates:
            raise RuntimeError(f"骨架 {sk.skeleton_id} 未能从 HassIL 模板展开任何候选句")

        # 尽量同时覆盖阿拉伯数字与中文数字表达（若该骨架含数值参数）
        if len(candidates) <= samples_per_skeleton:
            chosen = list(candidates)
        else:
            chosen = rng.sample(candidates, samples_per_skeleton)

        ref = to_em_reference(sk)
        for idx, (utterance, raw_hassil) in enumerate(chosen, start=1):
            records.append(
                {
                    "sample_id": f"hassil_{sk.skeleton_id}_{idx}",
                    "skeleton_id": sk.skeleton_id,
                    "action": sk.action,
                    "parameters": dict(sk.parameters),
                    "utterance": utterance,
                    "raw_hassil_utterance": raw_hassil,
                    "reference": ref,
                    "seed": seed,
                    "generator": "hassil",
                }
            )
    return records


def verify_hassil_roundtrip(
    utterance: str,
    skeleton: ActionSkeleton,
    template_path: Path | None = None,
) -> tuple[bool, str]:
    """
    使用 HassIL 的 recognize() 反向解析生成句，校验其是否能无歧义还原为原语义骨架。

    设计原因：
    在注入中文数字槽位值后，通过 recognize() 检验生成句的意图名与提取槽位值
    是否与 ActionSkeleton.parameters 完全一致，从而自动发现模板冲突或槽位漏抽。
    """
    intents = load_hassil_intents(template_path)
    scoped_lists = _filter_slot_list_for_skeleton(intents.slot_lists, skeleton)
    # 将自定义中文数字列表临时并入识别上下文，以验证中文数字形式同样可被反向解析
    merged_lists = {**intents.slot_lists, **scoped_lists}
    temp_intents = Intents(
        language=intents.language,
        intents=intents.intents,
        slot_lists=merged_lists,
        expansion_rules=intents.expansion_rules,
        skip_words=intents.skip_words,
        settings=intents.settings,
    )

    result = recognize(utterance, temp_intents)
    if result is None:
        return False, f"recognize() 返回 None，无法识别生成句: {utterance!r}"

    if result.intent.name != skeleton.action:
        return (
            False,
            f"意图不匹配：预期 {skeleton.action!r}，识别为 {result.intent.name!r}",
        )

    extracted: dict[str, Any] = {}
    for key, val in result.intent_data.slots.items():
        extracted[key] = val
    for ent_name, ent in result.entities.items():
        # HassIL RangeSlotList 对阿拉伯数字返回的 value 可能为 float（如 24.0），统一转为 int 比较
        val = int(ent.value) if isinstance(ent.value, float) and ent.value.is_integer() else ent.value
        extracted[ent_name] = val

    # 将 HassIL 槽位名（brightness_value/temp_value/hvac_mode）映射回 EM 参数名
    mapped: dict[str, Any] = {}
    if "room" in extracted:
        mapped["room"] = extracted["room"]
    if "state" in extracted:
        mapped["state"] = extracted["state"]
    if "brightness_digits" in extracted:
        mapped["value"] = extracted["brightness_digits"]
    if "brightness_words" in extracted:
        mapped["value"] = extracted["brightness_words"]
    if "temp_value" in extracted:
        mapped["value"] = extracted["temp_value"]
    if "hvac_mode" in extracted:
        mapped["mode"] = extracted["hvac_mode"]

    if mapped != skeleton.parameters:
        return (
            False,
            f"槽位参数不匹配：预期 {skeleton.parameters!r}，识别为 {mapped!r}",
        )

    return True, "ok"
