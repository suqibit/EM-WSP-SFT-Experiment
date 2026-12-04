"""
模块职责：
使用纯 Python 模板与词表实现 6 种 EM 动作的中文自然语言生成，
用于与 HassIL 实现进行同骨架、同词表规模的公平横向对比。

设计原则：
1. 词表与句式与 templates_zh.yaml 保持一致，以便剥离“词表大小差异”，
   单纯比较两种工程实现方式的代码复杂度、可维护性与展开多样性。
2. 同样支持固定随机种子（random.Random(seed)）保证生成结果可复现。
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from prototypes.hassil_mvp.skeletons import (
    ActionSkeleton,
    int_to_chinese_numeral,
    to_em_reference,
)

# 与 templates_zh.yaml 对齐的中文同义词表
_POLITE_PREFIXES = ("", "请", "麻烦", "帮我", "请帮我")
_DE_PARTICLES = ("", "的")
_OPEN_VERBS = ("打开", "开启", "启动")
_CLOSE_VERBS = ("关闭", "关掉", "关上")
_SET_VERBS = ("设为", "调到", "调至", "设置为", "调整到")
_LIGHT_NOUNS = ("灯", "灯光", "照明")
_AC_NOUNS = ("空调", "冷暖空调")
_VENT_NOUNS = ("新风", "新风系统")
_DND_NOUNS = ("勿扰模式", "勿扰", "免打扰模式")
_TEMP_UNITS = ("度", "摄氏度", "℃")
_PERCENT_SUFFIXES = ("", "%")

_ROOM_PHRASES: dict[str, tuple[str, ...]] = {
    "bedroom": ("卧室", "主卧"),
    "living_room": ("客厅",),
    "study": ("书房",),
    "kitchen": ("厨房",),
}

_HVAC_MODE_PHRASES: dict[str, tuple[str, ...]] = {
    "cool": ("制冷", "制冷模式", "冷风模式"),
    "heat": ("制热", "制热模式", "暖风模式"),
    "off": ("关闭", "关掉", "停止运行", "关机"),
}


def _expand_all_python_candidates(skeleton: ActionSkeleton) -> list[str]:
    """
    依据确定性骨架展开纯 Python 模板空间，返回去重且排序后的全部候选句。
    """
    action = skeleton.action
    params = skeleton.parameters
    candidates: set[str] = set()

    if action == "set_light":
        rooms = _ROOM_PHRASES[params["room"]]
        verbs = _OPEN_VERBS if params["state"] else _CLOSE_VERBS
        for p, v, r, de, noun in itertools.product(
            _POLITE_PREFIXES, verbs, rooms, _DE_PARTICLES, _LIGHT_NOUNS
        ):
            candidates.add(f"{p}{v}{r}{de}{noun}")
            candidates.add(f"{p}把{r}{de}{noun}{v}")

    elif action == "set_brightness":
        rooms = _ROOM_PHRASES[params["room"]]
        val = int(params["value"])
        digits_str = str(val)
        words_str = int_to_chinese_numeral(val)
        for p, r, de, sv, suf in itertools.product(
            _POLITE_PREFIXES, rooms, _DE_PARTICLES, _SET_VERBS, _PERCENT_SUFFIXES
        ):
            candidates.add(f"{p}把{r}{de}灯光亮度{sv}{digits_str}{suf}")
            candidates.add(f"{p}{r}亮度{sv}{digits_str}{suf}")
        for p, r, de, sv in itertools.product(
            _POLITE_PREFIXES, rooms, _DE_PARTICLES, _SET_VERBS
        ):
            candidates.add(f"{p}将{r}{de}亮度{sv}百分之{words_str}")
            candidates.add(f"{p}把{r}{de}灯光亮度{sv}百分之{words_str}")

    elif action == "set_temperature":
        val = int(params["value"])
        num_forms = (str(val), int_to_chinese_numeral(val))
        for p, ac, sv, num_txt, unit in itertools.product(
            _POLITE_PREFIXES, _AC_NOUNS, _SET_VERBS, num_forms, _TEMP_UNITS
        ):
            candidates.add(f"{p}把{ac}温度{sv}{num_txt}{unit}")
            candidates.add(f"{p}温度{sv}{num_txt}{unit}")
        for p, ac, num_txt, unit in itertools.product(
            _POLITE_PREFIXES, _AC_NOUNS, num_forms, _TEMP_UNITS
        ):
            candidates.add(f"{p}将{ac}设为{num_txt}{unit}")

    elif action == "set_ventilation":
        verbs = _OPEN_VERBS if params["state"] else _CLOSE_VERBS
        for p, v, noun in itertools.product(_POLITE_PREFIXES, verbs, _VENT_NOUNS):
            candidates.add(f"{p}{v}{noun}")
            candidates.add(f"{p}把{noun}{v}")

    elif action == "set_dnd":
        verbs = _OPEN_VERBS if params["state"] else _CLOSE_VERBS
        action_verb = "进入" if params["state"] else "退出"
        for p, noun in itertools.product(_POLITE_PREFIXES, _DND_NOUNS):
            candidates.add(f"{p}{action_verb}{noun}")
            for v in verbs:
                candidates.add(f"{p}{v}{noun}")

    elif action == "set_hvac":
        modes = _HVAC_MODE_PHRASES[params["mode"]]
        for p, ac, m in itertools.product(_POLITE_PREFIXES, _AC_NOUNS, modes):
            candidates.add(f"{p}把{ac}切换为{m}")
            candidates.add(f"{p}{ac}模式设为{m}")
            candidates.add(f"{p}开启{ac}{m}")

    else:
        raise ValueError(f"未支持的动作类型: {action!r}")

    return sorted(candidates)


def estimate_python_candidate_counts(skeletons: list[ActionSkeleton]) -> dict[str, int]:
    """统计每个骨架在纯 Python 实现下展开的唯一候选句总数。"""
    return {sk.skeleton_id: len(_expand_all_python_candidates(sk)) for sk in skeletons}


def generate_with_python(
    skeletons: list[ActionSkeleton],
    samples_per_skeleton: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    使用纯 Python 模板展开中文指令，并在固定随机种子下确定性抽样。
    """
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for sk in skeletons:
        candidates = _expand_all_python_candidates(sk)
        if len(candidates) <= samples_per_skeleton:
            chosen = list(candidates)
        else:
            chosen = rng.sample(candidates, samples_per_skeleton)

        ref = to_em_reference(sk)
        for idx, utterance in enumerate(chosen, start=1):
            records.append(
                {
                    "sample_id": f"py_{sk.skeleton_id}_{idx}",
                    "skeleton_id": sk.skeleton_id,
                    "action": sk.action,
                    "parameters": dict(sk.parameters),
                    "utterance": utterance,
                    "reference": ref,
                    "seed": seed,
                    "generator": "python",
                }
            )
    return records
