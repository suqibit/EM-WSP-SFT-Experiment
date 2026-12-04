"""
模块职责：
定义 HassIL 最小可行性验证阶段的小规模确定性语义骨架（ActionSkeleton）、
标准答案转换器以及 0–100 简体中文数字转换工具。

设计原因：
1. 根据 PROTOCOL.md §7.1，自然语言必须由确定性语义骨架严格控制标准答案，
   不依赖任何外部商业模型生成或修改真值。
2. 针对实测中发现的 HassIL/unicode-rbnf 在 zh-CN 下会输出大写金融数字
   （如“贰拾肆”“捌拾”“壹佰”）的问题，在骨架层提供规范、口语化的简体中文数字
   转换函数，供 HassIL 与纯 Python 生成器共同对比使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# EM 规范定义的 4 个房间标识符及其规范中文名称（仅用于语义验证）
ROOM_DISPLAY_ZH: dict[str, str] = {
    "bedroom": "卧室",
    "living_room": "客厅",
    "study": "书房",
    "kitchen": "厨房",
}

_CN_DIGITS = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")


@dataclass(frozen=True)
class ActionSkeleton:
    """
    单动作确定性语义骨架，描述测试/开发验证样本的目标动作与精确参数。
    """

    skeleton_id: str
    action: str
    parameters: dict[str, Any]


def to_em_reference(skeleton: ActionSkeleton) -> dict[str, Any]:
    """
    将确定性语义骨架转换为符合 TASK_SPEC.md v0.1.0 的标准 JSON 响应字典。
    """
    return {
        "status": "success",
        "actions": [
            {
                "action": skeleton.action,
                "parameters": dict(skeleton.parameters),
            }
        ],
        "reason": None,
    }


def int_to_chinese_numeral(num: int) -> str:
    """
    将 0–100 之间的整数确定性转换为常规口语简体中文数字。

    设计原因：
    EM 任务中亮度范围为 0–100，温度范围为 18–30。
    实测表明 unicode-rbnf 的 zh-CN 规则会同时产出“廿四”“贰拾肆”等非口语变体，
    本函数仅产出“零”“十八”“二十四”“八十”“一百”等日常表达，避免引入噪声。
    """
    if not isinstance(num, int) or isinstance(num, bool) or not (0 <= num <= 100):
        raise ValueError(f"仅支持 0–100 整数，收到: {num!r}")
    if num == 0:
        return "零"
    if num == 100:
        return "一百"
    if num < 10:
        return _CN_DIGITS[num]
    tens, ones = divmod(num, 10)
    tens_part = "十" if tens == 1 else f"{_CN_DIGITS[tens]}十"
    ones_part = "" if ones == 0 else _CN_DIGITS[ones]
    return f"{tens_part}{ones_part}"


def build_dev_skeletons() -> list[ActionSkeleton]:
    """
    构造小规模开发验证用的 18 条确定性骨架，覆盖全部 6 种 EM 动作及关键边界值。

    覆盖情况：
    - set_light: 4 个房间及 True/False 状态
    - set_brightness: 4 个房间及 0 / 50 / 80 / 100 边界与典型值
    - set_temperature: 18 / 24 / 26 / 30 边界与常用值
    - set_ventilation: True / False
    - set_dnd: True / False
    - set_hvac: cool / heat / off 全部模式
    """
    return [
        # 1. set_light（4 条）
        ActionSkeleton("sk_light_01", "set_light", {"room": "bedroom", "state": True}),
        ActionSkeleton("sk_light_02", "set_light", {"room": "living_room", "state": False}),
        ActionSkeleton("sk_light_03", "set_light", {"room": "study", "state": True}),
        ActionSkeleton("sk_light_04", "set_light", {"room": "kitchen", "state": False}),
        # 2. set_brightness（4 条，含 0 与 100 边界）
        ActionSkeleton("sk_bright_01", "set_brightness", {"room": "bedroom", "value": 0}),
        ActionSkeleton("sk_bright_02", "set_brightness", {"room": "living_room", "value": 50}),
        ActionSkeleton("sk_bright_03", "set_brightness", {"room": "study", "value": 80}),
        ActionSkeleton("sk_bright_04", "set_brightness", {"room": "kitchen", "value": 100}),
        # 3. set_temperature（4 条，含 18 与 30 边界）
        ActionSkeleton("sk_temp_01", "set_temperature", {"value": 18}),
        ActionSkeleton("sk_temp_02", "set_temperature", {"value": 24}),
        ActionSkeleton("sk_temp_03", "set_temperature", {"value": 26}),
        ActionSkeleton("sk_temp_04", "set_temperature", {"value": 30}),
        # 4. set_ventilation（2 条）
        ActionSkeleton("sk_vent_01", "set_ventilation", {"state": True}),
        ActionSkeleton("sk_vent_02", "set_ventilation", {"state": False}),
        # 5. set_dnd（2 条）
        ActionSkeleton("sk_dnd_01", "set_dnd", {"state": True}),
        ActionSkeleton("sk_dnd_02", "set_dnd", {"state": False}),
        # 6. set_hvac（3 条，覆盖全部运行模式）
        ActionSkeleton("sk_hvac_01", "set_hvac", {"mode": "cool"}),
        ActionSkeleton("sk_hvac_02", "set_hvac", {"mode": "heat"}),
        ActionSkeleton("sk_hvac_03", "set_hvac", {"mode": "off"}),
    ]
