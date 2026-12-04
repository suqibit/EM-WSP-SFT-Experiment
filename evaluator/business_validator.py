"""
模块职责：
依据 TASK_SPEC.md v0.3.0 实现确定性业务逻辑校验器（Business Logic Validator）、
设备级语义等价归约器（Canonicalizer）以及推荐规范输出形式检查器（CFCR Checker）。

校验边界与设计原则（对应 TASK_SPEC.md v0.3.0 §2–§3、§5、§6、§8.1–§8.3）：
1. 职责边界：Schema 仅负责静态结构/枚举/范围校验；本模块负责全部跨字段与跨动作动态业务语义校验。
2. 归约前原始冲突检测（重要）：对于具有边界值等价规约规则的设备（`set_cover` 的 `0/100` 与 `close/open`，
   `set_light` 的 `brightness=0` 与 `state=false`），必须**先跨全部调用收集并检验原始属性是否冲突**
   （例如 `position=100` 与 `position=50` 必须判 `conflicting_actions`），确认无冲突后再执行等价规约。
3. 覆盖全部 6 房间非对称部署与 8 类接口（`set_light`、`set_climate`、`set_cover`、`set_ventilation`、
   `set_dnd`、`set_media`、`control_vacuum`、`query_state`）。
4. 重复动作检测（R07）与推荐规范形式检查（CFCR）。
"""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal
from typing import Any

from evaluator.models import (
    ErrorType,
    ValidationResult,
    canonicalize_action,
    decimal_to_exact_int,
)

# 与 TASK_SPEC.md v0.3.0 §6 一致的三态响应与六类原因定义
VALID_STATUSES = frozenset({"success", "clarify", "rejected"})
CLARIFY_REASONS = frozenset({"missing_parameter", "ambiguous_target"})
REJECTED_REASONS = frozenset(
    {
        "unsupported_action",
        "invalid_parameter",
        "conflicting_actions",
        "irrelevant_request",
    }
)

# 与 TASK_SPEC.md v0.3.0 §2–§3 一致的 6 房间非对称部署与参数允许清单
LIGHT_ROOMS = frozenset({"bedroom", "living_room", "study", "kitchen", "bathroom", "balcony"})
CLIMATE_ROOMS = frozenset({"bedroom", "living_room", "study"})
COVER_ROOMS = frozenset({"bedroom", "living_room", "study", "balcony"})
MEDIA_ROOMS = frozenset({"living_room"})
VACUUM_ROOMS = frozenset({"bedroom", "living_room", "study", "kitchen"})

VALID_LIGHT_COLOR_TEMPS = frozenset({"warm", "neutral", "cool"})
VALID_CLIMATE_MODES = frozenset({"cool", "heat", "dry", "off"})
VALID_FAN_MODES = frozenset({"auto", "low", "medium", "high"})
VALID_COVER_STATES = frozenset({"open", "close"})
VALID_VENTILATION_LEVELS = frozenset({"auto", "low", "medium", "high"})
VALID_MEDIA_PLAYBACK = frozenset({"play", "pause"})
VALID_VACUUM_ACTIONS = frozenset({"start", "pause", "return_to_base"})

QUERY_ROOM_TARGETS: dict[str, frozenset[str]] = {
    "light": LIGHT_ROOMS,
    "temperature": LIGHT_ROOMS,
    "humidity": LIGHT_ROOMS,
    "climate": CLIMATE_ROOMS,
    "cover": COVER_ROOMS,
    "media": MEDIA_ROOMS,
}
QUERY_GLOBAL_TARGETS = frozenset({"ventilation", "dnd", "vacuum"})

ACTION_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "set_light": frozenset({"room", "state", "brightness", "color_temp"}),
    "set_climate": frozenset({"room", "mode", "temperature", "fan_mode"}),
    "set_cover": frozenset({"room", "state", "position"}),
    "set_ventilation": frozenset({"state", "level"}),
    "set_dnd": frozenset({"state"}),
    "set_media": frozenset({"room", "playback", "mute", "volume"}),
    "control_vacuum": frozenset({"action", "room"}),
    "query_state": frozenset({"target", "room"}),
}


def _to_exact_int(value: Any) -> int | None:
    """
    将合法精确整数（int、精确整数 Decimal 或有限整数 float）转为 Python int。
    严格排除 bool（Python 中 isinstance(True, int) 为 True）。
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        return decimal_to_exact_int(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    return None


def _format_device_desc(device_key: tuple[str, str | None]) -> str:
    """将归约后的设备键格式化为可读的中文描述，便于冲突错误定位。"""
    device_type, room = device_key
    if room is not None:
        return f"{device_type}({room})"
    return f"{device_type}(全局)"


def _build_business_error(message: str) -> ValidationResult:
    """构造基础结构或前置业务约束失败的 ValidationResult。"""
    return ValidationResult(
        is_valid=False,
        error_type=ErrorType.BUSINESS_RULE_ERROR.value,
        error_message=message,
        errors=(message,),
    )


def _validate_single_call(
    idx: int,
    act: Any,
) -> tuple[
    tuple[str, str | None] | None,
    dict[str, Any] | None,
    str | None,
    str | None,
]:
    """
    校验单条动作的基础结构/部署矩阵/参数域，并返回归约前的原始合法字段值。

    返回四元组：
    - device_key: ("light"|"climate"|"cover"|"ventilation"|"dnd"|"media"|"vacuum"|"query", scope)
    - raw_fields: 校验后的原始合法字段字典（未做边界值等价规约）
    - structural_error: 违反静态 Schema/部署域/参数范围的错误消息（BUSINESS_RULE_ERROR）
    - internal_conflict_error: 单条动作内部触发的作用域互斥消息（CONFLICTING_ACTIONS）
    """
    if not isinstance(act, dict):
        return None, None, f"actions[{idx}] 必须为对象", None

    action_name = act.get("action")
    params = act.get("parameters")
    if not isinstance(action_name, str) or action_name not in ACTION_ALLOWED_PARAMS:
        return None, None, f"actions[{idx}] 包含未支持的动作: {action_name!r}", None
    if not isinstance(params, dict):
        return None, None, f"actions[{idx}].parameters 必须为对象", None

    unknown_keys = sorted(
        (
            key
            for key in params.keys()
            if not isinstance(key, str) or key not in ACTION_ALLOWED_PARAMS[action_name]
        ),
        key=lambda key: (type(key).__name__, repr(key)),
    )
    if unknown_keys:
        return None, None, f"actions[{idx}] 包含未定义参数: {unknown_keys}", None

    if action_name == "set_light":
        room = params.get("room")
        if not isinstance(room, str) or room not in LIGHT_ROOMS:
            return None, None, f"actions[{idx}] 缺少合法的灯光 room 参数: {room!r}", None
        if not ({"state", "brightness", "color_temp"} & params.keys()):
            return (
                None,
                None,
                f"actions[{idx}] (set_light) 至少须提供 state、brightness 或 color_temp 之一",
                None,
            )
        raw_fields: dict[str, Any] = {}
        if "state" in params:
            if not isinstance(params["state"], bool):
                return None, None, f"actions[{idx}] (set_light) 的 state 必须为布尔值", None
            raw_fields["state"] = params["state"]
        if "brightness" in params:
            b_int = _to_exact_int(params["brightness"])
            if b_int is None or not (0 <= b_int <= 100):
                return None, None, f"actions[{idx}] (set_light) 的 brightness 必须为 0–100 精确整数", None
            raw_fields["brightness"] = b_int
        if "color_temp" in params:
            ct = params["color_temp"]
            if not isinstance(ct, str) or ct not in VALID_LIGHT_COLOR_TEMPS:
                return None, None, f"actions[{idx}] (set_light) 的 color_temp 非法: {ct!r}", None
            raw_fields["color_temp"] = ct
        return ("light", room), raw_fields, None, None

    if action_name == "set_climate":
        room = params.get("room")
        if not isinstance(room, str) or room not in CLIMATE_ROOMS:
            return None, None, f"actions[{idx}] (set_climate) 房间不支持或未安装空调: {room!r}", None
        if not ({"mode", "temperature", "fan_mode"} & params.keys()):
            return (
                None,
                None,
                f"actions[{idx}] (set_climate) 至少须提供 mode、temperature 或 fan_mode 之一",
                None,
            )
        raw_fields = {}
        if "mode" in params:
            mode_val = params["mode"]
            if not isinstance(mode_val, str) or mode_val not in VALID_CLIMATE_MODES:
                return None, None, f"actions[{idx}] (set_climate) 的 mode 非法: {mode_val!r}", None
            raw_fields["mode"] = mode_val
        if "temperature" in params:
            temp_int = _to_exact_int(params["temperature"])
            if temp_int is None or not (18 <= temp_int <= 30):
                return None, None, f"actions[{idx}] (set_climate) 的 temperature 必须为 18–30 精确整数", None
            raw_fields["temperature"] = temp_int
        if "fan_mode" in params:
            fm = params["fan_mode"]
            if not isinstance(fm, str) or fm not in VALID_FAN_MODES:
                return None, None, f"actions[{idx}] (set_climate) 的 fan_mode 非法: {fm!r}", None
            raw_fields["fan_mode"] = fm
        return ("climate", room), raw_fields, None, None

    if action_name == "set_cover":
        room = params.get("room")
        if not isinstance(room, str) or room not in COVER_ROOMS:
            return None, None, f"actions[{idx}] (set_cover) 房间不支持或未安装窗帘: {room!r}", None
        if not ({"state", "position"} & params.keys()):
            return None, None, f"actions[{idx}] (set_cover) 至少须提供 state 或 position 之一", None
        raw_fields = {}
        if "state" in params:
            st = params["state"]
            if not isinstance(st, str) or st not in VALID_COVER_STATES:
                return None, None, f"actions[{idx}] (set_cover) 的 state 非法: {st!r}", None
            raw_fields["state"] = st
        if "position" in params:
            pos_int = _to_exact_int(params["position"])
            if pos_int is None or not (0 <= pos_int <= 100):
                return None, None, f"actions[{idx}] (set_cover) 的 position 必须为 0–100 精确整数", None
            raw_fields["position"] = pos_int
        return ("cover", room), raw_fields, None, None

    if action_name == "set_ventilation":
        if not ({"state", "level"} & params.keys()):
            return None, None, f"actions[{idx}] (set_ventilation) 至少须提供 state 或 level 之一", None
        raw_fields = {}
        if "state" in params:
            if not isinstance(params["state"], bool):
                return None, None, f"actions[{idx}] (set_ventilation) 的 state 必须为布尔值", None
            raw_fields["state"] = params["state"]
        if "level" in params:
            lv = params["level"]
            if not isinstance(lv, str) or lv not in VALID_VENTILATION_LEVELS:
                return None, None, f"actions[{idx}] (set_ventilation) 的 level 非法: {lv!r}", None
            raw_fields["level"] = lv
        return ("ventilation", None), raw_fields, None, None

    if action_name == "set_dnd":
        state_val = params.get("state")
        if "state" not in params or not isinstance(state_val, bool):
            return None, None, f"actions[{idx}] (set_dnd) 缺少合法布尔型 state 参数", None
        return ("dnd", None), {"state": state_val}, None, None

    if action_name == "set_media":
        room = params.get("room")
        if not isinstance(room, str) or room not in MEDIA_ROOMS:
            return None, None, f"actions[{idx}] (set_media) 房间不支持或未安装媒体设备: {room!r}", None
        if not ({"playback", "mute", "volume"} & params.keys()):
            return (
                None,
                None,
                f"actions[{idx}] (set_media) 至少须提供 playback、mute 或 volume 之一",
                None,
            )
        raw_fields = {}
        if "playback" in params:
            pb = params["playback"]
            if not isinstance(pb, str) or pb not in VALID_MEDIA_PLAYBACK:
                return None, None, f"actions[{idx}] (set_media) 的 playback 非法: {pb!r}", None
            raw_fields["playback"] = pb
        if "mute" in params:
            if not isinstance(params["mute"], bool):
                return None, None, f"actions[{idx}] (set_media) 的 mute 必须为布尔值", None
            raw_fields["mute"] = params["mute"]
        if "volume" in params:
            vol_int = _to_exact_int(params["volume"])
            if vol_int is None or not (0 <= vol_int <= 100):
                return None, None, f"actions[{idx}] (set_media) 的 volume 必须为 0–100 精确整数", None
            raw_fields["volume"] = vol_int
        return ("media", room), raw_fields, None, None

    if action_name == "control_vacuum":
        vac_act = params.get("action")
        if not isinstance(vac_act, str) or vac_act not in VALID_VACUUM_ACTIONS:
            return None, None, f"actions[{idx}] (control_vacuum) 的 action 非法: {vac_act!r}", None
        raw_fields = {"action": vac_act}
        conflict_err: str | None = None
        if "room" in params:
            room = params["room"]
            if not isinstance(room, str) or room not in VACUUM_ROOMS:
                return None, None, f"actions[{idx}] (control_vacuum) 房间不支持或扫地机禁入: {room!r}", None
            raw_fields["room"] = room
            if vac_act in {"pause", "return_to_base"}:
                conflict_err = (
                    f"检测到扫地机作用域互斥（违反 R09）：control_vacuum(action={vac_act!r}) "
                    f"针对整机执行，不能指定清扫房间 room={room!r}"
                )
        return ("vacuum", None), raw_fields, None, conflict_err

    # query_state
    target = params.get("target")
    if not isinstance(target, str):
        return None, None, f"actions[{idx}] (query_state) 缺少合法字符串 target", None
    if target in QUERY_GLOBAL_TARGETS:
        if "room" in params:
            return None, None, f"actions[{idx}] (query_state) 全局查询 target={target!r} 不允许携带 room", None
        return ("query", target), {"target": target}, None, None
    if target in QUERY_ROOM_TARGETS:
        room = params.get("room")
        allowed_rooms = QUERY_ROOM_TARGETS[target]
        if not isinstance(room, str) or room not in allowed_rooms:
            return (
                None,
                None,
                f"actions[{idx}] (query_state) 目标 target={target!r} 不支持房间: {room!r}",
                None,
            )
        return ("query", f"{target}:{room}"), {"target": target, "room": room}, None, None
    return None, None, f"actions[{idx}] (query_state) 的 target 非法: {target!r}", None


def _resolve_device_raw_calls(
    device_key: tuple[str, str | None],
    calls: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[str]]:
    """
    依据 TASK_SPEC.md v0.3.0 §8.2 对同一设备的全部原始调用执行：
    第一步：归约前原始同属性与跨属性冲突检测；
    第二步：冲突检查通过后再执行边界值语义等价归约。
    """
    device_type, _ = device_key
    desc = _format_device_desc(device_key)
    conflicts: list[str] = []

    if device_type == "light":
        states = {c["state"] for c in calls if "state" in c}
        brightnesses = {c["brightness"] for c in calls if "brightness" in c}
        color_temps = {c["color_temp"] for c in calls if "color_temp" in c}
        if len(states) > 1:
            conflicts.append(f"检测到同一设备控制目标冲突（违反 R03）：{desc} 同时存在开关目标 {sorted(states)}")
        if len(brightnesses) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突亮度值 {sorted(brightnesses)}")
        if len(color_temps) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突色温 {sorted(color_temps)}")

        has_off = (False in states) or (0 in brightnesses)
        has_pos_bright = any(b > 0 for b in brightnesses)
        if True in states and 0 in brightnesses:
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R03）：{desc} 不能同时要求开启灯光与亮度设为 0")
        if has_off and (has_pos_bright or bool(color_temps)):
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R03/R09）：{desc} 不能同时要求关闭灯光与设定正亮度或色温")
        if conflicts:
            return None, conflicts

        if 0 in brightnesses or states == {False}:
            return {"state": False}, []
        target: dict[str, Any] = {"state": True}
        if brightnesses:
            target["brightness"] = next(iter(brightnesses))
        if color_temps:
            target["color_temp"] = next(iter(color_temps))
        return target, []

    if device_type == "climate":
        modes = {c["mode"] for c in calls if "mode" in c}
        temps = {c["temperature"] for c in calls if "temperature" in c}
        fans = {c["fan_mode"] for c in calls if "fan_mode" in c}
        if len(modes) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突运行模式 {sorted(modes)}")
        if len(temps) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突温度值 {sorted(temps)}")
        if len(fans) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突风速 {sorted(fans)}")
        if "off" in modes and (temps or fans):
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R03/R09）：{desc} 不能同时关闭空调（mode='off'）与设定温度或风速")
        if conflicts:
            return None, conflicts
        target = {}
        if modes:
            target["mode"] = next(iter(modes))
        if temps:
            target["temperature"] = next(iter(temps))
        if fans:
            target["fan_mode"] = next(iter(fans))
        return target, []

    if device_type == "cover":
        # 严格执行“归约前先查原始同属性冲突，再做 0/100 边界值等价归约”
        states = {c["state"] for c in calls if "state" in c}
        positions = {c["position"] for c in calls if "position" in c}
        if len(states) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R09）：{desc} 同时存在开关目标 {sorted(states)}")
        if len(positions) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R09）：{desc} 存在冲突开合度 {sorted(positions)}")
        if "close" in states and any(p > 0 for p in positions):
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R09）：{desc} 不能同时关闭窗帘与设定正开合度")
        if "open" in states and 0 in positions:
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R09）：{desc} 不能同时打开窗帘与设定开合度为 0")
        if conflicts:
            return None, conflicts

        if 0 in positions or states == {"close"}:
            return {"state": "close"}, []
        if 100 in positions or (states == {"open"} and not positions):
            return {"state": "open"}, []
        pos = next(iter(positions))
        return {"state": "open", "position": pos}, []

    if device_type == "ventilation":
        states = {c["state"] for c in calls if "state" in c}
        levels = {c["level"] for c in calls if "level" in c}
        if len(states) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突开关值 {sorted(states)}")
        if len(levels) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R09）：{desc} 存在冲突档位 {sorted(levels)}")
        if False in states and levels:
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R09）：{desc} 不能同时关闭新风与设定档位")
        if conflicts:
            return None, conflicts
        target = {"state": True} if levels else {"state": next(iter(states))}
        if levels:
            target["level"] = next(iter(levels))
        return target, []

    if device_type == "dnd":
        states = {c["state"] for c in calls if "state" in c}
        if len(states) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突目标值 {sorted(states)}")
            return None, conflicts
        return {"state": next(iter(states))}, []

    if device_type == "media":
        playbacks = {c["playback"] for c in calls if "playback" in c}
        mutes = {c["mute"] for c in calls if "mute" in c}
        volumes = {c["volume"] for c in calls if "volume" in c}
        if len(playbacks) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突播放动作 {sorted(playbacks)}")
        if len(mutes) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突静音状态 {sorted(mutes)}")
        if len(volumes) > 1:
            conflicts.append(f"检测到同一设备同一属性冲突（违反 R03）：{desc} 存在冲突音量值 {sorted(volumes)}")
        if True in mutes and any(v > 0 for v in volumes):
            conflicts.append(f"检测到同一设备跨属性冲突（违反 R09）：{desc} 不能同时静音（mute=true）与设定正音量")
        if conflicts:
            return None, conflicts
        target = {}
        if playbacks:
            target["playback"] = next(iter(playbacks))
        if mutes:
            target["mute"] = next(iter(mutes))
        if volumes:
            target["volume"] = next(iter(volumes))
        return target, []

    if device_type == "vacuum":
        actions_seen = {c["action"] for c in calls}
        if len(actions_seen) > 1:
            conflicts.append(f"检测到同一设备动作冲突（违反 R09）：{desc} 存在冲突扫地机动作 {sorted(actions_seen)}")
            return None, conflicts
        vac_act = next(iter(actions_seen))
        if vac_act in {"pause", "return_to_base"}:
            # 携带 room 的作用域冲突已由 _validate_single_call 提前捕获
            return {"action": vac_act}, []
        has_whole = any("room" not in c for c in calls)
        zone_rooms = frozenset(c["room"] for c in calls if "room" in c)
        if has_whole and zone_rooms:
            conflicts.append(f"检测到扫地机作用域冲突（违反 R09）：{desc} 不能同时请求全屋清扫与指定分区清扫")
            return None, conflicts
        if zone_rooms:
            return {"action": "start", "rooms": zone_rooms}, []
        return {"action": "start"}, []

    # query_state（相同 target/room 重复已由 R07 检查）
    return dict(calls[0]), []


def canonicalize_device_targets(
    response: Any,
) -> tuple[bool, dict[tuple[str, str | None], dict[str, Any]] | None, ValidationResult]:
    """
    执行 TASK_SPEC.md v0.3.0 业务逻辑校验，并同步输出规范化后的设备/查询级目标状态字典。
    """
    if not isinstance(response, dict):
        return False, None, _build_business_error("响应对象必须为字典类型")

    status = response.get("status")
    actions = response.get("actions")
    reason = response.get("reason")

    if not isinstance(status, str) or status not in VALID_STATUSES:
        return False, None, _build_business_error(f"非法响应状态: {status!r}")
    if not isinstance(actions, list):
        return False, None, _build_business_error("actions 字段必须为列表类型")

    if status == "clarify":
        if len(actions) != 0:
            return False, None, _build_business_error("clarify 状态下 actions 必须为空列表")
        if not isinstance(reason, str) or reason not in CLARIFY_REASONS:
            return False, None, _build_business_error(f"clarify 状态下 reason 非法: {reason!r}")
        return True, {}, ValidationResult(is_valid=True)

    if status == "rejected":
        if len(actions) != 0:
            return False, None, _build_business_error("rejected 状态下 actions 必须为空列表")
        if not isinstance(reason, str) or reason not in REJECTED_REASONS:
            return False, None, _build_business_error(f"rejected 状态下 reason 非法: {reason!r}")
        return True, {}, ValidationResult(is_valid=True)

    if reason is not None:
        return False, None, _build_business_error(f"success 状态下 reason 必须为 None，实际为: {reason!r}")
    if len(actions) == 0:
        return False, None, _build_business_error("success 状态下 actions 不能为空")

    seen_canonical: set[tuple[str, tuple[tuple[str, tuple[str, Any]], ...]]] = set()
    calls_by_device: dict[tuple[str, str | None], list[dict[str, Any]]] = defaultdict(list)
    conflict_errors: list[str] = []
    duplicate_errors: list[str] = []

    for idx, act in enumerate(actions):
        device_key, raw_fields, structural_err, internal_conflict_err = _validate_single_call(idx, act)
        if structural_err is not None or device_key is None or raw_fields is None:
            return False, None, _build_business_error(structural_err or "动作结构校验失败")

        if internal_conflict_err is not None:
            conflict_errors.append(internal_conflict_err)

        canonical_act = canonicalize_action(act)
        if canonical_act in seen_canonical:
            duplicate_errors.append(
                f"检测到重复动作（违反 R07 去重规则）: {_format_device_desc(device_key)}"
            )
            continue
        seen_canonical.add(canonical_act)
        calls_by_device[device_key].append(raw_fields)

    targets: dict[tuple[str, str | None], dict[str, Any]] = {}
    for device_key, dev_calls in calls_by_device.items():
        resolved, dev_conflicts = _resolve_device_raw_calls(device_key, dev_calls)
        if dev_conflicts:
            conflict_errors.extend(dev_conflicts)
        elif resolved is not None:
            targets[device_key] = resolved

    all_errors = conflict_errors + duplicate_errors
    if conflict_errors:
        return (
            False,
            None,
            ValidationResult(
                is_valid=False,
                error_type=ErrorType.CONFLICTING_ACTIONS.value,
                error_message="; ".join(all_errors),
                errors=tuple(all_errors),
            ),
        )
    if duplicate_errors:
        return (
            False,
            None,
            ValidationResult(
                is_valid=False,
                error_type=ErrorType.DUPLICATE_ACTIONS.value,
                error_message="; ".join(all_errors),
                errors=tuple(all_errors),
            ),
        )

    return True, targets, ValidationResult(is_valid=True)


def validate_business_logic(response: Any) -> ValidationResult:
    """对响应对象执行 TASK_SPEC.md v0.3.0 业务逻辑校验。"""
    _, _, validation_result = canonicalize_device_targets(response)
    return validation_result


def check_canonical_form(
    response: dict[str, Any],
    non_canonical_int_literals: tuple[str, ...] = (),
) -> tuple[bool, tuple[str, ...]]:
    """
    检查已通过校验且语义正确的 success 响应是否严格符合 R08–R09 推荐规范输出形式（CFCR，TASK_SPEC.md v0.3.0 §8.3）。
    """
    if response.get("status") != "success":
        return True, ()

    device_counts: dict[tuple[str, str | None], int] = {}
    used_brightness_zero = False
    missing_positive_state = False
    missing_color_temp_state = False
    used_cover_zero = False
    used_cover_hundred = False
    missing_cover_open_state = False
    missing_vent_level_state = False
    has_non_canonical_numeric = len(non_canonical_int_literals) > 0

    for act in response.get("actions", []):
        if not isinstance(act, dict):
            continue
        action_name = act.get("action")
        params = act.get("parameters")
        if not isinstance(action_name, str) or not isinstance(params, dict):
            continue

        if action_name in {"set_light", "set_climate", "set_cover", "set_media"}:
            raw_room = params.get("room")
            device_key = (action_name, raw_room if isinstance(raw_room, str) else None)
        elif action_name == "control_vacuum":
            raw_room = params.get("room")
            device_key = (
                f"control_vacuum:{params.get('action')}",
                raw_room if isinstance(raw_room, str) else None,
            )
        elif action_name == "query_state":
            target = params.get("target")
            raw_room = params.get("room")
            scope = f"{target}:{raw_room}" if isinstance(raw_room, str) else (str(target) if target else None)
            device_key = ("query_state", scope)
        else:
            device_key = (action_name, None)
        device_counts[device_key] = device_counts.get(device_key, 0) + 1

        if action_name == "set_light":
            if "brightness" in params:
                b_val = _to_exact_int(params["brightness"])
                if b_val == 0:
                    used_brightness_zero = True
                elif b_val is not None and b_val > 0 and params.get("state") is not True:
                    missing_positive_state = True
            if "color_temp" in params and params.get("state") is not True:
                missing_color_temp_state = True

        elif action_name == "set_cover" and "position" in params:
            p_val = _to_exact_int(params["position"])
            if p_val == 0:
                used_cover_zero = True
            elif p_val == 100:
                used_cover_hundred = True
            elif p_val is not None and 1 <= p_val <= 99 and params.get("state") != "open":
                missing_cover_open_state = True

        elif action_name == "set_ventilation" and "level" in params:
            if params.get("state") is not True:
                missing_vent_level_state = True

        for numeric_key in ("brightness", "temperature", "position", "volume"):
            if numeric_key in params and isinstance(params[numeric_key], (float, Decimal)):
                has_non_canonical_numeric = True

    reasons: list[str] = []
    if any(count > 1 for count in device_counts.values()):
        reasons.append("split_device_calls")
    if used_brightness_zero:
        reasons.append("light_off_uses_brightness_zero")
    if missing_positive_state:
        reasons.append("positive_brightness_missing_state")
    if missing_color_temp_state:
        reasons.append("color_temp_missing_state")
    if used_cover_zero:
        reasons.append("cover_close_uses_position_zero")
    if used_cover_hundred:
        reasons.append("cover_open_uses_position_hundred")
    if missing_cover_open_state:
        reasons.append("partial_cover_missing_open_state")
    if missing_vent_level_state:
        reasons.append("ventilation_level_missing_state")
    if has_non_canonical_numeric:
        reasons.append("non_canonical_integer_literal")

    return len(reasons) == 0, tuple(reasons)
