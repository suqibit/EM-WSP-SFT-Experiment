"""
模块职责：
实现独立于骨架生成器的确定性业务规则归约引擎（TASK_SPEC.md v0.3.0 R01–R11 & 五级优先级）。

核心处理流程：
1. 纯无关/纯外部通用请求判定（irrelevant_request）；
2. R03 单句自我纠正优先消解（剔除被撤回的口误子句及装饰性礼貌语）；
3. R01 场景展开（S01–S04）与 R02a 显式覆盖（含关联属性清理）/ R02b 显式取消跳过；
4. 有效非场景子句校验（R05/R10 6 房非对称部署、R06 缺参/模糊、参数范围、R08–R09 归约）；
5. 归约前原始同属性与跨属性冲突检测 + R07 兼容合并；
6. R04 原子性裁决与五级优先级选优，输出严格符合 CFCR 规范形式的 canonical_reference
   与基于展开后归一化动作结构的 combo_group（防场景别名绕过）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from data_engineering.models import RuleResolutionResult
from evaluator.business_validator import (
    CLARIFY_REASONS,
    CLIMATE_ROOMS,
    COVER_ROOMS,
    LIGHT_ROOMS,
    MEDIA_ROOMS,
    QUERY_GLOBAL_TARGETS,
    QUERY_ROOM_TARGETS,
    REJECTED_REASONS,
    VACUUM_ROOMS,
    VALID_CLIMATE_MODES,
    VALID_COVER_STATES,
    VALID_FAN_MODES,
    VALID_LIGHT_COLOR_TEMPS,
    VALID_MEDIA_PLAYBACK,
    VALID_VACUUM_ACTIONS,
    VALID_VENTILATION_LEVELS,
)

LIGHT_ROOM_ORDER: tuple[str, ...] = (
    "bedroom",
    "living_room",
    "study",
    "kitchen",
    "bathroom",
    "balcony",
)
CLIMATE_ROOM_ORDER: tuple[str, ...] = ("bedroom", "living_room", "study")
COVER_ROOM_ORDER: tuple[str, ...] = ("bedroom", "living_room", "study", "balcony")
MEDIA_ROOM_ORDER: tuple[str, ...] = ("living_room",)
VACUUM_ROOM_ORDER: tuple[str, ...] = ("bedroom", "living_room", "study", "kitchen")
QUERY_ROOM_TARGET_ORDER: tuple[str, ...] = (
    "light",
    "climate",
    "cover",
    "media",
    "temperature",
    "humidity",
)
QUERY_GLOBAL_TARGET_ORDER: tuple[str, ...] = ("ventilation", "dnd", "vacuum")

ERROR_PRIORITY: tuple[str, ...] = (
    "unsupported_action",
    "invalid_parameter",
    "conflicting_actions",
    "missing_parameter",
    "ambiguous_target",
)
_PRIORITY_RANK: dict[str, int] = {reason: idx for idx, reason in enumerate(ERROR_PRIORITY)}

# TASK_SPEC.md v0.3.0 §4 四项预定义场景配置
SCENE_CONFIGS: dict[str, dict[tuple[str, str | None], dict[str, Any]]] = {
    "S01": {
        ("light", "study"): {"state": True, "brightness": 80, "color_temp": "cool"},
        ("climate", "study"): {"temperature": 24},
        ("dnd", None): {"state": True},
    },
    "S02": {
        ("light", "bedroom"): {"state": False},
        ("cover", "bedroom"): {"state": "close"},
        ("climate", "bedroom"): {"temperature": 26},
        ("dnd", None): {"state": True},
    },
    "S03": {
        ("light", "living_room"): {"state": True, "brightness": 20, "color_temp": "warm"},
        ("cover", "living_room"): {"state": "close"},
        ("dnd", None): {"state": True},
    },
    "S04": {
        **{("light", r): {"state": False} for r in LIGHT_ROOM_ORDER},
        **{("climate", r): {"mode": "off"} for r in CLIMATE_ROOM_ORDER},
        **{("cover", r): {"state": "close"} for r in COVER_ROOM_ORDER},
        ("vacuum", None): {"action": "start"},
    },
}

_BROADCAST_ROOM_ORDERS: dict[str, tuple[str, ...]] = {
    "light": LIGHT_ROOM_ORDER,
    "temperature": LIGHT_ROOM_ORDER,
    "humidity": LIGHT_ROOM_ORDER,
    "climate": CLIMATE_ROOM_ORDER,
    "cover": COVER_ROOM_ORDER,
    "media": MEDIA_ROOM_ORDER,
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _add_defect(
    defects: list[dict[str, Any]],
    rules: list[str],
    *,
    clause_id: str,
    reason: str,
    rule: str,
    detail: str,
) -> None:
    defects.append({"clause_id": clause_id, "reason": reason, "rule": rule, "detail": detail})
    if rule not in rules:
        rules.append(rule)


def _mark_rule(rules: list[str], rule: str) -> None:
    if rule not in rules:
        rules.append(rule)


def _merge_device_target(
    targets: dict[tuple[str, str | None], dict[str, Any]],
    raw_history: dict[tuple[str, str | None], dict[str, set[Any]]],
    device_key: tuple[str, str | None],
    new_reduced: dict[str, Any],
    *,
    raw_fields: dict[str, Any] | None = None,
    clause_id: str,
    defects: list[dict[str, Any]],
    rules: list[str],
) -> None:
    """
    合并设备控制/查询目标；对具边界值等价归约的设备（light/cover）先检查归约前原始冲突再合并。
    """
    device_type, room = device_key
    dev_label = f"{device_type}({room})" if room else device_type

    if raw_fields is not None:
        hist = raw_history[device_key]
        if device_type == "light":
            if "brightness" in raw_fields:
                b = raw_fields["brightness"]
                if hist["brightness"] and b not in hist["brightness"]:
                    _add_defect(
                        defects, rules, clause_id=clause_id, reason="conflicting_actions",
                        rule="R03", detail=f"{dev_label} 原始亮度冲突：{sorted(hist['brightness'])} vs {b}",
                    )
                    return
                hist["brightness"].add(b)
        elif device_type == "cover":
            if "position" in raw_fields:
                p = raw_fields["position"]
                if hist["position"] and p not in hist["position"]:
                    _mark_rule(rules, "R03")
                    _add_defect(
                        defects, rules, clause_id=clause_id, reason="conflicting_actions",
                        rule="R09", detail=f"{dev_label} 原始开合度冲突：{sorted(hist['position'])} vs {p}",
                    )
                    return
                hist["position"].add(p)

    if device_key not in targets:
        targets[device_key] = dict(new_reduced)
        return

    existing = targets[device_key]

    if device_type == "light":
        if existing["state"] != new_reduced["state"]:
            if "color_temp" in existing or "color_temp" in new_reduced:
                _mark_rule(rules, "R09")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 开关状态冲突：{existing['state']} vs {new_reduced['state']}",
            )
            return
        if "brightness" in existing and "brightness" in new_reduced and existing["brightness"] != new_reduced["brightness"]:
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 亮度冲突：{existing['brightness']} vs {new_reduced['brightness']}",
            )
            return
        if "color_temp" in existing and "color_temp" in new_reduced and existing["color_temp"] != new_reduced["color_temp"]:
            _mark_rule(rules, "R09")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 色温冲突：{existing['color_temp']} vs {new_reduced['color_temp']}",
            )
            return
        if existing == new_reduced:
            _mark_rule(rules, "R07")
            return
        existing.update(new_reduced)
        _mark_rule(rules, "R08")
        return

    if device_type == "climate":
        if "mode" in existing and "mode" in new_reduced and existing["mode"] != new_reduced["mode"]:
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 运行模式冲突：{existing['mode']} vs {new_reduced['mode']}",
            )
            return
        if "temperature" in existing and "temperature" in new_reduced and existing["temperature"] != new_reduced["temperature"]:
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 温度冲突：{existing['temperature']} vs {new_reduced['temperature']}",
            )
            return
        if "fan_mode" in existing and "fan_mode" in new_reduced and existing["fan_mode"] != new_reduced["fan_mode"]:
            _mark_rule(rules, "R09")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 风速冲突：{existing['fan_mode']} vs {new_reduced['fan_mode']}",
            )
            return
        merged_mode = existing.get("mode") if "mode" in existing else new_reduced.get("mode")
        merged_temp = existing.get("temperature") if "temperature" in existing else new_reduced.get("temperature")
        merged_fan = existing.get("fan_mode") if "fan_mode" in existing else new_reduced.get("fan_mode")
        if merged_mode == "off" and (merged_temp is not None or merged_fan is not None):
            if merged_fan is not None:
                _mark_rule(rules, "R09")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 关空调与设温/风速互斥",
            )
            return
        if existing == new_reduced:
            _mark_rule(rules, "R07")
            return
        existing.update(new_reduced)
        _mark_rule(rules, "R08")
        return

    if device_type == "cover":
        if existing["state"] != new_reduced["state"]:
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 窗帘状态冲突：{existing['state']} vs {new_reduced['state']}",
            )
            return
        if "position" in existing and "position" in new_reduced and existing["position"] != new_reduced["position"]:
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 窗帘开合度冲突：{existing['position']} vs {new_reduced['position']}",
            )
            return
        if existing == new_reduced:
            _mark_rule(rules, "R07")
            return
        existing.update(new_reduced)
        _mark_rule(rules, "R09")
        return

    if device_type == "ventilation":
        if existing["state"] != new_reduced["state"]:
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 新风开关冲突：{existing['state']} vs {new_reduced['state']}",
            )
            return
        if "level" in existing and "level" in new_reduced and existing["level"] != new_reduced["level"]:
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 新风档位冲突：{existing['level']} vs {new_reduced['level']}",
            )
            return
        if existing == new_reduced:
            _mark_rule(rules, "R07")
            return
        existing.update(new_reduced)
        _mark_rule(rules, "R09")
        return

    if device_type == "dnd":
        if existing["state"] != new_reduced["state"]:
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R03", detail=f"{dev_label} 勿扰开关冲突",
            )
            return
        _mark_rule(rules, "R07")
        return

    if device_type == "media":
        for attr in ("playback", "mute", "volume"):
            if attr in existing and attr in new_reduced and existing[attr] != new_reduced[attr]:
                _add_defect(
                    defects, rules, clause_id=clause_id, reason="conflicting_actions",
                    rule="R03", detail=f"{dev_label} 媒体属性 {attr} 冲突：{existing[attr]!r} vs {new_reduced[attr]!r}",
                )
                return
        merged_mute = existing.get("mute") if "mute" in existing else new_reduced.get("mute")
        merged_vol = existing.get("volume") if "volume" in existing else new_reduced.get("volume")
        if merged_mute is True and merged_vol is not None and merged_vol > 0:
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 静音（mute=true）与正音量互斥",
            )
            return
        if existing == new_reduced:
            _mark_rule(rules, "R07")
            return
        existing.update(new_reduced)
        _mark_rule(rules, "R08")
        return

    if device_type == "vacuum":
        if existing["action"] != new_reduced["action"]:
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 扫地机动作冲突：{existing['action']} vs {new_reduced['action']}",
            )
            return
        if existing["action"] != "start":
            _mark_rule(rules, "R07")
            return
        ex_rooms = set(existing.get("rooms") or ())
        nw_rooms = set(new_reduced.get("rooms") or ())
        if bool(ex_rooms) != bool(nw_rooms):
            _mark_rule(rules, "R03")
            _add_defect(
                defects, rules, clause_id=clause_id, reason="conflicting_actions",
                rule="R09", detail=f"{dev_label} 全屋清扫与分区清扫冲突",
            )
            return
        if not ex_rooms and not nw_rooms:
            _mark_rule(rules, "R07")
            return
        if nw_rooms <= ex_rooms:
            _mark_rule(rules, "R07")
            return
        existing["rooms"] = sorted(ex_rooms | nw_rooms)
        _mark_rule(rules, "R07")
        return

    # query_state
    _mark_rule(rules, "R07")


def _check_room_ref(
    room_val: Any,
    *,
    allowed_rooms: frozenset[str],
    room_ref_type: str,
    clause_id: str,
    device_label: str,
    defects: list[dict[str, Any]],
    rules: list[str],
) -> bool:
    """校验房间引用（支持明确房间、未定义房间、非对称缺失设备房间、缺失与静态模糊指代），返回是否出错。"""
    if room_ref_type == "unknown_room":
        _add_defect(
            defects, rules, clause_id=clause_id, reason="unsupported_action",
            rule="R05", detail=f"{device_label} 指定了未定义房间: {room_val!r}",
        )
        return True
    if room_ref_type == "missing":
        _add_defect(
            defects, rules, clause_id=clause_id, reason="missing_parameter",
            rule="R06", detail=f"{device_label} 缺少房间参数 room",
        )
        return True
    if room_ref_type == "ambiguous":
        _add_defect(
            defects, rules, clause_id=clause_id, reason="ambiguous_target",
            rule="R06", detail=f"{device_label} 存在单轮静态模糊房间指代",
        )
        return True
    if not room_val:
        _add_defect(
            defects, rules, clause_id=clause_id, reason="missing_parameter",
            rule="R06", detail=f"{device_label} 缺少房间参数 room",
        )
        return True
    if room_val not in allowed_rooms:
        if room_val in LIGHT_ROOMS:
            _mark_rule(rules, "R10")
        _add_defect(
            defects, rules, clause_id=clause_id, reason="unsupported_action",
            rule="R05",
            detail=f"房间 {room_val!r} 未配备或不支持 {device_label}",
        )
        return True
    return False


def _validate_and_reduce_light_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    has_error = False
    if unsupported_attrs or any(k not in {"room", "state", "brightness", "color_temp"} for k in params):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="unsupported_action",
            rule="R05", detail=f"灯光包含未定义属性槽位: {unsupported_attrs or list(params.keys())}",
        )
        has_error = True

    if _check_room_ref(
        params.get("room"), allowed_rooms=LIGHT_ROOMS, room_ref_type=room_ref_type,
        clause_id=clause_id, device_label="灯光", defects=defects, rules=rules,
    ):
        has_error = True

    state_val: bool | None = None
    if "state" in params:
        if not isinstance(params["state"], bool):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"灯光 state 非法: {params['state']!r}")
            has_error = True
        else:
            state_val = params["state"]

    brightness_val: int | None = None
    if "brightness" in params:
        raw_b = params["brightness"]
        if not _is_strict_int(raw_b) or not (0 <= raw_b <= 100):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"灯光 brightness 越界或非整数: {raw_b!r}")
            has_error = True
        else:
            brightness_val = raw_b

    color_temp_val: str | None = None
    if "color_temp" in params:
        raw_ct = params["color_temp"]
        if not isinstance(raw_ct, str) or raw_ct not in VALID_LIGHT_COLOR_TEMPS:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"灯光 color_temp 非法枚举: {raw_ct!r}")
            has_error = True
        else:
            color_temp_val = raw_ct

    if missing_fields or not ({"state", "brightness", "color_temp"} & params.keys()):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="missing_parameter",
            rule="R06", detail=f"灯光缺少目标属性: {missing_fields or ['state/brightness/color_temp']}",
        )
        has_error = True

    if brightness_val == 0 and (state_val is True or color_temp_val is not None):
        if color_temp_val is not None:
            _mark_rule(rules, "R09")
        _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R03", detail="灯光同时要求 brightness=0 与开启/色温")
        has_error = True
    if state_val is False and ((brightness_val is not None and brightness_val > 0) or color_temp_val is not None):
        if color_temp_val is not None:
            _mark_rule(rules, "R09")
        _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R03", detail="灯光同时要求关灯与正亮度/色温")
        has_error = True

    if has_error:
        return None, {}

    raw_fields: dict[str, Any] = {}
    if state_val is not None:
        raw_fields["state"] = state_val
    if brightness_val is not None:
        raw_fields["brightness"] = brightness_val
    if color_temp_val is not None:
        raw_fields["color_temp"] = color_temp_val

    _mark_rule(rules, "R08")
    if brightness_val == 0 or (state_val is False and brightness_val is None and color_temp_val is None):
        return {"state": False}, raw_fields
    res: dict[str, Any] = {"state": True}
    if brightness_val is not None:
        res["brightness"] = brightness_val
    if color_temp_val is not None:
        res["color_temp"] = color_temp_val
    return res, raw_fields


def _validate_and_reduce_climate_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> dict[str, Any] | None:
    has_error = False
    if unsupported_attrs or any(k not in {"room", "mode", "temperature", "fan_mode"} for k in params):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="unsupported_action",
            rule="R05", detail=f"空调包含未定义属性槽位: {unsupported_attrs or list(params.keys())}",
        )
        has_error = True

    if _check_room_ref(
        params.get("room"), allowed_rooms=CLIMATE_ROOMS, room_ref_type=room_ref_type,
        clause_id=clause_id, device_label="空调", defects=defects, rules=rules,
    ):
        has_error = True

    reduced: dict[str, Any] = {}
    if "mode" in params:
        raw_mode = params["mode"]
        if not isinstance(raw_mode, str) or raw_mode not in VALID_CLIMATE_MODES:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"空调 mode 非法枚举: {raw_mode!r}")
            has_error = True
        else:
            reduced["mode"] = raw_mode
    if "temperature" in params:
        raw_temp = params["temperature"]
        if not _is_strict_int(raw_temp) or not (18 <= raw_temp <= 30):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"空调 temperature 越界或非整数: {raw_temp!r}")
            has_error = True
        else:
            reduced["temperature"] = raw_temp
    if "fan_mode" in params:
        raw_fan = params["fan_mode"]
        if not isinstance(raw_fan, str) or raw_fan not in VALID_FAN_MODES:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"空调 fan_mode 非法枚举: {raw_fan!r}")
            has_error = True
        else:
            reduced["fan_mode"] = raw_fan

    if missing_fields or not ({"mode", "temperature", "fan_mode"} & params.keys()):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="missing_parameter",
            rule="R06", detail=f"空调缺少目标属性（含单纯开机）: {missing_fields or ['mode/temperature/fan_mode']}",
        )
        has_error = True

    if reduced.get("mode") == "off" and ("temperature" in reduced or "fan_mode" in reduced):
        if "fan_mode" in reduced:
            _mark_rule(rules, "R09")
        _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R03", detail="空调同时要求 mode='off' 与设温或风速")
        has_error = True

    if has_error:
        return None
    _mark_rule(rules, "R08")
    return reduced


def _validate_and_reduce_cover_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    has_error = False
    if unsupported_attrs or any(k not in {"room", "state", "position"} for k in params):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="unsupported_action",
            rule="R05", detail=f"窗帘包含未定义属性槽位: {unsupported_attrs or list(params.keys())}",
        )
        has_error = True

    if _check_room_ref(
        params.get("room"), allowed_rooms=COVER_ROOMS, room_ref_type=room_ref_type,
        clause_id=clause_id, device_label="窗帘", defects=defects, rules=rules,
    ):
        has_error = True

    state_val: str | None = None
    if "state" in params:
        raw_s = params["state"]
        if not isinstance(raw_s, str) or raw_s not in VALID_COVER_STATES:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"窗帘 state 非法: {raw_s!r}")
            has_error = True
        else:
            state_val = raw_s

    pos_val: int | None = None
    if "position" in params:
        raw_p = params["position"]
        if not _is_strict_int(raw_p) or not (0 <= raw_p <= 100):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"窗帘 position 越界或非整数: {raw_p!r}")
            has_error = True
        else:
            pos_val = raw_p

    if missing_fields or not ({"state", "position"} & params.keys()):
        _add_defect(
            defects, rules, clause_id=clause_id, reason="missing_parameter",
            rule="R06", detail=f"窗帘缺少开关状态或开合度: {missing_fields or ['state/position']}",
        )
        has_error = True

        if state_val == "close" and pos_val is not None and pos_val > 0:
            _mark_rule(rules, "R03")
            _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R09", detail="窗帘同时要求 close 与正开合度")
            has_error = True
        if state_val == "open" and pos_val == 0:
            _mark_rule(rules, "R03")
            _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R09", detail="窗帘同时要求 open 与 position=0")
            has_error = True

    if has_error:
        return None, {}

    raw_fields: dict[str, Any] = {}
    if state_val is not None:
        raw_fields["state"] = state_val
    if pos_val is not None:
        raw_fields["position"] = pos_val

    _mark_rule(rules, "R09")
    if pos_val == 0 or (state_val == "close" and pos_val is None):
        return {"state": "close"}, raw_fields
    if pos_val == 100 or (state_val == "open" and pos_val is None):
        return {"state": "open"}, raw_fields
    return {"state": "open", "position": pos_val}, raw_fields


def _validate_and_reduce_ventilation_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> dict[str, Any] | None:
    has_error = False
    if unsupported_attrs or any(k not in {"state", "level"} for k in params):
        _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"新风包含未定义参数: {unsupported_attrs or list(params.keys())}")
        has_error = True

    state_val: bool | None = None
    if "state" in params:
        if not isinstance(params["state"], bool):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"新风 state 类型非法: {params['state']!r}")
            has_error = True
        else:
            state_val = params["state"]

    level_val: str | None = None
    if "level" in params:
        raw_lv = params["level"]
        if not isinstance(raw_lv, str) or raw_lv not in VALID_VENTILATION_LEVELS:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"新风 level 非法枚举: {raw_lv!r}")
            has_error = True
        else:
            level_val = raw_lv

    if missing_fields or not ({"state", "level"} & params.keys()):
        _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail="新风缺少开关或档位")
        has_error = True

    if state_val is False and level_val is not None:
        _mark_rule(rules, "R03")
        _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R09", detail="新风同时要求关闭与设定档位")
        has_error = True

    if has_error:
        return None
    _mark_rule(rules, "R08")
    if level_val is not None:
        _mark_rule(rules, "R09")
        return {"state": True, "level": level_val}
    return {"state": state_val}


def _validate_and_reduce_media_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> dict[str, Any] | None:
    has_error = False
    if unsupported_attrs or any(k not in {"room", "playback", "mute", "volume"} for k in params):
        _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"媒体包含未定义属性: {unsupported_attrs or list(params.keys())}")
        has_error = True

    if _check_room_ref(
        params.get("room"), allowed_rooms=MEDIA_ROOMS, room_ref_type=room_ref_type,
        clause_id=clause_id, device_label="媒体设备", defects=defects, rules=rules,
    ):
        has_error = True

    reduced: dict[str, Any] = {}
    if "playback" in params:
        pb = params["playback"]
        if not isinstance(pb, str) or pb not in VALID_MEDIA_PLAYBACK:
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"媒体 playback 非法: {pb!r}")
            has_error = True
        else:
            reduced["playback"] = pb
    if "mute" in params:
        mt = params["mute"]
        if not isinstance(mt, bool):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"媒体 mute 非法: {mt!r}")
            has_error = True
        else:
            reduced["mute"] = mt
    if "volume" in params:
        vol = params["volume"]
        if not _is_strict_int(vol) or not (0 <= vol <= 100):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"媒体 volume 越界或非整数: {vol!r}")
            has_error = True
        else:
            reduced["volume"] = vol

    if missing_fields or not ({"playback", "mute", "volume"} & params.keys()):
        _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail="媒体控制缺少 playback/mute/volume")
        has_error = True

    if reduced.get("mute") is True and reduced.get("volume", 0) > 0:
        _mark_rule(rules, "R03")
        _add_defect(defects, rules, clause_id=clause_id, reason="conflicting_actions", rule="R09", detail="媒体同时要求静音与正音量")
        has_error = True

    if has_error:
        return None
    _mark_rule(rules, "R08")
    return reduced


def _validate_and_reduce_vacuum_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> dict[str, Any] | None:
    has_error = False
    if unsupported_attrs or any(k not in {"action", "room"} for k in params):
        _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"扫地机包含未定义参数: {unsupported_attrs or list(params.keys())}")
        has_error = True

    vac_act = params.get("action")
    if missing_fields or not isinstance(vac_act, str):
        _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail="扫地机缺少 action 参数")
        has_error = True
        vac_act = None
    elif vac_act not in VALID_VACUUM_ACTIONS:
        _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail=f"扫地机 action 非法枚举: {vac_act!r}")
        has_error = True

    zone_room: str | None = None
    if "room" in params or room_ref_type in {"unknown_room", "missing", "ambiguous"}:
        if _check_room_ref(
            params.get("room"), allowed_rooms=VACUUM_ROOMS, room_ref_type=room_ref_type,
            clause_id=clause_id, device_label="扫地机清扫区域", defects=defects, rules=rules,
        ):
            has_error = True
        else:
            zone_room = str(params["room"])
            if vac_act in {"pause", "return_to_base"}:
                _mark_rule(rules, "R03")
                _add_defect(
                    defects, rules, clause_id=clause_id, reason="conflicting_actions",
                    rule="R09", detail=f"扫地机 {vac_act} 不允许指定房间 {zone_room!r}",
                )
                has_error = True

    if has_error or vac_act is None:
        return None
    _mark_rule(rules, "R08")
    if zone_room is not None:
        _mark_rule(rules, "R09")
        return {"action": vac_act, "rooms": [zone_room]}
    return {"action": vac_act}


def _validate_and_reduce_query_attrs(
    params: dict[str, Any],
    *,
    clause_id: str,
    room_ref_type: str,
    unsupported_attrs: list[str],
    missing_fields: list[str],
    defects: list[dict[str, Any]],
    rules: list[str],
) -> tuple[tuple[str, str] | None, dict[str, Any] | None]:
    has_error = False
    if unsupported_attrs or any(k not in {"target", "room"} for k in params):
        _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R11", detail=f"状态查询包含未定义参数: {unsupported_attrs or list(params.keys())}")
        has_error = True

    target = params.get("target")
    if not isinstance(target, str) or not target:
        _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail="状态查询缺少 target")
        return None, None

    if target in QUERY_GLOBAL_TARGETS:
        if "room" in params or room_ref_type in {"unknown_room", "ambiguous"}:
            _mark_rule(rules, "R10")
            _mark_rule(rules, "R11")
            _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"全局查询 {target!r} 不支持房间作用域")
            has_error = True
        if missing_fields:
            _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail=f"查询缺参: {missing_fields}")
            has_error = True
        if has_error:
            return None, None
        _mark_rule(rules, "R11")
        return ("query", target), {"target": target}

    if target in QUERY_ROOM_TARGETS:
        allowed_rooms = QUERY_ROOM_TARGETS[target]
        if _check_room_ref(
            params.get("room"), allowed_rooms=allowed_rooms, room_ref_type=room_ref_type,
            clause_id=clause_id, device_label=f"状态查询({target})", defects=defects, rules=rules,
        ):
            _mark_rule(rules, "R10")
            _mark_rule(rules, "R11")
            has_error = True
        if missing_fields:
            _add_defect(defects, rules, clause_id=clause_id, reason="missing_parameter", rule="R06", detail=f"查询缺参: {missing_fields}")
            has_error = True
        if has_error:
            return None, None
        room = str(params["room"])
        _mark_rule(rules, "R11")
        return ("query", f"{target}:{room}"), {"target": target, "room": room}

    # 如 outdoor_temperature / pm25 / weather / lock 等不支持查询目标
    _mark_rule(rules, "R10")
    _mark_rule(rules, "R11")
    _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"不支持的状态查询目标: {target!r}")
    return None, None


def _compute_cleared_default_attributes(
    before_default: dict[str, Any],
    override_params: dict[str, Any],
    after_target: dict[str, Any] | None,
) -> list[str]:
    if after_target is None:
        return []
    cleared: list[str] = []
    for attr, old_val in before_default.items():
        if attr not in after_target:
            cleared.append(attr)
        elif attr not in override_params and after_target.get(attr) != old_val:
            cleared.append(attr)
    return sorted(cleared)


def _strip_mod_derived_fields(mod: dict[str, Any]) -> dict[str, Any]:
    derived_keys = {
        "default_before_mod",
        "cleared_default_attributes",
        "target_after_mod",
        "omitted_default_action",
    }
    return {k: v for k, v in mod.items() if k not in derived_keys}


def _apply_scene_override(
    scene_targets: dict[tuple[str, str | None], dict[str, Any]],
    mod: dict[str, Any],
    *,
    defects: list[dict[str, Any]],
    rules: list[str],
) -> dict[str, Any]:
    """执行 R02a 场景显式覆盖及强制关联默认属性清理（覆盖全 8 接口关联属性）。"""
    base_mod = _strip_mod_derived_fields(mod)
    clause_id = str(base_mod.get("clause_id", base_mod.get("mod_id", "mod")))
    device_type = base_mod["device_type"]
    room = base_mod.get("room")
    params = dict(base_mod.get("parameters", {}))
    unsupported_attrs = list(base_mod.get("unsupported_attrs", []))
    missing_fields = list(base_mod.get("missing_fields", []))
    device_key = (device_type, room)
    before_default = dict(scene_targets.get(device_key, {}))

    if device_type == "light":
        reduced, _ = _validate_and_reduce_light_attrs(
            {"room": room, **params}, clause_id=clause_id, room_ref_type="explicit",
            unsupported_attrs=unsupported_attrs, missing_fields=missing_fields, defects=defects, rules=rules,
        )
        _mark_rule(rules, "R02a")
        if reduced is None:
            return {**base_mod, "default_before_mod": before_default, "cleared_default_attributes": [], "target_after_mod": None}
        if reduced["state"] is False:
            scene_targets[device_key] = {"state": False}
        else:
            existing = dict(scene_targets.get(device_key, {}))
            if existing.get("state") is False:
                existing = {}
            existing.update(reduced)
            scene_targets[device_key] = existing
        after_target = dict(scene_targets[device_key])
        return {
            **base_mod,
            "default_before_mod": before_default,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_default, params, after_target),
            "target_after_mod": after_target,
        }

    if device_type == "climate":
        reduced = _validate_and_reduce_climate_attrs(
            {"room": room, **params}, clause_id=clause_id, room_ref_type="explicit",
            unsupported_attrs=unsupported_attrs, missing_fields=missing_fields, defects=defects, rules=rules,
        )
        _mark_rule(rules, "R02a")
        if reduced is None:
            return {**base_mod, "default_before_mod": before_default, "cleared_default_attributes": [], "target_after_mod": None}
        if reduced.get("mode") == "off":
            scene_targets[device_key] = {"mode": "off"}
        else:
            existing = dict(scene_targets.get(device_key, {}))
            if existing.get("mode") == "off":
                existing.pop("mode", None)
            existing.update(reduced)
            scene_targets[device_key] = existing
        after_target = dict(scene_targets[device_key])
        return {
            **base_mod,
            "default_before_mod": before_default,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_default, params, after_target),
            "target_after_mod": after_target,
        }

    if device_type == "cover":
        reduced, _ = _validate_and_reduce_cover_attrs(
            {"room": room, **params}, clause_id=clause_id, room_ref_type="explicit",
            unsupported_attrs=unsupported_attrs, missing_fields=missing_fields, defects=defects, rules=rules,
        )
        _mark_rule(rules, "R02a")
        if reduced is None:
            return {**base_mod, "default_before_mod": before_default, "cleared_default_attributes": [], "target_after_mod": None}
        scene_targets[device_key] = dict(reduced)
        after_target = dict(scene_targets[device_key])
        return {
            **base_mod,
            "default_before_mod": before_default,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_default, params, after_target),
            "target_after_mod": after_target,
        }

    if device_type == "ventilation":
        _mark_rule(rules, "R02a")
        reduced = _validate_and_reduce_ventilation_attrs(
            params, clause_id=clause_id, unsupported_attrs=unsupported_attrs,
            missing_fields=missing_fields, defects=defects, rules=rules,
        )
        if reduced is None:
            return {**base_mod, "default_before_mod": before_default, "cleared_default_attributes": [], "target_after_mod": None}
        scene_targets[("ventilation", None)] = dict(reduced)
        after_target = dict(scene_targets[("ventilation", None)])
        return {
            **base_mod,
            "default_before_mod": before_default,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_default, params, after_target),
            "target_after_mod": after_target,
        }

    if device_type == "dnd":
        _mark_rule(rules, "R02a")
        global_key = ("dnd", None)
        before_global = dict(scene_targets.get(global_key, {}))
        if unsupported_attrs or any(k != "state" for k in params):
            _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail="dnd 覆盖包含未定义参数")
            return {**base_mod, "default_before_mod": before_global, "cleared_default_attributes": [], "target_after_mod": None}
        if "state" not in params or not isinstance(params["state"], bool):
            _add_defect(defects, rules, clause_id=clause_id, reason="invalid_parameter", rule="R04", detail="dnd 覆盖 state 非法")
            return {**base_mod, "default_before_mod": before_global, "cleared_default_attributes": [], "target_after_mod": None}
        scene_targets[global_key] = {"state": params["state"]}
        after_target = dict(scene_targets[global_key])
        return {
            **base_mod,
            "default_before_mod": before_global,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_global, params, after_target),
            "target_after_mod": after_target,
        }

    if device_type == "vacuum":
        _mark_rule(rules, "R02a")
        vac_key = ("vacuum", None)
        before_vac = dict(scene_targets.get(vac_key, {}))
        reduced = _validate_and_reduce_vacuum_attrs(
            params, clause_id=clause_id, room_ref_type="explicit",
            unsupported_attrs=unsupported_attrs, missing_fields=missing_fields, defects=defects, rules=rules,
        )
        if reduced is None:
            return {**base_mod, "default_before_mod": before_vac, "cleared_default_attributes": [], "target_after_mod": None}
        scene_targets[vac_key] = dict(reduced)
        after_target = dict(scene_targets[vac_key])
        return {
            **base_mod,
            "default_before_mod": before_vac,
            "cleared_default_attributes": _compute_cleared_default_attributes(before_vac, params, after_target),
            "target_after_mod": after_target,
        }

    _add_defect(defects, rules, clause_id=clause_id, reason="unsupported_action", rule="R05", detail=f"场景覆盖涉及未定义设备类型: {device_type!r}")
    return {**base_mod, "default_before_mod": before_default, "cleared_default_attributes": [], "target_after_mod": None}


def _format_actions(targets: dict[tuple[str, str | None], dict[str, Any]]) -> list[dict[str, Any]]:
    """按确定性规范顺序输出严格符合 v0.3.0 CFCR 的 actions 列表。"""
    actions: list[dict[str, Any]] = []

    for room in LIGHT_ROOM_ORDER:
        key = ("light", room)
        if key in targets:
            attrs = targets[key]
            params: dict[str, Any] = {"room": room, "state": attrs["state"]}
            if "brightness" in attrs:
                params["brightness"] = attrs["brightness"]
            if "color_temp" in attrs:
                params["color_temp"] = attrs["color_temp"]
            actions.append({"action": "set_light", "parameters": params})

    for room in CLIMATE_ROOM_ORDER:
        key = ("climate", room)
        if key in targets:
            attrs = targets[key]
            params = {"room": room}
            if "mode" in attrs:
                params["mode"] = attrs["mode"]
            if "temperature" in attrs:
                params["temperature"] = attrs["temperature"]
            if "fan_mode" in attrs:
                params["fan_mode"] = attrs["fan_mode"]
            actions.append({"action": "set_climate", "parameters": params})

    for room in COVER_ROOM_ORDER:
        key = ("cover", room)
        if key in targets:
            attrs = targets[key]
            params = {"room": room, "state": attrs["state"]}
            if "position" in attrs:
                params["position"] = attrs["position"]
            actions.append({"action": "set_cover", "parameters": params})

    if ("ventilation", None) in targets:
        attrs = targets[("ventilation", None)]
        params = {"state": attrs["state"]}
        if "level" in attrs:
            params["level"] = attrs["level"]
        actions.append({"action": "set_ventilation", "parameters": params})

    if ("dnd", None) in targets:
        actions.append({"action": "set_dnd", "parameters": {"state": targets[("dnd", None)]["state"]}})

    for room in MEDIA_ROOM_ORDER:
        key = ("media", room)
        if key in targets:
            attrs = targets[key]
            params = {"room": room}
            for attr in ("playback", "mute", "volume"):
                if attr in attrs:
                    params[attr] = attrs[attr]
            actions.append({"action": "set_media", "parameters": params})

    if ("vacuum", None) in targets:
        attrs = targets[("vacuum", None)]
        if attrs["action"] == "start" and attrs.get("rooms"):
            room_set = set(attrs["rooms"])
            for room in VACUUM_ROOM_ORDER:
                if room in room_set:
                    actions.append({"action": "control_vacuum", "parameters": {"action": "start", "room": room}})
        else:
            actions.append({"action": "control_vacuum", "parameters": {"action": attrs["action"]}})

    for target in QUERY_ROOM_TARGET_ORDER:
        for room in _BROADCAST_ROOM_ORDERS[target]:
            key = ("query", f"{target}:{room}")
            if key in targets:
                actions.append({"action": "query_state", "parameters": {"target": target, "room": room}})

    for target in QUERY_GLOBAL_TARGET_ORDER:
        key = ("query", target)
        if key in targets:
            actions.append({"action": "query_state", "parameters": {"target": target}})

    return actions


def _derive_action_combo_group(reference: dict[str, Any]) -> str:
    """
    基于展开并规范化后的动作结构计算组合留出分组键（combo_group），
    避免训练数据通过场景别名绕过测试集未见组合族。
    """
    status = reference["status"]
    if status != "success":
        return f"{status}:{reference['reason']}"

    combo_tokens: set[str] = set()
    for act in reference["actions"]:
        name = act["action"]
        p = act["parameters"]
        if name == "query_state":
            combo_tokens.add(f"query_state:{p['target']}:{p.get('room', 'global')}")
        elif name == "control_vacuum":
            combo_tokens.add(f"control_vacuum:{p['action']}:{p.get('room', 'global')}")
        else:
            combo_tokens.add(f"{name}:{p.get('room', 'global')}")
    return f"actions:{'+'.join(sorted(combo_tokens))}"


def _derive_intent_structure_group(
    raw_intent: dict[str, Any],
    reference: dict[str, Any],
    effective_scenes: list[str],
    rules: list[str],
) -> str:
    status = reference["status"]
    if status != "success":
        return f"{status}:{reference['reason']}:{raw_intent.get('utterance_type', 'unknown')}"

    action_names = sorted({act["action"] for act in reference["actions"]})
    if effective_scenes:
        scene_tag = "+".join(sorted(effective_scenes))
        mod_tags = [f"{m.get('operation')}_{m.get('device_type')}" for m in raw_intent.get("scene_modifications", [])]
        parts = [f"scene:{scene_tag}"]
        if mod_tags:
            parts.append("mods:" + "+".join(sorted(set(mod_tags))))
        return "|".join(parts)

    if len(reference["actions"]) == 1:
        return f"single:{action_names[0]}"

    if any(c.get("kind") in {"broadcast", "query_all_rooms"} for c in raw_intent.get("clauses", [])):
        return f"broadcast:{'+'.join(action_names)}"

    return f"combo:{_derive_action_combo_group(reference)}"


def resolve_raw_intent(raw_intent: dict[str, Any]) -> RuleResolutionResult:
    """依据 TASK_SPEC.md v0.3.0 从完整原始意图确定性计算规范标准答案、命中规则与组合分组。"""
    clauses = list(raw_intent.get("clauses", []))
    rules: list[str] = []
    defects: list[dict[str, Any]] = []

    # 1. 纯无关/纯外部通用请求判定
    if (
        raw_intent.get("utterance_type") == "irrelevant_request"
        and clauses
        and all(c.get("kind") == "irrelevant" for c in clauses)
    ):
        _mark_rule(rules, "R05")
        ref = {"status": "rejected", "actions": [], "reason": "irrelevant_request"}
        return RuleResolutionResult(
            canonical_reference=ref,
            applied_rules=tuple(rules),
            resolved_error_triggers=(
                {
                    "clause_id": str(clauses[0].get("clause_id", "c1")),
                    "reason": "irrelevant_request",
                    "rule": "R05",
                    "detail": "整条输入完全不包含 EM 家庭设备、房间、场景或查询意图",
                },
            ),
            winning_error_reason="irrelevant_request",
            combo_group=_derive_action_combo_group(ref),
            intent_structure_group=_derive_intent_structure_group(raw_intent, ref, [], rules),
            resolved_scene_modifications=(),
        )

    # 2. R03 单句自我纠正优先消解；记录无状态隐含意图(R11)与相似接口消歧(R10)
    utt_type = raw_intent.get("utterance_type")
    if utt_type in {"implicit_single", "implicit_comfort"}:
        _mark_rule(rules, "R11")
    elif utt_type == "similar_api_discrimination":
        _mark_rule(rules, "R10")

    self_corr = raw_intent.get("self_correction") or {}
    retracted_ids: set[str] = set()
    if self_corr.get("has_self_correction"):
        retracted_ids = {str(cid) for cid in self_corr.get("retracted_clauses", [])}
        _mark_rule(rules, "R03_self_correction")

    effective_clauses = [
        c for c in clauses
        if str(c.get("clause_id")) not in retracted_ids and c.get("kind") != "polite_or_context"
    ]
    if any(c.get("kind") == "polite_or_context" for c in clauses):
        _mark_rule(rules, "R04")

    # 3. 展开场景与处理 R02a/R02b 修改
    scene_targets: dict[tuple[str, str | None], dict[str, Any]] = {}
    raw_history: dict[tuple[str, str | None], dict[str, set[Any]]] = defaultdict(lambda: defaultdict(set))
    effective_scenes: list[str] = []
    resolved_scene_mods: list[dict[str, Any]] = []

    for clause in effective_clauses:
        if clause.get("kind") != "scene":
            continue
        cid = str(clause.get("clause_id", "scene"))
        op = clause.get("operation", "activate")
        scene_id = clause.get("scene_id")
        if op != "activate" or scene_id not in SCENE_CONFIGS:
            _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail=f"不支持的场景或退出操作: {op!r}, {scene_id!r}")
            continue
        _mark_rule(rules, "R01")
        effective_scenes.append(str(scene_id))
        for dev_key, dev_attrs in SCENE_CONFIGS[scene_id].items():
            _merge_device_target(
                scene_targets, raw_history, dev_key, dev_attrs,
                clause_id=cid, defects=defects, rules=rules,
            )

    for mod in raw_intent.get("scene_modifications", []):
        base_mod = _strip_mod_derived_fields(mod)
        mod_cid = base_mod.get("clause_id")
        if mod_cid is not None and str(mod_cid) in retracted_ids:
            resolved_scene_mods.append({**base_mod, "default_before_mod": {}, "cleared_default_attributes": [], "target_after_mod": None})
            continue
        op = base_mod.get("operation")
        if op == "skip_cancel":
            _mark_rule(rules, "R02b")
            dev_key = (base_mod["device_type"], base_mod.get("room"))
            before_default = dict(scene_targets.get(dev_key, {}))
            removed = scene_targets.pop(dev_key, None) is not None
            resolved_scene_mods.append({
                **base_mod,
                "default_before_mod": before_default,
                "cleared_default_attributes": sorted(before_default.keys()),
                "target_after_mod": None,
                "omitted_default_action": removed,
            })
        elif op == "override":
            resolved_scene_mods.append(_apply_scene_override(scene_targets, base_mod, defects=defects, rules=rules))
        else:
            _add_defect(defects, rules, clause_id=str(mod_cid or "mod"), reason="unsupported_action", rule="R05", detail=f"未知场景修改操作: {op!r}")
            resolved_scene_mods.append({**base_mod, "default_before_mod": {}, "cleared_default_attributes": [], "target_after_mod": None})

    # 4. 合并其余有效子句
    final_targets: dict[tuple[str, str | None], dict[str, Any]] = {k: dict(v) for k, v in scene_targets.items()}
    final_raw_history: dict[tuple[str, str | None], dict[str, set[Any]]] = defaultdict(lambda: defaultdict(set))
    has_multiple_effective_units = len(effective_clauses) > 1 or bool(raw_intent.get("scene_modifications"))

    for clause in effective_clauses:
        kind = clause.get("kind")
        cid = str(clause.get("clause_id", "c"))
        if kind == "scene":
            continue
        if kind == "irrelevant":
            _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail=f"混合外部无关任务: {clause.get('detail', '')!r}")
            continue
        if kind == "defect":
            _add_defect(defects, rules, clause_id=cid, reason=str(clause.get("defect_reason")), rule=str(clause.get("rule", "R05")), detail=str(clause.get("detail", clause.get("defect_reason"))))
            continue

        if kind == "broadcast":
            target = clause.get("target")
            params = dict(clause.get("parameters", {}))
            unsup = list(clause.get("unsupported_attrs", []))
            miss = list(clause.get("missing_fields", []))
            if target == "all_rooms_lights":
                reduced, raw_f = _validate_and_reduce_light_attrs({"room": "bedroom", **params}, clause_id=cid, room_ref_type="explicit", unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _mark_rule(rules, "R06"); _mark_rule(rules, "R07")
                    for r in LIGHT_ROOM_ORDER:
                        _merge_device_target(final_targets, final_raw_history, ("light", r), reduced, raw_fields=raw_f, clause_id=cid, defects=defects, rules=rules)
            elif target == "all_rooms_climate":
                reduced = _validate_and_reduce_climate_attrs({"room": "bedroom", **params}, clause_id=cid, room_ref_type="explicit", unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _mark_rule(rules, "R06"); _mark_rule(rules, "R07")
                    for r in CLIMATE_ROOM_ORDER:
                        _merge_device_target(final_targets, final_raw_history, ("climate", r), reduced, clause_id=cid, defects=defects, rules=rules)
            elif target == "all_rooms_covers":
                reduced, raw_f = _validate_and_reduce_cover_attrs({"room": "bedroom", **params}, clause_id=cid, room_ref_type="explicit", unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _mark_rule(rules, "R06"); _mark_rule(rules, "R07")
                    for r in COVER_ROOM_ORDER:
                        _merge_device_target(final_targets, final_raw_history, ("cover", r), reduced, raw_fields=raw_f, clause_id=cid, defects=defects, rules=rules)
            else:
                _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail=f"未支持的全屋广播: {target!r}")
            continue

        if kind == "query_all_rooms":
            q_target = clause.get("target")
            if q_target in {"light", "climate", "cover", "temperature", "humidity"}:
                _mark_rule(rules, "R11"); _mark_rule(rules, "R07")
                for r in _BROADCAST_ROOM_ORDERS[str(q_target)]:
                    _merge_device_target(final_targets, final_raw_history, ("query", f"{q_target}:{r}"), {"target": q_target, "room": r}, clause_id=cid, defects=defects, rules=rules)
            else:
                _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R11", detail=f"不支持的全屋查询目标: {q_target!r}")
            continue

        if kind == "action":
            action_name = clause.get("action")
            params = dict(clause.get("parameters", {}))
            room_ref_type = str(clause.get("room_ref_type", "explicit"))
            unsup = list(clause.get("unsupported_attrs", []))
            miss = list(clause.get("missing_fields", []))

            if action_name == "set_light":
                reduced, raw_f = _validate_and_reduce_light_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("light", str(params["room"])), reduced, raw_fields=raw_f, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "set_climate":
                reduced = _validate_and_reduce_climate_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("climate", str(params["room"])), reduced, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "set_cover":
                reduced, raw_f = _validate_and_reduce_cover_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("cover", str(params["room"])), reduced, raw_fields=raw_f, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "set_ventilation":
                reduced = _validate_and_reduce_ventilation_attrs(params, clause_id=cid, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("ventilation", None), reduced, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "set_dnd":
                has_err = False
                if unsup or any(k != "state" for k in params):
                    _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail="set_dnd 包含未定义参数")
                    has_err = True
                if miss or "state" not in params:
                    _add_defect(defects, rules, clause_id=cid, reason="missing_parameter", rule="R06", detail="set_dnd 缺少 state")
                    has_err = True
                elif not isinstance(params["state"], bool):
                    _add_defect(defects, rules, clause_id=cid, reason="invalid_parameter", rule="R04", detail="set_dnd state 类型非法")
                    has_err = True
                if not has_err:
                    _mark_rule(rules, "R08")
                    _merge_device_target(final_targets, final_raw_history, ("dnd", None), {"state": params["state"]}, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "set_media":
                reduced = _validate_and_reduce_media_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("media", str(params["room"])), reduced, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "control_vacuum":
                reduced = _validate_and_reduce_vacuum_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if reduced is not None:
                    _merge_device_target(final_targets, final_raw_history, ("vacuum", None), reduced, clause_id=cid, defects=defects, rules=rules)
            elif action_name == "query_state":
                q_key, q_val = _validate_and_reduce_query_attrs(params, clause_id=cid, room_ref_type=room_ref_type, unsupported_attrs=unsup, missing_fields=miss, defects=defects, rules=rules)
                if q_key is not None and q_val is not None:
                    _merge_device_target(final_targets, final_raw_history, q_key, q_val, clause_id=cid, defects=defects, rules=rules)
            else:
                _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail=f"未支持动作接口: {action_name!r}")
            continue

        _add_defect(defects, rules, clause_id=cid, reason="unsupported_action", rule="R05", detail=f"未识别子句类型: {kind!r}")

    if not defects and not final_targets:
        _add_defect(defects, rules, clause_id="summary", reason="conflicting_actions", rule="R02b" if raw_intent.get("scene_modifications") else "R03", detail="有效动作集为空")

    if defects:
        if has_multiple_effective_units or len(defects) > 1:
            _mark_rule(rules, "R04")
        winning_defect = min(defects, key=lambda item: _PRIORITY_RANK.get(item["reason"], len(ERROR_PRIORITY)))
        winning_reason = winning_defect["reason"]
        if winning_reason in CLARIFY_REASONS:
            final_status = "clarify"
        elif winning_reason in REJECTED_REASONS:
            final_status = "rejected"
        else:
            raise ValueError(f"未识别的裁决原因: {winning_reason!r}")
        ref = {"status": final_status, "actions": [], "reason": winning_reason}
        return RuleResolutionResult(
            canonical_reference=ref,
            applied_rules=tuple(rules),
            resolved_error_triggers=tuple(defects),
            winning_error_reason=winning_reason,
            combo_group=_derive_action_combo_group(ref),
            intent_structure_group=_derive_intent_structure_group(raw_intent, ref, effective_scenes, rules),
            resolved_scene_modifications=tuple(resolved_scene_mods),
        )

    actions = _format_actions(final_targets)
    if len(actions) > 1:
        _mark_rule(rules, "R07")
    _mark_rule(rules, "R08")
    ref = {"status": "success", "actions": actions, "reason": None}
    return RuleResolutionResult(
        canonical_reference=ref,
        applied_rules=tuple(rules),
        resolved_error_triggers=(),
        winning_error_reason=None,
        combo_group=_derive_action_combo_group(ref),
        intent_structure_group=_derive_intent_structure_group(raw_intent, ref, effective_scenes, rules),
        resolved_scene_modifications=tuple(resolved_scene_mods),
    )
