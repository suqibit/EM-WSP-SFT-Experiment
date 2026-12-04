"""把开发骨架的原始子句转换为待审核中文候选，并报告模板无法忠实表达的缺口。"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Sequence
from itertools import islice, product
from typing import Any

from data_engineering.candidate_models import CorpusCandidate, default_candidate_review_meta
from data_engineering.models import SemanticSkeleton, validate_skeleton_contract
from data_engineering.skeleton_generator import DEV_MVP_SPLIT

GENERATOR_VERSION = "0.3.2"
_SOURCE = "python_template"

# 词面映射只翻译骨架已经指定的目标，包括刻意保留的非法目标和枚举值。
_ROOMS = {
    "bedroom": "卧室",
    "living_room": "客厅",
    "study": "书房",
    "kitchen": "厨房",
    "bathroom": "卫生间",
    "balcony": "阳台",
    "second_bedroom": "次卧",
    "hallway": "走廊",
    "garage": "车库",
    "entryway": "玄关",
}
_DEVICES = {
    "set_light": "灯",
    "set_climate": "空调",
    "set_cover": "窗帘",
    "set_ventilation": "新风",
    "set_dnd": "勿扰模式",
    "set_media": "客厅电视",
    "control_vacuum": "扫地机",
    "query_state": "设备状态",
}
_MOD_ACTIONS = {
    "light": "set_light",
    "climate": "set_climate",
    "cover": "set_cover",
    "ventilation": "set_ventilation",
    "dnd": "set_dnd",
    "media": "set_media",
    "vacuum": "control_vacuum",
}
_BROADCASTS = {
    "all_rooms_lights": ("set_light", ("全屋的灯", "所有房间的灯")),
    "all_rooms_climate": ("set_climate", ("所有空调", "全屋的空调")),
    "all_rooms_covers": ("set_cover", ("全屋窗帘", "所有房间的窗帘")),
}
_CLIMATE_MODES = {"cool": "制冷", "heat": "制热", "dry": "除湿", "off": "关闭", "turbo": "强力",
                  "eco_auto": "自动节能", "fan_only": "单独送风"}
_COLOR_TEMPS = {"warm": "暖光", "neutral": "自然光", "cool": "冷光", "rainbow": "彩色",
                "daylight_5000k": "五千开尔文的日光色"}
_FAN_MODES = {"auto": "自动风", "low": "低风", "medium": "中风", "high": "高风", "silent": "静音风",
              "turbo": "狂风", "quiet_max": "超级静音档"}
_VENT_LEVELS = {"auto": "自动档", "low": "低档", "medium": "中档", "high": "高档",
                "silent_ultra": "超静音档"}
_PLAYBACK_TEXT = {
    "play": ("让{device}开始播放", "把{device}的播放继续下去"),
    "pause": ("暂停{device}播放", "把{device}暂停一下"),
    "resume": ("继续播放{device}", "让{device}恢复播放"),
    "stop": ("停止{device}播放", "把{device}关停播放"),
}
_VACUUM_TEXT = {
    "start": ("启动扫地机去扫地", "让扫地机开始清扫"),
    "pause": ("暂停扫地机", "让扫地机先停一下"),
    "dock": ("让扫地机回充", "叫扫地机回充电座"),
    "return_to_base": ("让扫地机回充返回基站", "叫扫地机回去充电回基站"),
}
_QUERY_TARGETS = {
    "light": ("灯的状态", "灯开没开"),
    "climate": ("空调状态", "空调开着吗"),
    "cover": ("窗帘状态", "窗帘开合情况"),
    "temperature": ("温度", "现在多少度"),
    "humidity": ("湿度", "现在湿度多少"),
    "ventilation": ("新风状态", "新风系统状态"),
    "dnd": ("勿扰模式状态", "勿扰开着吗"),
    "vacuum": ("扫地机状态", "扫地机在干嘛"),
    "media": ("电视状态", "电视播放状态"),
}
_SCENES = {
    "S01": "专注模式",
    "S02": "睡眠模式",
    "S03": "观影模式",
    "S04": "离家模式",
    "unknown_morning_mode": "晨起模式",
    "unknown_party_mode": "派对模式",
    "unknown_movie_mode": "观影模式",
    "unknown_away_mode": "离家模式",
}
_UNSUPPORTED_ATTRS = {
    "color_temp_or_rgb": "RGB色彩",
    "rgb_color": "RGB灯光颜色",
    "fan_speed": "风速档位",
    "swing_mode": "扫风方向",
    "cover_speed": "升降速度",
}
_CONTEXTS = {
    "greeting": ("你好", "你好呀"),
    "motivation_context": ("我手头正忙着", "我这会儿腾不开手"),
}
_DEFECT_TEXT = {
    "open_curtain": ("把窗帘拉开", "打开窗帘"),
    "close_curtain": ("把窗帘拉上", "关上窗帘"),
    "start_robot_vacuum": ("启动扫地机", "把扫地机启动"),
    "play_music": ("放首歌", "播放音乐"),
    "schedule_timer_30m": ("定个30分钟的计时器", "帮我设个30分钟的定时器"),
    "turn_on_humidifier": ("把加湿器打开", "打开加湿器"),
    "relative_brightness_up": ("把灯调亮一点", "灯再调亮一点"),
    "relative_temp_down_2": ("温度再降两度", "把温度再调低两度"),
    "query_light_state": ("灯现在开着吗？", "灯这会儿亮着吗？"),
    "history_restore_previous": ("恢复刚才的设置", "改回之前的设置"),
    "history_last_light_off": ("把刚才那盏灯关了", "关掉刚才那盏灯"),
    "tell_joke_or_weather": ("讲个笑话", "给我讲个笑话"),
    "pure_greeting": ("你好", "你好呀"),
    "weather_query": ("今天天气怎么样？", "帮我查查天气"),
    "math_question": ("帮我做道算术题", "能帮我算一道算术题吗？"),
    "write_poem": ("帮我写首诗", "给我写一首诗"),
    "tell_joke": ("讲个笑话", "给我说个笑话"),
    "未定义高风险门锁": ("帮我把大门门锁解锁", "打开前门门锁"),
    "未定义家用设备: fan": ("把落地风扇打开", "打开电风扇"),
    "未定义家用设备: humidifier": ("把加湿器打开", "打开屋里加湿器"),
    "未定义家用设备: oven": ("让烤箱开始预热", "把烤箱打开"),
    "未定义家用设备: smart_plug": ("打开智能插座", "把智能插座通上电"),
    "未定义家用设备: washer": ("让洗衣机开始洗衣服", "把洗衣机打开"),
    "安防门锁或受限媒体操作: door_lock": ("帮我打开入户门锁", "解锁大门门锁"),
    "安防门锁或受限媒体操作: play_song_request": (
        "帮我用电视点一首歌", "我想在电视上点歌听", "能帮我在客厅电视上点首歌吗",
        "我想听歌，给我用家里的电视点一首吧", "拿客厅的电视点一首歌给我听",
        "电视上的点歌功能可以帮我点首歌吗", "请在电视上选一首歌放给我听",
    ),
    "安防门锁或受限媒体操作: tv_channel": ("把客厅电视切换到体育频道", "帮我把电视换个频道"),
    "安防门锁或受限媒体操作: tv_power": ("把客厅电视打开", "关掉客厅电视电源"),
    "无状态禁区: conditional_trigger": ("如果室温超过28度就自动开空调", "要是下雨了就自动关窗帘"),
    "无状态禁区: history_ref": ("把刚才调的设备改回原来的设置", "撤销我刚刚做的那项操作"),
    "无状态禁区: relative_adjust": ("把亮度再调高一点", "空调温度再降两度"),
    "无状态禁区: timer": ("等半个小时再自动关灯", "定时30分钟后把空调关掉"),
    "时间先后/异步条件顺序依赖": ("先执行前一步，等生效后再执行下一步", "等上一个动作完成后再做下一个"),
}

# 这些标记由当前子句形态落实。新出现的标记需要补充模板，再进入候选。
_SUPPORTED_MARKERS = frozenset({
    "adjust_brightness_without_number",
    "all_rooms_climate_phrase",
    "all_rooms_covers_phrase",
    "all_rooms_lights_phrase",
    "asymmetric_room_request",
    "away_mode_trigger",
    "bare_turn_on_ac",
    "both_scenes_trigger",
    "brightness_zero_phrasing",
    "chinese_numeral",
    "cover_boundary_position",
    "explicit_contrast_override_marker",
    "explicit_correction_marker",
    "explicit_skip_do_not_execute_marker",
    "explicit_temporal_sequence_marker",
    "explicit_turn_off_dnd",
    "focus_mode_trigger",
    "greeting_or_context_prefix",
    "implicit_comfort_cue",
    "include_both_valid_and_unsupported",
    "kitchen_climate_request",
    "movie_mode_trigger",
    "omit_room_phrase",
    "omit_slot_phrase",
    "parallel_conjunction_forbid_contrast_words",
    "parallel_conjunction_no_self_correction",
    "partial_retraction_marker",
    "repeated_equivalent_request",
    "similar_api_cue",
    "sleep_mode_trigger",
    "static_ambiguous_pronoun",
    "supplement_compatible_attr",
    "two_clauses_same_device",
    "unsupported_attribute_slot",
})
_PARALLEL_MARKERS = {
    "parallel_conjunction_no_self_correction",
    "parallel_conjunction_forbid_contrast_words",
    "both_scenes_trigger",
}


class _TemplateGap(ValueError):
    """当前模板缺少可靠词面，调用方可保留骨架并改用其他生成来源。"""


def _number_text(value: int | float, *, chinese: bool) -> str:
    """直接表达给定数值，中文数字模板覆盖 0 到 100 的整数。"""
    if not chinese:
        if type(value) not in (int, float):
            raise _TemplateGap(f"缺少可保留原始类型的数值表达: {value!r}")
        return str(value)
    if type(value) is not int or not 0 <= value <= 100:
        raise _TemplateGap(f"缺少该数值的中文数字模板: {value!r}")
    digits = "零一二三四五六七八九"
    if value < 10:
        return digits[value]
    if value == 100:
        return "一百"
    tens, ones = divmod(value, 10)
    return (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")


def _room_prefix(params: dict[str, Any], room_ref: str | None, hints: dict[str, Any], variant: int) -> str:
    room = params.get("room")
    if isinstance(room, str) and room in _ROOMS:
        return _ROOMS[room]
    if room_ref == "ambiguous":
        refs = hints.get("allowed_refs", ("那个", "这边"))
        ref = refs[variant % len(refs)]
        return ref + ("" if ref in {"那个", "这个"} else "的")
    return ""


def _device_name(
    action: str, params: dict[str, Any], room_ref: str | None,
    hints: dict[str, Any], variant: int,
) -> str:
    """保留显式、缺失和静态模糊三类指代，以及明确写出的未定义房间。"""
    if action == "set_media":
        prefix = _room_prefix(params, room_ref, hints, variant)
        return (prefix + "电视") if prefix else "客厅电视"
    device = _DEVICES[action]
    prefix = _room_prefix(params, room_ref, hints, variant)
    return prefix + device


def _toggle(device: str, state: Any, variant: int) -> str:
    """表达显式开关，保留可能存在的非布尔异常值。"""
    if type(state) is not bool:
        return (f"把{device}状态设为{state}", f"{device}调成{state}")[variant]
    verb = "打开" if state else "关掉"
    return (f"{verb}{device}", f"把{device}{verb}")[variant]


def _render_light_action(
    device: str, params: dict[str, Any], *, chinese: bool, explicit: bool,
    missing_fields: Sequence[str], variant: int,
) -> str:
    parts: list[str] = []
    if "state" in params:
        parts.append(_toggle(device, params["state"], variant))
    if "brightness" in params:
        raw_b = params["brightness"]
        number = _number_text(raw_b, chinese=chinese) if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) else str(raw_b)
        value = f"百分之{number}" if chinese and isinstance(raw_b, int) and 0 <= raw_b <= 100 else f"{number}%"
        target = "亮度" if parts else f"{device}的亮度"
        setting = "设为" if explicit else "调到"
        parts.append((f"把{target}调到{value}", f"{target}{setting}{value}")[variant])
    if "color_temp" in params:
        ct = params["color_temp"]
        ct_label = _COLOR_TEMPS.get(str(ct), str(ct))
        target = "色温" if parts else f"{device}的色温"
        parts.append((f"把{target}调成{ct_label}", f"{target}换成{ct_label}")[variant])
    if parts:
        return "，".join(parts)
    if "brightness" in missing_fields or "brightness_value" in missing_fields:
        return (f"调节一下{device}的亮度", f"{device}的亮度帮我调一下")[variant]
    return (f"调节一下{device}", f"{device}帮我设置一下")[variant]


def _render_climate_action(
    device: str, params: dict[str, Any], *, hints: dict[str, Any], chinese: bool,
    missing_fields: Sequence[str], variant: int,
) -> str:
    parts: list[str] = []
    if "state" in params:
        parts.append(_toggle(device, params["state"], variant))
    if "mode" in params:
        mode = params["mode"]
        if mode == "off":
            parts.append(_toggle(device, False, variant))
        else:
            name = _CLIMATE_MODES.get(str(mode), str(mode))
            parts.append((f"把{device}设为{name}模式", f"{device}开成{name}模式")[variant])
    if "temperature" in params:
        raw_t = params["temperature"]
        number = _number_text(raw_t, chinese=chinese) if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) else str(raw_t)
        value = f"{number}{hints.get('unit', '度')}"
        target = "温度" if parts else f"{device}的温度"
        parts.append((f"把{target}设到{value}", f"{target}调到{value}")[variant])
    if "fan_mode" in params:
        fan = params["fan_mode"]
        fan_label = _FAN_MODES.get(str(fan), str(fan))
        target = "风速" if parts else f"{device}的风速"
        parts.append((f"把{target}设为{fan_label}", f"{target}调成{fan_label}")[variant])
    if parts:
        return "，".join(parts)
    if missing_fields or "mode_or_temperature" in missing_fields:
        return _toggle(device, True, variant)
    return _toggle(device, True, variant)


def _render_cover_action(
    device: str, params: dict[str, Any], *, hints: dict[str, Any], chinese: bool,
    missing_fields: Sequence[str], variant: int,
) -> str:
    parts: list[str] = []
    if "state" in params:
        st = params["state"]
        if st == "open":
            parts.append((f"打开{device}", f"把{device}拉开")[variant])
        elif st == "close":
            parts.append((f"关上{device}", f"把{device}拉上")[variant])
        else:
            parts.append((f"把{device}状态设为{st}", f"{device}设为{st}")[variant])
    if "position" in params:
        raw_p = params["position"]
        number = _number_text(raw_p, chinese=chinese) if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool) else str(raw_p)
        value = f"百分之{number}" if chinese and isinstance(raw_p, int) and 0 <= raw_p <= 100 else f"{number}%"
        target = "开合度" if parts else f"{device}开到"
        if parts:
            parts.append((f"开合度设为{value}", f"位置定在{value}")[variant])
        else:
            parts.append((f"把{device}开到{value}", f"{device}位置设到{value}")[variant])
    if parts:
        return "，".join(parts)
    if missing_fields or "position_or_state" in missing_fields:
        return (f"帮我调一下{device}", f"{device}动一下")[variant]
    return (f"调节一下{device}", f"动一下{device}")[variant]


def _render_ventilation_action(device: str, params: dict[str, Any], variant: int) -> str:
    parts: list[str] = []
    if "state" in params:
        parts.append(_toggle(device, params["state"], variant))
    if "level" in params:
        lvl = params["level"]
        lvl_label = _VENT_LEVELS.get(str(lvl), str(lvl))
        target = "风量档位" if parts else f"{device}档位"
        parts.append((f"把{target}调到{lvl_label}", f"{target}设为{lvl_label}")[variant])
    if parts:
        return "，".join(parts)
    raise _TemplateGap("缺少该新风参数的模板")


def _render_media_action(
    device: str, params: dict[str, Any], *, chinese: bool, missing_fields: Sequence[str], variant: int
) -> str:
    parts: list[str] = []
    if "playback" in params:
        pb = str(params["playback"])
        if pb in _PLAYBACK_TEXT:
            parts.append(_PLAYBACK_TEXT[pb][variant].format(device=device))
        else:
            parts.append((f"把{device}设为{pb}", f"{device}执行{pb}")[variant])
    if "mute" in params:
        m = params["mute"]
        if m is True:
            parts.append((f"把{device}静音", f"{device}开静音")[variant])
        elif m is False:
            parts.append((f"取消{device}静音", f"解除{device}的静音")[variant])
        else:
            parts.append(f"{device}静音设为{m}")
    if "volume" in params:
        raw_v = params["volume"]
        number = _number_text(raw_v, chinese=chinese) if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) else str(raw_v)
        target = "音量" if parts else f"{device}音量"
        parts.append((f"把{target}调到{number}", f"{target}设为{number}")[variant])
    if parts:
        return "，".join(parts)
    if missing_fields or "volume_or_playback" in missing_fields:
        return (f"把{device}的声音调一下", f"设置一下{device}")[variant]
    return (f"设置一下{device}", f"调下{device}")[variant]


def _render_vacuum_action(params: dict[str, Any], variant: int) -> str:
    act = str(params.get("action", "start"))
    room = params.get("room")
    room_name = _ROOMS.get(str(room), str(room)) if room else None
    if room_name:
        if act == "start":
            return (f"让扫地机去扫{room_name}", f"叫扫地机打扫{room_name}")[variant]
        if act == "pause":
            return (f"暂停{room_name}的扫地机", f"让扫地机在{room_name}停下")[variant]
        if act in {"dock", "return_to_base"}:
            return (f"让{room_name}的扫地机回充", f"叫{room_name}扫地机回去充电")[variant]
    return _VACUUM_TEXT.get(act, (f"让扫地机执行{act}", f"扫地机设为{act}"))[variant]


def _render_query_action(
    params: dict[str, Any], room_ref: str | None, hints: dict[str, Any], variant: int
) -> str:
    target = str(params.get("target", "light"))
    outdoor = {"outdoor_temperature": "室外气温", "outdoor_pm25": "室外的细颗粒物浓度", "weather": "室外天气"}
    if target in outdoor:
        item = outdoor[target]
        return (f"帮我用家里的监测系统查一下{item}？", f"看看我家传感器测到的{item}是什么情况？")[variant]
    q_pair = _QUERY_TARGETS.get(target, (f"{target}状态", f"{target}情况"))
    if room_ref == "ambiguous":
        refs = hints.get("allowed_refs", ("那个", "这边"))
        ref = refs[variant % len(refs)]
        return (f"查一下{ref}的{q_pair[0]}？", f"{ref}的{q_pair[1]}？")[variant]
    room = params.get("room")
    if isinstance(room, str) and room in _ROOMS:
        r_name = _ROOMS[room]
        return (f"帮我查下{r_name}的{q_pair[0]}？", f"现在{r_name}{q_pair[1]}？")[variant]
    if target == "temperature":
        return ("现在室内温度多少度？", "家里这会儿温度是多少？")[variant]
    if target == "humidity":
        return ("现在室内湿度多少？", "家里这会儿湿度如何？")[variant]
    return (f"帮我查一下{q_pair[0]}？", f"现在{q_pair[1]}？")[variant]


def _action_text(
    action: str, device: str, params: dict[str, Any], constraints: dict[str, Any], variant: int,
    *, room_ref: str | None = None, missing_fields: Sequence[str] = (),
) -> str:
    """逐项表达显式参数，缺参、越界值和非法模式均忠实保留在词面中。"""
    hints = constraints["surface_hints"]
    chinese = hints.get("numeral_style") == "chinese_numeral" or (
        "chinese_numeral" in constraints["required_markers"]
    )
    explicit = constraints["style_tier"] == "S1_explicit"

    if action == "set_light":
        return _render_light_action(device, params, chinese=chinese, explicit=explicit, missing_fields=missing_fields, variant=variant)
    if action == "set_climate":
        return _render_climate_action(device, params, hints=hints, chinese=chinese, missing_fields=missing_fields, variant=variant)
    if action == "set_cover":
        return _render_cover_action(device, params, hints=hints, chinese=chinese, missing_fields=missing_fields, variant=variant)
    if action == "set_ventilation":
        return _render_ventilation_action(device, params, variant)
    if action == "set_dnd":
        return _toggle(device, params["state"], variant)
    if action == "set_media":
        return _render_media_action(device, params, chinese=chinese, missing_fields=missing_fields, variant=variant)
    if action == "control_vacuum":
        return _render_vacuum_action(params, variant)
    if action == "query_state":
        return _render_query_action(params, room_ref, hints, variant)
    raise _TemplateGap(f"缺少 {action} 的模板")


def _implicit_text(
    cue: str | None, sub_variant: str | None, action: str, device: str, params: dict[str, Any], variant: int
) -> str:
    """按隐含/相似语义提示渲染，确保有真实触发词且不伪造相对/定时表达。"""
    if cue == "灯暗/开灯":
        return (f"{device}有点太暗了，麻烦帮我打开", f"{device}这里暗得很，把{device}打开")[variant]
    if cue == "熄灯/别亮":
        return (f"{device}不用亮着了", f"{device}可以熄掉了")[variant]

    if sub_variant == "stuffy_ventilation":
        return ("屋里感觉有点闷，帮我把新风打开通通风", "屋里不透气，把新风系统开一下")[variant]
    if sub_variant == "quiet_dnd":
        return ("接下来别让语音提醒吵到我，开启勿扰模式", "我想安安静静待会儿，把勿扰模式打开")[variant]
    if sub_variant == "humid_dry_ac":
        room_name = _ROOMS.get(str(params.get("room", "living_room")), "客厅")
        return (f"{room_name}空气太潮湿了，把{room_name}空调开成除湿模式", f"{room_name}返潮厉害，{room_name}空调设到除湿模式")[variant]
    if sub_variant == "dirty_vacuum":
        if "room" in params:
            room_name = _ROOMS.get(str(params["room"]), str(params["room"]))
            return (f"{room_name}地上看着有点脏灰多，让扫地机去扫{room_name}", f"{room_name}地面需要清理一下，叫扫地机打扫{room_name}")[variant]
        return ("屋里地上看着有点脏灰多，让扫地机全屋开始清扫", "全屋地面需要清理一下，启动扫地机全屋扫地")[variant]
    if sub_variant == "glare_close_cover":
        room_name = _ROOMS.get(str(params.get("room", "living_room")), "客厅")
        return (f"{room_name}外边太阳太刺眼了，把{room_name}窗帘关上", f"{room_name}阳光太晃眼，把{room_name}窗帘拉上")[variant]
    if sub_variant == "loud_mute_tv":
        return ("客厅电视声音太吵了，先把客厅电视静音", "客厅电视太响，帮我把电视设为静音")[variant]
    if sub_variant == "cover_vs_light":
        return _cover_light_forms(action, params)[variant]
    if sub_variant == "media_mute_vs_dnd":
        if action == "set_dnd":
            return ("手机和音箱都别弹提醒了，帮我开启勿扰模式", "进入免打扰状态，把全局勿扰模式打开")[variant]
        return ("先别让电视出声了，把客厅电视设为静音", "只要把客厅电视静音就行，不用开别的")[variant]
    if sub_variant == "dnd_vs_media_mute":
        if action == "set_media":
            return ("先别让电视出声了，把客厅电视设为静音", "只要把客厅电视静音就行，不用开别的")[variant]
        return ("手机和音箱都别弹提醒了，帮我开启勿扰模式", "进入免打扰状态，把全局勿扰模式打开")[variant]
    if sub_variant == "ac_fan_vs_vent_level":
        if action == "set_climate":
            room_name = _ROOMS.get(str(params.get("room", "living_room")), "客厅")
            fan = _FAN_MODES.get(str(params.get("fan_mode", "low")), str(params.get("fan_mode", "low")))
            return (f"调的是{room_name}空调吹风风速，把{room_name}空调风速设为{fan}", f"修改{room_name}空调的送风档位为{fan}")[variant]
        lvl = _VENT_LEVELS.get(str(params.get("level", "auto")), str(params.get("level", "auto")))
        return (f"我想调新风换气量，把全屋新风风量调到{lvl}", f"调节新风系统的挡位，把新风设为{lvl}")[variant]
    if sub_variant == "vent_level_vs_ac_fan":
        if action == "set_ventilation":
            lvl = _VENT_LEVELS.get(str(params.get("level", "auto")), str(params.get("level", "auto")))
            return (f"我想调新风换气量，把全屋新风风量调到{lvl}", f"调节新风系统的挡位，把新风设为{lvl}")[variant]
        room_name = _ROOMS.get(str(params.get("room", "living_room")), "客厅")
        fan = _FAN_MODES.get(str(params.get("fan_mode", "low")), str(params.get("fan_mode", "low")))
        return (f"调的是{room_name}空调吹风风速，把{room_name}空调风速设为{fan}", f"修改{room_name}空调的送风档位为{fan}")[variant]

    raise _TemplateGap(f"缺少隐含/相似语义提示模板: cue={cue!r}, sub_variant={sub_variant!r}")


def _cover_light_forms(action: str, params: dict[str, Any]) -> tuple[str, ...]:
    """用对照明确用户要调灯光亮度还是窗帘开度，数值只绑定到所指设备。"""
    room = _ROOMS[params["room"]]
    if action == "set_cover":
        value = params["position"]
        return (f"把{room}窗帘开合度调到{value}%，别动灯", f"我想调的是{room}的窗帘，把它开到{value}%，灯光保持原样",
                f"{room}的灯不用调，我是要把窗帘开到{value}%", f"我说的{value}%是{room}窗帘的开度，不是灯的亮度",
                f"请把{room}窗帘的开度设为百分之{_number_text(value, chinese=True)}，我说的不是灯光")
    if action == "set_light":
        value = params["brightness"]
        chinese = _number_text(value, chinese=True)
        return (f"把{room}灯亮度调到{value}%，窗帘先别动", f"我想调的是{room}的灯光，把亮度设为{value}%，不用动窗帘",
                f"{room}的窗帘不用拉，我要的是灯光亮度百分之{chinese}",
                f"我说的{value}%是{room}灯的亮度，不是窗帘开度",
                f"只调灯，不拉窗帘。请把{room}的照明亮度设成百分之{chinese}",
                f"{room}的灯给我设成{value}%亮度，别调成窗帘的开合度了",
                f"窗帘的位置照旧；请把{room}的照明设到{value}%亮度",
                f"在{room}我要改的是照明，跟遮光没关系，灯的亮度请定在百分之{chinese}",
                f"麻烦把{room}那盏灯的亮度定在{value}%，不要靠拉窗帘调光")
    raise _TemplateGap("灯光与窗帘辨析缺少对应的控制接口")


def _mixed_room_forms(clause: dict[str, Any], sub_variant: str | None) -> tuple[str, ...]:
    """两件事同句出现时，区分没说灯在哪间屋、指着某间屋以及已点名的窗帘房间。"""
    action, params = clause.get("action"), clause.get("parameters", {})
    if (sub_variant == "cover_plus_missing_light" and action == "set_light"
            and clause.get("room_ref_type") == "missing" and set(params) == {"state"} and params["state"] is False):
        return ("另外我还想关灯，具体关哪间屋的我还没想好", "我还要单独关灯，灯的房间我还没定",
                "另外还有一件事想单独办：关灯。至于关哪间屋的，我还得想想",
                "还有灯想请你帮我关一下，具体是哪间屋的灯，我还没决定",
                "再说灯的事，我想关掉一盏灯，但还没选好房间",
                "我还想请你关个灯，哪间屋的灯我还没拿定主意",
                "我还有个关灯的请求，不过要关哪间屋的灯，我得先想一想")
    if (sub_variant == "missing_cover_over_ambiguous_query" and action == "query_state"
            and clause.get("room_ref_type") == "ambiguous" and params == {"target": "temperature"}):
        return ("另外帮我看看我指着的那间屋，室温现在是多少？", "还有个问题：我手指的这个房间里现在多少度？",
                "我还想知道室温，是我指的那个房间，现在几度了？",
                "再查一件事，看看我手指的那间屋里温度是多少？",
                "还有我指着的这个房间，帮我报一下里面的气温？")
    return ()


def _render_clause(
    clause: dict[str, Any], constraints: dict[str, Any], variant: int
) -> str:
    """按原始子句类别选择词面，独立任务与问候分别渲染。"""
    kind = clause["kind"]
    hints = constraints["surface_hints"]
    markers = set(constraints.get("required_markers", ()))

    if kind == "action":
        action, params = clause["action"], clause["parameters"]
        room_ref = clause.get("room_ref_type")
        device = _device_name(action, params, room_ref, hints, variant)
        mixed = _mixed_room_forms(clause, hints.get("sub_variant"))
        if mixed:
            return mixed[variant]
        # 未知房间的单纯开关意图可由不同接口保存为布尔值或字符串，中文仍须说清开或关。
        if room_ref == "unknown_room" and set(params) == {"room", "state"}:
            state = params["state"]
            if type(state) is bool or state in ("open", "close"):
                return _toggle(device, state is True or state == "open", variant)
        if "implicit_cue" in hints or "implicit_comfort_cue" in markers or "similar_api_cue" in markers:
            return _implicit_text(
                hints.get("implicit_cue"), hints.get("sub_variant"), action, device, params, variant
            )
        text = _action_text(
            action, device, params, constraints, variant,
            room_ref=room_ref, missing_fields=clause.get("missing_fields", ()),
        )
        for attr in clause.get("unsupported_attrs", ()):
            text += f"，同时把{device}的{_UNSUPPORTED_ATTRS[attr]}也调一下"
        return text

    if kind == "query_all_rooms":
        target = clause["target"]
        q_pair = _QUERY_TARGETS.get(target, (f"{target}状态", f"{target}情况"))
        return (f"查一下所有房间的{q_pair[0]}？", f"全屋各房间的{q_pair[1]}？")[variant]

    if kind == "broadcast":
        action, devices = _BROADCASTS[clause["target"]]
        return _action_text(action, devices[variant], clause["parameters"], constraints, variant)

    if kind == "scene":
        sid = clause["scene_id"]
        name = _SCENES.get(sid, clause.get("scene_name") or sid)
        entry = {"activate": ("开启", "进入"), "exit": ("退出", "关闭")}[clause["operation"]]
        return entry[variant] + name

    if kind == "polite_or_context":
        role = clause["text_role"]
        if role == "greeting" and not constraints["allow_polite_prefix"]:
            raise _TemplateGap("原始问候与禁止礼貌前缀的约束冲突")
        return _CONTEXTS[role][variant]

    if kind in {"defect", "irrelevant"}:
        detail = clause["detail"]
        if detail in _DEFECT_TEXT:
            return _DEFECT_TEXT[detail][variant]
        raise _TemplateGap(f"缺少异常子句词面: {detail!r}")

    raise _TemplateGap(f"缺少 {kind!r} 子句模板")


def _render_modification(
    mod: dict[str, Any], constraints: dict[str, Any], variant: int
) -> str:
    """按场景修改操作渲染主动覆盖或放弃执行，仅使用用户写入的参数。"""
    params = dict(mod["parameters"])
    if mod.get("room") is not None:
        params["room"] = mod["room"]
    action = _MOD_ACTIONS[mod["device_type"]]
    device = _device_name(action, params, None, constraints["surface_hints"], variant)
    if mod["operation"] == "skip_cancel":
        if mod["parameters"]:
            raise _TemplateGap("缺少带参数的场景跳过模板")
        if action == "set_dnd":
            return ("不过别开勿扰模式", "但不用开勿扰模式")[variant]
        if action == "control_vacuum":
            return ("不过扫地机这次不用开始打扫", "但跳过扫地机那一项")[variant]
        return (f"不过{device}保持原样别动", f"但跳过{device}那项")[variant]
    text = _action_text(action, device, params, constraints, variant)
    if "supplement_compatible_attr" in constraints["required_markers"]:
        return ("另外" if variant == 0 else "同时") + text
    return ("不过" if variant == 0 else "但是") + text


def _render_temporal_sequence(
    clauses: list[dict[str, Any]], constraints: dict[str, Any], variant: int
) -> str:
    """按有序动作与 temporal_sequence 缺陷渲染异步条件等待语。"""
    if len(clauses) != 3:
        raise _TemplateGap("时序骨架须包含先后动作及时序依赖节点")
    first, second, dependency = clauses
    if dependency.get("kind") != "defect" or dependency.get("defect_code") != "temporal_sequence":
        if len(clauses) == 3 and clauses[1].get("kind") == "defect":
            first, dependency, second = clauses
        else:
            raise _TemplateGap("时序骨架缺少 temporal_sequence 依赖子句")
    start = _render_clause(first, constraints, variant)
    end = _render_clause(second, constraints, variant)
    return (
        f"先{start}，等前面动作生效完成后，再{end}。",
        f"先帮我{start}，确认执行完之后再去{end}。",
    )[variant]


def _retract_clause_phrase(clause: dict[str, Any], constraints: dict[str, Any], variant: int) -> str:
    kind = clause.get("kind")
    if kind == "action":
        action = clause["action"]
        params = clause.get("parameters", {})
        if action == "control_vacuum":
            target = "扫地机那项"
        elif action == "set_dnd":
            target = "勿扰模式"
        else:
            target = _device_name(action, params, clause.get("room_ref_type"), constraints["surface_hints"], variant)
        return (f"等等，{target}这项取消", f"不对，{target}先不用管了")[variant]
    return ("等等，刚才最后一项取消", "算了，刚才最后那项不用做了")[variant]


def _render_text(
    raw: dict[str, Any], constraints: dict[str, Any], variant: int,
    *, adapt_clause: Callable[[dict[str, Any]], str | None] | None = None,
) -> str:
    """组装完整指令，可替换单个原始子句词面，沿用改口、场景覆盖与并列逻辑。"""
    markers = set(constraints["required_markers"])
    unknown = markers - _SUPPORTED_MARKERS
    if unknown:
        raise _TemplateGap(f"缺少必需词面标记：{'、'.join(sorted(unknown))}")
    clauses = raw["clauses"]
    if "explicit_temporal_sequence_marker" in markers:
        return _render_temporal_sequence(clauses, constraints, variant)

    clause_by_id = {clause["clause_id"]: clause for clause in clauses}
    corrections: dict[str, dict[str, Any]] = {}
    cancellations: set[str] = set()
    for edge in raw["self_correction"]["correction_chain"]:
        before = edge.get("retracted_clause") or edge.get("retracted_clause_id")
        after = edge.get("effective_clause") if "effective_clause" in edge else edge.get("effective_clause_id")
        if before is None:
            continue
        if after is None:
            cancellations.add(before)
        else:
            corrections[after] = edge

    mods = list(raw["scene_modifications"])
    parts: list[str] = []
    last_clause_id: str | None = None
    for clause in clauses:
        clause_id = clause["clause_id"]
        adapted = adapt_clause(clause) if adapt_clause is not None else None
        text = adapted if adapted is not None else _render_clause(clause, constraints, variant)

        if clause_id in corrections:
            edge = corrections[clause_id]
            before_id = edge.get("retracted_clause") or edge.get("retracted_clause_id")
            if before_id != last_clause_id:
                raise _TemplateGap("缺少可明确指向非相邻子句的改口模板")
            marker_type = edge.get("correction_marker_type") or edge.get("marker_type")
            if marker_type == "partial_correction_unretracted_defect":
                before = clause_by_id[before_id]
                device = _device_name(
                    before["action"], before["parameters"], before.get("room_ref_type"),
                    constraints["surface_hints"], variant,
                )
                text = f"不对，{device}的设置说错了，{text}"
            else:
                text = ("不对，改成" if variant == 0 else "说错了，换成") + text
        elif parts and markers & _PARALLEL_MARKERS:
            text = "同时" + text
        elif len(parts) == 1 and raw["utterance_type"] in {
            "priority_conflicting_over_missing", "priority_conflicting_over_other"
        }:
            text = "同时" + text
        elif parts and clause["kind"] in {"defect", "irrelevant"}:
            text = ("另外，" if variant == 0 else "还要") + text

        parts.append(text)
        if clause_id in cancellations:
            parts.append(_retract_clause_phrase(clause, constraints, variant))
        last_clause_id = clause_id

    parts.extend(_render_modification(mod, constraints, variant) for mod in mods)
    sentence = "，".join(parts).replace("？，", "？")
    return sentence if sentence.endswith("？") else sentence + "。"


def _media_repair_forms(clause: dict[str, Any], constraints: dict[str, Any]) -> tuple[str, ...]:
    """把媒体控制和精确音量绑定到不同的中文句式，保留拆句、重复和冲突的原有位置。"""
    if (clause.get("action") != "set_media" or clause.get("missing_fields") or clause.get("unsupported_attrs")
            or clause.get("room_ref_type") not in (None, "explicit")):
        return ()
    params = clause["parameters"]
    if params.get("room") != "living_room" or set(params) - {"room", "playback", "volume"}:
        return ()
    play = params.get("playback")
    if play not in (None, "play", "pause"):
        return ()
    playback_forms = {
        "play": ("让客厅电视开始播放", "客厅的电视开始播吧", "请把客厅电视切到播放状态",
                 "在客厅电视上按一下播放", "帮我按客厅电视的播放键", "客厅那台电视可以开始播了"),
        "pause": ("暂停客厅电视的播放", "客厅那台电视先暂停", "点一下客厅电视的暂停键",
                  "请把客厅电视切到暂停状态", "让客厅电视的播放停顿一下"),
    }.get(play, ())
    if "volume" not in params:
        return playback_forms
    value = params["volume"]
    if type(value) is not int:
        return ()
    number = _number_text(value, chinese="chinese_numeral" in constraints["required_markers"]
                          or constraints["surface_hints"].get("numeral_style") == "chinese_numeral")
    volume_forms = (f"客厅电视的音量设成{number}", f"客厅电视那边，声音给我定在{number}",
                    f"把客厅电视的音量调到{number}格", f"我想把客厅电视的音量设在{number}这个数",
                    f"客厅那台电视，声音大小请设为{number}", f"帮我把客厅电视的音量设定值改成{number}")
    if play is None:
        return volume_forms
    return tuple(f"{action}，{setting}" for action in playback_forms for setting in volume_forms)


def _repair_clause_forms(clause: dict[str, Any], constraints: dict[str, Any]) -> tuple[str, ...]:
    """为有限状态请求保留多个自然问法，地点与查询范围均直接取自原始子句。"""
    sub_variant = constraints["surface_hints"].get("sub_variant")
    action, params = clause.get("action"), clause.get("parameters", {})
    mixed = _mixed_room_forms(clause, sub_variant)
    if mixed:
        return mixed
    if (sub_variant == "cover_vs_light" and action in ("set_light", "set_cover")
            and "similar_api_cue" in constraints["required_markers"]):
        return _cover_light_forms(action, params)
    if clause.get("kind") == "defect" and clause.get("defect_code") == "play_song_request":
        return _DEFECT_TEXT[clause["detail"]]
    if action == "set_cover" and params.get("room") in _ROOMS:
        room = _ROOMS[params["room"]]
        if sub_variant == "cover_plus_missing_light" and set(params) == {"room", "state"} and params["state"] == "close":
            return (f"请合上{room}的窗帘", f"{room}那幅帘子帮我拉上", f"把{room}里的窗帘给我关好",
                    f"我想把{room}的窗帘合起来", f"窗帘这件事是说{room}，帮我拉上")
        if sub_variant == "missing_cover_over_ambiguous_query" and set(params) == {"room"}:
            return (f"帮我调一下{room}的窗帘", f"{room}那幅窗帘请帮我弄一下", f"我想调整{room}窗帘")
    if ("implicit_cue" in constraints["surface_hints"]
            or {"implicit_comfort_cue", "similar_api_cue"} & set(constraints["required_markers"])):
        return ()
    if action == "set_media":
        return _media_repair_forms(clause, constraints)
    if action == "query_state":
        label = {"weather": "室外天气", "outdoor_pm25": "室外细颗粒物浓度",
                 "outdoor_temperature": "室外气温"}.get(params.get("target"))
        if set(params) == {"target"} and label:
            return (f"我家这套监测设备能不能查到{label}？", f"我想用家中的传感器了解{label}，帮我读一下",
                    f"请在家里的监测面板上查看{label}", f"家居系统里有没有{label}的监测信息，能给我看看吗",
                    f"我想知道{label}，从家里的设备能读取吗", f"能通过家里的监测设备告诉我{label}是什么情况吗")
    if clause.get("room_ref_type") != "unknown_room" or set(params) != {"room", "state"}:
        return ()
    room = _ROOMS.get(params["room"])
    if room is None or not (params["state"] is True or params["state"] == "open"):
        return ()
    if action == "set_light":
        return (f"能帮我点亮{room}的照明灯吗", f"我想让{room}的灯亮起来", f"去把{room}那盏灯给开了",
                f"{room}的照明帮我启动一下", f"把灯打开吧，我说的是{room}那盏",
                f"给{room}开个灯", f"让{room}亮一下灯吧")
    if action == "set_cover":
        return (f"我想让{room}那幅窗帘敞开", f"把窗帘拉开吧，要开的是{room}的",
                f"{room}那边能不能把帘子打开", f"请给{room}开一下窗帘", f"帮我把{room}里的窗帘往两边拉开")
    if action == "set_climate":
        return (f"能不能帮我把{room}的空调启动起来", f"让{room}那台空调开机吧",
                f"把空调开起来，是{room}那台", f"我想用{room}的空调，帮我开个机")
    return ()


def _repair_texts(skeleton: SemanticSkeleton, variants: Sequence[int]) -> Iterable[str]:
    """按骨架已有子句组合备用说法，数量有界，不改变开发集默认的两条对照预算。"""
    raw, constraints = skeleton.raw_intent, skeleton.nl_generation_constraints
    groups = {}
    for clause in raw["clauses"]:
        forms = _repair_clause_forms(clause, constraints)
        if forms:
            groups[clause["clause_id"]] = forms
    if groups:
        for choices in islice(product(*groups.values()), 96):
            bound = dict(zip(groups, choices))
            for variant in variants:
                yield _render_text(raw, constraints, variant,
                                   adapt_clause=lambda clause: bound.get(clause["clause_id"]))


def generate_template_candidates(
    skeletons: Iterable[SemanticSkeleton],
    *,
    seed: int = 42,
    allow_formal_splits: bool = False,
    include_repair_forms: bool = False,
) -> tuple[list[CorpusCandidate], dict[str, str]]:
    """生成候选及按骨架 ID 索引的覆盖缺口，保留骨架顺序。

    默认仅接收 dev_mvp 骨架；正式切分（train/val/test）须由正式数据生产入口显式传入
    allow_formal_splits=True。启用 include_repair_forms 可为定向返工增加参数绑定的替代表述。
    """
    if type(seed) is not int:
        raise ValueError("seed 必须为整数")
    candidates: list[CorpusCandidate] = []
    gaps: dict[str, str] = {}
    skeleton_ids: set[str] = set()
    for skeleton in skeletons:
        if not allow_formal_splits and skeleton.split != DEV_MVP_SPLIT:
            raise ValueError(f"模板入口仅接收 dev_mvp 骨架，收到 {skeleton.split!r}")
        if skeleton.skeleton_id in skeleton_ids:
            raise ValueError(f"骨架 ID 重复：{skeleton.skeleton_id}")
        skeleton_ids.add(skeleton.skeleton_id)
        ok, errors = validate_skeleton_contract(skeleton.to_dict())
        if not ok:
            raise ValueError(f"骨架 {skeleton.skeleton_id} 未通过契约审计：{errors}")

        variants = [0, 1]
        random.Random(f"{seed}:{skeleton.skeleton_id}").shuffle(variants)
        try:
            texts = dict.fromkeys(
                _render_text(skeleton.raw_intent, skeleton.nl_generation_constraints, variant)
                for variant in variants
            )
            if include_repair_forms:
                texts.update(dict.fromkeys(_repair_texts(skeleton, variants)))
        except (_TemplateGap, KeyError) as error:
            gaps[skeleton.skeleton_id] = (
                str(error) if isinstance(error, _TemplateGap) else f"缺少词面或子句映射：{error}"
            )
            continue
        for user_text in texts:
            identity = json.dumps(
                [_SOURCE, GENERATOR_VERSION, skeleton.skeleton_id, seed, user_text],
                ensure_ascii=False,
            ).encode("utf-8")
            candidates.append(CorpusCandidate.from_dict({
                "candidate_id": "cand_" + hashlib.sha256(identity).hexdigest(),
                "skeleton_id": skeleton.skeleton_id,
                "user_text": user_text,
                "canonical_reference": skeleton.canonical_reference,
                "taxonomy_node_id": skeleton.taxonomy_node_id,
                "category": skeleton.category,
                "style_tier": skeleton.style_tier,
                "combo_group": skeleton.combo_group,
                "intent_structure_group": skeleton.intent_structure_group,
                "split": skeleton.split,
                "data_source": _SOURCE,
                "license": {
                    "status": "pending_review",
                    "identifier": None,
                    "source_ref": "data_engineering/template_generator.py",
                },
                "generator_version": GENERATOR_VERSION,
                "seed": seed,
                "review_meta": default_candidate_review_meta(),
            }, skeleton=skeleton))
    return candidates, gaps
