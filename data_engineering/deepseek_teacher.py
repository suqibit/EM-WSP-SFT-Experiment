"""
DeepSeek V4.1 Flash 训练侧语料生成模块（遵循 PROTOCOL.md v0.3.0 §7.3 & §10.3）。

最小必要实现：
1. 官方 API 接入：默认 `base_url=https://api.deepseek.com`、`model=deepseek-flash`，
   API Key 仅从环境变量 `DEEPSEEK_API_KEY` 读取，仅使用标准库 `urllib.request`，不引入外部依赖。
2. 严格测试集隔离：禁止接收 `split="test"` 骨架；请求负载仅发送 `raw_intent` 与
   `nl_generation_constraints`，严禁向教师模型发送 `canonical_reference`；标准答案始终由
   Python 规则引擎产出的 `SemanticSkeleton` 绑定。
3. 契约校验、失败重试、断点续作与防泄漏：每条生成结果立即经 `CorpusCandidate.from_dict`
   与组内/跨切分近似重复校验，失败按指数退避重试；通过追加写入 `deepseek_candidates.jsonl`
   与 `deepseek_usage_log.jsonl` 实现断点续作，已完成的 `skeleton_id` 自动跳过。
4. Token、费用记录与预算上限（PROTOCOL §10.3）：忠实记录每次请求的 prompt/completion/total/cache-hit Token；
   仅在显式提供单价时计算估算费用；累计已返回的用量达到 `max_total_tokens` 或 `max_budget` 后停止派发。
   已发出的请求仍可产生用量，实际总量可能超过阈值，停机时记录断点状态。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import ssl
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from data_engineering.candidate_models import (
    CorpusCandidate,
    default_candidate_review_meta,
)
from data_engineering.models import SemanticSkeleton, validate_skeleton_contract
from data_engineering.production_pipeline import (
    _NearDupIndex,
    hash_normalized_text,
    hash_surface_core_text,
)

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_DATA_SOURCE = "deepseek_v4_1_flash"
DEEPSEEK_GENERATOR_VERSION = "deepseek_v4_1_flash_v4"

_ALLOWED_TEACHER_SPLITS: frozenset[str] = frozenset({"dev_mvp", "train", "val"})
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_INTERNAL_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:set_(?:light|climate|cover|ventilation|dnd|media)|"
    r"control_vacuum|query_state|return_to_base|canonical_reference|raw_intent|"
    r"missing_parameter|ambiguous_target|conflicting_actions|unsupported_action|"
    r"invalid_parameter|irrelevant_request|S0[1-4]|R(?:0[1-9]|1[01])[ab]?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_DIGITS = "零一二三四五六七八九"
_NUMBER_TOKEN = r"(?:[0-9]+|[零〇一二两三四五六七八九十百千]+)"
_SPOKEN_NUMBER = re.compile(
    rf"(?P<sign>负|[-−])?(?P<value>{_NUMBER_TOKEN})(?:[.点](?P<fraction>[0-9零〇一二三四五六七八九]+))?"
    r"(?:成(?P<tenth>[一二三四五六七八九半0-9])?)?"
)

_SYSTEM_PROMPT = (
    "你是 EM 模拟智能家居任务的中文自然语言指令生成器。"
    "请严格依据 TASK_SPEC.md v0.3.0 与给定的结构化意图 raw_intent 及 nl_generation_constraints，"
    "生成自然、地道并符合 style_tier 要求的中文用户指令。\n"
    "严格要求：\n"
    "1. 灯和温湿度覆盖卧室、客厅、书房、厨房、卫生间和阳台。空调覆盖客厅、卧室、书房；窗帘还覆盖阳台；扫地机可分区清扫客厅、卧室、书房、厨房。电视仅在客厅，新风与勿扰属于全屋。\n"
    "2. 8 个合法接口：灯光（开关/亮度 0..100/色温）、空调（制冷/制热/除湿/关闭、温度 18..30、风速）、窗帘（开关/位置 0..100）、新风（开关/档位）、勿扰模式（开关）、客厅媒体（播放/暂停、静音/取消静音、音量 0..100）、扫地机（开始/暂停/返回基座，只有开始可指定房间）、设备及全屋状态查询。若骨架表达越界、缺项、冲突或不支持的操作，照实说出原请求，保留缺陷，不替用户纠错。\n"
    "3. 4 个场景：S01 专注模式、S02 睡眠模式、S03 观影模式、S04 离家模式。\n"
    "4. 严禁增删子句语义，严禁擅自补全缺失房间/参数，严禁将静态模糊指代（如“那个”“这边”）具体化；隐含舒适提示须忠实表达语境触发词（如闷热通风、刺眼拉窗帘、潮湿除湿、脏污扫地、喧闹静音），不得引入相对调节或定时词。\n"
    "5. 若存在自我纠正（has_self_correction=true），必须按原顺序先说口误再自然改口；不可将不同意图的并行子句误写成否定改口。\n"
    "6. 场景覆盖要明确说出替代动作（例如关掉灯、让扫地机回充）；跳过场景子动作才用“别开/不用开/跳过”。遵守 required_markers、surface_hints 与 forbidden_additions，将提示的含义说成住户自然会说的中文。\n"
    "7. 用户话语中不要出现接口名、枚举名、规则编号、标签或键值对。只输出所要求的单行 JSON 对象。"
    "所有明示亮度、音量、温度及窗帘开度都要保留精确数值。按骨架要求用中文数字或阿拉伯数字；百分之二不能说成两成，97 不能说成最高。"
)


@dataclass(frozen=True)
class DeepSeekGenerationConfig:
    """DeepSeek V4.1 Flash 教师模型生成配置。"""

    base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    model: str = DEFAULT_DEEPSEEK_MODEL
    api_key_env: str = DEEPSEEK_API_KEY_ENV
    temperature: float = 0.7
    max_tokens: int = 32768  # deepseek-flash 思考模式默认 64K、上限 384K，给足 32K 预算避免思考截断
    timeout_seconds: float = 180.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.5
    max_workers: int = 8
    near_dup_threshold: float = 0.82
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None
    cache_hit_price_per_1m: float | None = None
    currency: str = "CNY"
    max_total_tokens: int | None = None
    max_budget: float | None = None
    rewrite_round: int = 0
    proposals_per_request: int = 1
    semantic_repair: bool = False


TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class TeacherRateLimited(RuntimeError):
    """保存服务端给出的最短退避秒数。"""

    def __init__(self, delay: float = 0.0):
        super().__init__("DeepSeek API HTTP 429")
        self.delay = delay


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    *,
    opener: urllib.request.OpenerDirector | None = None,
) -> dict[str, Any]:
    """基于标准库 urllib.request 的 OpenAI 兼容 JSON POST 传输。"""
    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        open_request = opener.open if opener is not None else urllib.request.urlopen
        with open_request(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"DeepSeek API HTTP {err.code}: {detail}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"DeepSeek API 网络错误: {err.reason}") from err
    return json.loads(raw)


def _semantic_repair_checks(sk: SemanticSkeleton) -> list[str]:
    """从这一条的原始意图提取措辞检查项，不读取标准答案或审核模型写的替代文本。"""
    raw = sk.raw_intent
    clauses = raw["clauses"]
    markers = set(sk.nl_generation_constraints.get("required_markers", ()))
    hints = sk.nl_generation_constraints.get("surface_hints", {})
    checks = []
    if any(c.get("text_role") == "motivation_context" for c in clauses):
        checks.append("第一分句必须给出住户为什么想做此事或为什么需要助手的具体生活背景，然后才提出请求。只有问候、打扰一下或我想知道都不合格。不要额外请求第二件事。")
        if hints.get("sub_variant") == "motivation_query":
            checks.append("动机应是独立于查询本身的生活需要，例如担心物品受潮，或在决定能否晾晒。不要只是把想知道读数、想了解情况、想看潮不潮重复一遍。所有提案都要做到。")
    if hints.get("sub_variant") == "quiet_dnd":
        checks.append("用想专心、想安静休息或不想收到提醒打断的意愿交代勿扰线索。不能拿环境噪音、电视音量或音响太吵充当原因。")
    if any(m["operation"] == "override" and (m["parameters"].get("state") is False or m["parameters"].get("mode") == "off") for m in raw["scene_modifications"]):
        checks.append("每一种提案都必须用明确的转折和主动的关闭、关机或熄灯动词，要求把被覆盖设备置为关闭状态。不要用别开、不必开、保持原样或跳过。")
    if any(m["operation"] == "skip_cancel" for m in raw["scene_modifications"]):
        checks.append("只免除场景中这个设备的默认动作，不能命令设备进入相反状态，也不要引入回充等无关动作。")
    if any(c.get("action") == "query_state" and c["parameters"].get("target") == "climate" for c in clauses):
        checks.append("查询分句必须点名空调，问空调运行状态或是否运行。不要问房间的温度或湿度。保留原始房间表达，包括缺房间。")
    if any(c.get("action") == "query_state" and c["parameters"].get("target") in {"weather", "outdoor_pm25", "outdoor_temperature"} for c in clauses):
        checks.append("请求的数据来源限定为家庭监测设备，请其读取室外指标；不可写成向通用助手查天气预报。")
    if any(c.get("parameters", {}).get("color_temp") == "daylight_5000k" for c in clauses):
        checks.append("以中文表达五千开尔文的日光色目标，保留五千这一数值。不得写英文字母、下划线或改成三种合法色温之一。")
    if any("mode_or_temperature" in c.get("missing_fields", ()) for c in clauses):
        checks.append("空调子句只要求开机。不要泛称调整空调，不要填模式、温度或风速，也不要解释没有填哪项。")
    if any(c.get("parameters", {}).get("playback") == "play" for c in clauses):
        checks.append("点名电视或播放器，明确操作的是当前媒体的播放功能。不要把打开电视电源、选音乐、点播节目或开机后播放当成同义说法。若有音量，精确保留。")
    if any(c.get("action") == "set_climate" and c["parameters"].get("fan_mode") in ("low", "medium", "high", "auto") for c in clauses):
        checks.append("在空调子句明确说是空调的送风，并把低、中、高、自动表达为具体档位。不能仅说要风变大或变小，也不能换成新风或电风扇。")
        if any(c.get("action") == "set_climate" and set(c["parameters"]) == {"room", "fan_mode"} for c in clauses):
            checks.append("只含房间和风速的子句只能调空调风速，绝不能顺便设置运行模式。送风量的档位和切换到单独送风模式是两件事。")
    if raw["utterance_type"] in {"multi_device_cross_domain", "same_domain_multi_room"}:
        checks.append("各子句写清其原有区域归属，尤其空调和窗帘都给了房间时，不要只写第一台设备的房间。不添加先后路线或等待条件。")
    if any(c.get("action") == "control_vacuum" and c["parameters"].get("action") == "start" and c["parameters"].get("room") for c in clauses):
        checks.append("房间指的是要清扫的区域，并非扫地机所在处。如果有多个房间，只列出目标分区，不安排先后清扫路线。")
    if raw["utterance_type"] == "priority_missing_over_ambiguous":
        checks.append("分别保留两项缺陷。若先提窗帘再模糊地询问温度，询问对象必须是前述房间以外的另一处不具名房间的环境温度。明确是另一处，保留静态指代，不替其指定新房名，也不要问窗帘本身的温度。")
    if raw["utterance_type"] == "self_correction":
        checks.append("先真正提出原始请求，清楚说出它的设备、原值和已有房间，再在本句撤回或替换指定部分。撤回只取消刚说的那一项，不能额外下关机命令；不要从否认或转述上一轮开始。")
    if raw["utterance_type"] == "scene_override":
        checks.append("现在启动原场景并给出这一次的例外，不要写成未来的定时触发、习惯设置或修改永久配置。")
    if any(c.get("defect_code") == "conditional_trigger" for c in clauses):
        checks.append("采用既有条件控制分支：环境温度超过阈值时开启空调。条件里的温度阈值和要执行的开机动作分开；不要给空调另设目标温度、运行模式、风速或房间，不要增添提醒。")
    if any(c.get("room_ref_type") == "missing" for c in clauses):
        checks.append("缺房间的子句只说设备本身，完全不谈选房间、未指定或哪个房间。不要用这、那、这里等指代。如果前句有地点，应另起独立请求，避免地点延续到后句。不添加重复、犹豫或改口。")
        if raw["utterance_type"] == "mixed_valid_and_missing":
            checks.append("两个子句须分别建立独立对象。让前句的地点只修饰前一台设备；后一件事用不定数量词引入新的设备，例如灯的数量词用一盏，不能用也把灯关掉去承接前一句。不要额外指明或否定任何地点。")
    if any(c.get("action") == "control_vacuum" and c["parameters"].get("action") == "return_to_base" and "room" in c["parameters"] for c in clauses):
        checks.append("住户明确把骨架里的房间当作本次回充的目的地，要求扫地机回该房间充电；不能改成清扫该区域，也不要把房间只用来描述机器或基座原本在哪里。")
    if any(c.get("defect_code") == "timer" for c in clauses):
        checks.append("这行的 timer 是家庭设备的延时控制。采用本项目该子变体既有的表达槽：设备为照明、目标为关闭、触发为半小时后、房间不指定。每个提案都要把到时执行的设备动作说出来，不要输出闹铃、个人提醒或单独计时器。")
    if any(c.get("defect_code") == "play_song_request" for c in clauses):
        checks.append("明确让家中的电视点播歌曲，表达媒体内容请求；不要只向聊天助手泛泛点歌，也不要新增电视开机命令。")
    if "similar_api_cue" in markers:
        checks.append("必须写清容易混淆的两个对象的区别，只对骨架指定的那一个发出操作，不操作另一对象。")
    if "implicit_comfort_cue" in markers or hints.get("implicit_cue"):
        checks.append("保留能推出意图的生活线索；不得只剩显式命令。")
    if markers & {"parallel_conjunction_no_self_correction", "parallel_conjunction_forbid_contrast_words"} or raw["utterance_type"].startswith("priority_"):
        checks.append("并列的互斥目标都要正向提出，同时有效。不要写先后、改口、否定其中一个、指出错误或要求选择；按指定子句顺序说出。")
        if any("conflict" in str(d.get("reason", "")) for d in raw.get("error_triggers", {}).get("clause_defects", [])):
            checks.append("互斥的两个目标之间必须有住户自然使用的并列词，例如同时、又要、一并、并且也。把连接词放在冲突的两项之间，不能只用逗号，也不能只放在后面无关的灯或查询之前。")
    if "explicit_temporal_sequence_marker" in markers:
        checks.append("要让后一步明确依赖前一个动作已执行或已生效；不要另设定时、提醒或等待用户发话。")
    if "chinese_numeral" in markers:
        checks.append("所有数值使用中文数字，严格遵守 surface_hints 指定的单位，包括百分之。")
    return checks


def _build_chat_payload(
    skeleton: SemanticSkeleton,
    config: DeepSeekGenerationConfig,
    *,
    retry_feedback: str | None = None,
    attempt: int = 1,
) -> dict[str, Any]:
    """构造仅含 raw_intent 与 nl_generation_constraints 的请求体（严禁包含 canonical_reference）。"""
    task_obj = {
        "skeleton_id": skeleton.skeleton_id,
        "category": skeleton.category,
        "taxonomy_node_id": skeleton.taxonomy_node_id,
        "style_tier": skeleton.style_tier,
        "raw_intent": skeleton.raw_intent,
        "nl_generation_constraints": skeleton.nl_generation_constraints,
    }
    if config.semantic_repair:
        checks = _semantic_repair_checks(skeleton)
        if checks:
            task_obj["nl_generation_constraints"] = {**skeleton.nl_generation_constraints, "逐项复核": checks}
    if config.proposals_per_request == 1:
        instruction = '请生成 1 条中文用户指令，仅返回 {"user_text":"..."}。'
    else:
        instruction = (
            f"请为同一骨架独立拟写 {config.proposals_per_request} 个完整说法。"
            "各句单独说出来都必须表达全部原意，同一个参数在每句里都要准确。"
            "用不同的动词、句式和信息组织方式，避免只改句首句尾。"
            '仅返回 {"user_texts":["第一种完整说法","第二种完整说法",...]}，句内不要写序号。'
        )
    user_msg = instruction + "\n" + json.dumps(task_obj, ensure_ascii=False)
    if retry_feedback:
        user_msg += f"\n注意（重试提示）：{retry_feedback}"
    if config.semantic_repair:
        user_msg += (
            "\n这批用于修正语义偏差。每一种说法写完后逐子句核对设备、房间、动作、数值、否定范围和指定的词面。"
            "query_state 的 climate 是询问指定空调本身的运行状态，temperature 和 humidity 才是环境读数。"
            "室外越界查询要让人听出是向家里的监测设备查询；纯通用天气则按普通天气问题表达。"
            "档位和色温要说出明确档位或颜色。播放是让电视播放当前内容；点歌越界则要指明使用家庭媒体设备。"
            "两个并列冲突必须同时提出，不能用先后、改口或请对方选择来化解。"
            "时序缺陷要写明等待前一个动作生效后才执行下一个；普通多动作不能额外约定等待、延时或条件。"
            "场景主动关机与跳过默认开机要用不同的动词。撤回某一项时先提出原请求，再明确取消整项并保留其余子句。"
            "缺少房间时用不带任何指示词的设备名；只有静态模糊指代才说那个、这边。"
            "把目的背景写成动机而非问候，把相似接口的区别和隐含线索自然说出来。"
            "不要透露错误原因、内部枚举、英文房间键、规则号或答案。不要编造当前状态、额外房间或外部任务。"
            "若指定中文数字或百分之形式，保留其形式和精确值。"
        )
    if config.rewrite_round:
        styles = (
            "从要达到的设备状态说起，再自然交代设备和位置。",
            "用对话里的疑问式请求，请对方执行同一个动作；查询仍然只询问信息。",
            "用住户交代怎么处理设备的口吻，调整动词和句子结构。",
            "在允许的范围把设备或属性作为话题，然后说清希望如何处理。",
            "把较长的要求分成自然的短分句；保持原有的先后、并列或改口关系。",
            "以日常语音助手听到的完整口头请求来表达，选和惯用模板不同的谓语。",
            "用简短、直接的主谓句，尽量少用连续的把字句。",
            "从房间或设备的称呼起句，用住户自然的说法指明具体操作。",
        )
        seed = f"{skeleton.skeleton_id}/{config.rewrite_round}/{attempt}".encode()
        cue = styles[int.from_bytes(hashlib.sha256(seed).digest()[:4], "big") % len(styles)]
        user_msg += ("\n这是同一骨架的独立重写。先考虑不同的句式，按要求返回完整表述。"
                     "不能只靠客套前后缀、编号、无关理由或虚构背景制造差异。"
                     "以下建议只在与原意、缺陷和指定风格一致时采用：" + cue)
    return {
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }


def _extract_text_options(response_json: Mapping[str, Any], count: int) -> list[str]:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("API 响应缺少 choices")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API 响应 message.content 为空")
    cleaned = _CODE_FENCE_RE.sub("", content.strip()).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("模型输出不是 JSON 对象")
    values = [parsed.get("user_text")] if count == 1 else parsed.get("user_texts")
    if not isinstance(values, list):
        raise ValueError("模型输出缺少拟写文本")
    options = list(dict.fromkeys(v.strip() for v in values[:count] if isinstance(v, str) and v.strip()))
    if not options:
        raise ValueError("模型未返回非空的用户话语")
    return options


def _integer_value(token: str) -> int:
    """读取阿拉伯数字或中文整数。"""
    token = token.replace("两", "二").replace("〇", "零")
    if token.isascii():
        return int(token)
    if all(ch in _DIGITS for ch in token):
        return int("".join(str(_DIGITS.index(ch)) for ch in token))
    units = {"十": 10, "百": 100, "千": 1000}
    result = digit = 0
    for ch in token:
        if ch in units:
            result += (digit or 1) * units[ch]
            digit = 0
        else:
            digit = _DIGITS.index(ch)
    return result + digit


def check_explicit_values(skeleton: SemanticSkeleton, text: str) -> None:
    """检查用户明说的原始参数，不把场景默认值、答案归约值或布尔值当成输入。"""
    raw = skeleton.raw_intent
    required = {
        value for clause in [*raw["clauses"], *raw["scene_modifications"]]
        for key, value in (clause.get("parameters") or {}).items()
        if key in {"brightness", "volume", "temperature", "position"} and type(value) is int
    }
    if not required:
        return
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("百分百", "一百").replace("百分之", "")
    text = re.sub(r"一(?:下|点点|起|并|块儿|遍)", " ", text)
    chinese_only = "chinese_numeral" in skeleton.nl_generation_constraints["required_markers"]
    mentioned = set()
    for match in _SPOKEN_NUMBER.finditer(text):
        if chinese_only and re.search(r"[0-9]", match[0]):
            continue
        number = _integer_value(match["value"])
        if match["fraction"]:
            digits = match["fraction"].translate(str.maketrans("〇" + _DIGITS, "00123456789"))
            number += Decimal("0." + digits)
        if "成" in match[0]:
            tenth = match["tenth"]
            number *= 10
            if tenth:
                number += 5 if tenth == "半" else _integer_value(tenth)
        mentioned.add(-number if match["sign"] else number)
    missing = required - mentioned
    if missing:
        raise ValueError(f"原始数值 {sorted(missing)} 须逐项准确写出，请按骨架指定数字形式表达，不用约数或近似档位")


def _extract_usage(response_json: Mapping[str, Any]) -> dict[str, int]:
    usage = response_json.get("usage")
    if not isinstance(usage, Mapping):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    cache_hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_miss = int(usage.get("prompt_cache_miss_tokens") or max(0, prompt_tokens - cache_hit))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prompt_cache_hit_tokens": cache_hit,
        "prompt_cache_miss_tokens": cache_miss,
    }


def _estimate_cost(usage: Mapping[str, int], config: DeepSeekGenerationConfig) -> float | None:
    """仅当显式配置输入/输出单价时计算估算费用；未配置时返回 None（PROTOCOL §10.3 不得虚构成本）。"""
    if config.input_price_per_1m is None or config.output_price_per_1m is None:
        return None
    cache_hit = usage.get("prompt_cache_hit_tokens", 0)
    cache_miss = usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0))
    completion = usage.get("completion_tokens", 0)
    hit_rate = (
        config.cache_hit_price_per_1m
        if config.cache_hit_price_per_1m is not None
        else config.input_price_per_1m
    )
    cost = (
        (cache_miss / 1_000_000.0) * config.input_price_per_1m
        + (cache_hit / 1_000_000.0) * hit_rate
        + (completion / 1_000_000.0) * config.output_price_per_1m
    )
    return round(cost, 8)


def _load_existing_candidates(
    candidates_path: Path, sk_by_id: Mapping[str, SemanticSkeleton]
) -> dict[str, CorpusCandidate]:
    existing: dict[str, CorpusCandidate] = {}
    if not candidates_path.exists():
        return existing
    for line in candidates_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        sid = raw.get("skeleton_id")
        sk = sk_by_id.get(sid)
        if sk is None:
            continue
        cand = CorpusCandidate.from_dict(raw, skeleton=sk)
        existing[cand.skeleton_id] = cand
    return existing


def _summarize_usage_log(
    usage_log_path: Path, config: DeepSeekGenerationConfig
) -> dict[str, Any]:
    totals = {
        "api_calls": 0,
        "succeeded_calls": 0,
        "failed_attempts": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
    }
    if usage_log_path.exists():
        for line in usage_log_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            totals["api_calls"] += 1
            if rec.get("status") == "ok":
                totals["succeeded_calls"] += 1
            else:
                totals["failed_attempts"] += 1
            usage = rec.get("usage") or {}
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_cache_hit_tokens",
                "prompt_cache_miss_tokens",
            ):
                totals[key] += int(usage.get(key) or 0)
    est_cost = _estimate_cost(totals, config)
    return {
        **totals,
        "estimated_cost": est_cost,
        "currency": config.currency if est_cost is not None else None,
        "pricing_note": (
            "computed_from_explicit_unit_rates"
            if est_cost is not None
            else "unpriced_unit_rates_not_set"
        ),
    }


def load_leakage_guard(
    guard_path: Path,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], str]:
    """读取封存测试集生成的 public_leakage_guard.json（不含任何测试原文），返回防泄漏指纹集合与文件 SHA-256。"""
    raw_bytes = guard_path.read_bytes()
    guard_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    forb_norm = frozenset(data.get("forbidden_normalized_text_hashes") or ())
    forb_core = frozenset(data.get("forbidden_surface_core_hashes") or ())
    holdout_combos = frozenset(data.get("holdout_combo_groups") or ())
    return forb_norm, forb_core, holdout_combos, guard_sha256


def generate_deepseek_candidates(
    skeletons: Sequence[SemanticSkeleton],
    *,
    output_dir: Path,
    config: DeepSeekGenerationConfig = DeepSeekGenerationConfig(),
    forbidden_text_hashes: frozenset[str] = frozenset(),
    forbidden_surface_core_hashes: frozenset[str] = frozenset(),
    forbidden_combo_groups: frozenset[str] = frozenset(),
    forbidden_reference_candidates: Sequence[CorpusCandidate] = (),
    transport: TransportFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    show_progress: bool = False,
) -> dict[str, Any]:
    """
    使用 DeepSeek V4.1 Flash 为训练/验证/开发骨架批量生成自然语言候选（支持断点续作与重试）。

    隔离保证：
    - 严格拒绝任何 `split="test"` 骨架；
    - 仅发送 `raw_intent` 与 `nl_generation_constraints`，`canonical_reference` 由原骨架强制绑定；
    - 已写入 `output_dir/deepseek_candidates.jsonl` 的 `skeleton_id` 自动跳过不重复调用 API。
    """
    if config.max_retries < 1:
        raise ValueError(f"max_retries 必须 >= 1，收到 {config.max_retries}")
    if config.max_workers < 1:
        raise ValueError(f"max_workers 必须 >= 1，收到 {config.max_workers}")
    if config.rewrite_round < 0:
        raise ValueError("返工轮次不能小于零")
    if config.proposals_per_request < 1:
        raise ValueError("每次拟写条数必须为正数")
    if config.max_total_tokens is not None and config.max_total_tokens <= 0:
        raise ValueError(f"max_total_tokens 必须 > 0，收到 {config.max_total_tokens}")
    if config.max_budget is not None:
        if config.max_budget <= 0:
            raise ValueError(f"max_budget 必须 > 0，收到 {config.max_budget}")
        if config.input_price_per_1m is None or config.output_price_per_1m is None:
            raise ValueError("启用 max_budget 费用上限时必须同时提供 input_price_per_1m 与 output_price_per_1m")

    sk_by_id: dict[str, SemanticSkeleton] = {}
    for sk in skeletons:
        if sk.split not in _ALLOWED_TEACHER_SPLITS:
            raise ValueError(
                f"DeepSeek 教师模型生成入口严禁接收 split={sk.split!r}（仅允许 {sorted(_ALLOWED_TEACHER_SPLITS)}）"
            )
        if sk.skeleton_id in sk_by_id:
            raise ValueError(f"输入骨架存在重复 skeleton_id：{sk.skeleton_id}")
        if sk.combo_group and sk.combo_group in forbidden_combo_groups:
            raise ValueError(
                f"骨架 {sk.skeleton_id} 命中测试集留出组合组 combo_group={sk.combo_group!r}，禁止用于非测试集生成"
            )
        ok, errs = validate_skeleton_contract(sk.to_dict())
        if not ok:
            raise ValueError(f"骨架 {sk.skeleton_id} 未通过 §7.4 契约校验：{errs}")
        sk_by_id[sk.skeleton_id] = sk

    api_key = os.environ.get(config.api_key_env, "").strip()
    if not api_key and transport is None:
        raise ValueError(
            f"未检测到环境变量 {config.api_key_env}，请先在本地环境配置 DeepSeek API Key。"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = out_dir / "deepseek_candidates.jsonl"
    usage_log_path = out_dir / "deepseek_usage_log.jsonl"
    summary_path = out_dir / "deepseek_summary.json"

    completed = _load_existing_candidates(candidates_path, sk_by_id)
    dup_idx = _NearDupIndex(threshold=config.near_dup_threshold)
    core_by_split = {"train": set(), "val": set()}

    def _index_candidate(candidate: CorpusCandidate) -> None:
        dup_idx.add(candidate)
        if candidate.split in core_by_split:
            core_by_split[candidate.split].add(hash_surface_core_text(candidate.user_text))

    for candidate in forbidden_reference_candidates:
        _index_candidate(candidate)
    for candidate in completed.values():
        _index_candidate(candidate)

    if transport is None:
        # 所有工作线程共享只读的证书配置，避免每次握手重复加载系统证书库。
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        call_fn = partial(_default_http_transport, opener=opener)
    else:
        call_fn = transport
    endpoint = config.base_url.rstrip("/") + "/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key or 'mocked-key'}",
        "Content-Type": "application/json",
    }

    skipped_existing = 0
    newly_generated = 0
    failed_skeleton_ids: list[str] = []
    skipped_due_to_budget: list[str] = []
    prior_usage = _summarize_usage_log(usage_log_path, config)
    running_tokens = int(prior_usage.get("total_tokens", 0))
    running_cost = float(prior_usage["estimated_cost"]) if prior_usage.get("estimated_cost") is not None else 0.0
    budget_stop_reason: str | None = None
    total_count = len(skeletons)
    state_lock = threading.Lock()
    network_lock = threading.Lock()
    active_requests = 0
    peak_requests = 0
    generator_version = DEEPSEEK_GENERATOR_VERSION
    if config.semantic_repair:
        generator_version += "_semantic6"
    if config.rewrite_round:
        generator_version += f"_rewrite{config.rewrite_round}"
    if config.proposals_per_request > 1:
        generator_version += f"_n{config.proposals_per_request}"

    def _check_budget_locked() -> str | None:
        nonlocal budget_stop_reason
        if budget_stop_reason is not None:
            return budget_stop_reason
        if config.max_total_tokens is not None and running_tokens >= config.max_total_tokens:
            budget_stop_reason = f"max_total_tokens reached: {running_tokens} >= {config.max_total_tokens}"
        elif config.max_budget is not None and running_cost >= config.max_budget:
            budget_stop_reason = f"max_budget reached: {running_cost:.6f} >= {config.max_budget:.6f} {config.currency}"
        return budget_stop_reason

    def _record_attempt_usage_locked(usage: Mapping[str, int]) -> None:
        nonlocal running_tokens, running_cost
        running_tokens += int(usage.get("total_tokens") or 0)
        attempt_cost = _estimate_cost(usage, config)
        if attempt_cost is not None:
            running_cost += attempt_cost
        _check_budget_locked()

    def _log_progress(msg: str) -> None:
        if show_progress:
            print(msg, file=sys.stderr, flush=True)

    pending_items: list[tuple[int, SemanticSkeleton]] = []
    for idx, sk in enumerate(skeletons, start=1):
        if sk.skeleton_id in completed:
            skipped_existing += 1
            _log_progress(f"[{idx}/{total_count}] SKIP  {sk.skeleton_id}")
        else:
            pending_items.append((idx, sk))

    with state_lock:
        _check_budget_locked()

    def _candidate_for_text(sk: SemanticSkeleton, user_text: str) -> CorpusCandidate:
        """由骨架绑定唯一答案，原话通过校验后才进入重复检查。"""
        if _INTERNAL_LITERAL_RE.search(user_text):
            raise ValueError("用户话语包含内部名称或编号，请改成自然中文")
        if config.semantic_repair and any(c.get("defect_code") == "timer" for c in sk.raw_intent["clauses"]):
            if not any(word in user_text for word in ("灯", "照明")):
                raise ValueError("本次定时表达须出现照明设备和到时关灯的操作，不能只设置计时或个人提醒")
        check_explicit_values(sk, user_text)
        if hash_normalized_text(user_text) in forbidden_text_hashes or hash_surface_core_text(user_text) in forbidden_surface_core_hashes:
            raise ValueError("生成文本命中跨切分禁止指纹")

        identity = [
            DEEPSEEK_DATA_SOURCE,
            generator_version,
            config.model,
            sk.skeleton_id,
            user_text,
        ]
        cand_id = "cand_" + hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        review_meta = default_candidate_review_meta()
        review_meta["notes"] = [
            f"由 {config.model} ({config.base_url}) 直接依据任务规范与确定性真值骨架生成。"
        ]
        return CorpusCandidate.from_dict(
            {
                "candidate_id": cand_id,
                "skeleton_id": sk.skeleton_id,
                "user_text": user_text,
                "canonical_reference": sk.canonical_reference,
                "taxonomy_node_id": sk.taxonomy_node_id,
                "category": sk.category,
                "style_tier": sk.style_tier,
                "combo_group": sk.combo_group,
                "intent_structure_group": sk.intent_structure_group,
                "split": sk.split,
                "data_source": DEEPSEEK_DATA_SOURCE,
                "license": {
                    "status": "pending_review",
                    "identifier": "deepseek_official_api",
                    "source_ref": f"{config.base_url.rstrip('/')}/v1/chat/completions#model={config.model}",
                },
                "generator_version": generator_version,
                "seed": None,
                "review_meta": review_meta,
            },
            skeleton=sk,
        )

    def _process_one(idx: int, sk: SemanticSkeleton) -> None:
        nonlocal newly_generated, active_requests, peak_requests
        retry_feedback: str | None = None
        last_error: str | None = None
        succeeded = False
        aborted_by_budget = False

        for attempt in range(1, config.max_retries + 1):
            with state_lock:
                if _check_budget_locked() is not None:
                    aborted_by_budget = True
                    break
            payload = _build_chat_payload(sk, config, retry_feedback=retry_feedback, attempt=attempt)
            t0 = time.perf_counter()
            usage: dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 0,
            }
            finish_reason: str | None = None
            response_model: str | None = None
            try:
                with network_lock:
                    active_requests += 1
                    peak_requests = max(peak_requests, active_requests)
                try:
                    resp = call_fn(endpoint, headers, payload, config.timeout_seconds)
                finally:
                    with network_lock:
                        active_requests -= 1
                usage = _extract_usage(resp)
                response_model = resp.get("model")
                choices = resp.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
                    raw_fr = choices[0].get("finish_reason")
                    finish_reason = str(raw_fr) if raw_fr is not None else None
                options = []
                option_error = None
                for user_text in _extract_text_options(resp, config.proposals_per_request):
                    try:
                        options.append(_candidate_for_text(sk, user_text))
                    except ValueError as exc:
                        option_error = exc
                if not options:
                    raise ValueError(str(option_error))

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                with state_lock:
                    if config.semantic_repair:
                        # 将接口原文与本次请求的摘要一起保留，发布时可按骨架核对实际选中的文字。
                        receipt = {
                            "skeleton_id": sk.skeleton_id,
                            "response_id": resp.get("id"),
                            "response_model": response_model,
                            "request_sha256": hashlib.sha256(json.dumps(
                                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                            ).encode("utf-8")).hexdigest(),
                            "content": resp["choices"][0]["message"]["content"],
                        }
                        with (out_dir / "semantic_repair_responses.jsonl").open("a", encoding="utf-8") as receipts:
                            receipts.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                        # 落盘每种真实返回的合格表述，隔离筛查或复审退回时可优先选用同次请求的其他说法。
                        with (out_dir / "semantic_repair_proposals.jsonl").open("a", encoding="utf-8") as bank:
                            bank.write(json.dumps([c.to_dict() for c in options], ensure_ascii=False, allow_nan=False) + "\n")
                    _record_attempt_usage_locked(usage)
                    for cand in options:
                        other = "val" if cand.split == "train" else "train"
                        if cand.split in core_by_split and hash_surface_core_text(cand.user_text) in core_by_split[other]:
                            dup_reason = "surface_core_equivalent"
                            continue
                        is_dup, dup_reason, _ = dup_idx.matches(cand)
                        if not is_dup:
                            break
                    else:
                        raise ValueError(f"生成文本触发重复/近似重复拦截: {dup_reason}")

                    # 校验通过：立即落盘单条候选与用量日志（线程安全，支持随时中断断点续作）
                    with candidates_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps(cand.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
                    with usage_log_path.open("a", encoding="utf-8") as uf:
                        uf.write(
                            json.dumps(
                                {
                                    "skeleton_id": sk.skeleton_id,
                                    "attempt": attempt,
                                    "status": "ok",
                                    "model": config.model,
                                    "response_model": response_model,
                                    "received_at": datetime.now(timezone.utc).isoformat(),
                                    "max_tokens": config.max_tokens,
                                    "finish_reason": finish_reason,
                                    "elapsed_ms": elapsed_ms,
                                    "usage": usage,
                                    "estimated_cost": _estimate_cost(usage, config),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    completed[sk.skeleton_id] = cand
                    _index_candidate(cand)
                    newly_generated += 1
                    _log_progress(
                        f"[{idx}/{total_count}] OK    {sk.skeleton_id} "
                        f"(attempt={attempt}, {elapsed_ms:.0f}ms, tokens={usage['total_tokens']})"
                    )
                succeeded = True
                break
            except Exception as exc:
                last_error = str(exc)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if isinstance(exc, ValueError):
                    retry_feedback = f"上次输出未通过校验（{last_error}）。请改换动词、句式或叙述视角，保留全部指定语义。"
                with state_lock:
                    if not last_error.startswith("生成文本触发重复/近似重复拦截:"):
                        _record_attempt_usage_locked(usage)
                    with usage_log_path.open("a", encoding="utf-8") as uf:
                        uf.write(
                            json.dumps(
                                {
                                    "skeleton_id": sk.skeleton_id,
                                    "attempt": attempt,
                                    "status": "retry_failed",
                                    "model": config.model,
                                    "response_model": response_model,
                                    "received_at": datetime.now(timezone.utc).isoformat(),
                                    "max_tokens": config.max_tokens,
                                    "finish_reason": finish_reason,
                                    "elapsed_ms": elapsed_ms,
                                    "error": last_error,
                                    "usage": usage,
                                    "estimated_cost": _estimate_cost(usage, config),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    _log_progress(
                        f"[{idx}/{total_count}] RETRY {sk.skeleton_id} "
                        f"(attempt={attempt}/{config.max_retries}, finish={finish_reason}, err={last_error})"
                    )
                if attempt < config.max_retries and config.retry_backoff_seconds > 0:
                    delay = config.retry_backoff_seconds * (2 ** (attempt - 1))
                    if isinstance(exc, TeacherRateLimited):
                        delay = max(delay, exc.delay) + random.uniform(0, delay)
                    sleep_fn(delay)

        if not succeeded:
            with state_lock:
                if aborted_by_budget:
                    skipped_due_to_budget.append(sk.skeleton_id)
                    _log_progress(f"[{idx}/{total_count}] STOP  {sk.skeleton_id} ({budget_stop_reason})")
                else:
                    failed_skeleton_ids.append(sk.skeleton_id)
                    _log_progress(f"[{idx}/{total_count}] FAIL  {sk.skeleton_id}")

    if config.max_workers == 1 or len(pending_items) <= 1:
        for idx, sk in pending_items:
            _process_one(idx, sk)
    else:
        worker_count = min(config.max_workers, len(pending_items))
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_process_one, idx, sk) for idx, sk in pending_items]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

    usage_summary = _summarize_usage_log(usage_log_path, config)
    summary = {
        "model": config.model,
        "base_url": config.base_url,
        "max_tokens": config.max_tokens,
        "data_source": DEEPSEEK_DATA_SOURCE,
        "total_skeletons": len(skeletons),
        "max_workers": config.max_workers,
        "peak_in_flight": peak_requests,
        "rewrite_round": config.rewrite_round,
        "proposals_per_request": config.proposals_per_request,
        "completed_total": len(completed),
        "skipped_existing": skipped_existing,
        "newly_generated": newly_generated,
        "failed_count": len(failed_skeleton_ids),
        "failed_skeleton_ids": failed_skeleton_ids,
        "stopped_by_budget_cap": budget_stop_reason is not None,
        "budget_stop_reason": budget_stop_reason,
        "skipped_due_to_budget_count": len(skipped_due_to_budget),
        "skipped_due_to_budget_ids": skipped_due_to_budget,
        "usage_summary": usage_summary,
        "candidates_path": str(candidates_path),
        "usage_log_path": str(usage_log_path),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="使用 DeepSeek V4.1 Flash 官方 API 为非测试集真值骨架生成训练语料（支持断点续作与费用记录）。"
    )
    parser.add_argument("--skeletons", required=True, type=Path, help="输入语义骨架 JSONL 路径（禁止 split=test）")
    parser.add_argument("--output-dir", required=True, type=Path, help="输出与断点续作目录")
    parser.add_argument("--base-url", default=DEFAULT_DEEPSEEK_BASE_URL, help="DeepSeek API Base URL")
    parser.add_argument("--model", default=DEFAULT_DEEPSEEK_MODEL, help="DeepSeek 模型名")
    parser.add_argument("--max-tokens", type=int, default=32768, help="单次请求最大输出 Token（含内部推理预算，deepseek-flash 上限 384K）")
    parser.add_argument("--max-retries", type=int, default=3, help="单条最大重试次数")
    parser.add_argument(
        "--concurrency",
        "--max-workers",
        dest="max_workers",
        type=int,
        default=16,
        help="并发请求线程数（默认 16，可根据官方 API 并发配额调整）",
    )
    parser.add_argument(
        "--leakage-guard",
        type=Path,
        default=None,
        help="可选：封存测试集的 public_leakage_guard.json 路径（用于在线防泄漏与 holdout 组合组拦截）",
    )
    parser.add_argument("--input-price-per-1m", type=float, default=None, help="可选：输入每百万 Token 单价")
    parser.add_argument("--output-price-per-1m", type=float, default=None, help="可选：输出每百万 Token 单价")
    parser.add_argument("--cache-hit-price-per-1m", type=float, default=None, help="可选：缓存命中每百万 Token 单价")
    parser.add_argument("--max-total-tokens", type=int, default=None, help="总词元数停止阈值，已发出的请求仍计入用量")
    parser.add_argument("--max-budget", type=float, default=None, help="估算费用停止阈值，须提供单价，已发出的请求仍计费")
    args = parser.parse_args(argv)

    skeletons = [
        SemanticSkeleton.from_dict(json.loads(line))
        for line in args.skeletons.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    forb_norm: frozenset[str] = frozenset()
    forb_core: frozenset[str] = frozenset()
    holdout_combos: frozenset[str] = frozenset()
    guard_sha256: str | None = None
    if args.leakage_guard is not None:
        forb_norm, forb_core, holdout_combos, guard_sha256 = load_leakage_guard(args.leakage_guard)

    cfg = DeepSeekGenerationConfig(
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        max_workers=args.max_workers,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
        cache_hit_price_per_1m=args.cache_hit_price_per_1m,
        max_total_tokens=args.max_total_tokens,
        max_budget=args.max_budget,
    )
    summary = generate_deepseek_candidates(
        skeletons,
        output_dir=args.output_dir,
        config=cfg,
        forbidden_text_hashes=forb_norm,
        forbidden_surface_core_hashes=forb_core,
        forbidden_combo_groups=holdout_combos,
        show_progress=True,
    )
    if args.leakage_guard is not None:
        summary["leakage_guard_path"] = str(args.leakage_guard)
        summary["leakage_guard_sha256"] = guard_sha256
        (args.output_dir / "deepseek_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
