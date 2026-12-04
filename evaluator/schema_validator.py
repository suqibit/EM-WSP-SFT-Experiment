"""
模块职责：
复用项目根目录 schemas/response.schema.json 与 jsonschema（Draft 2020-12）进行三态结构校验，
同时提供基于 Schema 单一事实来源的“未定义动作接口（工具调用幻觉）”独立识别能力。

设计原则（对应 TASK_SPEC.md v0.2.0）：
1. 不在 Python 代码中重复硬编码 Schema 已覆盖的结构约束，保持单一事实来源。
2. 扩展 Draft202012Validator 的 TypeChecker 以原生支持 Decimal 精确整数/数值判断，
   保证高精度非整数（如 Decimal('24.0000000000000001')）被 Schema 准确拦截。
3. 从 Schema 动态提取已定义动作集合（v0.2.0 为 4 个合并接口），独立识别工具调用幻觉。
"""

from __future__ import annotations

import json
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, validators

from evaluator.models import ErrorType, ValidationResult, is_exact_integer_decimal

# 默认指向项目中的正式响应 Schema 文件
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "response.schema.json"


def _is_exact_integer(_checker: Any, instance: Any) -> bool:
    """
    扩展 JSON Schema integer 类型检查以支持 Decimal 精确判断。

    设计原因：
    1. jsonschema 默认不把 Python Decimal 识别为 integer/number；
    2. 对高精度非整数保留的 Decimal，利用 is_exact_integer_decimal 精确判定，
       避免 24.0000000000000001 因 float 舍入被误判为整数；
    3. 对超大指数（如 1e1000000）的 Decimal 仍识别为 integer，随后由 Schema 的
       maximum 约束以 O(1) 复杂度安全拦截，不会引发大整数内存溢出。
    """
    if isinstance(instance, bool):
        return False
    if isinstance(instance, int):
        return True
    if isinstance(instance, float):
        return math.isfinite(instance) and instance.is_integer()
    if isinstance(instance, Decimal):
        return is_exact_integer_decimal(instance)
    return False


def _is_exact_number(_checker: Any, instance: Any) -> bool:
    """扩展 JSON Schema number 类型检查，支持有限 int/float/Decimal 并排除 bool。"""
    if isinstance(instance, bool):
        return False
    if isinstance(instance, int):
        return True
    if isinstance(instance, float):
        return math.isfinite(instance)
    if isinstance(instance, Decimal):
        return instance.is_finite()
    return False


_EXACT_TYPE_CHECKER = Draft202012Validator.TYPE_CHECKER.redefine(
    "integer", _is_exact_integer
).redefine("number", _is_exact_number)

_ExactDecimalDraft202012Validator = validators.extend(
    Draft202012Validator,
    type_checker=_EXACT_TYPE_CHECKER,
)


@lru_cache(maxsize=4)
def _load_validator_cached(resolved_path: str) -> Draft202012Validator:
    """
    加载并缓存支持精确 Decimal 的 Draft 2020-12 校验器实例，避免批量评分重复读盘。
    """
    with open(resolved_path, "r", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)
    # 启动阶段检查 Schema 自身合法性，确保规则定义可靠
    Draft202012Validator.check_schema(schema)
    return _ExactDecimalDraft202012Validator(schema)


def get_schema_validator(schema_path: Path | None = None) -> Draft202012Validator:
    """
    获取 JSON Schema 校验器。

    参数：
        schema_path: 可选的自定义 Schema 路径；默认使用 schemas/response.schema.json。
    """
    target_path = (schema_path or DEFAULT_SCHEMA_PATH).resolve()
    return _load_validator_cached(str(target_path))


@lru_cache(maxsize=4)
def _extract_defined_actions_cached(resolved_path: str) -> frozenset[str]:
    """
    直接从 Schema 的 $defs.action.oneOf 分支提取全部已定义动作名称。

    设计原因：
    保持 Schema 为动作清单唯一事实来源，当规范合并为 4 个接口或后续版本扩展时，
    无需在 Python 代码中同步维护第二份动作名称集合。
    """
    validator = _load_validator_cached(resolved_path)
    action_def = validator.schema.get("$defs", {}).get("action", {})
    defined: set[str] = set()
    for branch in action_def.get("oneOf", []):
        action_prop = branch.get("properties", {}).get("action", {})
        if isinstance(action_prop.get("const"), str):
            defined.add(action_prop["const"])
        if isinstance(action_prop.get("enum"), list):
            for name in action_prop["enum"]:
                if isinstance(name, str):
                    defined.add(name)
    return frozenset(defined)


def get_defined_actions(schema_path: Path | None = None) -> frozenset[str]:
    """返回 Schema 中已定义的全部合法动作标识符集合。"""
    target_path = (schema_path or DEFAULT_SCHEMA_PATH).resolve()
    return _extract_defined_actions_cached(str(target_path))


def detect_hallucinated_actions(
    data: Any,
    schema_path: Path | None = None,
) -> tuple[str, ...]:
    """
    检测模型输出中是否包含 Schema 未定义的动作接口（工具调用幻觉）。

    设计说明：
    1. 工具调用幻觉率仅统计能够被评分器从合法 JSON 对象中识别出未定义动作接口的样本占比；
       对于未通过严格 JSON 解析的输出，评分流水线将其 has_tool_hallucination 记为 None（未知），
       不将无法解析的输出误解释为“确定不存在工具幻觉”。
    2. 仅当 action 字段为字符串且不在已定义动作集合中时判定为未定义动作接口；
       若 action 字段缺失或为非字符串类型（如 123），则归类为普通 Schema 结构/类型错误。
    3. 按首次出现顺序去重返回，保证结果确定且便于审计记录。
    """
    if not isinstance(data, dict):
        return ()
    actions = data.get("actions")
    if not isinstance(actions, list):
        return ()

    defined_actions = get_defined_actions(schema_path=schema_path)
    seen: list[str] = []
    seen_set: set[str] = set()
    for item in actions:
        if not isinstance(item, dict):
            continue
        action_name = item.get("action")
        if isinstance(action_name, str) and action_name not in defined_actions:
            if action_name not in seen_set:
                seen_set.add(action_name)
                seen.append(action_name)
    return tuple(seen)


def validate_schema(data: Any, schema_path: Path | None = None) -> ValidationResult:
    """
    使用 schemas/response.schema.json 校验已解析的数据对象。

    参数：
        data: 已解析的 Python 对象（通常为 dict）。
        schema_path: 可选的自定义 Schema 路径。

    返回：
        ValidationResult，失败时携带按路径确定性排序后的错误信息。
    """
    validator = get_schema_validator(schema_path=schema_path)
    raw_errors = list(validator.iter_errors(data))
    if not raw_errors:
        return ValidationResult(is_valid=True)

    # 对错误列表排序，保证相同输入在多次运行下的错误消息顺序完全确定
    sorted_errors = sorted(
        raw_errors,
        key=lambda err: (tuple(str(part) for part in err.absolute_path), err.message),
    )

    formatted_messages: list[str] = []
    for err in sorted_errors:
        path_str = ".".join(str(part) for part in err.absolute_path) if err.absolute_path else "<root>"
        formatted_messages.append(f"[{path_str}] {err.message}")

    return ValidationResult(
        is_valid=False,
        error_type=ErrorType.SCHEMA_VALIDATION_ERROR.value,
        error_message="; ".join(formatted_messages),
        errors=tuple(formatted_messages),
    )
