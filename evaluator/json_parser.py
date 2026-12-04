"""
模块职责：
实现严格符合 RFC 8259 与 TASK_SPEC.md v0.2.0 输出规范的单 JSON 对象解析器。

主要约束：
1. 仅允许一个完整的 JSON 对象（拒绝数组、裸标量、多对象拼接及额外解释文本）。
2. 拒绝 Markdown 代码围栏（如 ```json ... ```）。
3. 拒绝 JSON 任意层级的重复键（object_pairs_hook 检测）。
4. 拒绝 NaN、Infinity、-Infinity 等非标准 JSON 数值（parse_constant 拦截）。
5. 仅允许 JSON 前后存在合法的 RFC 8259 空白字符（空格、制表符、换行与回车）。
6. 使用 Decimal 精确解析带小数点或指数的 JSON 数值，防止二进制浮点舍入导致
   高精度非整数（如 24.0000000000000001）被错误转换为整数 24。
7. 原样记录解析过程中遇到的非标准整数字面量（如 "24.0"、"2.4e1"、"-0.0"、"-0"），
   避免被 int 转换抹除原始格式信息，供 CFCR 形式遵循率审计使用。
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import Any

from evaluator.models import ErrorType, JsonParseResult, decimal_to_exact_int

# RFC 8259 定义的 4 种合法 JSON 空白字符：空格(0x20)、水平制表符(0x09)、换行(0x0A)、回车(0x0D)
_RFC8259_WHITESPACE = " \t\r\n"

# 跨 Python 版本确定性最大 JSON 嵌套深度上限。
# 正常 EM 业务响应结构最大嵌套深度仅为 4（顶层对象 -> actions -> 动作对象 -> parameters），
# 设定为 64 可确保不影响任何正常输出，同时在 Python 3.12 / 3.13+ 上一致拦截过深恶意嵌套。
MAX_JSON_NESTING_DEPTH: int = 64


def _find_excessive_nesting_depth(
    raw_text: str,
    max_depth: int = MAX_JSON_NESTING_DEPTH,
) -> int | None:
    """
    在线性时间内检查 JSON 文本的容器嵌套深度（{...} 与 [...]），
    准确忽略字符串字面量内部的括号并正确处理反斜杠转义（如 \" 与 \\）。

    设计原因：
    不同 Python 版本（例如 3.12 与 3.13+）对 json.loads 的递归深度行为存在差异，
    仅依赖捕获 RecursionError 会引发跨版本行为漂移。在调用 json.loads 之前执行
    显式深度扫描，可获得完全确定性的跨版本安全保护。

    返回：
        若深度首次超过 max_depth，返回触发越界时的深度值；否则返回 None。
    """
    depth = 0
    in_string = False
    escaped = False

    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return depth
        elif ch in "}]":
            if depth > 0:
                depth -= 1

    return None


class _DuplicateKeyError(ValueError):
    """内部异常：在 JSON 对象中检测到重复键时抛出，用于精确区分错误分类。"""


class _NonStandardConstantError(ValueError):
    """内部异常：在 JSON 中检测到 NaN/Infinity/-Infinity 时抛出。"""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """
    作为 json.loads 的 object_pairs_hook 钩子，逐层拦截重复键。

    设计原因：
    Python 标准库 json.loads 默认对重复键采取“后者覆盖前者”的静默策略，
    这会掩盖模型输出中的结构错误或重复参数，必须显式拒绝。
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"检测到重复的 JSON 键: {key!r}")
        result[key] = value
    return result


def _reject_non_standard_constant(token: str) -> Any:
    """
    作为 json.loads 的 parse_constant 钩子，拒绝非标准 JSON 数值常量。

    设计原因：
    Python 的 json.loads 默认接受 NaN、Infinity、-Infinity，但它们不属于标准 RFC 8259 JSON。
    """
    raise _NonStandardConstantError(f"检测到非标准 JSON 数值常量: {token!r}")


def parse_strict_json(raw_text: Any) -> JsonParseResult:
    """
    严格解析模型原始输出文本为单个 JSON 对象，并记录非标准整数字面量原始表示。

    参数：
        raw_text: 模型原始输出文本。

    返回：
        JsonParseResult，包含解析是否成功、解析后的 dict、错误分类/说明，
        以及捕获到的非标准整数字面量原始文本元组（用于 CFCR 校验）。
    """
    if not isinstance(raw_text, str):
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message=f"模型输出必须为字符串类型，实际收到: {type(raw_text).__name__}",
        )

    # 仅使用 RFC 8259 合法空白判空，不剥离全角空格或 UTF-8 BOM 等非法空白
    if raw_text.strip(_RFC8259_WHITESPACE) == "":
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.EMPTY_OUTPUT.value,
            error_message="模型输出为空或仅包含空白字符",
        )

    # 在进入 json.loads 前执行跨 Python 版本确定性嵌套深度拦截（忽略字符串内括号与转义）
    excessive_depth = _find_excessive_nesting_depth(raw_text, MAX_JSON_NESTING_DEPTH)
    if excessive_depth is not None:
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message=(
                f"JSON 嵌套层级过深（已超过最大允许深度 {MAX_JSON_NESTING_DEPTH}）"
            ),
        )

    # 每次解析调用使用局部列表收集非标准整数字面量，确保并发或批量调用互不干扰
    non_canonical_int_literals: list[str] = []

    def _parse_exact_json_int(token: str) -> int:
        """拦截 '-0' 这类非规范零字面量，并按常规整数解析。"""
        if token == "-0":
            non_canonical_int_literals.append(token)
        return int(token)

    def _parse_exact_json_float(token: str) -> int | Decimal:
        """
        采用精确十进制解析 JSON 浮点或科学计数法字面量。

        关键设计原因：
        1. 标准 float(token) 会将 24.0000000000000001 静默舍入为 24.0；改用 Decimal
           解析并在数学精确整数时转为 int，可保证 TSR 与高精度防舍入兼得。
        2. 任何带小数点或指数的精确整数字面量（如 24.0、2.4e1、-0.0）均同步保留其
           原始文本 token，供 CFCR 识别“非标准整数表示”。
        """
        dec = Decimal(token)
        exact_int = decimal_to_exact_int(dec)
        if exact_int is not None:
            non_canonical_int_literals.append(token)
            return exact_int
        return dec

    try:
        # strict=True 禁止字符串内出现未转义控制字符；
        # parse_int / parse_float 保留原始数值字面量形态并使用 Decimal 精确解析；
        # json.loads 原生允许前后 RFC 8259 空白，并自动拒绝多对象拼接或尾部附加解释文本。
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_standard_constant,
            parse_int=_parse_exact_json_int,
            parse_float=_parse_exact_json_float,
            strict=True,
        )
    except _DuplicateKeyError as exc:
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.DUPLICATE_JSON_KEY.value,
            error_message=str(exc),
        )
    except _NonStandardConstantError as exc:
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.NON_STANDARD_JSON_NUMBER.value,
            error_message=str(exc),
        )
    except json.JSONDecodeError as exc:
        # 优先识别 Markdown 代码围栏包裹情形，方便后续错误归因统计
        if "```" in raw_text:
            return JsonParseResult(
                is_valid=False,
                data=None,
                error_type=ErrorType.MARKDOWN_WRAPPED_JSON.value,
                error_message="检测到 Markdown 代码围栏包裹或非纯 JSON 输出",
            )
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message=f"JSON 解析失败（第 {exc.lineno} 行第 {exc.colno} 列）：{exc.msg}",
        )
    except InvalidOperation as exc:
        # 拦截极端科学计数法（如 1e9999999999999999999 或 1e-9999999999999999999）导致的 Decimal 溢出
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message=f"JSON 数值超出精确十进制解析范围：{exc}",
        )
    except ValueError as exc:
        # 拦截超过 Python sys.set_int_max_str_digits 限制的超大整数字符串等异常数值
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message=f"JSON 数值超出整数转换位数限制或格式异常：{exc}",
        )
    except RecursionError:
        # 防御极深嵌套结构导致的递归解析溢出，确保批量评分不中断
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.JSON_PARSE_ERROR.value,
            error_message="JSON 嵌套层级过深，超出递归解析深度限制",
        )

    if not isinstance(parsed, dict):
        return JsonParseResult(
            is_valid=False,
            data=None,
            error_type=ErrorType.NON_OBJECT_JSON.value,
            error_message=f"顶层 JSON 必须为对象（object），实际类型为: {type(parsed).__name__}",
        )

    return JsonParseResult(
        is_valid=True,
        data=parsed,
        error_type=None,
        error_message=None,
        non_canonical_int_literals=tuple(non_canonical_int_literals),
    )
