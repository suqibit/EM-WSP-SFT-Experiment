"""
模块职责：
定义 EM 自动评分系统的数据结构、错误分类枚举、审计异常、批量评估摘要
以及精确十进制数值与动作规范化辅助函数（对应 TASK_SPEC.md v0.2.0）。

设计原因：
1. 将共享的数据模型（JsonParseResult、ValidationResult、EvaluationResult、
   BatchEvaluationSummary）与错误分类（ErrorType）集中于独立模块，避免循环导入。
2. 命名选用 models.py 而非 types.py，避免与 Python 标准库 types 模块同名冲突。
3. 使用 Decimal 整数位数元组精确判断小数是否为数学整数，彻底消除 IEEE 754
   二进制浮点舍入导致的非整数误判（如 24.0000000000000001 被 float() 舍入为 24.0），
   同时严格隔离 Python 中 bool 与 int 等价（True == 1、False == 0）的混淆。
4. 在评分与汇总模型中分离主要指标 TSR（语义等价判定）与次要指标 CFCR（推荐输出形式遵循率），
   并保留原始非标准整数字面量列表以便精准判定数值字面量规范性。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import Enum
from typing import Any


class ErrorType(str, Enum):
    """
    确定性评分流水线的异常与错误分类枚举。

    继承 str 以便于结果直接序列化为 JSON 或字符串比较，同时保持枚举常量语义清晰。
    """

    # 数据集侧错误：标准答案自身不合法，不归咎于被测模型
    INVALID_REFERENCE = "invalid_reference"

    # 严格 JSON 解析阶段错误
    EMPTY_OUTPUT = "empty_output"
    MARKDOWN_WRAPPED_JSON = "markdown_wrapped_json"
    DUPLICATE_JSON_KEY = "duplicate_json_key"
    NON_STANDARD_JSON_NUMBER = "non_standard_json_number"
    NON_OBJECT_JSON = "non_object_json"
    JSON_PARSE_ERROR = "json_parse_error"

    # JSON Schema 校验阶段错误
    # 工具调用幻觉（输出包含未定义动作接口）独立分类，不与普通 Schema 错误混为一谈
    HALLUCINATED_ACTION = "hallucinated_action"
    SCHEMA_VALIDATION_ERROR = "schema_validation_error"

    # 业务逻辑校验阶段错误
    CONFLICTING_ACTIONS = "conflicting_actions"
    DUPLICATE_ACTIONS = "duplicate_actions"
    BUSINESS_RULE_ERROR = "business_rule_error"

    # 标准答案语义比对阶段错误
    STATUS_MISMATCH = "status_mismatch"
    REASON_MISMATCH = "reason_mismatch"
    EXTRA_ACTIONS = "extra_actions"
    MISSING_ACTIONS = "missing_actions"
    PARAMETER_MISMATCH = "parameter_mismatch"
    ACTION_MISMATCH = "action_mismatch"


class DataAuditError(ValueError):
    """
    正式批量评估数据审计异常。

    设计原因：
    根据已确认规范，标准答案无效时单样本保留 score=None，但正式批量评估
    不得静默排除此类样本，必须显式抛出或上报数据审计错误。
    """

    def __init__(
        self,
        message: str,
        *,
        invalid_indices: tuple[int, ...],
        invalid_sample_ids: tuple[str | None, ...],
        details: tuple[str, ...],
        results: tuple[EvaluationResult, ...],
    ) -> None:
        super().__init__(message)
        self.message = message
        self.invalid_indices = invalid_indices
        self.invalid_sample_ids = invalid_sample_ids
        self.details = details
        self.results = results


@dataclass(frozen=True)
class JsonParseResult:
    """
    严格 JSON 解析阶段的返回结果。

    补充说明：
    non_canonical_int_literals 原样记录输入 JSON 中被识别为数学精确整数、
    但原始写法并非标准 JSON 整数的字面量（如 "24.0"、"2.4e1"、"-0.0"、"-0"），
    确保即使底层标量已规范为 Python int，仍可在后续阶段精确审计 CFCR 数值形式规范性。
    """

    is_valid: bool
    data: dict[str, Any] | None
    error_type: str | None = None
    error_message: str | None = None
    non_canonical_int_literals: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationResult:
    """Schema 校验或业务逻辑校验的通用返回结果。"""

    is_valid: bool
    error_type: str | None = None
    error_message: str | None = None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationResult:
    """
    单条测试样本的完整自动评分结果。

    字段说明：
    - is_correct: 样本是否完全正确（布尔值）。
    - score: 主要评价二元分数；完全正确为 1，模型错误为 0；
      当标准答案自身不合法时为 None，防止将数据集构建错误计入模型失分。
    - reference_valid: 标准答案是否通过解析、Schema 与业务规则校验。
    - json_valid: 模型输出是否通过严格 JSON 解析。
    - schema_valid: 模型输出是否通过 JSON Schema 校验。
    - business_valid: 模型输出是否通过业务逻辑校验。
    - reference_match: 模型输出是否与标准答案语义完全匹配。
    - error_type: 失败时的确定性错误分类（成功时为 None）。
    - error_message: 失败时的可读中文错误说明（成功时为 None）。
    - canonical_form: 是否严格遵循推荐规范输出形式（仅当 score == 1 且 status == "success"
      时为 True/False；其余情形如 TSR=0、clarify、rejected 或 invalid_reference 均为 None）。
    - non_canonical_reasons: canonical_form 为 False 时的非规范形式原因标识元组。
    - has_tool_hallucination: 模型输出中是否识别到未定义动作接口（工具调用幻觉）；
      True 表示在合法 JSON 中检测到未定义动作，False 表示已成功解析 JSON 且未检测到未定义动作，
      None 表示输出无法解析为合法 JSON 对象而无法判定（不得解释为确定不存在幻觉）。
    - hallucinated_actions: 检测到的未定义动作名称元组（按首次出现顺序去重）。
    - finish_reason: 推理引擎返回的原始停止原因（未提供时为 None）。
    - is_truncated: 输出是否截断；仅依据 finish_reason 判定，未知时为 None。
    """

    is_correct: bool
    score: int | None
    reference_valid: bool
    json_valid: bool
    schema_valid: bool
    business_valid: bool
    reference_match: bool
    error_type: str | None = None
    error_message: str | None = None
    canonical_form: bool | None = None
    non_canonical_reasons: tuple[str, ...] = ()
    has_tool_hallucination: bool | None = None
    hallucinated_actions: tuple[str, ...] = ()
    finish_reason: str | None = None
    is_truncated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为纯基础类型字典，便于逐题评估结果序列化为 JSON/JSONL 落盘。"""
        return asdict(self)


@dataclass(frozen=True)
class BatchEvaluationSummary:
    """
    批量自动评估汇总结果与数据审计状态。

    设计原因：
    1. 统一计算主要指标（TSR）及次要指标（JSON 合法率、Schema 合法率、业务合法率、
       推荐输出形式遵循率 CFCR、工具调用幻觉率、输出截断率及错误分布）。
    2. 显式记录 invalid_reference_count 与 audit_passed；当存在无效标准答案时，
       不静默剔除样本并伪造有效 TSR，而是将全部比率置为 None。
    3. 依据 TASK_SPEC.md v0.2.0 §8.3，CFCR 严格以 TSR == 1 且 status == "success"
       的样本数（cfcr_denominator）为分母；当 cfcr_denominator == 0 时置为 None。
    4. tool_hallucination_rate 仅统计能够被评分器从合法 JSON 中识别出的未定义动作接口样本占比，
       无法解析 JSON 的样本标记 has_tool_hallucination=None（不可判定），报告时应结合 json_valid_rate 解读。
    """

    total_samples: int
    valid_reference_count: int
    invalid_reference_count: int
    invalid_reference_indices: tuple[int, ...]
    correct_count: int
    task_success_rate: float | None
    json_valid_count: int
    json_valid_rate: float | None
    schema_valid_count: int
    schema_valid_rate: float | None
    business_valid_count: int
    business_valid_rate: float | None
    cfcr_denominator: int
    canonical_form_count: int
    canonical_form_compliance_rate: float | None
    hallucination_count: int
    tool_hallucination_rate: float | None
    truncated_count: int
    truncation_known_count: int
    truncation_unknown_count: int
    truncation_rate: float | None
    error_counts: dict[str, int]
    audit_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的纯字典结构。"""
        return asdict(self)


def is_exact_integer_decimal(value: Decimal) -> bool:
    """
    在不进行浮点转换且不受 decimal 上下文精度限制的前提下，判断 Decimal 是否精确等于整数。

    关键设计原因：
    若使用 Decimal 算术运算（如 value % 1 == 0 或 int(value) == value），会受到当前线程
    decimal.getcontext().prec（默认 28 位）限制而发生舍入。直接检查 as_tuple() 的
    digits 与 exponent：当 exp >= 0 时必定为整数；当 exp < 0 时仅当小数部分全部数字
    digits[exp:] 全为 0 才是精确整数（Python 负切片在 abs(exp) >= len(digits) 时
    自动覆盖全部数字，因此 0.0001 为 False、0.0000 为 True、24 + 1e-38 为 False）。
    """
    if not value.is_finite():
        return False
    _, digits, exp = value.as_tuple()
    if not isinstance(exp, int):
        return False
    if exp >= 0:
        return True
    return all(digit == 0 for digit in digits[exp:])


def decimal_to_exact_int(
    value: Decimal,
    max_exponent: int = 1000,
    max_digits: int = 1000,
) -> int | None:
    """
    若 Decimal 精确等于整数且指数与数字位数规模安全，则无损转换为 Python int；否则返回 None。

    设计原因：
    1. 将 24.0、2.4e1、-0.0 等数学等价整数转为 Python int，保证与 24、0 语义等价。
    2. 对超大指数（如 1e1000000）及超长数字串（如 5000 位 "9"*5000 + ".0"）设置
       max_exponent 与 max_digits 保护，避免 int() 触发 Python 4300 位字符串转换限制
       （ValueError）或内存/CPU 消耗；超限时返回 None 并保留为 Decimal，交由 Schema 以
       O(1) 复杂度直接比较范围后拒绝。
    """
    if not is_exact_integer_decimal(value):
        return None
    sign, digits, exp = value.as_tuple()
    if not isinstance(exp, int):
        return None
    # 处理 0.0、-0.0、0e1000000 等零值表示
    if all(digit == 0 for digit in digits):
        return 0
    if exp >= 0:
        if exp > max_exponent or len(digits) + exp > max_digits:
            return None
        magnitude = int("".join(str(digit) for digit in digits)) * (10**exp)
    else:
        int_digits = digits[:exp]
        if len(int_digits) > max_digits:
            return None
        magnitude = int("".join(str(digit) for digit in int_digits)) if int_digits else 0
    return -magnitude if sign else magnitude


def canonicalize_scalar(value: Any) -> tuple[str, Any]:
    """
    将参数标量值规范化为 (类型标签, 规范值) 二元组，用于确定性集合比较与去重。

    关键设计原因：
    1. 在 Python 中 bool 是 int 的子类（True == 1、False == 0 且哈希相同），
       若直接比较或放入集合会导致 0 与 False、1 与 True 混淆。因此必须最先检查 bool。
    2. 对 Decimal 与有限整数浮点均按精确数学整数语义统一为 ("int", ...)，
       使 24、24.0、2.4e1 完全等价，同时保留高精度非整数的精确十进制形态以便区分。
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, Decimal):
        exact_int = decimal_to_exact_int(value)
        if exact_int is not None:
            return ("int", exact_int)
        if value.is_finite():
            return ("decimal", value.normalize())
        return ("decimal", str(value))
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return ("int", int(value))
        return ("float", value)
    if value is None:
        return ("null", None)
    if isinstance(value, str):
        return ("str", value)
    return (type(value).__name__, repr(value))


def canonicalize_action(
    action: dict[str, Any],
) -> tuple[str, tuple[tuple[str, tuple[str, Any]], ...]]:
    """
    将单个动作对象规范化为可哈希、不可变的元组表示。

    设计原因：
    1. TASK_SPEC.md 规定 JSON 对象字段顺序及多动作集合顺序不影响评分，
       对 parameters 按键名排序并结合 canonicalize_scalar 可消除键顺序与等价数值差异。
    2. 返回的可哈希元组可直接用于重复动作检测与规范化集合比对。
    """
    action_name = str(action["action"])
    params = action["parameters"]
    sorted_params = tuple(
        (key, canonicalize_scalar(params[key])) for key in sorted(params.keys())
    )
    return (action_name, sorted_params)


def contains_non_finite_float(obj: Any) -> bool:
    """
    递归检查 Python 对象中是否包含非有限数值（float 或 Decimal 的 NaN/Infinity）。

    设计原因：
    当标准答案或响应以 Python dict 形式直接传入时，可能绕过严格 JSON 字符串解析，
    需额外防呆检查以避免非标准数值混入评分流程。
    """
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, Decimal):
        return not obj.is_finite()
    if isinstance(obj, dict):
        return any(contains_non_finite_float(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(contains_non_finite_float(item) for item in obj)
    return False
