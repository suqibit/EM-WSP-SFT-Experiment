"""
EM-WSP-SFT-Experiment 确定性校验与自动评分包（TASK_SPEC.md v0.2.0）。

模块职责：
对外统一导出严格 JSON 解析器、JSON Schema 校验器、工具调用幻觉检测、
业务逻辑校验与设备级语义等价归约器、CFCR 推荐规范形式检查器、
输出截断判定、批量评估审计接口及结果数据模型。
"""

from evaluator.business_validator import (
    canonicalize_device_targets,
    check_canonical_form,
    validate_business_logic,
)
from evaluator.json_parser import parse_strict_json
from evaluator.models import (
    BatchEvaluationSummary,
    DataAuditError,
    ErrorType,
    EvaluationResult,
    JsonParseResult,
    ValidationResult,
    canonicalize_action,
    canonicalize_scalar,
    decimal_to_exact_int,
    is_exact_integer_decimal,
)
from evaluator.schema_validator import (
    detect_hallucinated_actions,
    get_defined_actions,
    get_schema_validator,
    validate_schema,
)
from evaluator.scorer import (
    classify_truncation,
    compare_responses,
    evaluate_batch,
    score_response,
    summarize_results,
    validate_reference,
    validate_response,
)

__all__ = [
    "BatchEvaluationSummary",
    "DataAuditError",
    "ErrorType",
    "EvaluationResult",
    "JsonParseResult",
    "ValidationResult",
    "canonicalize_action",
    "canonicalize_device_targets",
    "canonicalize_scalar",
    "check_canonical_form",
    "classify_truncation",
    "compare_responses",
    "decimal_to_exact_int",
    "detect_hallucinated_actions",
    "evaluate_batch",
    "get_defined_actions",
    "get_schema_validator",
    "is_exact_integer_decimal",
    "parse_strict_json",
    "score_response",
    "summarize_results",
    "validate_business_logic",
    "validate_reference",
    "validate_response",
    "validate_schema",
]
