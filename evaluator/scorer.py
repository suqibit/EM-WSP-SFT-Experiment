"""
模块职责：
实现 EM 模拟智能家居与个人助手任务（TASK_SPEC.md v0.2.0）的确定性自动评分主程序（Scorer）、
语义等价比对器、CFCR 形式遵循评估、输出截断判定预留接口及正式批量评估审计汇总。

评分流水线设计（依据 PROTOCOL.md v0.2.0 与 TASK_SPEC.md v0.2.0 §8）：
1. 独立校验标准答案（Reference）：确保标准答案自身合法；若标准答案不合法，
   单样本保留 score=None 与 invalid_reference（不归咎于被测模型），
   并在正式批量评估中抛出 DataAuditError 或显式标记审计失败，严禁静默排除。
2. 严格 JSON 解析：仅接收合法 RFC 8259 单 JSON 对象，使用 Decimal 精确解析浮点，
   并保留原始非标准整数字面量记录供 CFCR 使用。
3. JSON Schema 校验：复用 schemas/response.schema.json（三态 + 4 合并接口），
   并将未定义动作接口独立分类为 hallucinated_action（工具调用幻觉）。
4. 业务逻辑校验与语义归约：执行 R03 同属性/跨属性冲突与 R07 重复检查。
5. 标准答案语义结构比对：比较三态 status、reason，或归约后的设备级目标状态
   CanonicalTargetState（忽略键顺序、多动作顺序、合法拆分及 brightness=0 等价写法）。
6. CFCR 形式遵循指标：仅以 TSR == 1 且 status == "success" 的样本为分母计算；
   分母为 0 或批量审计未通过时严格记为 None（不可用）。
7. 输出截断预留接口：仅依据推理引擎返回的停止原因（finish_reason）判定，
   无法获取或无法识别时标记为未知（None），不根据 JSON 残缺程度擅自推断。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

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
    ValidationResult,
    contains_non_finite_float,
)
from evaluator.schema_validator import detect_hallucinated_actions, validate_schema

# 常见推理引擎（Hugging Face Transformers / vLLM / OpenAI 兼容接口）的截断与正常停止标识
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_new_tokens"})
_NON_TRUNCATED_FINISH_REASONS = frozenset(
    {"stop", "eos", "eos_token", "end_turn", "stop_sequence"}
)


def classify_truncation(finish_reason: str | None) -> bool | None:
    """
    依据推理引擎提供的停止原因（finish_reason）判定是否发生输出截断。

    设计原因：
    根据已确认规范，输出截断率只能依据推理引擎停止原因判定；
    无法获得停止原因或停止原因未定义时返回 None（未知），绝不根据 JSON 残缺程度推断。
    """
    if not isinstance(finish_reason, str):
        return None
    normalized = finish_reason.strip().lower()
    if not normalized:
        return None
    if normalized in _TRUNCATED_FINISH_REASONS:
        return True
    if normalized in _NON_TRUNCATED_FINISH_REASONS:
        return False
    return None


def validate_response(
    response: Any,
    schema_path: Path | None = None,
) -> ValidationResult:
    """
    对已解析的响应 Python 对象依次执行非标准浮点检查、Schema 校验与业务逻辑校验。

    设计原因：
    供内部或外部批量数据质量检查工具直接调用，统一复用同一套校验流水线。
    """
    if contains_non_finite_float(response):
        msg = "响应对象包含非标准浮点值（NaN/Infinity）"
        return ValidationResult(
            is_valid=False,
            error_type=ErrorType.NON_STANDARD_JSON_NUMBER.value,
            error_message=msg,
            errors=(msg,),
        )

    schema_res = validate_schema(response, schema_path=schema_path)
    if not schema_res.is_valid:
        return schema_res

    return validate_business_logic(response)


def validate_reference(
    reference: dict[str, Any] | str,
    schema_path: Path | None = None,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """
    校验标准答案（支持传入 dict 或严格 JSON 字符串）自身的合法性。

    返回：
        (is_valid, parsed_reference_dict, error_message)
    """
    if isinstance(reference, str):
        parse_res = parse_strict_json(reference)
        if not parse_res.is_valid or parse_res.data is None:
            return False, None, f"标准答案 JSON 解析失败：{parse_res.error_message}"
        ref_data = parse_res.data
    elif isinstance(reference, dict):
        if contains_non_finite_float(reference):
            return False, None, "标准答案包含非标准浮点值（NaN/Infinity）"
        ref_data = reference
    else:
        return (
            False,
            None,
            f"标准答案类型必须为 dict 或 str，实际收到: {type(reference).__name__}",
        )

    schema_res = validate_schema(ref_data, schema_path=schema_path)
    if not schema_res.is_valid:
        return False, None, f"标准答案未通过 JSON Schema 校验：{schema_res.error_message}"

    biz_res = validate_business_logic(ref_data)
    if not biz_res.is_valid:
        return False, None, f"标准答案未通过业务逻辑校验：{biz_res.error_message}"

    return True, ref_data, None


def compare_responses(
    predicted: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[bool, str | None, str | None]:
    """
    对已通过 Schema 与业务校验的模型响应与标准答案进行语义等价结构比对。

    设计说明（TASK_SPEC.md v0.2.0 §8.2 & R08）：
    1. 先比较三态 status；clarify 与 rejected 状态下精确比对 reason。
    2. success 状态下将双方动作集合分别归约为设备级目标状态字典 CanonicalTargetState：
       - 不受 JSON 对象键顺序与多动作排列顺序影响；
       - 兼容合法调用拆分（如分开开关与亮度、分开空调模式与温度）；
       - 兼容 brightness=0 与 state=false 语义等价，以及 24/24.0/2.4e1 数学整数等价。
    3. 精细区分错误类别：status_mismatch、reason_mismatch、extra_actions、
       missing_actions、parameter_mismatch、action_mismatch。
    """
    pred_status = predicted["status"]
    ref_status = reference["status"]
    if pred_status != ref_status:
        return (
            False,
            ErrorType.STATUS_MISMATCH.value,
            f"响应状态不匹配：预期 {ref_status!r}，实际 {pred_status!r}",
        )

    if ref_status in ("clarify", "rejected"):
        pred_reason = predicted["reason"]
        ref_reason = reference["reason"]
        if pred_reason != ref_reason:
            return (
                False,
                ErrorType.REASON_MISMATCH.value,
                f"响应原因不匹配：预期 {ref_reason!r}，实际 {pred_reason!r}",
            )
        return True, None, None

    # status == "success"：归约至设备级规范控制目标后比对
    pred_ok, pred_targets, pred_biz = canonicalize_device_targets(predicted)
    ref_ok, ref_targets, ref_biz = canonicalize_device_targets(reference)
    if not pred_ok or pred_targets is None:
        return False, pred_biz.error_type, pred_biz.error_message
    if not ref_ok or ref_targets is None:
        return False, ErrorType.INVALID_REFERENCE.value, ref_biz.error_message

    if pred_targets == ref_targets:
        return True, None, None

    pred_keys = set(pred_targets.keys())
    ref_keys = set(ref_targets.keys())

    if ref_keys < pred_keys and all(pred_targets[k] == ref_targets[k] for k in ref_keys):
        extra_count = len(pred_keys - ref_keys)
        return (
            False,
            ErrorType.EXTRA_ACTIONS.value,
            f"存在 {extra_count} 个多余控制设备目标（模型输出超出标准答案控制范围）",
        )

    if pred_keys < ref_keys and all(pred_targets[k] == ref_targets[k] for k in pred_keys):
        missing_count = len(ref_keys - pred_keys)
        return (
            False,
            ErrorType.MISSING_ACTIONS.value,
            f"缺少 {missing_count} 个必要控制设备目标（模型输出未覆盖标准答案全部设备）",
        )

    # 若设备键集合完全一致，则必然是设备属性（开关、亮度、模式、温度）出错；
    # 若设备类型多重集完全一致但房间键不同，则为房间参数出错。
    if pred_keys == ref_keys or sorted(k[0] for k in pred_keys) == sorted(k[0] for k in ref_keys):
        return (
            False,
            ErrorType.PARAMETER_MISMATCH.value,
            "控制设备类型匹配，但房间或设备属性参数不匹配",
        )

    ref_desc = sorted(f"{k[0]}({k[1]})" if k[1] else k[0] for k in ref_keys)
    pred_desc = sorted(f"{k[0]}({k[1]})" if k[1] else k[0] for k in pred_keys)
    return (
        False,
        ErrorType.ACTION_MISMATCH.value,
        f"控制目标集合不匹配：预期设备 {ref_desc}，实际设备 {pred_desc}",
    )


def score_response(
    raw_output: Any,
    reference: dict[str, Any] | str,
    schema_path: Path | None = None,
    finish_reason: str | None = None,
) -> EvaluationResult:
    """
    自动评分主入口：输入模型原始输出文本及标准答案，返回确定性 EvaluationResult。

    参数：
        raw_output: 模型原始输出文本。
        reference: 标准答案（dict 或严格 JSON 字符串）。
        schema_path: 可选的自定义 JSON Schema 路径。
        finish_reason: 可选的推理引擎停止原因（用于输出截断率统计，未知时保持 None）。

    关键设计原因：
    1. 独立评估模型输出自身的 json_valid / schema_valid / business_valid /
       has_tool_hallucination 状态，与标准答案自身的 reference_valid 状态解耦。
    2. 当标准答案自身不合法时，保留 score=None 与 error_type="invalid_reference"。
    3. 当模型输出可解析为 JSON 对象且包含未定义动作接口时，独立分类为 hallucinated_action；
       当输出无法解析为合法 JSON 对象时，has_tool_hallucination 保持 None（未知/不可判定），
       绝不将解析失败样本解释为“确定不存在幻觉”。
    4. 仅当 TSR == 1 且 status == "success" 时计算 canonical_form（用于 CFCR），
       clarify、rejected 与错误样本均保持 canonical_form=None。
    """
    is_truncated = classify_truncation(finish_reason)
    ref_valid, ref_data, ref_error = validate_reference(reference, schema_path=schema_path)

    # 对模型输出执行独立的三阶段校验及工具调用幻觉检测
    parse_res = parse_strict_json(raw_output)
    json_valid = parse_res.is_valid
    schema_valid = False
    business_valid = False
    hallucinated_actions: tuple[str, ...] = ()
    # 无法解析 JSON 时无法判定是否存在未定义动作，保持 None（不可判定）
    has_tool_hallucination: bool | None = None

    schema_res: ValidationResult | None = None
    biz_res: ValidationResult | None = None

    if json_valid and parse_res.data is not None:
        hallucinated_actions = detect_hallucinated_actions(
            parse_res.data, schema_path=schema_path
        )
        has_tool_hallucination = len(hallucinated_actions) > 0
        schema_res = validate_schema(parse_res.data, schema_path=schema_path)
        schema_valid = schema_res.is_valid

        if schema_valid:
            biz_res = validate_business_logic(parse_res.data)
            business_valid = biz_res.is_valid

    # 若标准答案自身不合法，优先上报数据错误（score=None 表示不可评分）
    if not ref_valid or ref_data is None:
        return EvaluationResult(
            is_correct=False,
            score=None,
            reference_valid=False,
            json_valid=json_valid,
            schema_valid=schema_valid,
            business_valid=business_valid,
            reference_match=False,
            error_type=ErrorType.INVALID_REFERENCE.value,
            error_message=ref_error,
            canonical_form=None,
            non_canonical_reasons=(),
            has_tool_hallucination=has_tool_hallucination,
            hallucinated_actions=hallucinated_actions,
            finish_reason=finish_reason,
            is_truncated=is_truncated,
        )

    # 阶段 1：严格 JSON 解析失败（幻觉状态无法判定，保持 None）
    if not json_valid or parse_res.data is None:
        return EvaluationResult(
            is_correct=False,
            score=0,
            reference_valid=True,
            json_valid=False,
            schema_valid=False,
            business_valid=False,
            reference_match=False,
            error_type=parse_res.error_type,
            error_message=parse_res.error_message,
            canonical_form=None,
            non_canonical_reasons=(),
            has_tool_hallucination=None,
            hallucinated_actions=(),
            finish_reason=finish_reason,
            is_truncated=is_truncated,
        )

    # 阶段 2：JSON Schema 校验失败（优先独立标记工具调用幻觉）
    if not schema_valid and schema_res is not None:
        if has_tool_hallucination:
            error_type = ErrorType.HALLUCINATED_ACTION.value
            error_message = (
                f"检测到未定义动作接口（工具调用幻觉）：{list(hallucinated_actions)}；"
                f"Schema 详情：{schema_res.error_message}"
            )
        else:
            error_type = schema_res.error_type
            error_message = schema_res.error_message
        return EvaluationResult(
            is_correct=False,
            score=0,
            reference_valid=True,
            json_valid=True,
            schema_valid=False,
            business_valid=False,
            reference_match=False,
            error_type=error_type,
            error_message=error_message,
            canonical_form=None,
            non_canonical_reasons=(),
            has_tool_hallucination=has_tool_hallucination,
            hallucinated_actions=hallucinated_actions,
            finish_reason=finish_reason,
            is_truncated=is_truncated,
        )

    # 阶段 3：业务逻辑校验失败
    if not business_valid and biz_res is not None:
        return EvaluationResult(
            is_correct=False,
            score=0,
            reference_valid=True,
            json_valid=True,
            schema_valid=True,
            business_valid=False,
            reference_match=False,
            error_type=biz_res.error_type,
            error_message=biz_res.error_message,
            canonical_form=None,
            non_canonical_reasons=(),
            has_tool_hallucination=has_tool_hallucination,
            hallucinated_actions=hallucinated_actions,
            finish_reason=finish_reason,
            is_truncated=is_truncated,
        )

    # 阶段 4：标准答案语义结构比对
    matched, match_error_type, match_error_msg = compare_responses(parse_res.data, ref_data)
    if not matched:
        return EvaluationResult(
            is_correct=False,
            score=0,
            reference_valid=True,
            json_valid=True,
            schema_valid=True,
            business_valid=True,
            reference_match=False,
            error_type=match_error_type,
            error_message=match_error_msg,
            canonical_form=None,
            non_canonical_reasons=(),
            has_tool_hallucination=False,
            hallucinated_actions=(),
            finish_reason=finish_reason,
            is_truncated=is_truncated,
        )

    # 阶段 5：仅对 TSR == 1 且 status == "success" 的样本计算 CFCR 推荐形式遵循状态
    canonical_form: bool | None = None
    non_canonical_reasons: tuple[str, ...] = ()
    if parse_res.data["status"] == "success":
        canonical_form, non_canonical_reasons = check_canonical_form(
            parse_res.data,
            non_canonical_int_literals=parse_res.non_canonical_int_literals,
        )

    return EvaluationResult(
        is_correct=True,
        score=1,
        reference_valid=True,
        json_valid=True,
        schema_valid=True,
        business_valid=True,
        reference_match=True,
        error_type=None,
        error_message=None,
        canonical_form=canonical_form,
        non_canonical_reasons=non_canonical_reasons,
        has_tool_hallucination=False,
        hallucinated_actions=(),
        finish_reason=finish_reason,
        is_truncated=is_truncated,
    )


def summarize_results(
    results: Sequence[EvaluationResult],
    *,
    strict_audit: bool = True,
    sample_ids: Sequence[str | None] | None = None,
) -> BatchEvaluationSummary:
    """
    汇总批量单样本评分结果，并执行正式批量评估的数据审计检查。

    参数：
        results: EvaluationResult 序列。
        strict_audit: 默认 True（正式批量评估模式）；当发现任何标准答案无效样本时，
            拒绝静默排除并立即抛出 DataAuditError；若设为 False（审计排查模式），
            仍不剔除异常样本，并将 audit_passed=False 与各比率置为 None。
        sample_ids: 可选的样本 ID 序列，用于在审计报错中精确定位问题样本。
    """
    if sample_ids is not None and len(sample_ids) != len(results):
        raise ValueError(
            f"sample_ids 长度（{len(sample_ids)}）必须与 results 长度（{len(results)}）一致"
        )

    total = len(results)
    invalid_indices: list[int] = []
    invalid_sample_ids: list[str | None] = []
    invalid_details: list[str] = []

    for idx, res in enumerate(results):
        if not res.reference_valid or res.score is None:
            sid = sample_ids[idx] if sample_ids is not None else None
            invalid_indices.append(idx)
            invalid_sample_ids.append(sid)
            id_desc = f"sample_id={sid!r}" if sid is not None else f"index={idx}"
            invalid_details.append(f"[{id_desc}] {res.error_message}")

    if invalid_indices and strict_audit:
        raise DataAuditError(
            f"批量评估数据审计失败：发现 {len(invalid_indices)} 条标准答案不合法样本，"
            f"严禁静默排除（详情：{'; '.join(invalid_details)}）",
            invalid_indices=tuple(invalid_indices),
            invalid_sample_ids=tuple(invalid_sample_ids),
            details=tuple(invalid_details),
            results=tuple(results),
        )

    invalid_ref_count = len(invalid_indices)
    valid_ref_count = total - invalid_ref_count
    audit_passed = invalid_ref_count == 0

    correct_count = sum(1 for r in results if r.score == 1)
    json_valid_count = sum(1 for r in results if r.json_valid)
    schema_valid_count = sum(1 for r in results if r.schema_valid)
    business_valid_count = sum(1 for r in results if r.business_valid)
    # 仅统计经过 JSON 解析后可被评分器明确识别出未定义动作接口的样本数
    hallucination_count = sum(1 for r in results if r.has_tool_hallucination is True)

    # 依据局部修订 5：CFCR 仅以 TSR == 1 且 status == "success" 的样本（canonical_form 非空）为分母
    cfcr_denominator = sum(1 for r in results if r.score == 1 and r.canonical_form is not None)
    canonical_form_count = sum(1 for r in results if r.score == 1 and r.canonical_form is True)

    truncated_count = sum(1 for r in results if r.is_truncated is True)
    truncation_known_count = sum(1 for r in results if r.is_truncated is not None)
    truncation_unknown_count = total - truncation_known_count

    error_counter = Counter(r.error_type for r in results if r.error_type is not None)
    error_counts = {key: error_counter[key] for key in sorted(error_counter)}

    # 仅在样本数 > 0 且数据审计全部通过时计算正式评价比率；
    # 存在无效标准答案时不静默修改分母，统一保持 None。
    can_compute_rates = total > 0 and audit_passed
    task_success_rate = (correct_count / total) if can_compute_rates else None
    json_valid_rate = (json_valid_count / total) if can_compute_rates else None
    schema_valid_rate = (schema_valid_count / total) if can_compute_rates else None
    business_valid_rate = (business_valid_count / total) if can_compute_rates else None
    tool_hallucination_rate = (hallucination_count / total) if can_compute_rates else None

    # CFCR 分母为 0 或数据审计未通过时严格记为 None（不可用），不返回 0.0
    canonical_form_compliance_rate = (
        (canonical_form_count / cfcr_denominator)
        if (can_compute_rates and cfcr_denominator > 0)
        else None
    )

    # 输出截断率仅在所有样本的停止原因均已知时给出正式比例，否则保持 None（未知）
    truncation_rate = (
        (truncated_count / total)
        if (can_compute_rates and truncation_unknown_count == 0)
        else None
    )

    return BatchEvaluationSummary(
        total_samples=total,
        valid_reference_count=valid_ref_count,
        invalid_reference_count=invalid_ref_count,
        invalid_reference_indices=tuple(invalid_indices),
        correct_count=correct_count,
        task_success_rate=task_success_rate,
        json_valid_count=json_valid_count,
        json_valid_rate=json_valid_rate,
        schema_valid_count=schema_valid_count,
        schema_valid_rate=schema_valid_rate,
        business_valid_count=business_valid_count,
        business_valid_rate=business_valid_rate,
        cfcr_denominator=cfcr_denominator,
        canonical_form_count=canonical_form_count,
        canonical_form_compliance_rate=canonical_form_compliance_rate,
        hallucination_count=hallucination_count,
        tool_hallucination_rate=tool_hallucination_rate,
        truncated_count=truncated_count,
        truncation_known_count=truncation_known_count,
        truncation_unknown_count=truncation_unknown_count,
        truncation_rate=truncation_rate,
        error_counts=error_counts,
        audit_passed=audit_passed,
    )


def evaluate_batch(
    samples: Sequence[dict[str, Any]],
    *,
    schema_path: Path | None = None,
    strict_audit: bool = True,
) -> tuple[list[EvaluationResult], BatchEvaluationSummary]:
    """
    对批量样本执行确定性评分与审计汇总。

    每条样本字典约定字段：
    - raw_output: 模型原始输出文本（必需，缺省为 None 并按解析失败处理）
    - reference: 标准答案（必需，dict 或 str）
    - finish_reason: 可选的推理引擎停止原因（默认 None）
    - sample_id: 可选的样本标识符（用于数据审计报告定位）
    """
    results: list[EvaluationResult] = []
    sample_ids: list[str | None] = []

    for item in samples:
        sid_raw = item.get("sample_id")
        sample_ids.append(str(sid_raw) if sid_raw is not None else None)
        res = score_response(
            raw_output=item.get("raw_output"),
            reference=item.get("reference"),
            schema_path=schema_path,
            finish_reason=item.get("finish_reason"),
        )
        results.append(res)

    summary = summarize_results(
        results,
        strict_audit=strict_audit,
        sample_ids=sample_ids,
    )
    return results, summary
