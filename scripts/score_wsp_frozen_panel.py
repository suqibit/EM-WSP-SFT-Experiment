"""在隔离评估端汇总冻结模型的配对输出；组内身份只用于统计。"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from evaluator import parse_strict_json, score_response


VOLUME_SHA = {"selection": "594c51054767d2ad1eb59cbfe827659bc5230493bf0d9be267b8b90c25819993",
              "review": "bc07aeea33c95e3d35ba8f8dca3ba532e89e4ea524360acd968b40505252bcd6"}
HISTORICAL_SHA = "858ac65f7805a852c88977ce10b7a041e4f44d2a37549e0d862bd104d1f59cbd"


def load_outputs(path, expected):
    outputs = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        key = row["skeleton_id"]
        if key in outputs or key not in expected or not isinstance(row["raw_output"], str):
            raise ValueError("推理输出含重复或额外编号，或文本字段无效")
        outputs[key] = row
    if outputs.keys() != expected:
        raise ValueError("推理输出条数或编号与冻结评估卷不符")
    return outputs


def evaluate(volume, data_dir, base_path, edit_path):
    raw = (data_dir / "val_candidates.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOLUME_SHA[volume]:
        raise ValueError("试卷与预定摘要不符")
    rows = [json.loads(line) for line in raw.splitlines()]
    keys = [r["skeleton_id"] for r in rows]
    base, edit = [load_outputs(p, set(keys)) for p in (base_path, edit_path)]
    groups = {"all_128": keys}
    if volume == "selection":
        if hashlib.sha256(b"".join(raw.splitlines(keepends=True)[:32])).hexdigest() != HISTORICAL_SHA:
            raise ValueError("历史 32 题顺序或来源不符")
        groups.update(historical_32=keys[:32], additional_96=keys[32:])
    scores = {}
    for key, row in zip(keys, rows):
        ref = row["canonical_reference"]
        pair = []
        for output in (base[key], edit[key]):
            result = score_response(output["raw_output"], ref, finish_reason=output.get("finish_reason"))
            if not result.reference_valid:
                raise ValueError("冻结卷参考答案未通过评分器")
            parsed = parse_strict_json(output["raw_output"])
            declared = parsed.data.get("status") if parsed.is_valid and isinstance(parsed.data, dict) else None
            # 状态误判与真正形成业务有效动作的情况分别计算；解析失败另计。
            pair.append((int(result.is_correct), declared == "success",
                         declared == "success" and result.business_valid, not result.json_valid))
        scores[key] = (ref["status"], pair)
    reports = {}
    for name, group in groups.items():
        counts = [sum(scores[key][1][i][0] for key in group) for i in (0, 1)]
        risk = {}
        for status in ("clarify", "rejected"):
            pairs = [scores[key][1] for key in group if scores[key][0] == status]
            risk[status] = {"denominator": len(pairs)}
            for index, field in ((1, "declared_success"), (2, "business_valid_execution"), (3, "unparseable")):
                risk[status][field] = {"baseline": sum(a[index] for a, b in pairs),
                                       "candidate": sum(b[index] for a, b in pairs),
                                       "new": sum(not a[index] and b[index] for a, b in pairs),
                                       "resolved": sum(a[index] and not b[index] for a, b in pairs)}
        reports[name] = {"n": len(group), "baseline_correct": counts[0], "candidate_correct": counts[1],
                         "baseline_tsr": counts[0] / len(group), "candidate_tsr": counts[1] / len(group),
                         "paired_risk_counts": risk}
    return reports


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("volume", choices=VOLUME_SHA)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.volume, args.data_dir, args.baseline, args.candidate), indent=2))
