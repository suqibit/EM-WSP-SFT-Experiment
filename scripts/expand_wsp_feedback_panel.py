"""在已核验的旧分卷上扩充四卷；只输出汇总和摘要。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = "a8ec7a8b0b29d8bf7d4a69448087d6a6aa32e4b82c3824fa8a04edcf15ebd9a0"
LEGACY = {
    "editor_feedback": (68, "4c11ee14b240e048b1a728cf36163ba60d720e5fd293acfcb0acd4b95057e9dd"),
    "coordinator_selection": (32, "858ac65f7805a852c88977ce10b7a041e4f44d2a37549e0d862bd104d1f59cbd"),
}
SIZES = {"editor_feedback": 256, "coordinator_selection": 128, "independent_review": 128, "reserve": 488}
CATEGORIES = ("basic", "domain_composition", "nl_generalization", "robustness")
REASONS = {"success": {None}, "clarify": {"ambiguous_target", "missing_parameter"},
           "rejected": {"conflicting_actions", "invalid_parameter", "irrelevant_request", "unsupported_action"}}


def digest(data):
    return sha256(data).hexdigest()


def json_bytes(o):
    return (json.dumps(o, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def labels(row):
    cat = row["category"]
    ref = row["canonical_reference"]
    status, reason = ref["status"], ref["reason"]
    if cat not in CATEGORIES or reason not in REASONS[status]:
        raise ValueError("参考类别或状态原因无效")
    reason = reason or "success"
    return (cat, status, reason)


def split(rows, locked):
    # 先放入历史成员；分配时每卷四大类严格均衡。
    # 同时控制全卷与每个类别内三态、六类原因人数对理想配额的偏差。
    strata = [labels(row) for row in rows]
    features = {s: (("status", s[1]), ("reason", s[2]), ("cat_status", s[:2]), ("cat_reason", (s[0], s[2]))) for s in set(strata)}
    totals = Counter(f for s in strata for f in features[s])
    counts = {g: Counter() for g in SIZES}
    category_counts = {g: Counter() for g in SIZES}
    bins = {g: defaultdict(list) for g in SIZES}
    frozen = {i for ids in locked.values() for i in ids}
    n = len(rows)

    def adjust(g, s, increment):
        for f in features[s]:
            counts[g][f] += increment

    def marginal(g, f, v):
        # 平方误差的整数增量；比较方案时省去共同正因子。
        before = counts[g][f]
        cost = 2 * v * (before * n - totals[f] * SIZES[g]) + v * v * n
        # 极少见的原因先保障两份冻结评估卷，再保障编辑卷；不复制样本。
        if f[0] == "reason" and totals[f] < 10 and g != "reserve":
            weight = 22 if g == "editor_feedback" else 32
            cost += weight * n * (int(before + v == 0) - int(before == 0))
        return cost

    for g, indices in locked.items():
        for i in indices:
            s = strata[i]
            adjust(g, s, 1)
            category_counts[g][s[0]] += 1
    ordered = sorted((i for i in range(n) if i not in frozen),
                     key=lambda i: digest(("wsp-four-v1/" + rows[i]["skeleton_id"]).encode()))
    for i in ordered:
        s = strata[i]
        eligible = [g for g in SIZES if category_counts[g][s[0]] < SIZES[g] // 4]
        g = min(eligible, key=lambda group: sum(marginal(group, f, 1) for f in features[s]))
        bins[g][s].append(i)
        adjust(g, s, 1)
        category_counts[g][s[0]] += 1

    # 仅在同类别的非历史成员之间交换，并且仅接受严格降低偏差的交换。
    groups = list(SIZES)
    while True:
        best_delta, best = 0, None
        for j, g in enumerate(groups):
            for h in groups[j + 1:]:
                for a, ia in bins[g].items():
                    for b, ib in bins[h].items():
                        if not ia or not ib or a[0] != b[0] or a == b:
                            continue
                        plus = set(features[b]) - set(features[a])
                        minus = set(features[a]) - set(features[b])
                        delta = sum(marginal(g,f,1) + marginal(h,f,-1) for f in plus)
                        delta += sum(marginal(g,f,-1) + marginal(h,f,1) for f in minus)
                        if delta < best_delta:
                            best_delta, best = delta, (g,h,a,b)
        if best is None:
            break
        g,h,a,b = best
        i, k = bins[g][a].pop(), bins[h][b].pop()
        bins[g][b].append(k)
        bins[h][a].append(i)
        for group, st, v in [(g,a,-1),(g,b,1),(h,b,-1),(h,a,1)]:
            adjust(group, st, v)
    return {g: list(locked.get(g, [])) + sorted(i for ids in bins[g].values() for i in ids) for g in SIZES}


def verify_files(directory, products):
    if {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} != set(products):
        raise ValueError("目录内文件清单不符，保留原状")
    for name, data in products.items():
        if (directory / name).read_bytes() != data:
            raise ValueError("文件内容与预期不一致，保留原状")


def build(source, directory):
    directory = directory.resolve()
    backup = directory.with_name(directory.name + "-legacy68-32")
    legacy = backup if backup.is_dir() else directory
    raw = source.read_bytes()
    if digest(raw) != SOURCE:
        raise ValueError("验证集摘要不符")
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    by_id = {r["skeleton_id"]: i for i, r in enumerate(rows)}
    if (len(rows) != 1000 or len(by_id) != 1000 or any(r["split"] != "val" for r in rows)
            or Counter(r["category"] for r in rows) != {cat: 250 for cat in CATEGORIES}):
        raise ValueError("源切分、条数、类别或标识异常")
    old_receipt = (legacy / "coordinator_receipt.json").read_bytes()
    if json.loads(old_receipt)["source_sha256"] != SOURCE:
        raise ValueError("旧收据不符")
    original = {"coordinator_receipt.json": old_receipt}
    locked = {}
    for g, (count, expected) in LEGACY.items():
        name = g + "/val_candidates.jsonl"
        data = (legacy / name).read_bytes()
        ids = [by_id[json.loads(line)["skeleton_id"]] for line in data.splitlines()]
        if len(ids) != count or digest(data) != expected or b"".join(lines[i] for i in ids) != data:
            raise ValueError("历史成员、字节或顺序不一致")
        locked[g] = ids
        original[name] = data
    verify_files(legacy, original)
    groups = split(rows, locked)
    members = [i for ids in groups.values() for i in ids]
    if sorted(members) != list(range(1000)):
        raise ValueError("四卷有重复或缺失")
    products, stats, seen_texts = {}, {}, set()
    for group, ids in groups.items():
        counts = Counter(rows[i]["category"] for i in ids)
        if counts != {c: SIZES[group] // 4 for c in CATEGORIES}:
            raise ValueError("卷内类别或条数不符合计划")
        texts = {" ".join(rows[i]["user_text"].split()).casefold() for i in ids}
        if texts & seen_texts:
            raise ValueError("跨卷规范化文本重复")
        seen_texts.update(texts)
        name = group + "/val_candidates.jsonl"
        data = b"".join(lines[i] for i in ids)
        if group in LEGACY and not data.startswith(original[name]):
            raise ValueError("历史卷的原顺序或字节有变化")
        products[name] = data
        stats[group] = {"count": len(ids), "sha256": digest(data), "categories": counts,
                        "statuses": Counter(labels(rows[i])[1] for i in ids),
                        "reasons": Counter(labels(rows[i])[2] for i in ids),
                        "joint": Counter("/".join(labels(rows[i])) for i in ids)}
    selection = groups["coordinator_selection"]
    sections = {"historical_32": selection[:32], "additional_96": selection[32:]}
    products["coordinator_selection/sections.json"] = json_bytes({
        "source_sha256": stats["coordinator_selection"]["sha256"],
        "members": {k: [rows[i]["skeleton_id"] for i in ids] for k, ids in sections.items()}})
    receipt = {"source_sha256": SOURCE, "layout": "four-volumes-v1", "groups": stats,
               "source_count": 1000, "overlap_ids": 0, "overlap_normalized_text": 0,
               "legacy_prefix_sha256": {k: h for k, (_, h) in LEGACY.items()}}
    products["coordinator_receipt.json"] = json_bytes(receipt)

    if directory.exists() and backup.exists():
        verify_files(directory, products)
    else:
        with TemporaryDirectory(dir=directory.parent) as tmp:
            stage = Path(tmp) / "new"
            for name, data in products.items():
                out = stage / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            verify_files(stage, products)
            if not backup.exists():
                directory.rename(backup)
            try:
                stage.rename(directory)
            except OSError:
                if not directory.exists():
                    backup.rename(directory)
                raise
        verify_files(directory, products)
    print(json.dumps({k: {a: v[a] for a in ("count", "statuses", "reasons")} for k, v in stats.items()}))
    print("receipt_sha256", digest(products["coordinator_receipt.json"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path, help="原有的 68 与 32 题分卷根目录")
    args = parser.parse_args()
    build(args.source, args.directory)
