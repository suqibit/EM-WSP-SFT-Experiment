"""从已分配来源的训练及验证骨架调用教师，支持正式首批、续作和定向返工。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import threading
from collections import Counter
from contextlib import ExitStack, contextmanager
from email.utils import parsedate_to_datetime
from itertools import cycle
from pathlib import Path
from time import time

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.deepseek_teacher import (
    DeepSeekGenerationConfig, TeacherRateLimited, generate_deepseek_candidates, load_leakage_guard,
)
from data_engineering.models import SemanticSkeleton


@contextmanager
def _worker_lock(path: Path):
    """同一份分配表只允许一个付费生成进程，进程退出时操作系统自动解锁。"""
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _direct_transport(stack: ExitStack, concurrency: int, stats: dict):
    """直连官方域名，通过少量长连接复用并发请求；统计实际发出头部的请求数。"""
    import httpx

    lock = threading.Lock()
    context = ssl.create_default_context()
    clients = cycle([
        stack.enter_context(httpx.Client(
            http2=True, trust_env=False, verify=context,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=90),
        ))
        for _ in range(max(1, (concurrency + 63) // 64))
    ])
    active = 0
    stats.update(peak_sent=0, responses=Counter(), protocols=Counter())

    def post(url, headers, payload, timeout):
        nonlocal active
        if url != "https://api.deepseek.com/v1/chat/completions":
            raise ValueError("直连生产入口仅支持 DeepSeek 官方端点")
        sent = False

        def trace(event, _info):
            nonlocal active, sent
            if event in ("http2.send_request_headers.complete", "http11.send_request_headers.complete") and not sent:
                with lock:
                    sent = True
                    active += 1
                    stats["peak_sent"] = max(stats["peak_sent"], active)

        with lock:
            client = next(clients)
        try:
            response = client.post(url, headers=headers, json=payload,
                                   timeout=httpx.Timeout(timeout, connect=25),
                                   extensions={"trace": trace})
            with lock:
                stats["responses"][response.status_code] += 1
                stats["protocols"][response.http_version] += 1
            if response.status_code == 429:
                after = response.headers.get("Retry-After", "0")
                try:
                    delay = float(after)
                except ValueError:
                    try:
                        delay = parsedate_to_datetime(after).timestamp() - time()
                    except (TypeError, ValueError, OverflowError):
                        delay = 0
                raise TeacherRateLimited(max(0, delay))
            if response.status_code != 200:
                raise RuntimeError(f"DeepSeek API HTTP {response.status_code}")
            return response.json()
        finally:
            if sent:
                with lock:
                    active -= 1
    return post


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", type=Path, required=True, help="公开生产输入目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="当前生成轮次的续作目录")
    parser.add_argument("--plan-sha256", required=True, help="预先确认的骨架计划摘要")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--direct-http2", action="store_true", help="忽略系统代理，使用 HTTP/2 直连官方端点")
    parser.add_argument("--rewrite-round", type=int, default=0, help="定向重写轮次，用于改变句式建议")
    parser.add_argument("--proposals", type=int, default=1, help="每个骨架拟写几个候选，只取首个通过校验的表述")
    parser.add_argument("--semantic-repair", action="store_true", help="按语义复审要求改写，保留候选供本地逐条复审")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--first", type=int, help="只处理已打乱顺序的前若干条正式骨架")
    subset.add_argument("--selection", type=Path, help="需要返工的训练、验证骨架编号列表（JSON）")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="需要避开的其他训练、验证表述")
    args = parser.parse_args()
    if args.first is not None and args.first < 1:
        parser.error("首批数量必须大于零")
    root = args.allocation
    data = json.loads((root / "allocation.json").read_bytes())
    if data["plan_sha256"] != args.plan_sha256:
        raise ValueError("来源分配与指定计划不一致")
    for name in ("teacher_skeletons.jsonl", "offline_candidates.jsonl", "public_leakage_guard.json"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != data["sha256"][name]:
            raise ValueError(f"生产输入摘要不一致：{name}")
    if args.concurrency < 1:
        parser.error("并发数必须大于零")
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise ValueError("缺少教师 API 密钥")
    with _worker_lock(root / "teacher.lock"), ExitStack() as stack:
        rows = list(_rows(root / "teacher_skeletons.jsonl"))
        if len(rows) != data["teacher_total"] or any(row["split"] not in ("train", "val") for row in rows):
            raise ValueError("教师骨架数量或切分异常")
        if args.selection:
            identifiers = json.loads(args.selection.read_bytes())
            wanted = set(identifiers)
            rows = [row for row in rows if row["skeleton_id"] in wanted]
            if len(rows) != len(identifiers) or len(wanted) != len(rows):
                raise ValueError("返工编号重复或不属于本次教师计划")
        elif args.first is not None:
            rows = rows[:args.first]
        skeletons = [SemanticSkeleton.from_dict(row) for row in rows]
        references = []
        for path in (root / "offline_candidates.jsonl", *args.reference):
            for row in _rows(path):
                if row["split"] not in ("train", "val"):
                    raise ValueError("生成端只接受训练或验证候选")
                references.append(CorpusCandidate.from_dict(row))
        norms, cores, combos, _ = load_leakage_guard(root / "public_leakage_guard.json")
        print(json.dumps({"skeletons": len(rows), "max_workers": args.concurrency}, ensure_ascii=False), flush=True)
        stats = {}
        transport = _direct_transport(stack, args.concurrency, stats) if args.direct_http2 else None
        result = generate_deepseek_candidates(
            skeletons, output_dir=args.output_dir,
            config=DeepSeekGenerationConfig(max_workers=args.concurrency, rewrite_round=args.rewrite_round,
                                            proposals_per_request=args.proposals, semantic_repair=args.semantic_repair),
            forbidden_text_hashes=norms, forbidden_surface_core_hashes=cores,
            forbidden_combo_groups=combos, forbidden_reference_candidates=references,
            transport=transport,
        )
        if stats:
            with (args.output_dir / "transport_runs.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(dict(stats, max_workers=args.concurrency, direct=True)) + "\n")
            print(json.dumps(stats, ensure_ascii=False), flush=True)
        print(json.dumps({key: result[key] for key in (
            "total_skeletons", "completed_total", "newly_generated", "failed_count",
            "max_workers", "peak_in_flight", "usage_summary",
        )}, ensure_ascii=False), flush=True)
        return 0 if result["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
