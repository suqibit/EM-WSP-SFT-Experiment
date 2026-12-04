"""检查两路云端命题交付，供隔离审核使用。控制台只显示汇总。"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from types import SimpleNamespace
import zipfile

from data_engineering.candidate_models import CorpusCandidate
from data_engineering.production_pipeline import find_near_duplicate_pairs, import_proposition_batch, seal_external_test_workspace
from scripts.prepare_a2_followup import NEW, OLD, RELEASE, REPO, check, digest, encode, publish, write_zip


PLAN = "f7c3485cce500f8bec82e65e7af0cd876511c4ceba7fc1f1afd7f6a33329a90f"


def read_shard(source, archive):
    expected = {f"{source}_batch_{i:03d}_import.jsonl" for i in range(1, 51)}
    result = {}
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            path = PurePosixPath(item.filename)
            if item.is_dir() or "__MACOSX" in path.parts or not path.name.endswith(".jsonl"):
                continue
            check(path.name in expected and path.name not in result, "存在额外批次或重名文件")
            check(item.file_size < 1024*1024, "批次文件大小异常")
            rows = [json.loads(line) for line in z.read(item).decode("utf-8-sig").splitlines() if line.strip()]
            check(len(rows)==10, "单批数量不符")
            result[path.name] = rows
    check(result.keys()==expected,"批次不完整")
    return result


def check_inputs(astra, carbon, review=None):
    subprocess.run(["powershell","-NoProfile","-File",str(REPO/"watch_test_reads.ps1"),
                    "-Mode","Allow","-ReaderPid",str(os.getpid()),"-Minutes","60",
                    "-Reason","追试盲查两路导入结果及跨库重复，仅汇总"],check=True)
    root = NEW / "test_isolated/proposition_workspace"
    raw_plan = (root/"shard_plan_private.json").read_bytes()
    check(digest(raw_plan)==PLAN,"计划来源不符")
    plan=json.loads(raw_plan)
    skeletons={s["skeleton_id"]:s for s in plan["skeletons"]}
    authors={source:read_shard(source, path) for source,path in (("astra",astra),("carbon",carbon))}
    ordered={}
    pool=[]
    by_id={}
    sources={}
    for batch in plan["batches"]:
        src=batch["source"]
        bid=batch["batch_id"]
        rows=authors[src][bid+"_import.jsonl"]
        check(all(isinstance(r,dict) and set(r)=={"skeleton_id","proposition_source","user_text"}
                  and r["proposition_source"]==src and isinstance(r["user_text"],str) and r["user_text"].strip()
                  for r in rows),"来源、字段或文本无效")
        index={r["skeleton_id"]:r for r in rows}
        check(len(index)==10 and set(index)==set(batch["skeleton_ids"]),"分片归属不符")
        ordered[bid]=[index[sid] for sid in batch["skeleton_ids"]]
        for sid in batch["skeleton_ids"]:
            sk=skeletons[sid]
            r=index[sid]
            by_id[sid]=r
            sources[sid]=(src,bid)
            pool.append(SimpleNamespace(candidate_id=sid,skeleton_id=sid,user_text=r["user_text"],
                                        canonical_reference=sk["canonical_reference"]))
    check(len(pool)==len(by_id)==1000,"新卷数量或唯一性不符")
    submission=digest(encode(ordered))
    out=NEW/"incoming_checks"/submission
    issues=defaultdict(set)
    # 相同或近似的两道新题保留一条；原数据一侧不向命题者回传任何文字。
    for hit in find_near_duplicate_pairs(pool,threshold=0.82):
        issues[hit["skeleton_id_b"]].add("new_volume_duplicate")
    locked=json.loads((RELEASE/"training_data_lock.json").read_bytes())
    for split in ("train","val","test"):
        path=(OLD if split=="test" else RELEASE/"train_val")/f"{split}_candidates.jsonl"
        raw=path.read_bytes()
        expected=("5c936bd9687eac808384acd5afc80634edbc9dfdf1ac97d09470120ee9d584cf"
                  if split=="test" else locked["splits"][split]["candidates_sha256"])
        check(digest(raw)==expected, "对照数据摘要不符")
        prior=[CorpusCandidate.from_dict(json.loads(line)) for line in raw.splitlines()]
        for hit in find_near_duplicate_pairs(pool,prior,threshold=0.82):
            issues[hit["skeleton_id_a"]].add("prior_"+split+"_overlap")
    public={"submission_sha256":submission,"plan_sha256":PLAN,"received":len(pool),"flagged":len(issues),
            "by_source":dict(Counter(sources[sid][0] for sid in issues)),"review_ready":not issues}
    if issues:
        for src in authors:
            fixes=[]
            for sid,reasons in issues.items():
                owner,bid=sources[sid]
                if owner==src:
                    fixes.append({"batch":bid,"skeleton_id":sid,"reasons":sorted(reasons)})
            if fixes:
                write_zip(out/(src+"_rewrite.zip"),{"flags.jsonl":b"".join(encode(f)+b"\n" for f in fixes),
                          "README.txt":"基于原任务仅重写标记项，勿改变语义。交回合并修订后的本路全量50批 ZIP；聊天只报数量。".encode()})
    else:
        audit_rows=[]
        audit_ids={}
        for item in pool:
            sk=skeletons[item.skeleton_id]
            entry={"user_text":item.user_text,"raw_intent":sk["raw_intent"],"constraints":sk["nl_generation_constraints"],
                   "reference":sk["canonical_reference"]}
            token=digest(encode([item.skeleton_id,entry]))
            audit_ids[token]=item.skeleton_id
            audit_rows.append({"id":token,**entry})
        audit_rows.sort(key=lambda row:row["id"])
        public["review_zip_sha256"]=write_zip(out/"independent_review.zip",{
            "TASK_SPEC.md":(REPO/"TASK_SPEC.md").read_bytes(),
            "items.jsonl":b"".join(encode(r)+b"\n" for r in audit_rows),
            "START_HERE.txt":("独立核对1000条指令与意图、约束、参考答案是否一致，检查歧义和内部标签泄漏。"
                              "仅输出UTF-8 JSONL，每行包含 id、verdict（pass、needs_revision 或 uncertain）、issue_type。"
                              "不得改写题面；在云端交付审核文件，聊天只报汇总。").encode()})
    publish(out/"receipt.json",encode(public)+b"\n")
    if review is not None:
        check(public["review_ready"],"程序检查尚未通过")
        decisions = [json.loads(line) for line in review.read_bytes().decode("utf-8-sig").splitlines() if line.strip()]
        by_token = {r["id"]:r for r in decisions}
        check(len(decisions)==len(by_token)==1000 and set(by_token)=={r["id"] for r in audit_rows},
              "复审回执与本版题面、真值不对应")
        verdicts = Counter(r["verdict"] for r in decisions)
        check(set(verdicts)<= {"pass","needs_revision","uncertain"}, "复审状态无效")
        if verdicts != {"pass":1000}:
            for src in authors:
                flagged=[]
                for token,r in by_token.items():
                    sid=audit_ids[token]
                    owner,bid=sources[sid]
                    if owner==src and r["verdict"]!="pass":
                        flagged.append({"batch":bid,"skeleton_id":sid,"verdict":r["verdict"],
                                        "issue_type":r.get("issue_type")})
                if flagged:
                    version=digest(review.read_bytes())
                    write_zip(out/(src+"_semantic_"+version[:16]+".zip"),{
                        "flags.jsonl":b"".join(encode(f)+b"\n" for f in flagged),
                        "README.txt":"在原云端命题会话对本方标记项复核并修订，交回全量50批 ZIP。协调聊天只报总数。".encode()})
            print(json.dumps({"sealed":False,"review_counts":verdicts}))
            return
        # 复核完成再绑定真实参考答案，沿用现有分层、语义与严格评分器审计。
        # 每版单独建区，后续重试使用同一输入；候选锁最后写入。
        staging = out / "accepted_volume"
        workspace = staging / "test_isolated/proposition_workspace"
        for name in ("shard_plan_private.json","shard_plan_private.sha256"):
            publish(workspace/name, (root/name).read_bytes())
        for name in ("progress.json","accepted_propositions.jsonl"):
            if not (workspace/name).exists():
                publish(workspace/name,(root/name).read_bytes())
        candidate_lock = staging/"test_isolated/private_test_lock_manifest.json"
        if not candidate_lock.exists():
            for batch_id, batch_rows in ordered.items():
                import_proposition_batch(staging,batch_id=batch_id,rows_or_path=batch_rows,trusted_plan_sha256=PLAN)
            seal_external_test_workspace(staging,trusted_plan_sha256=PLAN)
        from data_engineering.production_pipeline import verify_manifest_trusted_hash
        lock = verify_manifest_trusted_hash(candidate_lock,candidate_lock.with_suffix(".sha256"))
        sealed_path = candidate_lock.parent/"test_candidates.jsonl"
        sealed_bytes = sealed_path.read_bytes()
        sealed_rows = [json.loads(line) for line in sealed_bytes.splitlines()]
        check(lock.sample_count==1000 and lock.semantic_audit_passed and lock.evaluator_audit_passed and
              digest(sealed_bytes)==lock.candidates_sha256 and len(sealed_rows)==1000 and
              {r["skeleton_id"] for r in sealed_rows}==set(by_id) and
              all(r["user_text"]==by_id[r["skeleton_id"]]["user_text"] and
                  r["canonical_reference"]==skeletons[r["skeleton_id"]]["canonical_reference"] for r in sealed_rows),
              "封卷内容或参考答案不符")
        final={**public,"review_result_sha256":digest(review.read_bytes()),"review_pass":1000,
               "candidate_lock":lock.manifest_sha256,"test_sha256":lock.candidates_sha256,
               "human_reviewed":False,"study":"A2-B2-followup-01"}
        # 追试独立封存，不修改原七模型的最终锁。已有终卷时拒绝另发不同版本。
        publish(NEW/"followup_final.lock.json",encode(final)+b"\n")
        public.update(sealed=True,final_receipt_sha256=digest(encode(final)+b"\n"))
    print(json.dumps(public,ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--astra",type=Path,required=True)
    ap.add_argument("--carbon",type=Path,required=True)
    ap.add_argument("--review",type=Path,help="独立审核端返回的完整 UTF-8 JSONL")
    args=ap.parse_args()
    try:
        check_inputs(args.astra,args.carbon,args.review)
    except Exception as exc:
        import traceback
        frame=traceback.extract_tb(exc.__traceback__)[-1]
        raise SystemExit(f"盲查未通过：{type(exc).__name__}，{Path(frame.filename).name} 第 {frame.lineno} 行") from None
