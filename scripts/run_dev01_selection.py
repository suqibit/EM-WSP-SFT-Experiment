"""执行隔离选点；分别生成官方基座和指定冻结候选的八个固定批次。"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(model_dir, name, output):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    root = Path.cwd()
    env = read(root / "environment.json")
    settings = read(root / "inference.json")
    # 兼容已发出的 dev01 包；新包明确指定冻结候选的分片摘要。
    candidate_sha = settings.get("candidate_sha256", "e60be60005453d04f1a094d8d72fd070da42035d7796e9a5058bdd6bb17190f3")
    prompt_path = root / "prompts/system_prompt.txt"
    selection = root / "selection/val_candidates.jsonl"
    if digest(prompt_path) != settings["prompt_sha256"] or digest(selection) != "594c51054767d2ad1eb59cbfe827659bc5230493bf0d9be267b8b90c25819993":
        raise ValueError("试卷或提示词校验失败")
    # 基座与候选除模型分片外共用同一固定版本的配置和分词文件。
    for filename, expected in env["files"].items():
        if name == "candidate" and filename.endswith(".safetensors"):
            expected = candidate_sha
        if digest(model_dir / filename) != expected:
            raise ValueError(f"模型文件校验失败：{filename}")
    shard = model_dir / "model.safetensors-00001-of-00001.safetensors"
    expected_shard = {"baseline":"04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
                      "candidate":candidate_sha}[name]
    if digest(shard) != expected_shard:
        raise ValueError("冻结分片摘要不符")
    rows = [json.loads(line) for line in selection.read_bytes().splitlines()]
    if len(rows) != 128 or len({r["skeleton_id"] for r in rows}) != 128:
        raise ValueError("选点卷标识异常")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(settings["seed"])
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, device_map=None, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cpu().eval()
    if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise ValueError("模型没有按冻结设置绑定词表权重")
    system = prompt_path.read_bytes().decode("utf-8")
    output.mkdir(exist_ok=True, parents=True)
    for start in range(0,128,16):
        panel = rows[start:start+16]
        done = output / f"{name}-{start:03d}.json"
        marker = done.with_suffix(".started")
        if done.is_file():
            saved = read(done)
            if [x["skeleton_id"] for x in saved] != [x["skeleton_id"] for x in panel]:
                raise ValueError("已保存批次标识不符")
            continue
        prompts = [tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":r["user_text"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in panel]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        # 每个模型的每个批次只能启动一次。已发起但中断的批次记账后停止，避免隐性超额。
        with marker.open("x") as f:
            f.write(f"{name} {start} 16\n")
        with torch.inference_mode():
            seqs=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True,
                                eos_token_id=[248046,248044],pad_token_id=248044)
        saved=[]
        for row, seq in zip(panel, seqs[:,batch["input_ids"].shape[1]:].tolist()):
            stop=next((i for i,t in enumerate(seq) if t in (248046,248044)),len(seq))
            saved.append({"skeleton_id":row["skeleton_id"],"raw_output":tok.decode(seq[:stop],skip_special_tokens=False,
                          clean_up_tokenization_spaces=False),"finish_reason":"stop" if stop<len(seq) else "length"})
        temp=done.with_suffix(".tmp")
        temp.write_text(json.dumps(saved,ensure_ascii=False),encoding="utf-8")
        os.replace(temp,done)
        print(f"{name} 完成 {start+16}/128",flush=True)
    records=[row for start in range(0,128,16) for row in read(output/f"{name}-{start:03d}.json")]
    (output/f"{name}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir",type=Path)
    parser.add_argument("name",choices=["baseline","candidate"])
    parser.add_argument("private_output",type=Path)
    args=parser.parse_args()
    generate(args.model_dir,args.name,args.private_output)
