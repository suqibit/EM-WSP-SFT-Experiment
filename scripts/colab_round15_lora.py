"""在 Colab 上运行 T4 的 LoRA 试训或单种子正式训练，可从同一运行目录续训。"""

import argparse
from array import array
import contextlib
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import uuid


BASE_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="包含训练集、验证集和数据锁的解包目录")
    parser.add_argument("--model-dir", type=Path, required=True, help="已下载的原始 Qwen3.5-0.8B 目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="持久化目录，程序在其下按模式和种子分目录")
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="试训的优化步数，默认 32")
    parser.add_argument("--stop-after", type=int, help="仅试训，在指定总步号保存并退出；去掉本参数即可继续")
    parser.add_argument("--epochs", type=int, help="正式训练完整轮数，默认 1")
    parser.add_argument("--pilot-val-size", type=int, help="试训抽取的验证条数，默认最多 32")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096, help="整段输入长度上限；超过即报告，不截断")
    parser.add_argument("--save-every", type=int, help="每隔多少个已更新的优化步存档；默认试训 8、正式 500")
    args = parser.parse_args(argv)
    if args.mode == "pilot":
        if args.epochs is not None:
            parser.error("试训请使用 --steps")
        args.steps = 32 if args.steps is None else args.steps
        args.pilot_val_size = 32 if args.pilot_val_size is None else args.pilot_val_size
        if args.stop_after is not None and not 0 < args.stop_after < args.steps:
            parser.error("--stop-after 应当大于零并小于试训总步数")
    else:
        if args.steps is not None or args.stop_after is not None or args.pilot_val_size is not None:
            parser.error("--steps、--stop-after 和 --pilot-val-size 仅适用于试训")
        args.epochs = 1 if args.epochs is None else args.epochs
    if args.save_every is None:
        args.save_every = 8 if args.mode == "pilot" else 500
    if not 0 <= args.seed < 2**63 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("种子应为非负 63 位整数，学习率应为有限正数")
    if any(v is not None and v < 1 for v in (args.steps, args.epochs, args.pilot_val_size,
                                              args.max_length, args.save_every)):
        parser.error("步数、轮数、条数、长度上限和保存间隔都必须大于零")
    return args


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """临时文件和目标文件位于同一目录，读者只能看到完整的 JSON。"""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_bytes())


def verify_inputs(data_dir, model_dir):
    files = {name: digest(data_dir / name) for name in (
        "train_candidates.jsonl", "val_candidates.jsonl", "system_prompt.txt", "training_data_lock.json",
    )}
    splits = read_json(data_dir / "training_data_lock.json")["splits"]
    for split in ("train", "val"):
        if splits[split]["candidates_sha256"] != files[f"{split}_candidates.jsonl"]:
            raise ValueError(f"{split} 文件的 SHA-256 与数据锁不一致")
        if type(splits[split]["actual"]) is not int or splits[split]["actual"] < 1:
            raise ValueError(f"{split} 的锁定条数无效")
    weights = sorted(model_dir.glob("*.safetensors"))
    if len(weights) != 1 or digest(weights[0]) != BASE_SHA256:
        raise ValueError("模型目录须包含与协议记录一致的单分片基座权重")
    model_files = {weights[0].name: BASE_SHA256}
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and path.suffix in {".json", ".jinja", ".txt", ".model"}:
            model_files[path.name] = digest(path)
    return files, model_files, splits


@dataclass
class Example:
    tokens: array
    prefix_length: int

    @property
    def answer_length(self):
        return len(self.tokens) - self.prefix_length


def encode_example(sample, tokenizer, prompt):
    user = sample["user_text"]
    answer = sample["canonical_reference"]
    if not isinstance(user, str) or not user.strip() or not isinstance(answer, dict):
        raise ValueError("样本字段无效")
    prefix = tokenizer.apply_chat_template(
        [{"role": "system", "content": prompt}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tokens = array("I", tokenizer.encode(prefix, add_special_tokens=False))
    prefix_length = len(tokens)
    if prefix_length == 0 or tokenizer.eos_token_id is None:
        raise ValueError("分词器缺少前缀或 EOS")
    answer_text = json.dumps(answer, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    tokens.extend(tokenizer.encode(answer_text, add_special_tokens=False))
    tokens.append(tokenizer.eos_token_id)
    return Example(tokens, prefix_length)


def load_split(path, split, tokenizer, prompt, limit, expected_count, seen):
    examples = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sid = row["skeleton_id"]
                if row["split"] != split or not isinstance(sid, str) or not sid or sid in seen:
                    raise ValueError("切分或编号无效")
                example = encode_example(row, tokenizer, prompt)
            except Exception as err:
                raise ValueError(f"{split} 第 {line_number} 行的切分、唯一编号、字段或分词失败（{type(err).__name__}）") from None
            if len(example.tokens) > limit:
                raise ValueError(f"{split} 第 {line_number} 行需要 {len(example.tokens)} 个词元，超过上限 {limit}")
            seen.add(sid)
            examples.append(example)
    if len(examples) != expected_count or not examples:
        raise ValueError(f"{split} 实际 {len(examples)} 条，锁定 {expected_count} 条")
    return examples


def order_for(examples, seed, label, epoch=0, pilot_size=None):
    """每轮使用独立的洗牌器；试训优先覆盖真实词元数最长的样本。"""
    indices = list(range(len(examples)))
    random.Random(f"em-wsp/{seed}/{label}/{epoch}").shuffle(indices)
    if pilot_size is not None:
        longest = max(indices, key=lambda i: len(examples[i].tokens))
        indices.remove(longest)
        indices = [longest, *indices][:pilot_size]
    return indices


def make_batch(torch, example):
    ids = torch.tensor(example.tokens.tolist(), dtype=torch.long, device="cuda").unsqueeze(0)
    labels = ids.clone()
    labels[:, :example.prefix_length] = -100
    return ids, labels


@contextlib.contextmanager
def local_run_lock(directory):
    """防止同一 Colab 运行时的两个单元格重复训练；跨运行时发布依靠独立目录及原子重命名。"""
    import fcntl

    name = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / f"em-wsp-{name}.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("本运行时已有进程使用这个训练目录") from None
        yield


def prepare_directory(directory, identity):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".init-") as temp:
            source = Path(temp) / "run"
            source.mkdir()
            write_json(source / "run_manifest.json", identity)
            source.rename(directory)
    manifest = directory / "run_manifest.json"
    if not manifest.is_file() or read_json(manifest) != identity:
        raise ValueError("已有目录的模型、数据、软件版本或训练参数不一致。不同配置请指定新的输出父目录。")


def checkpoint_path(directory, step):
    return directory / f"checkpoint-{step:08d}"


def latest_checkpoint(directory):
    candidates = [(int(path.name[11:]), path) for path in directory.glob("checkpoint-*")
                  if path.is_dir() and path.name[11:].isdigit()]
    if not candidates:
        return None
    step, path = max(candidates)
    if path != checkpoint_path(directory, step):
        raise ValueError("已有断点目录名无效")
    meta = read_json(path / "checkpoint.json")
    if meta["step"] != step or meta["run_sha256"] != digest(directory / "run_manifest.json"):
        raise ValueError("已有断点不属于本次运行")
    for item in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "training_state.pt"):
        if digest(path / item) != meta["files"][item]:
            raise ValueError(f"断点文件校验失败：{item}")
    return path


def save_checkpoint(directory, torch, model, optimizer, scaler, names, progress):
    """先完整写入适配器、优化器、缩放器与随机状态，再一次发布整步断点。"""
    step = progress["step"]
    target = checkpoint_path(directory, step)
    if target.exists():
        raise FileExistsError("该步断点已存在，可能有其他运行时正在写入")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".saving-") as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        model.save_pretrained(stage / "adapter", safe_serialization=True, save_embedding_layers=False)
        torch.save({
            "progress": progress.copy(), "names": names, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(), "python_rng": random.getstate(),
        }, stage / "training_state.pt")
        names_on_disk = ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "training_state.pt")
        write_json(stage / "checkpoint.json", {
            "step": step, "run_sha256": digest(directory / "run_manifest.json"),
            "files": {name: digest(stage / name) for name in names_on_disk},
        })
        stage.rename(target)
    print(f"已保存断点 {step}", flush=True)


def update_step(torch, model, optimizer, scaler, params, example):
    ids, labels = make_batch(torch, example)
    before = torch.cat([p.detach().reshape(-1) for p in params])
    for retry in range(9):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("训练损失不是有限数")
        prior_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < prior_scale:
            # AMP 溢出时优化器跳过了本步；降低缩放倍数后重试原样本，步号不前移。
            continue
        after = torch.cat([p.detach().reshape(-1) for p in params])
        if not torch.isfinite(after).all().item() or torch.equal(after, before):
            raise FloatingPointError("适配器参数非有限或本步未更新")
        optimizer.zero_grad(set_to_none=True)
        return value, retry
    raise FloatingPointError("同一步反复发生 AMP 梯度溢出")


def validate(torch, model, examples, order):
    started = time.perf_counter()
    model.eval()
    total = 0.0
    count = 0
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for i in order:
                example = examples[i]
                ids, labels = make_batch(torch, example)
                loss = model(input_ids=ids, labels=labels, use_cache=False).loss.item()
                if not math.isfinite(loss):
                    raise FloatingPointError("验证损失不是有限数")
                total += loss * example.answer_length
                count += example.answer_length
    finally:
        model.train()
    return {"loss": total / count, "answer_tokens": count, "samples": len(order),
            "seconds": time.perf_counter() - started}


def run(args):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("请先在 Colab 连接 GPU 运行时")
    started = time.perf_counter()
    files, model_files, splits = verify_inputs(args.data_dir, args.model_dir)
    identity = {
        "format": 1, "script_sha256": digest(Path(__file__)), "mode": args.mode, "seed": args.seed,
        "steps": args.steps, "epochs": args.epochs, "pilot_val_size": args.pilot_val_size,
        "lr": args.lr, "max_length": args.max_length, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"], "batch_size": 1, "accumulation_steps": 1,
        "optimizer": "AdamW", "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
        "amp": "fp16", "initial_grad_scale": 128, "gradient_checkpointing": "non_reentrant",
        "supervision": "canonical_reference+EOS", "enable_thinking": False,
        "data_sha256": files, "model_sha256": model_files,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "accelerate", "safetensors")},
        "python": sys.version.split()[0], "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    }
    directory = args.output_dir.resolve() / f"{args.mode}_seed{args.seed}"
    with local_run_lock(directory):
        prepare_directory(directory, identity)
        checkpoint = latest_checkpoint(directory)
        summary_path = directory / "run_summary.json"
        if summary_path.exists():
            summary = read_json(summary_path)
            if checkpoint is None or checkpoint.name != checkpoint_path(directory, summary["completed_steps"]).name:
                raise ValueError("完成报告与末步断点不一致")
            validate_selected_adapter(directory, summary)
            print(f"该配置已完成，选中 {summary['selected_adapter']}", flush=True)
            return
        if args.stop_after is not None and checkpoint is not None and int(checkpoint.name[11:]) >= args.stop_after:
            print("已经到达计划暂停的步号。去掉 --stop-after 参数即可继续。", flush=True)
            return
        progress = {"step": 0, "train_seconds": 0.0, "train_answer_tokens": 0, "weighted_train_loss": 0.0,
                    "amp_retries": 0, "peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
        stage = "分词与初始化"
        try:
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
            prompt = (args.data_dir / "system_prompt.txt").read_text(encoding="utf-8")
            seen = set()
            sets = {s: load_split(args.data_dir / f"{s}_candidates.jsonl", s, tokenizer, prompt,
                                  args.max_length, splits[s]["actual"], seen) for s in ("train", "val")}
            train, val = sets["train"], sets["val"]
            if args.steps is not None and args.steps > len(train):
                raise ValueError("试训步数超过训练样本数")
            epoch_size = args.steps or len(train)
            total_steps = epoch_size * (args.epochs or 1)
            val_order = (order_for(val, args.seed, "validation", pilot_size=args.pilot_val_size)
                         if args.mode == "pilot" else range(len(val)))
            lengths = {s: max(len(x.tokens) for x in rows) for s, rows in sets.items()}
            print(f"模式 {args.mode}，GPU {identity['gpu']}，共 {total_steps} 步；训练/验证最长词元数 {lengths}", flush=True)
            base = Qwen3_5ForConditionalGeneration.from_pretrained(
                args.model_dir, dtype=torch.float16, device_map={"": 0}, local_files_only=True,
            )
            if checkpoint is None:
                config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                                    lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"])
                model = get_peft_model(base, config)
            else:
                model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            pairs = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            if not pairs or any("lora_" not in name for name, _ in pairs):
                raise ValueError("可训练参数与 LoRA 配置不符")
            names, params = map(list, zip(*pairs))
            optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda", init_scale=128)
            if checkpoint is not None:
                saved = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
                if saved["names"] != names or saved["progress"]["step"] != int(checkpoint.name[11:]):
                    raise ValueError("断点的训练参数顺序或步数不一致")
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
                torch.set_rng_state(saved["torch_rng"])
                torch.cuda.set_rng_state(saved["cuda_rng"])
                random.setstate(saved["python_rng"])
                progress = saved["progress"]
                del saved
            torch.cuda.reset_peak_memory_stats()
            if checkpoint is None:
                save_checkpoint(directory, torch, model, optimizer, scaler, names, progress)
            metrics = []
            for epoch in range(args.epochs or 1):
                end_step = (epoch + 1) * epoch_size
                selection = order_for(train, args.seed, "train", epoch, pilot_size=args.steps)
                stage = "优化"
                while progress["step"] < end_step:
                    step = progress["step"]
                    sample = train[selection[step - epoch * epoch_size]]
                    tick = time.perf_counter()
                    loss, retries = update_step(torch, model, optimizer, scaler, params, sample)
                    progress["step"] += 1
                    progress["train_seconds"] += time.perf_counter() - tick
                    progress["train_answer_tokens"] += sample.answer_length
                    progress["weighted_train_loss"] += loss * sample.answer_length
                    progress["amp_retries"] += retries
                    if progress["step"] == 1 or progress["step"] % 10 == 0 or progress["step"] == end_step:
                        print(f"已更新 {progress['step']}/{total_steps}，训练损失 {loss:.5f}", flush=True)
                    pause = progress["step"] == args.stop_after
                    if pause or progress["step"] % args.save_every == 0 or progress["step"] == end_step:
                        for key, value in gpu_peaks(torch).items():
                            progress[key] = max(progress[key], value)
                        save_checkpoint(directory, torch, model, optimizer, scaler, names, progress)
                    if pause:
                        print(f"已按计划暂停在第 {progress['step']} 步。去掉 --stop-after 参数即可继续。", flush=True)
                        return
                stage = "验证"
                metric_file = directory / f"validation-{end_step:08d}.json"
                checkpoint_hash = digest(checkpoint_path(directory, end_step) / "checkpoint.json")
                if metric_file.is_file():
                    measurement = read_json(metric_file)
                else:
                    if end_step != progress["step"]:
                        raise ValueError("较早轮次的验证记录缺失，不能用后续权重冒充")
                    measurement = validate(torch, model, val, val_order)
                    measurement.update(step=end_step, epoch=epoch + 1, checkpoint_sha256=checkpoint_hash, **gpu_peaks(torch))
                    write_json(metric_file, measurement)
                if (measurement["step"] != end_step or measurement["checkpoint_sha256"] != checkpoint_hash
                        or measurement["samples"] != len(val_order) or not math.isfinite(measurement["loss"])):
                    raise ValueError("验证记录的检查点或损失无效")
                metrics.append(measurement)
                print(f"第 {epoch+1} 轮验证损失 {measurement['loss']:.5f}（按答案词元加权）", flush=True)
            best = min(metrics, key=lambda x: (x["loss"], x["step"]))
            selected = checkpoint_path(directory, best["step"])
            summary = {
                "mode": args.mode, "seed": args.seed, "completed_steps": total_steps,
                "selected_adapter": f"{selected.name}/adapter", "selected_step": best["step"],
                "selected_val_loss": best["loss"], "validation": metrics, "max_sequence_lengths": lengths,
                "train_loss": progress["weighted_train_loss"] / progress["train_answer_tokens"],
                "train_answer_tokens": progress["train_answer_tokens"], "train_seconds": progress["train_seconds"],
                "validation_seconds": sum(x["seconds"] for x in metrics), "amp_retries": progress["amp_retries"],
                "peak_allocated_gib": max(progress["peak_allocated_gib"], *(m["peak_allocated_gib"] for m in metrics)),
                "peak_reserved_gib": max(progress["peak_reserved_gib"], *(m["peak_reserved_gib"] for m in metrics)),
                "last_invocation_seconds": time.perf_counter() - started,
            }
            validate_selected_adapter(directory, summary)
            write_json(summary_path, summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        except (Exception, KeyboardInterrupt) as err:
            failure = {"stage": stage, "last_successful_update": progress["step"], "error_type": type(err).__name__,
                       "oom": isinstance(err, torch.OutOfMemoryError), "invocation_seconds": time.perf_counter() - started,
                       **gpu_peaks(torch)}
            write_json(directory / f"failure-{uuid.uuid4().hex}.json", failure)
            print("本次运行中止。恢复时将读取最近一次完整断点。", file=sys.stderr, flush=True)
            raise


def gpu_peaks(torch):
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3}


def validate_selected_adapter(directory, summary):
    selected = checkpoint_path(directory, summary["selected_step"])
    if summary["selected_adapter"] != f"{selected.name}/adapter":
        raise ValueError("选中适配器的路径与步号不符")
    meta = read_json(selected / "checkpoint.json")
    if meta["step"] != summary["selected_step"] or meta["run_sha256"] != digest(directory / "run_manifest.json"):
        raise ValueError("选中检查点的训练配置或步号不符")
    for name in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
        if meta["files"][name] != digest(selected / name):
            raise ValueError("选中适配器的摘要不符")


if __name__ == "__main__":
    run(arguments())
