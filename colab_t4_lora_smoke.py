"""在 Colab 中用已下载的预检模型执行两步 LoRA 试训。"""

import json
import os
import tempfile
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, get_peft_model_state_dict
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def main() -> None:
    repo_dir = Path(os.environ.get("EM_WSP_REPO_DIR", "/content/EM-WSP-SFT-Experiment"))
    model_dir = Path(os.environ.get("EM_WSP_MODEL_DIR", repo_dir / "models/Qwen3.5-0.8B"))
    if not torch.cuda.is_available():
        raise RuntimeError("请先连接 Colab GPU。")
    if not any(model_dir.glob("*.safetensors")):
        raise FileNotFoundError("请先在当前 Colab 会话运行原 Cell 2，准备和校验模型文件。")

    prompt = (repo_dir / "prompts/system_prompt.txt").read_text(encoding="utf-8")
    samples_path = repo_dir / "prototypes/colab_precheck/dev_precheck_samples_24.jsonl"
    samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(samples) != 24 or any(sample["split"] != "dev_mvp" for sample in samples):
        raise ValueError("需要预检包中的 24 条 dev_mvp 样本。")

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float16, device_map={"": 0}, local_files_only=True
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]
    )
    model = get_peft_model(base, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.print_trainable_parameters()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    print(f"GPU: {torch.cuda.get_device_name(0)} | FP16 AMP | batch size: 1", flush=True)
    torch.cuda.reset_peak_memory_stats()

    longest_samples = sorted(samples, key=lambda sample: len(sample["user_text"]), reverse=True)[:2]
    for step, sample in enumerate(longest_samples, start=1):
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": sample["user_text"]},
        ]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        answer = json.dumps(sample["canonical_reference"], ensure_ascii=False, separators=(",", ":"))
        target_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        input_ids = torch.tensor([prefix_ids + target_ids], device="cuda")
        labels = input_ids.clone()
        labels[:, :len(prefix_ids)] = -100

        before = [param.detach().clone() for param in trainable]
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"第 {step} 步的 loss 不是有限数。")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if all(torch.equal(param.detach(), old) for param, old in zip(trainable, before)):
            raise RuntimeError(f"第 {step} 步没有检测到 LoRA 参数更新。")
        print(
            f"step {step}/2 | tokens={input_ids.shape[1]} | loss={loss.item():.4f} "
            f"| {elapsed:.2f} s | adapter updated", flush=True
        )

    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.3f} GiB", flush=True)
    print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved() / 1024**3:.3f} GiB", flush=True)
    adapter_dir = Path(tempfile.mkdtemp(prefix="t4_lora_smoke_", dir="/content"))
    expected = {key: tensor.detach().cpu().clone() for key, tensor in get_peft_model_state_dict(model).items()}
    model.save_pretrained(adapter_dir, save_embedding_layers=False)
    base = model.unload()
    reloaded = PeftModel.from_pretrained(base, adapter_dir)
    actual = get_peft_model_state_dict(reloaded)
    if actual.keys() != expected.keys() or any(not torch.equal(actual[key].cpu(), tensor) for key, tensor in expected.items()):
        raise RuntimeError("重新加载的 LoRA 权重与保存前不一致。")
    print(f"Adapter saved and reloaded: {adapter_dir}", flush=True)


if __name__ == "__main__":
    main()
