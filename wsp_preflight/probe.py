"""Two independent pilot commands. No dataset loader, training interface or decoding constraints."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import psutil
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from weights import BASE_HASH, SHARD, digest

SYSTEM = '把用户想要的灯的最终状态写成一个 JSON 对象。唯一字段 lamp 的值只能是 "on" 或 "off"。只输出对象。'
CASES = {"light": ("手上端着东西，替我把壁灯点亮。", "on"),
         "dark": ("壁灯就让它灭着吧，别再照着了。", "off")}
PREFIX = '{"lamp":"'
REQUEST_LIMIT, CALL_LIMIT, TOKEN_LIMIT = 8, 64, 14


class Ledger:
    def __init__(self, folder):
        self.db = sqlite3.connect(folder / "budget.sqlite", isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT, phase TEXT, sample TEXT, mode TEXT, tokens INTEGER, stamp REAL)")

    def charge(self, kind, phase, sample, mode, tokens=0):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            used = self.db.execute("SELECT COUNT(*) FROM events WHERE kind=?", (kind,)).fetchone()[0]
            if used >= {"request": REQUEST_LIMIT, "call": CALL_LIMIT}[kind]:
                raise RuntimeError(f"{kind} budget exhausted")
            self.db.execute("INSERT INTO events VALUES (NULL,?,?,?,?,?,?)", (kind, phase, sample, mode, tokens, time.time()))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def export(self):
        self.db.row_factory = sqlite3.Row
        return [dict(x) for x in self.db.execute("SELECT * FROM events ORDER BY id")]


def metrics(start, cpu, device):
    p = psutil.Process()
    mem = p.memory_info()
    if sys.platform == "win32":
        peak = mem.peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return dict(seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                rss_bytes=mem.rss, peak_rss_bytes=peak, available_ram=psutil.virtual_memory().available,
                gpu_alloc_peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)


@torch.inference_mode()
def run(model_dir, out, phase, device, patch=None):
    start, cpu = time.perf_counter(), time.process_time()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{phase}.json"
    if target.exists():
        raise FileExistsError(target)
    fingerprint = digest(model_dir / SHARD)
    expected = BASE_HASH if phase == "base" else json.loads(patch.read_text(encoding="utf-8"))["edited_sha256"]
    if fingerprint != expected:
        raise ValueError("checkpoint hash mismatch")
    ledger = Ledger(out)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    net, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
        output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(str(info))
    net.eval().requires_grad_(False).to(device)
    emb = net.get_output_embeddings().weight
    lm = net.model.language_model
    block = lm.layers[-1].mlp.down_proj
    token_ids = [tok.encode(s, add_special_tokens=False) for s in ("on", "off")]
    if any(len(i) != 1 for i in token_ids):
        raise ValueError("probe assumes single-token labels")
    on, off = [i[0] for i in token_ids]
    axis = (emb[on].float()-emb[off].float()) * (1+lm.norm.weight.float())
    # Contribution to pre-normalization on-minus-off numerator at the final block.
    readout = axis @ block.weight.float()
    records, features = {}, {}
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), net.config.text_config.eos_token_id}
    for sample, (command, answer) in CASES.items():
        chat = tok.apply_chat_template([dict(role="system", content=SYSTEM), dict(role="user", content=command)],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        record = records[sample] = dict(command=command, expected=answer, template_sha256=hashlib.sha256(chat.encode()).hexdigest())
        for mode in ("free", "prefix"):
            ledger.charge("request", phase, sample, mode)
            text = chat if mode == "free" else chat + PREFIX
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            if mode == "prefix" and any(tok.encode(text+s, add_special_tokens=False) != ids[0].tolist()+[i]
                                        for s,i in (("on",on),("off",off))):
                raise ValueError("prefix token boundary mismatch")
            generated = []
            hook = None
            if mode == "prefix":
                def capture(module, args):
                    features[sample] = args[0][0,-1].float().clone()
                hook = block.register_forward_pre_hook(capture)
            try:
                for _ in range(TOKEN_LIMIT if mode == "free" else 1):
                    ledger.charge("call", phase, sample, mode, ids.shape[1])
                    scores = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0,-1].float()
                    if not torch.isfinite(scores).all():
                        raise ValueError("nonfinite logits")
                    nxt = int(scores.argmax())
                    if mode == "prefix":
                        record["prefix_logits"] = dict(on=float(scores[on]), off=float(scores[off]), top=tok.decode([nxt]),
                                                      on_minus_off=float(scores[on]-scores[off]))
                        break
                    generated.append(nxt)
                    if nxt in stop_ids:
                        break
                    ids = torch.cat((ids, ids.new_tensor([[nxt]])), dim=1)
            finally:
                if hook is not None:
                    hook.remove()
            if mode == "free":
                body = tok.decode([i for i in generated if i not in stop_ids], skip_special_tokens=False)
                try:
                    obj = json.loads(body)
                    valid = True
                except ValueError:
                    obj, valid = None, False
                record.update(text=body, token_ids=generated, eos=generated[-1] in stop_ids, json_valid=valid,
                              exact=obj == {"lamp":answer})
    contrast = (features["light"]-features["dark"]) * readout
    def feature(i):
        return dict(i=i, light=float(features["light"][i]), dark=float(features["dark"][i]),
                    readout=float(readout[i]), contrast=float(contrast[i]), column_norm=float(block.weight[:,i].float().norm()))
    ranked = contrast.abs().topk(8).indices.tolist()
    result = dict(scope="PILOT_ONLY_DO_NOT_INHERIT", phase=phase, shard_sha256=fingerprint,
                  prompt=SYSTEM, diagnostic_prefix=PREFIX, label_token_ids=[on,off], records=records,
                  features=[feature(i) for i in ranked], tied=emb.data_ptr()==net.get_input_embeddings().weight.data_ptr(),
                  loading={k:list(v) for k,v in info.items() if v}, model=type(net).__name__,
                  torch=torch.__version__, transformers=transformers.__version__, python=sys.version, host=platform.platform(),
                  device=device, gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                  total_ram_bytes=psutil.virtual_memory().total, disk_free_bytes=shutil.disk_usage(out).free,
                  resources=metrics(start,cpu,device), ledger=ledger.export())
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=["base","edited"])
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    parser.add_argument("--patch", type=Path)
    a = parser.parse_args()
    run(a.model, a.out, a.phase, a.device, a.patch)
