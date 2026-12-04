"""核验并准备七模型正式评估的输入，只处理权重、补丁与训练回执。"""
import base64
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DATA = Path("D:/EM-WSP-V030-Data")
WORK = DATA / "formal-seven-v030"
DOWNLOADS = Path.home() / "Downloads"
SHARD = "model.safetensors-00001-of-00001.safetensors"
BASE = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
V3 = "312bcf17078fb5648792066b899259af757fabd82037ec855588a3938e83e0de"
E5 = "0953bd16f86e6a053dfc129b712f48a6210ea5cf985438a3832eb9706b7f41d4"
REV = "8b92658cce30f4b57adb84a7a6fdf15b9d5902fc"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == payload, f"已有文件内容不同：{path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def adapter(label, bundle, expected):
    directory = WORK / label
    for name, sha in expected.items():
        payload = bundle.read("adapter/" + name)
        require(hashlib.sha256(payload).hexdigest() == sha, f"{label} 适配器校验失败")
        put(directory / name, payload)
    config = json.loads((directory / "adapter_config.json").read_bytes())
    require(config["peft_type"] == "LORA" and config["r"] == 8 and config["lora_alpha"] == 16
            and set(config["target_modules"]) == {"q_proj", "v_proj"}, "LoRA 配置不符")


def prepare_known():
    packages = {
        "A2": ("WSP-formal-A2-V3-selection128-evaluator.zip", "e3a8af7824bd9e5e6187a3ac2b15a26023e4d60c589d1e323c30593159d11772"),
        "A3": ("WSP-formal-A3-E5-selection128-evaluator.zip", "d303734b578ecbcf10c13c90c2a550d2bdae940508774c3e2b4580852c32d96a"),
    }
    for label, (filename, expected_zip) in packages.items():
        archive = DOWNLOADS / filename
        require(digest(archive) == expected_zip, f"{label} 发布包不符")
        with zipfile.ZipFile(archive) as z:
            env = json.loads(z.read("environment.json"))
            require(env["revision"] == REV and env["files"][SHARD] == BASE, "基座版本不符")
            put(WORK / "official_files.json", json.dumps(env["files"], sort_keys=True).encode())
            put(WORK / "system_prompt.txt", z.read("prompts/system_prompt.txt"))
            for name, sha in env["files"].items():
                if name == SHARD:
                    continue
                path = REPO / "models" / "Qwen3.5-0.8B" / name
                if path.is_file():
                    payload = path.read_bytes()
                elif (WORK / "C" / name).is_file():
                    payload = (WORK / "C" / name).read_bytes()
                else:
                    with urllib.request.urlopen(f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REV}/{name}", timeout=35) as resp:
                        payload = resp.read()
                require(hashlib.sha256(payload).hexdigest() == sha, f"模型文件摘要不匹配：{name}")
                put(WORK / "C" / name, payload)
                put(WORK / label / name, payload)
            source = REPO / "models" / "Qwen3.5-0.8B" / SHARD
            require(digest(source) == BASE, "基座权重不符")
            if not (WORK / "C" / SHARD).exists():
                os.link(source, WORK / "C" / SHARD)
            target = WORK / label / SHARD
            expected = V3 if label == "A2" else E5
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                    temp = Path(f.name)
                try:
                    shutil.copyfile(source, temp)
                    patch = json.loads(z.read("patch.json"))
                    with temp.open("r+b") as f:
                        for span in patch["segments"]:
                            if label == "A2":
                                f.seek(span["offset"])
                                before = zlib.decompress(base64.b64decode(span["before"]))
                                require(f.read(len(before)) == before, "补丁原始字节不匹配")
                                f.seek(span["offset"])
                                f.write(zlib.decompress(base64.b64decode(span["after"])))
                            else:
                                off, n = span["payload_offset"], span["nbytes"]
                                delta = z.read("delta.bin")[off:off+n]
                                f.seek(span["file_offset"])
                                after = bytes(a ^ b for a,b in zip(f.read(n), delta))
                                f.seek(span["file_offset"])
                                f.write(after)
                    require(digest(temp) == expected, f"{label} 重建失败")
                    os.link(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            require(digest(target) == expected, f"{label} 候选不符")
    # 已经由正式训练断点核实的两份独立下载记录。
    frozen = [
        ("B1", "adapter-20261202T135032Z-1-001.zip", "fe0bd2e05873ad640525ce109028602fa504ab2667932407094d4337ff1b5574", "8788d8705ad6645bd3e42870887b3deae41aabedba09a7e573342b44e86ea0fe"),
        ("B2", "adapter-20261203T045648Z-1-001.zip", "fe978ac4567aca228c251307b3e90d30820c717bdd75372d8d95d57a5f38fd36", "ac7d14a393392fcb2e91a9e13ae002c43c68aebaa0382e3f08f95d12d6905043"),
    ]
    for label, filename, weight, config in frozen:
        with zipfile.ZipFile(DOWNLOADS / filename) as z:
            adapter(label, z, {"adapter_model.safetensors":weight, "adapter_config.json":config})


def prepare_b3(path):
    with zipfile.ZipFile(path) as z:
        manifest = z.read("run_manifest.json")
        m = json.loads(manifest)
        s = json.loads(z.read("run_summary.json"))
        cp = json.loads(z.read("checkpoint.json"))
        require(m["mode"] == s["mode"] == "formal" and m["seed"] == s["seed"] == 2026, "B3 身份不符")
        require(m["model_sha256"][SHARD] == BASE and m["data_sha256"]["training_data_lock.json"] ==
                "3c50a97991b13675c89386540e71ebe5c743c7b5a560739a87f4059d98ddbde7", "B3 基座或语料不符")
        require(s["completed_steps"] == s["selected_step"] == cp["step"] == 9892 and
                s["selected_adapter"] == "checkpoint-00009892/adapter", "B3 选点不符")
        require(cp["run_sha256"] == hashlib.sha256(manifest).hexdigest(), "B3 断点不属于本次训练")
        require(any(x["step"] == 9892 and x["samples"] == 1000 and x["checkpoint_sha256"] ==
                    hashlib.sha256(z.read("checkpoint.json")).hexdigest() for x in s["validation"]), "B3 验证回执不符")
        adapter("B3", z, {n:cp["files"]["adapter/"+n] for n in ("adapter_model.safetensors","adapter_config.json")})
        for name in ("run_manifest.json","run_summary.json","checkpoint.json"):
            put(WORK / "B3-evidence" / name, z.read(name))


if __name__ == "__main__":
    prepare_known()
    print("基座、A1、A2、A3、B1、B2 核验完成。")
