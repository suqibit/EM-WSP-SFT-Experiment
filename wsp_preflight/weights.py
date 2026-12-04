"""Offline, byte-preserving pilot edits to the pinned, single-file Qwen release."""
import argparse
import hashlib
import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

SHARD = "model.safetensors-00001-of-00001.safetensors"
BASE_HASH = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
REV = "2fc06364715b967f1860aea9cf38778875588b17"
TARGET = "model.language_model.layers.23.mlp.down_proj.weight"
TAG = "PILOT_ONLY_DO_NOT_INHERIT"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def floats(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def inventory(base):
    path = base / SHARD
    if digest(path) != BASE_HASH:
        raise ValueError("unexpected base")
    desc, offset = header(path)
    records = {}
    for name, t in desc.items():
        if name == "__metadata__":
            continue
        dtype = {"BF16": "<u2", "F32": "<f4"}[t["dtype"]]
        count = math.prod(t["shape"])
        data = np.memmap(path, mode="r", dtype=dtype, offset=offset+t["data_offsets"][0], shape=count)
        low, high, total, squares = math.inf, -math.inf, 0., 0.
        zeros = 0
        for start in range(0, count, 524288):
            block = data[start:start+524288]
            x = floats(block) if t["dtype"] == "BF16" else block
            low, high = min(low, float(x.min())), max(high, float(x.max()))
            total += x.sum(dtype=np.float64)
            squares += np.square(x).sum(dtype=np.float64)
            zeros += int((x == 0).sum())
        mean = total / count
        records[name] = dict(shape=t["shape"], dtype=t["dtype"], count=count, min=low, max=high,
                             mean=mean, rms=math.sqrt(squares/count), std=math.sqrt(max(0., squares/count-mean**2)), zeros=zeros)
    return dict(base_sha256=BASE_HASH, bytes=path.stat().st_size, tensors=records)


def column(path, name, index):
    desc, offset = header(path)
    t = desc[name]
    if t["dtype"] != "BF16" or len(t["shape"]) != 2 or not 0 <= index < t["shape"][1]:
        raise ValueError("expected a valid BF16 matrix column")
    return np.memmap(path, mode="r", dtype="<u2", offset=offset+t["data_offsets"][0], shape=tuple(t["shape"]))[:, index].copy()


def propose(base, index, scale, reason):
    path = base / SHARD
    if digest(path) != BASE_HASH or not reason.strip():
        raise ValueError("base or rationale mismatch")
    before = column(path, TARGET, index)
    # BF16, round-to-nearest-even after performing the declared scalar operation in FP32.
    scaled = floats(before) * np.float32(scale)
    if not np.isfinite(scaled).all():
        raise ValueError("non-finite column")
    u = scaled.view(np.uint32)
    after = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")
    if np.array_equal(before, after):
        raise ValueError("no bit changes")
    return dict(scope=TAG, base_sha256=BASE_HASH, tensor=TARGET, column=index, scale=scale,
                reason=reason, before=before.tolist(), after=after.tolist(),
                changed=int(np.count_nonzero(before != after)))


def materialize(source, dest, patch, reverse=False):
    source, dest = source.resolve(), dest.resolve()
    if dest.exists() or dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError("destination must be new and disjoint")
    if patch["scope"] != TAG or patch["base_sha256"] != BASE_HASH or patch["tensor"] != TARGET:
        raise ValueError("not this pilot")
    incoming = patch["edited_sha256"] if reverse else BASE_HASH
    if digest(source / SHARD) != incoming:
        raise ValueError("unexpected input checksum")
    old, new = ("after", "before") if reverse else ("before", "after")
    row_bits = column(source / SHARD, TARGET, patch["column"])
    if row_bits.tolist() != patch[old] or len(patch[new]) != row_bits.size:
        raise ValueError("column does not match diff")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for f in source.iterdir():
            if f.is_file() and f.name != "PILOT_ONLY.json":
                shutil.copyfile(f, stage / f.name)
        file = stage / SHARD
        desc, offset = header(file)
        t = desc[TARGET]
        with file.open("r+b") as out:
            for i, bits in enumerate(patch[new]):
                pos = i*t["shape"][1] + patch["column"]
                out.seek(offset + t["data_offsets"][0] + 2*pos)
                out.write(struct.pack("<H", bits))
        result = digest(file)
        expected = BASE_HASH if reverse else patch.get("edited_sha256", result)
        if result != expected:
            raise ValueError("output checksum mismatch")
        (stage / "PILOT_ONLY.json").write_text(json.dumps(dict(scope=TAG, sha256=result, rollback=reverse)))
        stage.rename(dest)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["inspect", "edit", "replay", "rollback"])
    cli.add_argument("source", type=Path)
    cli.add_argument("record", type=Path)
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--column", type=int)
    cli.add_argument("--scale", type=float)
    cli.add_argument("--reason")
    a = cli.parse_args()
    if a.action in {"inspect", "edit"}:
        if a.record.exists():
            cli.error("record already exists")
        if a.action == "inspect":
            record = inventory(a.source)
        else:
            record = propose(a.source, a.column, a.scale, a.reason)
            record["edited_sha256"] = materialize(a.source, a.dest, record)
        with a.record.open("x", encoding="utf-8") as out:
            json.dump(record, out, ensure_ascii=False, indent=1, allow_nan=False)
    else:
        patch = json.loads(a.record.read_text(encoding="utf-8"))
        print(materialize(a.source, a.dest, patch, reverse=a.action == "rollback"))
