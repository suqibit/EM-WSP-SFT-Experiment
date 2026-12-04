"""Independently compare the entire shard byte-for-byte with the frozen diff."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from weights import BASE_HASH, SHARD, digest, header


def verify(base, edited, restored, patch):
    started = time.perf_counter()
    a, b, c = [d / SHARD for d in (base, edited, restored)]
    meta, offset = header(a)
    t = meta[patch["tensor"]]
    stride = t["shape"][1]
    expected = {}
    for row, (old, new) in enumerate(zip(patch["before"], patch["after"], strict=True)):
        pos = offset+t["data_offsets"][0]+2*(row*stride+patch["column"])
        for k, (x, y) in enumerate(zip(old.to_bytes(2,"little"), new.to_bytes(2,"little"))):
            if x != y:
                expected[pos+k] = (x,y)
    byte_count = 0
    with a.open("rb") as fa, b.open("rb") as fb, c.open("rb") as fc:
        for pos in itertools.count(0, 4*1024**2):
            x,y,z = [f.read(4*1024**2) for f in (fa,fb,fc)]
            if x != z or len(x) != len(y):
                raise ValueError("rollback or shard size mismatch")
            if not x:
                break
            if x != y:
                for j in np.flatnonzero(np.frombuffer(x,"u1") != np.frombuffer(y,"u1")).tolist():
                    if expected.pop(pos+j, None) != (x[j],y[j]):
                        raise ValueError("unexplained byte difference")
                    byte_count += 1
    hashes = [digest(f) for f in (a,b,c)]
    if expected or hashes != [BASE_HASH,patch["edited_sha256"],BASE_HASH]:
        raise ValueError("incomplete diff or hash mismatch")
    sidecars = {}
    for f in base.iterdir():
        if f.is_file() and f != a:
            sidecars[f.name] = digest(f)
            if any(digest(d/f.name) != sidecars[f.name] for d in (edited,restored)):
                raise ValueError("sidecar mismatch")
    return dict(bytes_compared_per_shard=a.stat().st_size, changed_bytes=byte_count,
                hashes=hashes, sidecars=sidecars, seconds=time.perf_counter()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base","edited","restored","patch","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    result = verify(a.base,a.edited,a.restored,json.loads(a.patch.read_text(encoding="utf-8")))
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
