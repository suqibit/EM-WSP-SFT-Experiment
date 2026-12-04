"""Run one pilot command and append process-level resource accounting, including failures."""
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

import psutil

folder = Path(__file__).resolve().parent
script, *args = sys.argv[1:]
if script not in {"weights.py", "probe.py", "verify.py"}:
    raise ValueError("unknown pilot command")
out = folder / "measurements"
out.mkdir(exist_ok=True)
disk = shutil.disk_usage(folder).free
start, cpu = time.time(), time.process_time()
event = dict(script=script, args=args, started_unix=start, pid=os.getpid())
sys.argv = [script,*args]
try:
    runpy.run_path(str(folder/script), run_name="__main__")
    event["status"] = "ok"
except BaseException as exc:
    event.update(status="error", error=repr(exc))
    raise
finally:
    mem = psutil.Process().memory_info()
    event.update(wall_seconds=time.time()-start, cpu_seconds=time.process_time()-cpu,
                 rss_bytes=mem.rss, disk_free_before=disk, disk_free_after=shutil.disk_usage(folder).free)
    if sys.platform == "win32":
        event["peak_rss_bytes"] = mem.peak_wset
    else:
        import resource
        event["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    with (out/"processes.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(event,ensure_ascii=False)+"\n")
