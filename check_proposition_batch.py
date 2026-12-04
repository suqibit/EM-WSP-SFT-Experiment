"""用临时工作区预检命题批次，只报告条数与结果。"""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from data_engineering import get_proposition_workspace_status, import_proposition_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="在正式写入前运行批次导入校验")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--sha", required=True, help="独立保存的原计划 SHA-256")
    parser.add_argument("--astra", required=True, type=Path)
    parser.add_argument("--carbon", required=True, type=Path)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    isolated = workspace / "test_isolated"
    source = isolated / "proposition_workspace"
    if (isolated / "private_test_lock_manifest.json").exists():
        raise ValueError("候选测试集已经封存")

    get_proposition_workspace_status(workspace, trusted_plan_sha256=args.sha)
    # 在同一隔离目录内复用正式校验逻辑，避免修改原计划和导入进度。
    with TemporaryDirectory(prefix="proposition-check-", dir=isolated) as temporary:
        trial = Path(temporary).resolve()
        if trial.parent != isolated.resolve():
            raise RuntimeError("临时目录未继承原隔离路径")
        target = trial / "test_isolated" / "proposition_workspace"
        target.mkdir(parents=True)
        for name in (
            "shard_plan_private.json",
            "shard_plan_private.sha256",
            "progress.json",
            "accepted_propositions.jsonl",
        ):
            copyfile(source / name, target / name)

        for source_name, results in (("astra", args.astra), ("carbon", args.carbon)):
            batch = f"{source_name}_batch_001"
            try:
                status = import_proposition_batch(
                    trial, batch_id=batch, rows_or_path=results, trusted_plan_sha256=args.sha,
                )
            except Exception as error:
                print(json.dumps({
                    "batch": batch, "passed": False, "error_type": type(error).__name__,
                }, ensure_ascii=False))
                raise SystemExit(1) from None
            print(json.dumps({
                "batch": batch,
                "checked": status["batches"][batch]["imported_count"],
                "passed": True,
            }, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"passed": False, "error_type": type(error).__name__}))
        raise SystemExit(1) from None
