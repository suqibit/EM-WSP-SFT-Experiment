"""在隔离评估端核对正式测试卷，仅输出题数与摘要。"""
import argparse
import hashlib
from pathlib import Path

from data_engineering.production_pipeline import verify_lock_for_formal_evaluation


def verify_final_volume(directory, trusted_digest):
    lock = verify_lock_for_formal_evaluation(
        directory / "private_final_test_lock_manifest.json",
        trusted_lock_sha256=trusted_digest,
    )
    # 原样定卷共用候选时的两份文件，避免产生第二套题库。
    for name, expected in (
        ("test_candidates.jsonl", lock.candidates_sha256),
        ("test_skeletons.jsonl", lock.skeletons_sha256),
    ):
        digest = hashlib.sha256()
        count = 0
        with (directory / name).open("rb") as stream:
            for line in stream:
                digest.update(line)
                count += bool(line.strip())
        if digest.hexdigest() != expected or count != lock.sample_count:
            raise ValueError(f"{name} 的内容或行数与最终锁不符")
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="正式卷隔离目录")
    parser.add_argument("--trusted", type=Path, default=Path(__file__).resolve().parents[1]
                        / "experiments" / "v030_final_test_trusted.sha256")
    args = parser.parse_args()
    final = verify_final_volume(args.directory, args.trusted)
    print(f"最终卷核验通过，共 {final.sample_count} 道，最终锁 {final.manifest_sha256}")
