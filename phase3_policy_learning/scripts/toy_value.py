"""合成任务上的最小长期价值学习验证入口。

只训练一个表格 Q-learning，只跑两个精确可解的玩具任务，不读取任何真实答卷。
用法：
    python phase3_policy_learning/scripts/toy_value.py \
        --out-dir <dir> [--seeds 0,1,2] [--episodes 10000] [--wall-seconds 300]
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))

from p3.audit import write_json  # noqa: E402
from p3.toy import (  # noqa: E402
    MAX_ASKS_TOTAL,
    MAX_EPISODES_TOTAL,
    MAX_WALL_SECONDS,
    PRESET_SEEDS,
    TASK_CONTROL,
    TASK_XOR,
    run_batch,
)

_SOURCE = _HERE.parents[1] / "src" / "p3" / "toy.py"


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part) for part in text.split(",") if part.strip())
    if not seeds:
        raise SystemExit("--seeds must name at least one seed")
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="新建目录，已存在即拒绝")
    parser.add_argument("--seeds", default=",".join(str(s) for s in PRESET_SEEDS))
    parser.add_argument("--episodes", type=int, default=10_000, help="每个(seed, 任务)的 episode 数")
    parser.add_argument("--wall-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise SystemExit("--episodes must be positive")
    if args.wall_seconds > MAX_WALL_SECONDS:
        raise SystemExit(f"--wall-seconds must not exceed {MAX_WALL_SECONDS}")
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{out_dir}")
    seeds = _parse_seeds(args.seeds)
    if args.episodes * len(seeds) * 2 > MAX_EPISODES_TOTAL:
        raise SystemExit(
            f"episode 总数将超过冻结上限 {MAX_EPISODES_TOTAL}；不自动扩额度"
        )

    out_dir.mkdir(parents=True)
    result = run_batch(
        seeds=seeds,
        episodes_per_task=args.episodes,
        task_names=(TASK_XOR, TASK_CONTROL),
        wall_seconds=args.wall_seconds,
    )
    report = {
        "config": {
            "seeds": list(seeds),
            "episodes_per_task": args.episodes,
            "tasks": [TASK_XOR, TASK_CONTROL],
            "caps": {
                "episodes": MAX_EPISODES_TOTAL,
                "asks": MAX_ASKS_TOTAL,
                "wall_seconds": MAX_WALL_SECONDS,
            },
            "epsilon": 0.1,
            "gamma": 1.0,
        },
        "result": {k: v for k, v in result.items() if k != "q_tables"},
        "manifest": {
            "source_sha256": _sha256(_SOURCE),
            "git_commit": _git_commit(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "episodes_total": result["episodes_total"],
            "asks_total": result["asks_total"],
            "elapsed_seconds": result["elapsed_seconds"],
        },
    }
    write_json(report, out_dir / "report.json")
    write_json({"tables": result["q_tables"]}, out_dir / "q_tables.json")
    print(
        "[toy] "
        f"completed={result['completed']} "
        f"episodes={result['episodes_total']} asks={result['asks_total']} "
        f"elapsed={result['elapsed_seconds']:.2f}s"
    )
    for cell in result["cells"]:
        print(
            f"  seed={cell['seed']} task={cell['task']} order={cell['order']} "
            f"value={cell['value']:.4f} exact={cell['exact_value']:.4f} "
            f"one_step={cell['one_step_value']:.4f} "
            f"error={cell['error_rate']:.4f} regret={cell['regret']:+.4f}"
        )
    return 0 if result["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
