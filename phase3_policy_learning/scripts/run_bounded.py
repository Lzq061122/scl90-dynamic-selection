"""以可终止的外部进程运行一条命令，并强制整次运行的总墙钟上限。

裁定要求：7200 秒是**整次命令**的上限，包含模型拟合、关联表、强序生成（约 2841 次
LR 拟合）、选参、评价与报告。逐步骤的 Ledger 检查不足以中断一条不可分割的拟合链，
所以真实运行必须由外部进程监管：到期即终止进程树，并如实记录 timeout / partial。

用法::

    python phase3_policy_learning/scripts/run_bounded.py \\
        --timeout 7200 --out outputs/run/bound.json -- \\
        python phase3_policy_learning/scripts/smoke_baselines.py --data ... --out ...

退出码：子进程的退出码；超时被终止时为 124。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_TAIL = 4000


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:  # pragma: no cover - 本机为 Windows
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover - 兜底
        proc.kill()


def run_bounded(command, *, timeout: float) -> dict:
    """运行 ``command``，超过 ``timeout`` 秒时终止整个进程树。"""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    started = time.monotonic()
    popen_kwargs = {}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **popen_kwargs,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover - 兜底
            stdout, stderr = "", ""
    elapsed = time.monotonic() - started
    code = 124 if timed_out else int(proc.returncode or 0)
    return {
        "command": list(command),
        "timeout_seconds": float(timeout),
        "elapsed_seconds": round(elapsed, 3),
        "timed_out": timed_out,
        "exit_code": code,
        "stdout_tail": (stdout or "")[-_TAIL:],
        "stderr_tail": (stderr or "")[-_TAIL:],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="bounded external process runner")
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")

    payload = run_bounded(command, timeout=args.timeout)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    state = "timed_out" if payload["timed_out"] else f"exit={payload['exit_code']}"
    print(f"[bounded] {state} elapsed={payload['elapsed_seconds']}s -> {out}")
    return payload["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
