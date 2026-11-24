# -*- coding: utf-8 -*-
"""EXP-01 第二批复现性：干净进程重跑五个组的主脚本并比对产物哈希。

用法（在 exp01_intrinsic/ 下）：
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"
    python outputs/x/_repro/run_all.py

做三件事：
1. 先把 outputs/{a,b,c,d,e}、outputs/figures/{a..e}、outputs/cache 备份到
   outputs/x/_repro/backup/（只在备份不存在时做一次）；
2. 依次在独立子进程里重跑 A/B/C/D/E 主脚本，日志写 outputs/x/_repro/log_<组>.txt；
3. 重算 manifest_after.json，与 manifest_before.json 逐文件比对，
   结果写 outputs/x/_repro/hash_compare.json（不覆盖、不回滚，只报告）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
REPRO = PKG / "outputs" / "x" / "_repro"
BACKUP = REPRO / "backup"

GROUPS = ["a", "b", "c", "d", "e"]
SCRIPTS = {
    "a": "scripts/a_group_structure.py",
    "b": "scripts/b_profiles.py",
    "c": "scripts/c_item_value.py",
    "d": "scripts/d_dependence.py",
    "e": "scripts/e_probe.py",
}
TARGETS = [
    *[f"outputs/{g}" for g in GROUPS],
    *[f"outputs/figures/{g}" for g in GROUPS],
    "outputs/cache",
]


def manifest() -> dict:
    out = {}
    for rel in TARGETS:
        d = PKG / rel
        if not d.exists():
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file():
                key = str(f.relative_to(PKG)).replace("\\", "/")
                out[key] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                            "bytes": f.stat().st_size}
    return out


def backup() -> None:
    if BACKUP.exists() and any(BACKUP.iterdir()):
        print(f"备份已存在，跳过：{BACKUP}")
        return
    BACKUP.mkdir(parents=True, exist_ok=True)
    for rel in TARGETS:
        src = PKG / rel
        if not src.exists():
            continue
        dst = BACKUP / rel
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    print(f"已备份到 {BACKUP}")


def main() -> int:
    backup()
    before = json.loads((REPRO / "manifest_before.json").read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    runs = {}
    for g in GROUPS:
        script = SCRIPTS[g]
        t0 = time.time()
        log = REPRO / f"log_{g}.txt"
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            proc = subprocess.run([sys.executable, script], cwd=str(PKG), env=env,
                                  stdout=fh, stderr=subprocess.STDOUT)
        runs[g] = {"script": script, "returncode": int(proc.returncode),
                   "seconds": round(time.time() - t0, 1), "log": str(log.relative_to(PKG))}
        print(f"[{g}] {script} rc={proc.returncode} {runs[g]['seconds']}s")
    after = manifest()
    compared = []
    for key in sorted(set(before) | set(after)):
        b = before.get(key, {})
        a = after.get(key, {})
        same = b.get("sha256") == a.get("sha256") and bool(b) and bool(a)
        compared.append({"file": key, "before": b.get("sha256"), "after": a.get("sha256"),
                         "before_bytes": b.get("bytes"), "after_bytes": a.get("bytes"),
                         "identical": same,
                         "status": ("identical" if same else
                                    ("new_file" if not b else ("missing_after" if not a else "differs")))})
    summary = {
        "runs": runs,
        "n_files_before": len(before),
        "n_files_after": len(after),
        "n_identical": sum(1 for c in compared if c["identical"]),
        "n_case_sensitive_total": len(compared),
        "differing": [c for c in compared if not c["identical"]],
        "compared": compared,
    }
    (REPRO / "hash_compare.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"比对：{summary['n_identical']}/{len(compared)} 逐位一致；"
          f"差异 {len(summary['differing'])} 个")
    return 0 if all(r["returncode"] == 0 for r in runs.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
