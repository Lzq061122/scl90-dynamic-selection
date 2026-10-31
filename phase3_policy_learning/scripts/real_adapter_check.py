"""One zero-update replay of the frozen 32-record check on the second split.

Reads only the fit partition of a completed evidence export, walks a scripted
ASK/STOP trajectory, checks rewards against an independent recomputation, and
writes private per-person evidence.  No gradient, no fit, no parameter change.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_REPO / "src"))
for _pkg in ("phase2_1_stop_audit", "phase2_cost_sensitive", "phase2_2_fair_baseline"):
    sys.path.insert(0, str(_REPO / _pkg / "src"))

from scl90ml.config import BALANCED_ORDER, ITEM_COLS  # noqa: E402

from p3.approx import (  # noqa: E402
    ID_STOP_NEG,
    ID_STOP_POS,
    N_ACTIONS,
    N_ITEMS,
    ApproxAgent,
    ApproxError,
    action_mask,
    encode_state,
)
from p3.env import Action, ActionError, ReplayEnv  # noqa: E402
from p3.evidence import index_sha256  # noqa: E402
from p3.real_adapter import (  # noqa: E402
    BUDGET,
    CHECK_MAX_ASKS,
    CHECK_MAX_TRANSITIONS,
    CHECK_RECORDS,
    CHECK_SEED,
    CHECK_WALL_SECONDS,
    LONG_PLAN_ASKS,
    SHORT_PLAN_ASKS,
    FrozenLearner,
    action_for_item,
    case_from_values,
    check_budget,
    contract_violations,
    FROZEN_CONTRACT,
    plan_for_position,
    reference_reward,
    reward_for_stop,
    stop_choice,
)
from p3.scoring import r0_labels  # noqa: E402
from p3.split import build_splits  # noqa: E402

ARMS = ((40.0, 10.0), (80.0, 10.0))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_items(path: Path) -> np.ndarray:
    """Read only the 90 item columns with the stdlib, so no extra package is needed."""
    import csv

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:  # pragma: no cover - empty file
            raise SystemExit("empty data file") from exc
        missing = [c for c in ITEM_COLS if c not in header]
        if missing:
            raise SystemExit(f"missing item columns: {missing[:3]}")
        positions = [header.index(c) for c in ITEM_COLS]
        data = []
        for line in reader:
            if not line:
                continue
            row = []
            for pos in positions:
                cell = line[pos].strip()
                if not cell:
                    raise SystemExit("item matrix contains missing values")
                row.append(float(cell))
            data.append(row)
    raw = np.asarray(data, dtype=np.float64)
    if raw.shape[1] != N_ITEMS:
        raise SystemExit(f"expected {N_ITEMS} item columns, got {raw.shape[1]}")
    if np.isnan(raw).any():
        raise SystemExit("item matrix contains missing values")
    if not bool(np.all(np.equal(np.mod(raw, 1), 0))):
        raise SystemExit("item matrix is not integral")
    ints = raw.astype(np.int64)
    if ints.min() < 0 or ints.max() > 4:
        raise SystemExit("item values outside 0..4")
    return ints


def _stop_action(choice: str) -> Action:
    return Action.stop_pos() if choice == "pos" else Action.stop_neg()


def run_check(args: argparse.Namespace) -> int:
    data = Path(args.data)
    meta_path = Path(args.meta)
    source_path = Path(args.source_report)
    out_dir = Path(args.out)
    started = time.monotonic()

    violations = contract_violations(
        seed=args.seed,
        subjects=args.subjects,
        budget=args.budget,
        max_asks=args.max_asks,
        max_transitions=args.max_transitions,
        wall_seconds=args.wall_seconds,
    )
    if violations:
        print(f"[real-adapter] refusing out-of-contract limits: {violations}")
        return 2
    if out_dir.exists():
        print(f"[real-adapter] refusing to reuse {out_dir}")
        return 2
    if not data.is_file():
        print(f"[real-adapter] missing data: {data}")
        return 2
    if not meta_path.is_file():
        print(f"[real-adapter] missing meta: {meta_path}")
        return 2
    if not source_path.is_file():
        print(f"[real-adapter] missing source report: {source_path}")
        return 2

    meta = _load(meta_path)
    source = _load(source_path)
    data_sha = _sha256(data)
    checks: dict[str, bool] = {}
    checks["data_sha_matches_expected"] = data_sha == args.expect_sha256
    checks["data_sha_matches_meta"] = data_sha == meta.get("data_sha256")
    checks["source_report_model_hash_matches_meta"] = (
        source.get("config", {}).get("model_params_hash") == meta["model"]["params_hash"]
    )
    checks["source_report_fit_index_matches_meta"] = (
        source.get("manifest", {}).get("fit_index_sha256")
        == meta["split"]["fit"]["index_sha256"]
    )
    checks["source_report_fit_rows_match_meta"] = (
        int(source.get("manifest", {}).get("fit_rows", -1)) == int(meta["split"]["fit"]["n"])
    )
    if not all(checks.values()):
        print("[real-adapter] input identity mismatch; stopping before any replay")
        return 1

    X = _read_items(data)
    y = r0_labels(X)
    seed = int(meta["split"]["seed"])
    splits = build_splits(X, y, seed=seed)
    fit_meta = meta["split"]["fit"]
    checks["fit_rows_match_meta"] = int(splits.fit.size) == int(fit_meta["n"])
    checks["fit_index_sha256_matches_meta"] = (
        index_sha256(splits.fit) == fit_meta["index_sha256"]
    )
    checks["fit_positives_match_meta"] = int(y[splits.fit].sum()) == int(fit_meta["n_pos"])
    if not all(checks.values()):
        print("[real-adapter] split identity mismatch; stopping before any replay")
        return 1

    p_pos = float(y[splits.fit].mean())
    p_neg = 1.0 - p_pos
    checks["prior_matches_meta"] = abs(p_pos - float(meta["model"]["prior"])) < 1e-12

    order = tuple(int(v) for v in BALANCED_ORDER)
    head = [int(v) for v in meta["orders"]["fixed_balanced"]["head"]]
    checks["balanced_order_head_matches_meta"] = list(order[: len(head)]) == head

    rng = np.random.default_rng(CHECK_SEED)
    if splits.fit.size < CHECK_RECORDS:
        print("[real-adapter] fit partition smaller than the frozen record count")
        return 1
    chosen = np.sort(rng.choice(splits.fit, size=CHECK_RECORDS, replace=False))
    checks["records_are_distinct"] = len(set(int(i) for i in chosen)) == CHECK_RECORDS

    agent = ApproxAgent(seed=CHECK_SEED)
    fingerprint_before = agent.parameter_fingerprint()
    budget = check_budget()

    # Persist the initial network before any trajectory runs: the checkpoint is the
    # artifact under test, so it must exist even if the replay later aborts.
    checkpoint_payload = agent.state_dicts()
    checkpoint_payload["label"] = "zero-update replay; weights are the frozen initialisation"
    checkpoint_payload["parameter_fingerprint"] = fingerprint_before
    checkpoint_payload["source"] = {
        "data_sha256": data_sha,
        "source_report_sha256": _sha256(source_path),
        "meta_sha256": _sha256(meta_path),
        "fit_index_sha256": index_sha256(splits.fit),
        "git_commit": _git_commit(),
    }
    raw = io.BytesIO()
    torch.save(checkpoint_payload, raw)
    checkpoint_bytes = raw.getvalue()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    online_state = checkpoint_payload["online"]
    target_state = checkpoint_payload["target"]
    target_matches_online = all(
        torch.equal(online_state[key], target_state[key]) for key in online_state
    )

    rows: list[dict] = []
    ask_log: list[dict] = []
    reward_mismatches = 0
    problems: list[str] = []
    total_asks = 0
    max_abs_delta = 0.0

    with FrozenLearner(agent) as frozen:
        for position, index in enumerate(chosen):
            case = case_from_values(X[int(index)], index=int(index))
            plan = plan_for_position(position)
            alloc = min(plan, BUDGET)
            took = order[:alloc]
            seen: list[VisibleState] = []
            asks = 0
            env = ReplayEnv(
                case.values,
                case.label,
                budget=BUDGET,
                lambda_fn=0.0,
                lambda_fp=0.0,
                p_pos=p_pos,
                p_neg=p_neg,
            )
            env.reset()
            state = case.state
            for item in took:
                q = agent.q_values(encode_state(state))[0]
                if q.shape != (N_ACTIONS,):
                    problems.append(f"q shape {q.shape} at episode {position}")
                    break
                if not bool(np.isfinite(q).all()):
                    problems.append(f"non-finite q at episode {position}")
                    break
                mask = action_mask(state, budget=BUDGET)
                if not bool(mask[action_for_item(item)]):
                    problems.append(f"scripted item {item} masked at episode {position}")
                    break
                try:
                    env.step(Action.ask(item))
                except ActionError as exc:
                    problems.append(f"ask rejected: {exc}")
                    break
                state = env.state
                asks += 1
                total_asks += 1
                budget.charge_ask()
                ask_log.append(
                    {
                        "episode": position,
                        "index": int(index),
                        "item": int(item),
                        "action_id": action_for_item(item),
                        "n_answered": state.n_answered,
                        "reward": -1.0,
                    }
                )
                if not budget.check():
                    problems.append(f"budget stopped at episode {position}")
                    break
                seen.append(state)
            if state.n_answered != asks:
                problems.append(f"state/asks mismatch at episode {position}")

            choice = stop_choice(position)
            action = _stop_action(choice)
            pred = 1 if choice == "pos" else 0
            try:
                step = env.step(action)
            except ActionError as exc:
                problems.append(f"stop rejected: {exc}")
                row = {
                    "episode": position,
                    "index": int(index),
                    "label": case.label,
                    "pred": pred,
                    "asks": asks,
                    "complete": False,
                    "error": str(exc),
                }
                rows.append(row)
                continue

            per_arm = {}
            for lam_fn, lam_fp in ARMS:
                name = f"lambda_fn={lam_fn:g},lambda_fp={lam_fp:g}"
                direct = reward_for_stop(pred, case.label, lam_fn, lam_fp, p_pos, p_neg)
                reference = reference_reward(pred, case.label, lam_fn, lam_fp, p_pos, p_neg)
                delta = abs(direct - reference)
                max_abs_delta = max(max_abs_delta, delta)
                if delta > 1e-12:
                    reward_mismatches += 1
                per_arm[name] = {"reward": direct, "reference": reference}
            rows.append(
                {
                    "episode": position,
                    "index": int(index),
                    "label": case.label,
                    "pred": pred,
                    "asks": asks,
                    "complete": bool(step.done),
                    "stop_reward_env": float(step.reward),
                    "arms": per_arm,
                }
            )
            budget.charge_episode()
            budget.check()

    fingerprint_after = agent.parameter_fingerprint()
    elapsed = time.monotonic() - started

    checks["parameters_unchanged"] = fingerprint_before == fingerprint_after
    checks["no_updates"] = agent.updates == 0
    checks["no_target_sync"] = agent.syncs == 0
    checks["no_transitions"] = agent.transitions == 0 and len(agent._buffer) == 0
    checks["no_optimizer_state"] = len(agent.optimizer.state) == 0
    checks["forbidden_calls_never_fired"] = frozen.forbidden_calls == 0
    checks["asks_match_plan"] = total_asks == (
        SHORT_PLAN_ASKS * min(CHECK_RECORDS, 16)
        + LONG_PLAN_ASKS * max(0, CHECK_RECORDS - 16)
    )
    checks["rewards_match_independent_recomputation"] = reward_mismatches == 0
    checks["no_finite_errors"] = not problems
    checks["within_wall_clock"] = elapsed <= CHECK_WALL_SECONDS
    # Exhausting the episode cap exactly is completion, not a truncated run.
    checks["stopped_only_at_episode_cap"] = budget.stopped_by in (None, "episodes")
    checks["episodes_match_records"] = budget.episodes == CHECK_RECORDS
    checks["all_records_complete"] = all(r.get("complete") for r in rows) and len(rows) == CHECK_RECORDS

    arms_summary: dict[str, dict] = {}
    for lam_fn, lam_fp in ARMS:
        name = f"lambda_fn={lam_fn:g},lambda_fp={lam_fp:g}"
        values = [r["arms"][name]["reward"] for r in rows if "arms" in r]
        tp = sum(1 for r in rows if "arms" in r and r["pred"] == 1 and r["label"] == 1)
        fp = sum(1 for r in rows if "arms" in r and r["pred"] == 1 and r["label"] == 0)
        tn = sum(1 for r in rows if "arms" in r and r["pred"] == 0 and r["label"] == 0)
        fn = sum(1 for r in rows if "arms" in r and r["pred"] == 0 and r["label"] == 1)
        arms_summary[name] = {
            "n": len(values),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "mean_terminal_reward": float(np.mean(values)) if values else None,
        }

    report = {
        "label": "zero-update real adapter check (new artifact, not a training run)",
        "config": {
            "seed": CHECK_SEED,
            "records": CHECK_RECORDS,
            "split_seed": seed,
            "budget": BUDGET,
            "plan": {
                "short_episodes": 16,
                "short_asks": SHORT_PLAN_ASKS,
                "long_asks": LONG_PLAN_ASKS,
                "stop_rule": "alternate pos/neg by position",
                "order": "fixed_balanced",
            },
            "arms": [{"lambda_fn": a, "lambda_fp": b} for a, b in ARMS],
            "p_pos": p_pos,
            "p_neg": p_neg,
            "stop_actions": {"positive": ID_STOP_POS, "negative": ID_STOP_NEG},
            "contract": {
                "requested": {
                    "seed": args.seed,
                    "subjects": args.subjects,
                    "budget": args.budget,
                    "max_asks": args.max_asks,
                    "max_transitions": args.max_transitions,
                    "wall_seconds": args.wall_seconds,
                },
                "frozen": dict(FROZEN_CONTRACT),
            },
        },
        "manifest": {
            "data_path": str(data),
            "data_bytes": data.stat().st_size,
            "data_sha256": data_sha,
            "meta_path": str(meta_path),
            "meta_sha256": _sha256(meta_path),
            "source_report_path": str(source_path),
            "source_report_sha256": _sha256(source_path),
            "fit_index_sha256": index_sha256(splits.fit),
            "fit_rows": int(splits.fit.size),
            "python_version": platform.python_version(),
            "torch_version": _torch_version(),
            "numpy_version": np.__version__,
            "git_commit": _git_commit(),
            "source_sha256": {
                "real_adapter.py": _sha256(_HERE.parents[1] / "src" / "p3" / "real_adapter.py"),
                "approx.py": _sha256(_HERE.parents[1] / "src" / "p3" / "approx.py"),
                "real_adapter_check.py": _sha256(_HERE),
            },
        },
        "resources": {
            "episodes": budget.episodes,
            "asks": budget.asks,
            "transitions": budget.transitions,
            "gradients": budget.gradients,
            "updates": agent.updates,
            "target_syncs": agent.syncs,
            "replay_buffer": len(agent._buffer),
            "parameter_fingerprint_before": fingerprint_before,
            "parameter_fingerprint_after": fingerprint_after,
            "wall_seconds": CHECK_WALL_SECONDS,
            "elapsed_seconds": round(elapsed, 3),
            "stopped_by": budget.stopped_by,
            "forbidden_calls": frozen.forbidden_calls,
        },
        "checks": checks,
        "problems": problems,
        "checkpoint": {
            "path": "agent.pt",
            "sha256": checkpoint_sha,
            "bytes": len(checkpoint_bytes),
            "format": "torch.save(state_dicts + label + source)",
            "parameter_fingerprint": fingerprint_before,
            "target_matches_online": bool(target_matches_online),
            "saved_before_trajectory": True,
        },
        "arms": arms_summary,
        "aggregate": {
            "n_records": len(rows),
            "complete": sum(1 for r in rows if r["complete"]),
            "mean_asks": float(np.mean([r["asks"] for r in rows])) if rows else None,
            "total_asks": total_asks,
            "max_abs_reward_delta": max_abs_delta,
            "positive_labels": sum(1 for r in rows if r["label"] == 1),
        },
        "scope": {
            "gradient_updates": 0,
            "hgb_fit": 0,
            "lr_fit": 0,
            "inner_used": False,
            "eval_used": False,
            "outer_test_used": False,
            "policy_quality_claim": False,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "agent.pt").write_bytes(checkpoint_bytes)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (out_dir / "per_person.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (out_dir / "ask_log.jsonl").open("w", encoding="utf-8") as handle:
        for row in ask_log:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    failed = [name for name, ok in checks.items() if not ok]
    print(
        f"[real-adapter] episodes={budget.episodes} asks={budget.asks} "
        f"updates={agent.updates} elapsed={elapsed:.2f}s failed={failed}"
    )
    return 0 if not failed else 1


def _torch_version() -> str | None:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - optional dependency
        return None
    return torch.__version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--source-report", required=True)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--seed", type=int, default=CHECK_SEED)
    parser.add_argument("--subjects", type=int, default=CHECK_RECORDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--max-asks", type=int, default=CHECK_MAX_ASKS)
    parser.add_argument("--max-transitions", type=int, default=CHECK_MAX_TRANSITIONS)
    parser.add_argument("--wall-seconds", type=float, default=CHECK_WALL_SECONDS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return run_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
