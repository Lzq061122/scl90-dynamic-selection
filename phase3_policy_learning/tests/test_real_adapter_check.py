"""End-to-end checks for the zero-update real adapter replay; needs torch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scl90ml.config import BALANCED_ORDER, ITEM_COLS  # noqa: E402

from p3.approx import ApproxAgent, ApproxError, encode_state  # noqa: E402
from p3.evidence import index_sha256  # noqa: E402
from p3.real_adapter import FrozenLearner  # noqa: E402
from p3.scoring import r0_labels  # noqa: E402
from p3.split import build_splits  # noqa: E402
from p3.state import VisibleState  # noqa: E402

import importlib.util  # noqa: E402

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "real_adapter_check.py"


def load_script():
    spec = importlib.util.spec_from_file_location("real_adapter_check", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def hashlib_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_case(tmp_path: Path, *, rows: int = 900) -> tuple[Path, Path, Path, str]:
    rng = np.random.default_rng(11)
    X = rng.integers(0, 2, size=(rows, 90))
    positive = rng.random(rows) < 0.45
    X[positive, :30] = rng.integers(3, 5, size=(int(positive.sum()), 30))
    data = tmp_path / "items.csv"
    with data.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(ITEM_COLS) + "\n")
        for row in X:
            handle.write(",".join(str(int(v)) for v in row) + "\n")
    y = r0_labels(np.asarray(X))
    splits = build_splits(np.asarray(X), y, seed=20261031)
    fit_meta = {
        "n": int(splits.fit.size),
        "index_sha256": index_sha256(splits.fit),
        "n_pos": int(y[splits.fit].sum()),
    }
    meta = {
        "data_sha256": hashlib_of(data),
        "split": {"seed": 20261031, "fit": fit_meta},
        "model": {"prior": float(y[splits.fit].mean()), "params_hash": "a" * 64},
        "orders": {"fixed_balanced": {"head": [int(v) for v in BALANCED_ORDER[:8]]}},
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    source = tmp_path / "source-report.json"
    source.write_text(
        json.dumps(
            {
                "config": {"model_params_hash": "a" * 64, "seed": 20261031},
                "split": {"fit": int(splits.fit.size)},
                "manifest": {
                    "fit_index_sha256": index_sha256(splits.fit),
                    "fit_rows": int(splits.fit.size),
                },
            }
        ),
        encoding="utf-8",
    )
    return data, meta_path, source, meta["data_sha256"]


def contract_args(data: Path, meta: Path, source: Path, sha: str, out: Path, **overrides) -> list[str]:
    values = {
        "--data": str(data),
        "--meta": str(meta),
        "--source-report": str(source),
        "--expect-sha256": sha,
        "--seed": "20261103",
        "--subjects": "32",
        "--budget": "40",
        "--max-asks": "1280",
        "--max-transitions": "1312",
        "--wall-seconds": "300",
        "--out": str(out),
    }
    values.update({f"--{k.replace('_', '-')}": str(v) for k, v in overrides.items()})
    argv: list[str] = []
    for key, value in values.items():
        argv.extend([key, value])
    return argv


def test_contract_arguments_are_required(tmp_path: Path) -> None:
    module = load_script()
    with pytest.raises(SystemExit) as excinfo:
        module.main(["--data", str(tmp_path / "nope.csv")])
    assert excinfo.value.code == 2


def test_budget_arguments_cannot_exceed_the_frozen_caps(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    for flag, value in (
        ("max_asks", 1281),
        ("max_transitions", 1313),
        ("subjects", 33),
        ("budget", 41),
        ("wall_seconds", 301),
        ("seed", 20261104),
    ):
        code = module.main(
            contract_args(data, meta, source, sha, tmp_path / f"out-{flag}", **{flag: value})
        )
        assert code == 2, flag
        assert not (tmp_path / f"out-{flag}").exists(), flag


def test_missing_inputs_are_refused(tmp_path: Path) -> None:
    module = load_script()
    code = module.main(
        contract_args(
            tmp_path / "nope.csv",
            tmp_path / "nope.json",
            tmp_path / "nope-source.json",
            "0" * 64,
            tmp_path / "out",
        )
    )
    assert code == 2
    assert not (tmp_path / "out").exists()


def test_existing_output_directory_is_refused(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    code = module.main(contract_args(data, meta, source, sha, out))
    assert code == 2


def test_wrong_data_sha_stops_before_the_replay(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, _sha = write_case(tmp_path)
    code = module.main(contract_args(data, meta, source, "f" * 64, tmp_path / "out"))
    assert code == 1
    assert not (tmp_path / "out").exists()


def test_source_report_identity_is_required(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["config"]["model_params_hash"] = "b" * 64
    source.write_text(json.dumps(payload), encoding="utf-8")
    code = module.main(contract_args(data, meta, source, sha, tmp_path / "out"))
    assert code == 1
    assert not (tmp_path / "out").exists()


def test_full_zero_update_replay_writes_evidence(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    out = tmp_path / "out"
    code = module.main(contract_args(data, meta, source, sha, out))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert code == 0, report["problems"]
    assert all(report["checks"].values()), report["checks"]
    assert report["resources"]["asks"] == 688
    assert report["resources"]["updates"] == 0
    assert report["resources"]["gradients"] == 0
    assert report["resources"]["transitions"] == 0
    assert report["resources"]["episodes"] == 32
    assert (
        report["resources"]["parameter_fingerprint_before"]
        == report["resources"]["parameter_fingerprint_after"]
    )
    assert report["scope"]["policy_quality_claim"] is False
    lines = (out / "per_person.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 32
    assert report["aggregate"]["total_asks"] == 688


def test_frozen_learner_turns_every_update_into_an_error() -> None:
    agent = ApproxAgent(seed=3)
    with FrozenLearner(agent) as frozen:
        with pytest.raises(ApproxError):
            agent.remember(None)  # type: ignore[arg-type]
        with pytest.raises(ApproxError):
            agent.maybe_update(None)  # type: ignore[arg-type]
        with pytest.raises(ApproxError):
            agent.sync_target()
        with pytest.raises(ApproxError):
            agent.optimizer.step()
    assert frozen.forbidden_calls == 4
    assert agent.updates == 0


def test_checkpoint_is_written_and_reports_its_own_sha(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    out = tmp_path / "out"
    code = module.main(contract_args(data, meta, source, sha, out))
    assert code == 0

    checkpoint = out / "agent.pt"
    assert checkpoint.is_file()
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["checkpoint"]["path"] == "agent.pt"
    assert report["checkpoint"]["sha256"] == hashlib_of(checkpoint)
    assert report["checkpoint"]["bytes"] == checkpoint.stat().st_size
    assert (
        report["checkpoint"]["parameter_fingerprint"]
        == report["resources"]["parameter_fingerprint_after"]
    )
    assert report["checkpoint"]["target_matches_online"] is True


def test_checkpoint_reloads_to_the_same_weights_and_q_values(tmp_path: Path) -> None:
    module = load_script()
    data, meta, source, sha = write_case(tmp_path)
    out = tmp_path / "out"
    assert module.main(contract_args(data, meta, source, sha, out)) == 0

    payload = torch.load(out / "agent.pt", map_location="cpu", weights_only=False)
    restored = ApproxAgent(seed=payload["config"]["seed"])
    restored.online.load_state_dict(payload["online"])
    restored.target.load_state_dict(payload["target"])
    assert restored.parameter_fingerprint() == payload["parameter_fingerprint"]

    fresh = ApproxAgent(seed=payload["config"]["seed"])
    assert fresh.parameter_fingerprint() == payload["parameter_fingerprint"]
    state = VisibleState(
        mask=tuple([1] * 3 + [0] * 87),
        values=tuple([4, 0, 3] + [-1] * 87),
        n_answered=3,
    )
    encoded = encode_state(state)
    assert np.array_equal(restored.q_values(encoded), fresh.q_values(encoded))
