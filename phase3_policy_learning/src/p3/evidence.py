"""Optional local evidence export for a smoke run.

The exporter is additive: switching it on writes files and changes nothing about
the model, the probabilities, the question order or the aggregates. Switching it
off creates no directory and leaves every reported number identical. It exists so
a frozen run never has to be re-fitted later just to recover per-person rows.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

EXPORT_LABEL = "phase3 smoke evidence export"
EXPORT_NOTICE = (
    "Local per-person evidence written by the smoke run itself, not a later "
    "reconstruction. Never publish subjects, answers or paths."
)
PAIRED_METHOD_A = "eig"
PAIRED_METHOD_B = "fixed_auc"


def index_sha256(indices) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


class EvidenceWriter:
    """Writes model, split, orders, stops and per-person rows, in that order."""

    def __init__(self, directory) -> None:
        self.dir = Path(directory)
        if self.dir.exists():
            raise FileExistsError(f"evidence directory already exists: {self.dir}")
        self.dir.mkdir(parents=True)
        self._people = self.dir / "per_person.jsonl"
        self._people.write_text("", encoding="utf-8")
        self._rows: dict[str, list[dict]] = {}
        self.meta: dict = {}

    def write_model(self, model) -> Path:
        path = self.dir / "model.pkl"
        payload = {
            "label": EXPORT_LABEL,
            "notice": EXPORT_NOTICE,
            "model": model,
            "prior": float(model.prior),
            "params": model.params(),
            "params_hash": model.params_hash(),
            "seed": int(model.seed),
        }
        with path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=4)
        return path

    def write_meta(self, payload: dict) -> None:
        self.meta = dict(payload)
        _write_json(self.dir / "meta.json", self.meta)

    def append_policy(self, name: str, run: dict, subjects, labels, groups) -> None:
        preds = np.asarray(run["predictions"], dtype=np.int64)
        asks = np.asarray(run["asks"], dtype=np.int64)
        complete = np.asarray(run.get("complete", np.ones(len(preds), dtype=bool)), dtype=bool)
        records: list[dict] = []
        with self._people.open("a", encoding="utf-8") as handle:
            for i in range(len(preds)):
                record = {
                    "policy": name,
                    "subject": int(subjects[i]),
                    "group": int(groups[i]),
                    "label": int(labels[i]),
                    "pred": int(preds[i]),
                    "asks": int(asks[i]),
                    "complete": bool(complete[i]),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
        self._rows[name] = records

    def finalize(self) -> dict:
        summary = {"policies": {name: len(rows) for name, rows in self._rows.items()}}
        _write_json(self.dir / "summary.json", summary)

        a_rows = self._rows.get(PAIRED_METHOD_A, [])
        b_rows = self._rows.get(PAIRED_METHOD_B, [])
        if a_rows and b_rows:
            by_subject = {row["subject"]: row for row in b_rows}
            paired_rows = []
            for row in a_rows:
                other = by_subject.get(row["subject"])
                if other is None or not row["complete"] or not other["complete"]:
                    continue
                if row["pred"] not in (0, 1) or other["pred"] not in (0, 1):
                    continue
                paired_rows.append(
                    {
                        "subject": row["subject"],
                        "group": row["group"],
                        "label": row["label"],
                        "pred_a": row["pred"],
                        "asks_a": row["asks"],
                        "pred_b": other["pred"],
                        "asks_b": other["asks"],
                    }
                )
            if paired_rows:
                _write_json(
                    self.dir / "paired_input.json",
                    {
                        "label": EXPORT_LABEL,
                        "notice": EXPORT_NOTICE,
                        "method_a": PAIRED_METHOD_A,
                        "method_b": PAIRED_METHOD_B,
                        "manifest": self.meta,
                        "rows": paired_rows,
                    },
                )
        return summary
