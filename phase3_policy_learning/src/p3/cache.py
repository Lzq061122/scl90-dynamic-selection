"""预测器缓存：任何身份散列不符都必须拒绝复用。

指纹覆盖数据文件 SHA、训练行索引 SHA、模型超参与种子；加载时逐字比对，
不做"版本相近就用"的兜底。
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path


class CacheMismatch(RuntimeError):
    """缓存的指纹与本次运行不符。"""


def build_fingerprint(*, data_sha256: str, train_index_sha256: str, params: dict, seed: int) -> str:
    payload = json.dumps(
        {
            "data_sha256": data_sha256,
            "train_index_sha256": train_index_sha256,
            "params": params,
            "seed": int(seed),
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_model(model, path, fingerprint: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"fingerprint": fingerprint, "model": model}, fh, protocol=4)


def load_model(path, expected_fingerprint: str):
    path = Path(path)
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    stored = payload.get("fingerprint")
    if stored != expected_fingerprint:
        raise CacheMismatch(
            f"cache fingerprint mismatch: stored={stored!r} expected={expected_fingerprint!r}"
        )
    return payload["model"]


__all__ = ["CacheMismatch", "build_fingerprint", "load_model", "save_model"]
