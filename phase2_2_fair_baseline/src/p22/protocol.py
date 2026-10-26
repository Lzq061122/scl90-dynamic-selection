"""外层数据划分。每个种子只切一次，所有方法共用。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scl90ml.splits import stratified_group_split


@dataclass(frozen=True)
class Split:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray

    @property
    def X_tr(self) -> np.ndarray:
        return self.X[self.tr]

    @property
    def y_tr(self) -> np.ndarray:
        return self.y[self.tr]

    @property
    def X_va(self) -> np.ndarray:
        return self.X[self.va]

    @property
    def y_va(self) -> np.ndarray:
        return self.y[self.va]

    @property
    def X_te(self) -> np.ndarray:
        return self.X[self.te]

    @property
    def y_te(self) -> np.ndarray:
        return self.y[self.te]


def outer_split(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> Split:
    tags = stratified_group_split(y, groups, seed)
    return Split(
        X=X,
        y=y,
        groups=np.asarray(groups),
        tr=np.where(tags == "train")[0],
        va=np.where(tags == "val")[0],
        te=np.where(tags == "test")[0],
    )
