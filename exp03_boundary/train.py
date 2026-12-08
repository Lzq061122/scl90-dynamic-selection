"""Train on development roles exclusively. Run from any working directory."""
from __future__ import annotations

import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import platform
import sys
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
from cohort import (ANALYSIS_READY_SHA256, FROZEN_ORDER, HERE, OUT, PRIVATE, SEED, cohort_summary,
                    legacy_model, load_roles, read_order, sha, write_json)
from models import ResidualBank, fit_networks, paths, train_risk


def main():
    PRIVATE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    rows = load_roles(["fit", "value", "risk"])
    pd.DataFrame(cohort_summary(rows)).to_csv(OUT / "development_cohort.csv", index=False)
    fit = rows["fit"]
    orders = paths(fit, read_order())
    print("Training prefix classifiers", flush=True)
    net = fit_networks(fit, orders)
    prior = legacy_model(fit)
    W = prior.coef_.reshape(90, 6)
    old = (W, float(prior.intercept_[0] + W[:, 0].sum()))
    models = (old, net, ResidualBank(fit, orders))
    print("Training conditional risk", flush=True)
    risks = train_risk(rows["risk"], orders, models)
    joblib.dump((orders, models, risks), PRIVATE / "model.joblib", compress=1)
    write_json(OUT / "training.json", {
        "data_sha256_raw": ANALYSIS_READY_SHA256, "base_order_raw": sha(FROZEN_ORDER),
        "protocol_sha256": sha(HERE / "PROTOCOL.md"), "seed": SEED,
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                     "joblib": joblib.__version__, "platform": platform.platform()},
        "threads": 1, "orders_one_based": (orders + 1).tolist(), "prefix_network_epochs": 42,
        "fit_roles": {"classifiers":"fit", "candidate_library":"fit plus frozen historic order",
                      "risk_heads":"risk", "value_policy":"value", "thresholds":"val"},
    })
    print("Development models saved", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

