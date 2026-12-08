"""Check archive-only invariants, clinical endpoint counts, thresholds and frozen hashes."""
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
from common import HERE, MODELS, RESULTS, TARGETS, METRICS, sha, write_json


def main():
    lock=json.loads((RESULTS/"lock.json").read_text())
    assert all(sha(HERE/k)==v for k,v in lock["sha256"].items())
    audit=json.loads((RESULTS/"audit_record.json").read_text())
    assert audit["lock_sha256"]==sha(RESULTS/"lock.json")
    assert audit["audit_source_sha256"]==sha(HERE/"audit.py")
    assert audit["mechanism_source_sha256"]==sha(HERE/"mechanism.py")
    t=pd.read_csv(RESULTS/"audit_workpoints.csv")
    for r in t.itertuples():
        assert r.tp+r.fn==r.positive and r.tn+r.fp==r.negative and r.positive+r.negative==r.n
        assert r.boundary_fn<=r.fn and r.winner==(r.arm==lock["winners"][r.target])
        for key,goal,hit,n in zip(METRICS,TARGETS[r.target],[r.tp,r.tn,r.boundary-r.boundary_fn],
                                  [r.positive,r.negative,r.boundary]):
            assert np.isclose(getattr(r,key),hit/n)
            assert np.isclose(getattr(r,"lower_"+key),beta.ppf(.05/6,hit,n-hit+1),atol=2e-8)
        assert r.pass_lower==all(getattr(r,"lower_"+m)>=g for m,g in zip(METRICS,TARGETS[r.target]))
    cert=pd.read_csv(RESULTS/"certificate_audit.csv")
    assert (cert.fn+cert.fp==0).all()
    chosen=pd.read_csv(RESULTS/"structure_sweep.csv").query("selected")
    directions=pd.read_csv(RESULTS/"direction_summary.csv")
    assert len(chosen)==1 and len(directions)==int(chosen.k.iloc[0])
    assert directions.winner_pos.sum()==t.positive.iloc[0]
    assert len(pd.read_csv(RESULTS/"direction_weights.csv"))==90*len(directions)
    grid=pd.read_csv(RESULTS/"value_grid.csv.gz")
    assert len(grid)==audit["value_grid_rows"] and len(t)==audit["frozen_workpoints"]
    print(json.dumps({"frozen_hashes":len(lock["sha256"]),"grid":len(grid),"workpoints":len(t),"weights":len(directions)*90,
                      "internal_n":audit["rows"],"all_exact_arms":len(cert)},ensure_ascii=True))


if __name__=="__main__":
    main()

