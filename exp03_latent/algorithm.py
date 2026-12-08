"""Streaming frozen policy. Pass exactly the ordered answers returned by the questionnaire."""
import argparse
import json
import joblib
import numpy as np
from common import HERE, MODELS, RESULTS, STEPS, sha
from acquisition import score


class Session:
    def __init__(self, policy, calibration, gate, learned=False):
        self.state = policy.start()
        self.cal = calibration
        self.gate = gate
        self.learned = learned
        self.pending = None
        self.result = None

    def next_item(self):
        if self.result is not None:
            return None
        if self.pending is None:
            self.pending = int(self.state.next_item()[0])+1
        return self.pending

    def submit(self, item, answer):
        if self.result is not None or item!=self.next_item():
            raise ValueError("submit the requested item in order")
        self.state.observe(np.array([item-1]),np.array([answer]))
        self.pending = None
        k = self.state.k
        gate = self.gate
        if k in STEPS and k>=gate["first"]:
            f,raw,yes,no = self.state.evidence()
            if self.learned:
                yes,no = self.state.learned_bounds()
            p = float(score(self.cal,f,raw,yes,no,k==90)[0])
            if k==gate["cap"] or p<=gate["low"] or p>=gate["high"]:
                self.result = {"asked":k,"r0_prediction":int(p>=gate["judge"])}
        return self.result


def load_session(target="primary",challenger=False):
    lock = json.loads((RESULTS/"lock.json").read_text(encoding="utf-8"))
    if target not in lock["winners"] or (challenger and target!="primary"):
        raise ValueError("choose primary or strict; challenger uses the primary endpoint")
    arm = "latent_router_bound" if challenger else lock["winners"][target]
    gate = next(g for g in lock["workpoints"] if g["arm"]==arm and g["target"]==target)
    for name in ("models/policies.joblib","acquisition.py","structure.py","common.py","routing.py"):
        if sha(HERE/name)!=lock["sha256"][name]:
            raise ValueError("frozen policy checksum differs: "+name)
    policies = joblib.load(MODELS/"policies.joblib")
    policy,cal = policies[arm.removesuffix("_bound")]
    return Session(policy,cal,gate,arm.endswith("_bound"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=["primary","strict"],default="primary")
    parser.add_argument("--challenger",action="store_true")
    parser.add_argument("--answers",type=int,nargs="*",default=[])
    args = parser.parse_args()
    session = load_session(args.target,args.challenger)
    for ans in args.answers:
        session.submit(session.next_item(),ans)
    print(json.dumps(session.result or {"asked":session.state.k,"next_item":session.next_item()}))

