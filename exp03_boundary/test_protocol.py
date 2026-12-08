import unittest
import numpy as np
from types import SimpleNamespace
from cohort import CUT, MAPPING, components, certified, exact_distance, expose
from evaluation import Trace, decisions, lower_bounds, nondominated, PairedBootstrap
from extension import WitnessPolicy, certificate_finish
from models import net_input
from replay import dense_baseline
from selection import assign


class ProtocolTests(unittest.TestCase):
    def test_exact_distance_against_independent_milp(self):
        from cohort import REPO
        import sys
        sys.path.insert(0,str(REPO/"exp01_revision/src"))
        from exp01_revision.flip_distance import flip_distance_positive
        rng = np.random.default_rng(32)
        x = rng.binomial(4,rng.uniform(.09,.36,(30,1)),(30,90))
        z = exact_distance(x)
        yes = (components(x,np.arange(90))[0]>=CUT).any(1)
        ids = [np.where(col)[0] for col in MAPPING[:,2:].T]
        for i in np.flatnonzero(yes):
            optimum, solved, *_ = flip_distance_positive(x[i],ids)
            self.assertTrue(solved)
            self.assertEqual(z[i],optimum)
        self.assertEqual(exact_distance(np.zeros((1,90),dtype=int))[0],6)

    def test_score_boundaries_and_excluded_items(self):
        v = np.zeros((2,90),int)
        v[0, :43] = 1
        v[1, :44] = 1
        lower, upper, _ = components(v,np.arange(90))
        np.testing.assert_array_equal(lower,upper)
        np.testing.assert_array_equal(lower[:,1]>=CUT[1], [False,True])
        q = np.where(MAPPING[:,2]==1)[0]
        a = np.ones((2,len(q)),int)
        a[0,0] = 0
        lo, _, _ = components(a,q)
        np.testing.assert_array_equal(lo[:,2]>=CUT[2], [False,True])

    def test_extreme_completions_and_no_early_false_proofs(self):
        rng = np.random.default_rng(8)
        x = rng.binomial(4,.14,(130,90)).astype(int)
        order = rng.permutation(90)
        for k in (1,4,38,72,89,90):
            lo, hi, _ = components(expose(x,order,k),order[:k])
            pos,neg = certified(lo,hi)
            for fill in (0,4):
                completed = np.full_like(x,fill)
                completed[:,order[:k]] = x[:,order[:k]]
                truth = components(completed,np.arange(90))[0]
                d = (truth>=CUT).any(1)
                self.assertTrue(d[pos].all() and (~d[neg]).all())

    def test_masks_missing_and_answered_zero(self):
        x = np.zeros((4,90),int)
        q = np.array([7,19,34])
        enc = net_input(expose(x,q,3),q)
        x[:,[0,5,60,82]] = 4
        np.testing.assert_array_equal(enc,net_input(expose(x,q,3),q))
        np.testing.assert_array_equal(enc[:,90:180].sum(1),3)

    def test_true_adaptive_closure_and_shuffled_suffix(self):
        rng = np.random.default_rng(33)
        x = rng.binomial(4,rng.uniform(.03,.24,(120,1)),(120,90))
        order = rng.permutation(90)
        policy = WitnessPolicy(SimpleNamespace(x=x[:50]),order)
        truth = (components(x,np.arange(90))[0]>=CUT).any(1)
        for k0 in (0,12,20,90):
            pred, stop = certificate_finish(x,order,policy,k0,True)
            np.testing.assert_array_equal(pred,truth)
            self.assertTrue(np.all((stop>=1)&(stop<=90)))
        w = np.zeros((90,6))
        _,_,yp,yn = dense_baseline(x,order,(w,0.))
        np.testing.assert_array_equal((yp|yn).argmax(1)+1,stop)

    def test_stopping_ties_cap_and_cost(self):
        v = np.array([[.6,.9,.1],[.5,.45,.52],[.6,.3,.5]])
        tr = Trace(v,v,np.array([2,8,90]))
        cfg = dict(first=2,cap=90,low=.3,high=.8,judge=.5)
        pred,k = decisions(tr,cfg)
        np.testing.assert_array_equal(pred,[True,True,False])
        np.testing.assert_array_equal(k,[8,90,8])
        np.testing.assert_array_equal(decisions(tr,dict(first=8,cap=8,low=.45,high=.45,judge=.5))[0],
                                      [True,False,False])

    def test_action_decisions_use_observed_prefix(self):
        class FakeNet:
            def predict_proba(self,z):
                p = np.minimum(1,z[:,-3]/4)
                return np.c_[1-p,p]
        class Gate:
            def predict(self,feat):
                return np.c_[feat[:,0], .5-feat[:,0], np.ones(len(feat))]
        rng = np.random.default_rng(42)
        orders = np.tile(np.arange(90),(9,1))
        for a in range(3):
            for b in range(3):
                o = orders[3*a+b]
                o[5:12] = np.roll(o[5:12],a)
                o[12:20] = np.roll(o[12:20],b)
        x = rng.integers(0,5,(70,90))
        p = assign("fitted_q",x,orders,FakeNet(),{"fitted_q":[Gate()]*4})
        x[:,12:] = 4-x[:,12:]
        np.testing.assert_array_equal(p,assign("fitted_q",x,orders,FakeNet(),{"fitted_q":[Gate()]*4}))

    def test_paired_identity_and_pareto(self):
        r = SimpleNamespace(pattern=np.array([1,1,2,3,4,5,6,7]*20),
              y=np.array([0,0,1,1,0,0,1,1]*20,bool),near=np.array([0,0,1,0,0,0,0,1]*20,bool))
        # Use singleton-rich support for bootstrap endpoint denominators.
        r.pattern = np.arange(len(r.y))//2
        v = (r.y, np.ones(len(r.y),int)*10)
        self.assertTrue(all(a["difference"]==a["low95"]==a["high95"]==0 for a in PairedBootstrap(r).compare(v,v)))
        self.assertLess(lower_bounds(30,30),1)
        np.testing.assert_array_equal(nondominated(np.array([[2,.9,.9,.7],[3,.9,.9,.7],[4,1.,.9,.9],[2,.9,.9,.7]])),
                                      [True,False,True,True])

if __name__=="__main__":
    unittest.main()

