"""Regression tests for sequential information boundaries, certificate identities and deployment."""
import json
from itertools import product
import numpy as np
import pytest
from scipy.special import logsumexp
from common import RESULTS, STEPS, MAPPING, CUT, MAXIMA
from acquisition import Moments, Policy, collect, probabilities
from algorithm import Session, load_session
from certificate import exact_static
from gates import replay
from structure import Surface,TEMP,features


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(61)
    x = rng.integers(0,5,(135,90),dtype=np.int16)
    y = x[:,[2,7,12,13]].sum(1)>=9
    moment = Moments.fit(x,y,rank=5)
    model = Surface(rng.uniform(0,.4,(180,4)),np.array([-38.,-39.,-42.,-40.]))
    return x,Policy(model,moment,"adaptive",x)


def test_filter_matches_dense_conditioning(example):
    x,policy = example
    state = policy.start()
    ids = np.array([3,7,14,27,31])
    for j in ids:
        state.observe(np.array([j]),x[:1,j])
    m = policy.moments
    L = m.load.reshape(180,-1)
    cov = L @ L.T
    for j in range(90):
        cov[2*j:2*j+2,2*j:2*j+2] += m.noise[j]
    seen = np.column_stack((2*ids,2*ids+1)).ravel()
    actual = np.column_stack((x[0,ids],x[0,ids]>0)).ravel()
    weights = policy.weights.reshape(180,-1)
    cross = weights.T @ cov[:,seen]
    coeff = np.linalg.solve(cov[np.ix_(seen,seen)],cross.T)
    mean = policy.mean + (actual-m.center.ravel()[seen]) @ coeff
    var = np.diag(weights.T@cov@weights-cross@coeff)
    z,v = state.posterior()
    np.testing.assert_allclose(z[0],mean,atol=1e-7)
    np.testing.assert_allclose(v[0],var,atol=1e-7)


def test_gain_reduces_conditional_variance(example):
    x,policy=example
    s=policy.start()
    for _ in range(11):
        q=s.next_item()
        _,before=s.posterior()
        s.observe(q,x[:1,q[0]])
        _,after=s.posterior()
        assert np.all(before>=after-1e-7)
    assert s.seen.sum()==11


def test_no_unasked_answers_and_paths_are_permutations(example):
    x,policy=example
    t=collect(policy,x[:3])
    for order in t[4]:
        assert np.array_equal(np.sort(order),np.arange(90))
    changed=x[:1].copy()
    suffix=t[4][0,8:]
    changed[0,suffix] = (changed[0,suffix]+2)%5
    t2=collect(policy,changed)
    np.testing.assert_array_equal(t[4][0,:9],t2[4][0,:9])
    np.testing.assert_allclose(t[0][0,STEPS<=8],t2[0][0,STEPS<=8])
    np.testing.assert_allclose(t[1][0,-1],1/(1+np.exp(-TEMP*logsumexp(policy.model.logits(x[:1])/TEMP))))


def test_global_mixture_yields_shared_order(example):
    x,p=example
    fixed=Policy(p.model,p.moments,"global",x)
    t=collect(fixed,x[:8])
    assert np.all(t[4]==t[4][0])


def test_learned_bounds_all_completions(example):
    x,p=example
    s=p.start()
    for j in range(88):
        s.observe(np.array([j]),x[:1,j])
    t=np.repeat(x[:1],25,axis=0)
    t[:,88:]=list(product(range(5),repeat=2))
    z=TEMP*logsumexp(p.model.logits(t)/TEMP,axis=1)
    yes,no=s.learned_bounds()
    assert yes[0]==np.all(z>=0) and no[0]==np.all(z<0)
    np.testing.assert_allclose(s.low_z[0],p.model.logits(t[:1])[0],atol=1e-8)
    np.testing.assert_allclose((s.low_z+s.remaining_range)[0],p.model.logits(t[-1:])[0],atol=1e-8)


def test_exact_static_first_valid_certificate():
    rng=np.random.default_rng(62)
    x=np.vstack((np.zeros((1,90)),np.full((1,90),4),rng.binomial(3,.23,(100,90)))).astype(int)
    order=rng.permutation(90)
    pred,k=exact_static(x,order)
    lo=np.zeros((len(x),11))
    rem=MAPPING.sum(0).copy()
    oracle=np.zeros(len(x),int)
    for t,j in enumerate(order,1):
        inc=x[:,j,None]*MAPPING[j]
        inc[:,1]=x[:,j]>0
        lo+=inc
        rem-=MAPPING[j]
        hit=(lo>=CUT).any(1)|(lo+rem*MAXIMA<CUT).all(1)
        oracle[(oracle==0)&hit]=t
    np.testing.assert_array_equal(k,oracle)
    np.testing.assert_array_equal(pred,(lo>=CUT).any(1))


def test_duplicate_invalid_and_wrong_id(example):
    x,p=example
    s=p.start()
    q=s.next_item()
    for val in (1.5,5,-1):
        with pytest.raises(ValueError):
            s.observe(q,np.array([val]))
    s.observe(q,np.array([2]))
    with pytest.raises(ValueError):
        s.observe(q,np.array([2]))
    assert s.k==1
    sess=load_session()
    with pytest.raises(ValueError):
        sess.submit(sess.next_item()%90+1,1)


@pytest.mark.parametrize("target,challenger",[("primary",False),("strict",False),("primary",True)])
def test_stream_matches_batch_and_enforces_stop(target,challenger):
    sess=load_session(target,challenger)
    rng=np.random.default_rng(620)
    x=rng.binomial(3,.21,(5,90))
    policy=sess.state.policy
    traces=collect(policy,x)
    selected=replay(probabilities(traces,sess.cal,sess.learned),sess.gate)
    for i,row in enumerate(x):
        s=Session(policy,sess.cal,sess.gate,sess.learned)
        while (q:=s.next_item()) is not None:
            assert q==traces[4][i,s.state.k]+1
            s.submit(q,int(row[q-1]))
        assert s.result=={"asked":int(selected[1][i]),"r0_prediction":int(selected[0][i])}
        with pytest.raises(ValueError):
            s.submit(1,0)


def test_final_judgement_only_applies_at_cap():
    p=np.full((2,len(STEPS)),.45)
    p[0,0]=.88
    g=dict(first=2,cap=32,low=.02,high=.85,judge=.35)
    pred,n=replay(p,g)
    assert pred.tolist()==[True,True] and n.tolist()==[2,32]
    pred,n=replay(p,dict(g,judge=.50))
    assert pred.tolist()==[True,False] and n.tolist()==[2,32]

