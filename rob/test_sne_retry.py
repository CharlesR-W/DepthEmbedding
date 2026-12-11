"""SEA dual gradients, package parity, replay and genuinely held-out rows."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rob.affinity import rows
from rob.sne_retry import RetryFailure, _cost, _evaluate, solve_site


@pytest.fixture
def cloud():
    rng = np.random.default_rng(41)
    features = rng.normal(size=(78,13))
    features /= np.linalg.norm(features,axis=1,keepdims=True)
    return features[:64]@features[:64].T,features[64:]@features[:64].T


def test_full_dual_gradient_and_hessian(cloud):
    c,_=cloud
    cost=torch.tensor(_cost(c)[0],dtype=torch.float64)
    rng=np.random.default_rng(234)
    h=np.log(15.)
    a=torch.tensor(rng.normal(size=len(c))*.1+h,dtype=torch.float64)
    e=torch.tensor(1+rng.random(size=len(c)),dtype=torch.float64)
    v=torch.tensor(rng.normal(size=(2,len(c))),dtype=torch.float64)
    f,g,_,(aa,ab,bb)=_evaluate(cost,h,a,e,True)
    hv=torch.stack((aa.sum(1)*v[0]+ab.sum(1)*v[1]+aa@v[0]+ab@v[1],
                    ab.sum(1)*v[0]+bb.sum(1)*v[1]+ab@v[0]+bb@v[1]))
    eps=1e-5
    fp,gp,_=_evaluate(cost,h,a+eps*v[0],e+eps*v[1])
    fm,gm,_=_evaluate(cost,h,a-eps*v[0],e-eps*v[1])
    np.testing.assert_allclose((fp-fm)/(2*eps),(g*v).sum(),rtol=1e-7,atol=1e-7)
    np.testing.assert_allclose((gp-gm)/(2*eps),hv,rtol=1e-6,atol=1e-7)


def test_cold_and_ea_warm_agree_on_primal_and_disjoint_rows(cloud):
    c,x=cloud
    solved=[solve_site(c,15,method=method,cross=x) for method in ("dual64","ea-dual64")]
    for P,k,d in solved:
        assert d["passed"] and d["potential_dtype"]==d["bandwidth_dtype"]=="torch.float64"
        assert d["complementarity"] < 2e-4 and d["replay_l1_max"] < 2e-3
        assert d["oos"]["active_entropy_error"] < 5e-4
        np.testing.assert_allclose(P.sum(1),1,atol=1e-10)
        np.testing.assert_allclose(P,P.T,atol=1e-11)
        np.testing.assert_allclose(np.diag(P),0,atol=1e-14)
        np.testing.assert_allclose(k["oos_rows"],rows(x,k),atol=1e-10)
        json.dumps(d,allow_nan=False)
    np.testing.assert_allclose(solved[0][0],solved[1][0],atol=1e-6)
    np.testing.assert_allclose(solved[0][1]["oos_rows"],solved[1][1]["oos_rows"],atol=1e-6)


@pytest.mark.parametrize(("method","module"),[("authors64","snekhorn.affinities"),("torchdr64","torchdr")])
def test_package_normalization_and_dtype(cloud,method,module):
    pytest.importorskip(module)
    c,x=cloud
    P,_,checks=solve_site(c,15,method=method,cross=x[:2])
    baseline,_,_=solve_site(c,15,method="dual64")
    assert checks["input_dtype"]==checks["probability_dtype"]=="torch.float64"
    np.testing.assert_allclose(P,baseline,atol=1e-5)


def test_failed_attempt_records_worst_rows(cloud):
    pytest.importorskip("torchdr")
    c,_=cloud
    with pytest.raises(RetryFailure) as err:
        solve_site(c,15,method="torchdr64",max_iter=1)
    d=err.value.diagnostics
    assert not d["passed"] and d["worst_rows"]
    assert d["row_sum_error"]>2e-5
    json.dumps(d,allow_nan=False)


def test_ea_start_matches_existing_ea_kernel_in_original_cost_units(cloud):
    from xp.dm import ea_kernel
    from rob.sne_retry import _ea_start
    cos,_=cloud
    ref=ea_kernel(cos,15)
    d,scale,offset=_cost(cos)
    h=np.log(15)
    a,e=_ea_start(torch.tensor(d,dtype=torch.float64),h)
    mu=(a-h*e).numpy();width=e.numpy()
    # D=scale*(1-cos)+offset. The width and log normalizer here match
    # xp.dm's single-row conditional before symmetrization and Sinkhorn.
    expected=scale/ref["beta"]
    np.testing.assert_allclose(width,expected,rtol=2e-10)
    np.testing.assert_allclose(mu,scale*ref["dmin"]+offset-expected*ref["logz"],rtol=2e-10)
    fitted=(mu[:,None]-d)/width[:,None]
    distances=1-cos
    np.fill_diagonal(distances,np.inf)
    original=-ref["beta"][:,None]*(distances-ref["dmin"][:,None])-ref["logz"][:,None]
    np.testing.assert_allclose(np.exp(fitted),np.exp(original),atol=1e-10)


def test_rejects_a_different_feasible_matrix_with_same_entropy(cloud,monkeypatch):
    import rob.sne_retry as sea
    c,_=cloud
    original=sea._direct
    def wrongly_paired(*args,**kwargs):
        P,mu,e,info=original(*args,**kwargs)
        order=np.arange(len(c))[::-1]
        return P[np.ix_(order,order)],mu,e,info
    monkeypatch.setattr(sea,"_direct",wrongly_paired)
    with pytest.raises(RetryFailure) as err:
        solve_site(c,15,method="dual64")
    checks=err.value.diagnostics
    assert checks["row_sum_error"]<2e-5 and checks["worst_rows"]
    assert checks["passed"] is False
    assert checks["stationarity_row_l1"]>2e-3
