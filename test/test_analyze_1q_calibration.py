import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_1q_calibration as m


def test_ties_and_reordered_labels():
    assert m.decision_labels([6,4,4],10,10).tolist()==[1]*5+[0]*6


def test_duplicate_reference():
    assert np.all(m.decision_labels([3,3],10,10)==0)


def test_exact_matches_previous():
    p=[.8,.1,.4,.6]; n=100
    pmf=binom.pmf(np.arange(n+1)[None,:],n,np.array(p)[:,None])
    assert np.allclose(m.exact_matrix(pmf,m.decision_labels(p,n),4),m.base.confusion(p,n),atol=1e-12)


def test_endpoints():
    p=np.array([0.,1.]); n=10
    pmf=binom.pmf(np.arange(n+1)[None,:],n,p[:,None])
    assert np.array_equal(m.exact_matrix(pmf,m.decision_labels([0,10],n,10),2),np.eye(2))


def test_reproducible(tmp_path):
    source=Path(__file__).resolve().parents[1]/'results/width/1q_geometry/centroids.csv'
    if not source.exists(): pytest.skip('local geometry output required')
    a=m.analyze(source,tmp_path/'a',(10,),20,4,7)
    b=m.analyze(source,tmp_path/'b',(10,),20,4,7)
    assert a==b
    assert len(a)==6
    assert all(0<=r['hc_all3_independent_cal']<=1 for r in a)
