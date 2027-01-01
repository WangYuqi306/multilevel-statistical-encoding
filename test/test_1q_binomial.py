import importlib.util
from pathlib import Path
import pytest

pytest.importorskip('scipy')
SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_1q_binomial.py'
spec=importlib.util.spec_from_file_location('day3b1b',SCRIPT)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_binomial_endpoints():
    assert m.binom_interval(100,0,0,0)==1
    assert m.binom_interval(100,0,1,100)==0
    assert m.binom_interval(100,1,100,100)==1
    assert m.binom_interval(100,1,0,99)==0


def test_normalization_and_permutation():
    probs=[.8,.1,.4,.6]
    mat=m.confusion(probs,100)
    assert all(sum(row)==pytest.approx(1,abs=1e-12) for row in mat)
    assert all(0<=v<=1 for row in mat for v in row)
    assert m.decision_intervals(probs,100)[1][0]==0
    assert m.decision_intervals(probs,100)[0][1]==100


def test_integer_boundary_tie_original_index():
    # Midpoint 0.5, n=10 -> x=5 exactly; class index 0 wins.
    assert m.decision_intervals([.6,.4],10)[0][0]==5
    assert m.decision_intervals([.6,.4],10)[1][1]==4


def test_all3_same_label_not_cube_macro():
    mat=[[.8,.2],[.4,.6]]
    scores=m.metrics(mat)
    assert scores['macro_accuracy']==pytest.approx(.7)
    assert scores['all3_accuracy']==pytest.approx((.8**3+.6**3)/2)
    assert scores['all3_accuracy']!=pytest.approx(.7**3)


def test_pair_bayes_error():
    assert m.pairwise_bayes_error([0,1],10,0,1)==0
    assert m.pairwise_bayes_error([.5,.5],10,0,1)==.5
    assert 0<m.pairwise_bayes_error([.3,.4],100,0,1)<.5


def test_n95_easy():
    result=m.n95_search([0,1],'macro_accuracy',max_shots=10)
    assert result['shots']==1


def test_csv_input():
    source=Path(__file__).resolve().parents[1]/'results'/'width'/'day3b1b'/'centroids_reference.csv'
    if source.exists():
        groups=m.load_centroids(source)
        assert len(groups)==6
        assert len(groups['20P','V4-large-q0'][0])==20
