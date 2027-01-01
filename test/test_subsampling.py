import numpy as np
import pytest

from tqeb.subsampling import allocate_shots, generate_subsamples, subsample_counts

COUNTS = {'000': 1200, '001': 500, '010': 200, '011': 100}
SOURCE = 'native_counts'

@pytest.mark.parametrize('n', [1, 100, 500, 1000, 1999, 2000])
def test_conservation(n):
    out = subsample_counts(COUNTS, n, counts_source=SOURCE, seed=42)
    assert sum(out.values()) == n
    assert all(0 < v <= COUNTS[k] for k, v in out.items())


def test_full_budget_copy():
    out = subsample_counts(COUNTS, 2000, counts_source=SOURCE)
    assert out == COUNTS and out is not COUNTS


def test_reproducible_and_order_independent():
    a = subsample_counts(COUNTS, 500, counts_source=SOURCE, seed=42)
    b = subsample_counts(dict(reversed(list(COUNTS.items()))), 500, counts_source=SOURCE, seed=42)
    assert a == b


def test_joint_support():
    out = subsample_counts({'00': 500, '11': 500}, 500, counts_source=SOURCE, seed=42)
    assert set(out) <= {'00', '11'}


@pytest.mark.parametrize('source', ['unknown', 'probability_reconstructed', None])
def test_unverified_rejected(source):
    with pytest.raises(ValueError):
        subsample_counts(COUNTS, 500, counts_source=source)


@pytest.mark.parametrize('source', ['shot_records', 'native_counts', 'probability_exact'])
def test_verified_sources(source):
    assert sum(subsample_counts(COUNTS, 500, counts_source=source).values()) == 500


@pytest.mark.parametrize('counts', [{}, {'0': -1}, {'0': 1.0}, {'0': True}, {'0': 0}, {'0': 1, '11': 2}, {'x': 3}])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        subsample_counts(counts, 1, counts_source=SOURCE)


@pytest.mark.parametrize('n', [0, -1, 2001, 1.5, True])
def test_invalid_budget(n):
    with pytest.raises(ValueError):
        subsample_counts(COUNTS, n, counts_source=SOURCE)


def test_repeats_and_full_budget():
    a = generate_subsamples(COUNTS, [100, 500, 1000, 2000], counts_source=SOURCE)
    assert a == generate_subsamples(COUNTS, [2000, 1000, 500, 100], counts_source=SOURCE)
    assert [len(v) for v in a.values()] == [100, 100, 100, 1]
    assert all(sum(c.values()) == n for n, draws in a.items() for c in draws)
    assert len({tuple(c.items()) for c in a[500]}) > 1


def test_hypergeometric_moments():
    draws = generate_subsamples({'0': 60, '1': 40}, [20], counts_source=SOURCE, repeats=5000, seed=123)[20]
    x = np.array([d.get('0', 0) for d in draws])
    assert abs(x.mean() - 12) < .15
    assert abs(x.var() - 20*.6*.4*80/99) < .3


@pytest.mark.parametrize('n,expected', [(100,[34,33,33]), (500,[167,167,166]), (1000,[334,333,333]), (2000,[667,667,666])])
def test_basis_budget(n, expected):
    assert allocate_shots(n, ['X','Y','Z']) == dict(zip(['X','Y','Z'], expected))


@pytest.mark.parametrize('n,bases', [(2,['X','Y','Z']), (10,[]), (10,['X','X']), (10,'XYZ')])
def test_invalid_basis_budget(n,bases):
    with pytest.raises(ValueError):
        allocate_shots(n,bases)


def test_rng_seed_conflict():
    with pytest.raises(ValueError):
        subsample_counts(COUNTS, 100, counts_source=SOURCE, seed=42, rng=np.random.default_rng(42))
