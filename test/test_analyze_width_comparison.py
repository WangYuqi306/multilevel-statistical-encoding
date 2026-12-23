import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('width_analysis',Path(__file__).resolve().parents[1]/'scripts/analyze_width_comparison.py')
a=importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
def test_threshold():
    assert a.threshold({100:.95,500:1})==(100,'left_censored')
    assert a.threshold({100:.9,500:.95})==(500,'first_tested_pass')
    assert a.threshold({100:.9,500:.94})==(None,'right_censored')
def test_counts_and_bit_order():
    assert a.p1({'001':3,'100':1},3,4)==[.75,0,.25]
    with pytest.raises(ValueError): a.p1({'001':3},3,4)
    with pytest.raises(ValueError): a.p1({'00x':4},3,4)
def test_decoder_boundaries():
    assert a.fixed(.25,'LMH')=='M'
    assert a.fixed(.75,'LMH')=='M'
    assert a.fixed(.5,'01')=='1'
    assert a.predict(.5,{'A':0,'B':1},'HC')=='A'
def test_bootstrap():
    idx=np.random.default_rng(20260910).integers(0,10,(1000,10))
    assert a.stats(np.ones(10),idx)==dict(mean=1.,sd=0.,ci_low=1.,ci_high=1.,degenerate=True)
    r=a.stats(np.arange(10)/10,idx); assert r['ci_low']<r['mean']<r['ci_high']
    assert a.stats(np.zeros(10),idx)['degenerate']
def test_incomplete_input(tmp_path):
    with pytest.raises(FileNotFoundError): a.load_blocks(tmp_path)
