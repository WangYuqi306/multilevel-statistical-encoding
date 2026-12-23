import importlib.util
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('width_batch',ROOT/'scripts/run_width_comparison.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def protocol(): return m.read(ROOT/'configs/encoding_width/width_comparison_protocol.json')

def test_plan_and_budget():
    p=protocol(); plan=m.build_block_plan(p)
    assert plan==m.build_block_plan(p)
    assert len({b['block_id'] for b in plan})==80
    assert m.estimate_resources(plan,p)==dict(blocks=80,groups=320,jobs=400,calibration_circuits=2940,test_circuits=6400,circuit_shots=11640000)
    assert m.estimate_resources([b for b in plan if b['index']==0],p)['circuit_shots']==1164000

def test_commands():
    p=protocol()
    for b in m.build_block_plan(p):
        cmd=m.build_command(b,p,Path('output'))
        assert ('--width-config' in cmd)==(b['condition']=='post-encoding')
        assert cmd[cmd.index('--test-shots')+1:cmd.index('--trials')]==['100','500','1000','2000']

def test_counts():
    m.check_counts({'000':100},3,100)
    for counts in ({},{'00':100},{'002':100},{'000':99},{'000':True},{'000':101,'001':-1}):
        with pytest.raises(ValueError): m.check_counts(counts,3,100)

def test_frozen_config():
    m.load_protocol(ROOT/'configs/encoding_width/width_comparison_protocol.json')
