import sys
from pathlib import Path
import pytest
from tqeb.width_mapping import *


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import verify_width_hardware_mapping as driver


def test_layouts():
    m=build_nested_mappings(range(15)); assert m['1']==[0,5,10]; assert m['2']==[0,1,5,6,10,11]; assert m['3']==[0,1,2,5,6,7,10,11,12]; assert m['5']==list(range(15))
    layout=list(range(23,8,-1)); validate_nested_mappings(layout,build_nested_mappings(layout))

@pytest.mark.parametrize('layout',[[0]*15,list(range(14)),list(range(14))+[24],list(range(14))+[True]])
def test_invalid(layout):
    with pytest.raises(ValueError): validate_reference_mapping(layout)


def test_plan_and_analysis():
    p=diagnostic_plan(range(15)); assert len(p)==41
    records={r['id']:{r['expected']:500} for r in p}; s,readout,m=analyze(p,records)
    assert all(r['passed'] for r in s); assert len(readout)==sum(n*(n+2) for n in (3,6,9,15)); assert m[3][0]['X0']==1
    records['1q_walk_00']={'100':500}; assert not all(r['passed'] for r in analyze(p,records)[0])
    records['1q_walk_00']={'100':499}
    with pytest.raises(ValueError): analyze(p,records)

@pytest.mark.parametrize('raw',['100','10000000000'])
def test_sdk_counts(raw):
    pytest.importorskip("qiskit_aer")
    from tqeb.backends.lqcloud import LQCloudSampler, to_lqcloud_circuit
    s=LQCloudSampler(None,layout=[0,5,10],reverse_counts=True,strict_counts=True)
    assert s._clean({raw:500},3,500)=={'001':500}


def test_nonmonotonic_sdk_counts():
    pytest.importorskip("qiskit_aer")
    from tqeb.backends.lqcloud import LQCloudSampler, to_lqcloud_circuit
    s=LQCloudSampler(None,layout=[10,0,5],reverse_counts=True,strict_counts=True)
    assert s._clean({'001':500},3,500)=={'001':500}
    with pytest.raises(ValueError): s._clean({'001':499},3,500)


def test_circuit_conversion():
    pytest.importorskip("qiskit_aer")
    from tqeb.backends.lqcloud import LQCloudSampler, to_lqcloud_circuit
    pytest.importorskip('qiskit')
    class Fake:
        def __init__(self,n,c): self.n=n; self.c=c; self.ops=[]
        def x(self,q): self.ops.append(('x',q))
        def barrier(self): self.ops.append(('barrier',))
        def measure(self,q,c): self.ops.append(('measure',q,c))
    for r in diagnostic_plan(range(15)):
        c=build_circuit(r); f=to_lqcloud_circuit(c,Fake,r['layout']); assert f.n==max(r['layout'])+1; assert f.c==len(r['layout'])
        assert [op for op in f.ops if op[0]=='measure']==[('measure',q,i) for i,q in enumerate(r['layout'])]
        expected=r['layout'] if r['kind']=='one' else [] if r['target'] is None else [r['layout'][r['target']]]
        assert [op[1] for op in f.ops if op[0]=='x']==expected


def test_journal_resume(tmp_path):
    pytest.importorskip("qiskit_aer")
    from tqeb.backends.lqcloud import LQCloudSampler, to_lqcloud_circuit
    m={'plan':diagnostic_plan(range(15))}; r=m['plan'][0]; p=tmp_path/'hardware_tasks.jsonl'; ident=r['id']
    driver.append(p,{'id':ident,'event':'intent'}); assert driver.replay(tmp_path,m)==({},[ident])
    base=dict(id=ident,task_id='task1',layout=r['layout'],requested_shots=500,reverse_counts=True,circuit_index=0)
    driver.append(p,dict(base,event='submitted')); assert driver.replay(tmp_path,m)==({},[ident])
    driver.append(p,dict(base,event='result',sdk_counts={'000':500},logical_counts={'000':500})); assert driver.replay(tmp_path,m)==({ident:{'000':500}},[])
