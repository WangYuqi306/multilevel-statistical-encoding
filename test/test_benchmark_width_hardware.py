import json
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tqeb.hardware_checkpoint import append,collect,replay,digest


def normalize(raw,r):
    assert sum(raw.values())==r['shots']
    return raw


def plan(): return [dict(id='a',layout=[0],shots=100),dict(id='b',layout=[0],shots=500)]


class Fake:
    def __init__(self): self.calls=0
    def run(self,circuits,shots):
        self.calls+=1
        e=dict(task_id=str(shots),layout=[0],requested_shots=shots,reverse_counts=True,circuit_index=0)
        self.on_raw_result(dict(e,event='submitted'))
        self.on_raw_result(dict(e,event='result',sdk_counts={'0':shots},logical_counts={'0':shots}))


def test_resume(tmp_path):
    f=Fake(); p=plan()
    collect(tmp_path,p,[None,None],f,normalize)
    collect(tmp_path,p,[None,None],f,normalize)
    assert f.calls==2


def test_ambiguous(tmp_path):
    p=plan(); append(tmp_path/'hardware_tasks.jsonl',dict(id='a',event='intent',plan_sha256=digest(p[0])))
    f=Fake()
    with pytest.raises(RuntimeError): collect(tmp_path,p,[None,None],f,normalize)
    assert f.calls==0


def test_tamper(tmp_path):
    p=plan(); collect(tmp_path,p,[None,None],Fake(),normalize)
    j=tmp_path/'hardware_tasks.jsonl'; rows=[json.loads(x) for x in j.read_text().splitlines()]; rows[2]['logical_counts']={'1':100}; j.write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(ValueError): replay(j,p,normalize)


@pytest.mark.parametrize('scheme,n,total',[('1q20p',140,192000),('2q5p',110,132000),('3q3p',107,126000),('5qbinary',110,132000)])
def test_block(scheme,n,total):
    pytest.importorskip('qiskit'); pytest.importorskip('qiskit_aer')
    from benchmark_width_hardware import prepare_block,summarize
    mapping=ROOT/'results/width/day3c1_mq02/validated_mapping.json'
    assert mapping.exists(), 'Copy audited Day 3C-1B directory into repository'
    m,cs=prepare_block(scheme,0,mapping,ROOT/'configs/encoding_width/prespecified_post_encoding_parameters.json')
    assert len(cs)==n and sum(r['shots'] for r in m['plan'])==total
    # Deterministic synthetic counts, no cloud. Avoid expensive 15Q statevectors.
    records={r['id']:{'0'*m['active_qubits']:r['shots']} for r in m['plan']}
    result=summarize(m,records)
    assert len(result['summary'])==4 and len(result['test_results'])==80
