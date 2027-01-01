import copy
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_width_hardware_comparison as b

def test_plan():
    rows=b.plan(b.PROTOCOL)
    assert len(rows)==12 and len({r['path'] for r in rows})==12
    assert sum(r['circuits'] for r in rows)==1401
    assert sum(r['shots'] for r in rows)==1746000
    assert sum(r['shots'] for r in rows[:4])==582000
    assert [r['scheme'] for r in rows]==sum(b.ORDERS,[])

def test_protocol():
    p=copy.deepcopy(b.PROTOCOL); p['threshold']=.9
    with pytest.raises(ValueError): b.plan(p)

def test_command(tmp_path):
    r=b.plan(b.PROTOCOL)[0]
    assert '--execute' not in b.command(r,tmp_path,tmp_path,tmp_path,'--dry-run')
    assert b.command(r,tmp_path,tmp_path,tmp_path,'--execute',True)[-1]=='--resume'

def test_global_duplicate(tmp_path):
    rows=b.plan(b.PROTOCOL)
    for r in rows[:2]:
        f=tmp_path/r['path']; f.mkdir(parents=True)
        (f/'hardware_tasks.jsonl').write_text(json.dumps(dict(event='submitted',task_id='same'))+'\n')
    with pytest.raises(ValueError,match='Duplicate'): b.global_ids(tmp_path,rows)

def test_receipt(tmp_path):
    for f in b.FILES: (tmp_path/f).write_text(f)
    h=b.hashes(tmp_path); b.verify_receipt(tmp_path,h)
    (tmp_path/'run.json').write_text('changed')
    with pytest.raises(ValueError): b.verify_receipt(tmp_path,h)

def test_no_implicit_execute(tmp_path):
    with pytest.raises(ValueError,match='execute'): b.main(['--output',str(tmp_path),'--pilot'])

def test_lock(tmp_path):
    with b.locked(tmp_path):
        with pytest.raises(FileExistsError):
            with b.locked(tmp_path): pass

def test_pilot_gate_and_resume(tmp_path,monkeypatch):
    rows=b.plan(b.PROTOCOL); out=tmp_path/'out'; mapping=tmp_path/'mapping'; config=tmp_path/'config'; mapping.write_text('m'); config.write_text('c')
    protocol=tmp_path/'protocol'; protocol.write_text(json.dumps(b.PROTOCOL))
    real_sha=b.sha
    monkeypatch.setattr(b,'sha',lambda p: b.PROTOCOL['config_sha256'] if p==config else real_sha(p))
    # Mock only the hardware/block boundary; exercise actual orchestration and receipts.
    monkeypatch.setattr(b,'inspect_block',lambda out,r,m,c,receipts: (out/r['path']/'run.json').exists())
    calls=[]
    def invoke(r,out,m,c,mode,resume=False):
        if mode=='--execute':
            calls.append(r['path']); f=out/r['path']; f.mkdir(parents=True)
            for name in b.FILES: (f/name).write_text('')
            (f/'summary.csv').write_text('scheme,test_shots,decoder,all_position_recovery,codeword_recovery,per_qubit_accuracy,n_trials\n')
    monkeypatch.setattr(b,'invoke',invoke)
    args=['--output',str(out),'--mapping',str(mapping),'--width-config',str(config),'--protocol',str(protocol)]
    assert b.main(args+['--dry-run'])==0
    assert b.main(args+['--pilot','--execute'])==0
    assert calls==[r['path'] for r in rows[:4]]
    with pytest.raises(ValueError,match='Pilot requires'): b.main(args+['--resume','--execute'])
    assert b.main(args+['--audit-only'])==0
    assert b.main(args+['--resume','--execute'])==0
    assert calls==[r['path'] for r in rows]
    assert b.main(args+['--resume','--execute'])==0
    assert len(calls)==12
