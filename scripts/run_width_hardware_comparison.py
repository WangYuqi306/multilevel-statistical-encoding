"""Frozen MQ02 experiment orchestration. No cloud access without explicit authorization."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tqeb.hardware_checkpoint import read, write, append, locked, digest

ORDERS = [['1q20p','2q5p','3q3p','5qbinary'],['5qbinary','3q3p','2q5p','1q20p'],['2q5p','5qbinary','1q20p','3q3p']]
CAL = dict(zip(ORDERS[0], [60,30,27,30]))
PROTOCOL = dict(id='day3c2b-mq02-v1', base_commit='a6dc2a0', processor='MQ02', condition='post-encoding', positions=3, labels=20, cal_shots=2000, test_shots=[100,500,1000,2000], orders=ORDERS, primary_decoder='HC', reference_decoders=['EC','Fixed'], primary_metric='all_position_recovery', threshold=.95, pilot_round=1, include_pilot_if_protocol_unchanged=True, require_integrity_audit=True, performance_based_exclusion=False, automatic_retry=False, calibration_reuse='within_block_only', test_sampling='independent', config_sha256='587b9b64c3621faeb2e7bd85babc39a203bb591d08130cdd6be6a0cafc095ae4', diagnostic_sha256='3ecb72990285a5709fef1206b645f621d1299a31e2e20a2819251b3611e271c1')
FILES = ['block_manifest.json','software.json','hardware_tasks.jsonl','run.json','summary.csv']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def plan(p):
    require(p==PROTOCOL,'Frozen protocol mismatch')
    return [dict(round=i+1,block=i,scheme=s,path=f'blocks/round_{i+1:02d}/{s}',circuits=CAL[s]+80,shots=CAL[s]*2000+72000) for i,order in enumerate(p['orders']) for s in order]

def csv_write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def command(r,out,mapping,config,mode,resume=False):
    cmd=[sys.executable,str(ROOT/'benchmark_width_hardware.py'),'--scheme',r['scheme'],'--block',str(r['block']),'--output',str(out/r['path']),'--mapping',str(mapping),'--width-config',str(config),mode]
    return cmd+(['--resume'] if resume else [])

def invoke(*args,**kwargs): subprocess.run(command(*args,**kwargs),cwd=ROOT,check=True)

def task_ids(folder):
    path=folder/'hardware_tasks.jsonl'
    if not path.exists(): return []
    return [e['task_id'] for e in map(json.loads,path.read_text(encoding='utf-8').splitlines()) if e['event']=='submitted']

def global_ids(out,rows):
    ids=[t for r in rows for t in task_ids(out/r['path'])]
    require(all(isinstance(t,str) and t for t in ids) and len(ids)==len(set(ids)),'Duplicate or invalid global task ID')
    return ids

def hashes(folder): return {f:sha(folder/f) for f in FILES}

def verify_receipt(folder,receipt):
    require(hashes(folder)==receipt,'Completed block file changed')

def inspect_block(out,r,mapping,config,receipts):
    folder=out/r['path']; key=r['path']
    if key in receipts: verify_receipt(folder,receipts[key])
    if not (folder/'block_manifest.json').exists():
        require(not folder.exists() or not any(folder.iterdir()),'Unrecognized partial block')
        return False
    # Replay before calling the single-block audit (which regenerates outputs).
    from benchmark_width_hardware import prepare_block, normalize, summarize
    from tqeb.hardware_checkpoint import replay
    m,_=prepare_block(r['scheme'],r['block'],mapping,config)
    require(read(folder/'block_manifest.json')==m,'Block manifest mismatch')
    records,ambiguous=replay(folder/'hardware_tasks.jsonl',m['plan'],normalize)
    require(not ambiguous,'Ambiguous task; manual reconciliation required')
    if len(records)!=r['circuits']:
        require(key not in receipts and not (folder/'run.json').exists(),'Unexpected incomplete block')
        return False
    require(sum(x['shots'] for x in m['plan'])==r['shots'],'Block budget mismatch')
    if (folder/'run.json').exists():
        require(digest(read(folder/'run.json'))==digest(summarize(m,records)),'Existing run differs from raw data')
    if key not in receipts:
        invoke(r,out,mapping,config,'--audit-only')
    a=read(folder/'audit_summary.json')
    require(a['passed'] and a['complete'] and a['completed']==r['circuits'] and a['valid_circuit_shots']==r['shots'],'Block audit failed')
    if key in receipts: verify_receipt(folder,receipts[key])
    return True

def scan(out,rows,mapping,config,receipts):
    global_ids(out,rows)
    completed=[]
    for r in rows:
        if len(completed)!=rows.index(r):
            require(not (out/r['path']/'block_manifest.json').exists(), 'Out-of-order started block')
        if inspect_block(out,r,mapping,config,receipts):
            require(len(completed)==rows.index(r),'Out-of-order completed block')
            completed.append(r); receipts[r['path']]=hashes(out/r['path'])
    write(out/'experiment_checkpoint.json',receipts)
    report=dict(completed=len(completed),expected=12,complete=len(completed)==12,pilot_complete=len(completed)>=4,valid_circuit_shots=sum(r['shots'] for r in completed),valid_circuits=sum(r['circuits'] for r in completed),unique_submitted_tasks=len(global_ids(out,rows)))
    write(out/'audit_summary.json',report)
    csv_write(out/'resource_summary.csv',completed,list(rows[0]))
    summaries=[]
    for r in completed:
        with (out/r['path']/'summary.csv').open(newline='',encoding='utf-8') as f:
            summaries.extend(dict(round=r['round'],block=r['block'],**x) for x in csv.DictReader(f))
    csv_write(out/'block_summary.csv',summaries,['round','block','scheme','test_shots','decoder','all_position_recovery','codeword_recovery','per_qubit_accuracy','n_trials'])
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=ROOT/'configs/encoding_width/width_hardware_protocol_mq02.json'); p.add_argument('--mapping',type=Path,default=ROOT/'results/width/day3c1_mq02/validated_mapping.json'); p.add_argument('--width-config',type=Path,default=ROOT/'configs/encoding_width/prespecified_post_encoding_parameters.json'); p.add_argument('--output',type=Path,required=True)
    g=p.add_mutually_exclusive_group(); [g.add_argument('--'+x,action='store_true') for x in ['dry-run','pilot','resume','audit-only','status']]; p.add_argument('--execute',action='store_true'); a=p.parse_args(argv)
    require(a.execute==(a.pilot or a.resume),'--execute required exactly for pilot/resume')
    rows=plan(read(a.protocol)); out=a.output.resolve(); mapping=a.mapping.resolve(); config=a.width_config.resolve()
    manifest=dict(protocol=PROTOCOL,plan=rows,mapping_sha256=sha(mapping),config_sha256=sha(config),driver_sha256=sha(Path(__file__)),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'benchmark_width_hardware.py',ROOT/'benchmark_width.py',*sorted((ROOT/'src/tqeb').rglob('*.py')),ROOT/'scripts/verify_width_hardware_mapping.py']})
    require(manifest['config_sha256']==PROTOCOL['config_sha256'],'Config changed')
    with locked(out):
        mp=out/'experiment_manifest.json'
        if mp.exists(): require(read(mp)==manifest,'Experiment manifest mismatch')
        else:
            require(not(a.resume or a.audit_only or a.status) and all(x.name=='.execution.lock' for x in out.iterdir()),'Expected fresh experiment directory')
            for r in rows: invoke(r,out,mapping,config,'--dry-run')
            write(mp,manifest); csv_write(out/'block_plan.csv',rows,list(rows[0]))
        cp=out/'experiment_checkpoint.json'; receipts=read(cp) if cp.exists() else {}
        require(set(receipts)<= {r['path'] for r in rows},'Unknown receipt')
        if a.status:
            print(read(out/'audit_summary.json') if (out/'audit_summary.json').exists() else {'completed':0}); return 0
        report=scan(out,rows,mapping,config,receipts)
        if a.pilot or a.resume:
            gate=out/'pilot_acceptance.json'
            if a.resume:
                require(report['pilot_complete'] and gate.exists() and read(gate)==dict(manifest_sha256=digest(manifest),receipts={r['path']:receipts[r['path']] for r in rows[:4]}),'Pilot requires independent audit before resume')
            else: require(report['completed']<=4,'Pilot already superseded')
            for r in rows[:4] if a.pilot else rows:
                if r['path'] in receipts: continue
                folder=out/r['path']; global_ids(out,rows)
                append(out/'execution_log.jsonl',dict(event='block_start',path=r['path'],timestamp=datetime.now(timezone.utc).isoformat()))
                invoke(r,out,mapping,config,'--execute',resume=(folder/'block_manifest.json').exists())
                report=scan(out,rows,mapping,config,receipts)
                append(out/'execution_log.jsonl',dict(event='block_complete',path=r['path'],timestamp=datetime.now(timezone.utc).isoformat()))
        elif a.audit_only and report['pilot_complete']:
            write(out/'pilot_acceptance.json',dict(manifest_sha256=digest(manifest),receipts={r['path']:receipts[r['path']] for r in rows[:4]}))
        print(json.dumps(report,indent=2)); return 0

if __name__=='__main__': raise SystemExit(main())
