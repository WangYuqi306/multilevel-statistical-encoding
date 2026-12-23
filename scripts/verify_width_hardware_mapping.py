"""MQ02 preflight: offline plan, explicit execution, conservative resume, audit."""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tqeb.width_mapping import diagnostic_plan, build_nested_mappings, build_circuit, analyze, marginals


def now(): return datetime.now(timezone.utc).isoformat()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)
def append(p,obj):
    with p.open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def table(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def manifest(layout):
    paths=['src/tqeb/width_mapping.py','scripts/verify_width_hardware_mapping.py','src/tqeb/backends/lqcloud.py']
    return dict(protocol='day3c1b-v1',backend='lqcloud_mq02',processor='MQ02',capacity=24,reference_layout=layout,mappings=build_nested_mappings(layout),shots=500,thresholds={'zero_max':.2,'one_min':.8,'walk_target_min':.8,'walk_other_max':.2},counts_source='lqcloud_sdk_counts_unverified',source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},plan=diagnostic_plan(layout))


def replay(out,m):
    """Raw durable journal is authoritative; never retry an ambiguous attempt."""
    from tqeb.backends.lqcloud import LQCloudSampler
    plan={r['id']:r for r in m['plan']}; events={}; records={}; task_ids=set()
    path=out/'hardware_tasks.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            e=json.loads(line); ident=e['id']
            if ident not in plan: raise ValueError('Unexpected circuit ID')
            events.setdefault(ident,[]).append(e)
    for ident,es in events.items():
        r=plan[ident]; kinds=[e['event'] for e in es]
        if kinds!=['intent','submitted','result']: continue
        _,s,t=es
        if not s.get('task_id') or s['task_id']!=t.get('task_id') or s['task_id'] in task_ids: raise ValueError('Missing, inconsistent or duplicate task ID')
        task_ids.add(s['task_id'])
        for e in (s,t):
            if e['layout']!=r['layout'] or e['requested_shots']!=500 or e['reverse_counts'] is not True or e['circuit_index']!=0: raise ValueError('SDK event mismatch')
        sampler=LQCloudSampler(None,layout=r['layout'],reverse_counts=True,strict_counts=True)
        counts=sampler._clean(t['sdk_counts'],n_qubits=len(r['layout']),shots=500)
        if counts!=t['logical_counts']: raise ValueError('Raw/normalized counts mismatch')
        marginals(counts,len(r['layout']),500); records[ident]=counts
    return records,sorted(set(events)-set(records))


def audit(out,m):
    frozen=out/'validated_mapping.json'
    if frozen.exists(): frozen.unlink()
    records,ambiguous=replay(out,m)
    write(out/'raw_counts.json',records)
    write(out/'checkpoint.json',{'completed':sorted(records),'ambiguous':ambiguous})
    report=dict(expected=41,completed=len(records),ambiguous=ambiguous,complete=len(records)==41 and not ambiguous,passed=False)
    if report['complete']:
        summary,readout,matrices=analyze(m['plan'],records)
        table(out/'diagnostic_summary.csv',summary); table(out/'qubit_readout_summary.csv',readout)
        for w,rows in matrices.items(): table(out/f'response_matrix_{w}q.csv',rows)
        report['failed_diagnostics']=[r['id'] for r in summary if not r['passed']]; report['passed']=not report['failed_diagnostics']
    write(out/'audit_summary.json',report)
    if report['passed']:
        write(frozen,dict(processor=m['processor'],backend=m['backend'],reference_layout=m['reference_layout'],mappings=m['mappings'],protocol_sha256=digest(m),raw_counts_sha256=digest(records),journal_sha256=hashlib.sha256((out/'hardware_tasks.jsonl').read_bytes()).hexdigest(),validated_at=now(),scope='Logical readout diagnostic only; server physical compilation unverified'))
    print(json.dumps(report,indent=2)); return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--backend',choices=['lqcloud_mq02'],default='lqcloud_mq02'); p.add_argument('--processor',choices=['MQ02'],default='MQ02'); p.add_argument('--reference-layout',default=','.join(map(str,range(15)))); p.add_argument('--shots',type=int,choices=[500],default=500); p.add_argument('--output',type=Path,required=True); p.add_argument('--timeout',type=int,default=1800)
    mode=p.add_mutually_exclusive_group(); mode.add_argument('--dry-run',action='store_true'); mode.add_argument('--execute',action='store_true'); mode.add_argument('--audit-only',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args(argv)
    if a.resume and not a.execute: p.error('--resume requires --execute')
    m=manifest([int(x) for x in a.reference_layout.split(',')]); out=a.output
    print(json.dumps({'circuits':len(m['plan']),'circuit_shots':20500,'mappings':m['mappings']},indent=2))
    if not (a.execute or a.audit_only):
        for r in m['plan']: build_circuit(r)
        print('Offline circuit construction complete; no cloud calls.'); return 0
    # Exclusive lock; after a crash inspect journal before manually removing stale lock.
    out.mkdir(parents=True,exist_ok=True); lock=out/'.execution.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    try:
        mp=out/'diagnostic_manifest.json'
        if mp.exists():
            if read(mp)!=m: raise ValueError('Manifest mismatch')
            if not (a.resume or a.audit_only): raise ValueError('Existing run: use --resume or --audit-only')
        else:
            if a.resume or a.audit_only or any(x!=lock for x in out.iterdir()): raise ValueError('Expected fresh output directory')
            write(mp,m); write(out/'diagnostic_plan.json',m['plan']); write(out/'software.json',{'qiskit':version('qiskit'),'lqcloud':version('lqcloud'),'python':sys.version})
        if a.audit_only: return 0 if audit(out,m)['passed'] else 1
        if read(out/'software.json')!={'qiskit':version('qiskit'),'lqcloud':version('lqcloud'),'python':sys.version}: raise ValueError('Software changed')
        records,ambiguous=replay(out,m)
        if ambiguous: raise RuntimeError(f'Ambiguous attempts; inspect provider before any retry: {ambiguous}')
        from tqeb.backends.lqcloud import make_lqcloud_backend
        samplers={}
        for r in m['plan']:
            ident=r['id']; w=r['width']
            if ident in records: continue
            if w not in samplers:
                samplers[w],_=make_lqcloud_backend(a.backend,shots=500,timeout=a.timeout,n_qubits=len(r['layout']),layout=r['layout'],batch=False,strict_counts=True)
            sampler=samplers[w]; circuit=build_circuit(r)
            def log(e): append(out/'hardware_tasks.jsonl',dict(e,id=ident,timestamp=now()))
            sampler.on_raw_result=log
            log({'event':'intent','expected':r['expected']})
            sampler.run([circuit],shots=500)
            records,ambiguous=replay(out,m)
            if ambiguous or ident not in records: raise RuntimeError('Incomplete task journal')
            write(out/'checkpoint.json',{'completed':sorted(records),'ambiguous':[]})
            print(f'{len(records)}/41 {ident}',flush=True)
        return 0 if audit(out,m)['passed'] else 1
    finally: lock.unlink()

if __name__=='__main__': raise SystemExit(main())
