"""Durable single-circuit journal; no automatic retries of ambiguous tasks."""
import json
import os
import hashlib
from datetime import datetime, timezone
from contextlib import contextmanager


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def append(path,obj):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())


@contextmanager
def locked(folder):
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.execution.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    try: yield
    finally: lock.unlink()


def replay(path,plan,normalize):
    expected={r['id']:r for r in plan}; events={}; results={}; tasks=set()
    if len(expected)!=len(plan): raise ValueError('Duplicate plan ID')
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            e=json.loads(line); ident=e['id']
            if ident not in expected: raise ValueError('Unknown circuit ID')
            events.setdefault(ident,[]).append(e)
    for ident,es in events.items():
        r=expected[ident]
        if [e['event'] for e in es]!=['intent','submitted','result']: continue
        i,s,t=es
        if i.get('plan_sha256')!=digest(r): raise ValueError('Intent mismatch')
        task=s.get('task_id')
        if not task or task!=t.get('task_id') or task in tasks: raise ValueError('Invalid task ID')
        tasks.add(task)
        for e in (s,t):
            if e['layout']!=r['layout'] or e['requested_shots']!=r['shots'] or e['reverse_counts'] is not True or e['circuit_index']!=0: raise ValueError('SDK event mismatch')
        counts=normalize(t['sdk_counts'],r)
        if counts!=t['logical_counts']: raise ValueError('Normalized counts mismatch')
        results[ident]=counts
    return results,sorted(set(events)-set(results))


def collect(folder,plan,circuits,sampler,normalize):
    journal=folder/'hardware_tasks.jsonl'
    records,ambiguous=replay(journal,plan,normalize)
    if ambiguous: raise RuntimeError(f'Ambiguous tasks: {ambiguous}; do not retry automatically')
    for r,circuit in zip(plan,circuits,strict=True):
        ident=r['id']
        if ident in records: continue
        def log(e):
            append(journal,dict(e,id=ident,timestamp=datetime.now(timezone.utc).isoformat()))
        sampler.on_raw_result=log
        log({'event':'intent','plan_sha256':digest(r)})
        sampler.run([circuit],shots=r['shots'])
        records,ambiguous=replay(journal,plan,normalize)
        if ambiguous or ident not in records: raise RuntimeError('Incomplete journal; inspect provider')
        write(folder/'checkpoint.json',{'completed':sorted(records),'ambiguous':[]})
        print(f'{len(records)}/{len(plan)} {ident}',flush=True)
    return records
