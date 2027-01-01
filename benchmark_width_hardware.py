"""Day 3C-2A: one frozen MQ02 width block. Offline by default."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
from importlib.metadata import version
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from tqeb.hardware_checkpoint import digest,read,write,locked,replay,collect
from tqeb.width_mapping import build_nested_mappings,diagnostic_plan,analyze,marginals

SCHEMES={'1q20p':1,'2q5p':2,'3q3p':3,'5qbinary':5}
GRID=[100,500,1000,2000]
CONFIG_SHA='587b9b64c3621faeb2e7bd85babc39a203bb591d08130cdd6be6a0cafc095ae4'
DIAG_SHA='3ecb72990285a5709fef1206b645f621d1299a31e2e20a2819251b3611e271c1'


def file_sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok,msg):
    if not ok: raise ValueError(msg)


def normalize(raw,r):
    from tqeb.backends.lqcloud import LQCloudSampler
    n=len(r['layout'])
    counts=LQCloudSampler(None,layout=r['layout'],reverse_counts=True,strict_counts=True)._clean(raw,n_qubits=n,shots=r['shots'])
    marginals(counts,n,r['shots'])
    return counts


def validate_mapping(path):
    f=read(path); d=path.parent; m=read(d/'diagnostic_manifest.json'); raw=read(d/'raw_counts.json')
    require(f['processor']==m['processor']=='MQ02' and f['backend']==m['backend']=='lqcloud_mq02','Wrong processor')
    require(digest(m)==f['protocol_sha256']==DIAG_SHA,'Diagnostic protocol changed')
    require(digest(raw)==f['raw_counts_sha256'] and file_sha(d/'hardware_tasks.jsonl')==f['journal_sha256'],'Diagnostic evidence hash mismatch')
    require(f['reference_layout']==m['reference_layout']==list(range(15)),'Reference layout changed')
    require(f['mappings']==m['mappings']==build_nested_mappings(f['reference_layout']),'Mapping mismatch')
    require(m['plan']==diagnostic_plan(f['reference_layout']),'Diagnostic plan mismatch')
    summary,_,_=analyze(m['plan'],raw)
    require(all(r['passed'] for r in summary),'Diagnostic failed')
    # Replay the original diagnostic journal using its original implementation.
    from scripts.verify_width_hardware_mapping import replay as diagnostic_replay
    records,ambiguous=diagnostic_replay(d,m)
    require(not ambiguous and records==raw,'Diagnostic journal mismatch')
    return f


def prepare_block(scheme,block,mapping,config):
    from benchmark_width import prepare,resource_accounting
    from tqeb.width_config import resolve_layers
    from tqeb.encoding import load_layers,AMINO_ACIDS
    f=validate_mapping(mapping); w=SCHEMES[scheme]; layout=f['mappings'][str(w)]
    require(file_sha(config)==CONFIG_SHA,'Frozen V4 file changed')
    args=SimpleNamespace(scheme=scheme,positions=3,condition='post-encoding',width_config=config,layers=None)
    resolved=resolve_layers(args,w,load_layers)
    s,layers,cal,words,tests=prepare(args,resolved=resolved)
    plan=[]; circuits=[]
    def add(c,ident,shots,**fields):
        require(c.num_qubits==3*w and c.num_clbits==3*w,'Unexpected circuit width')
        plan.append(dict(id=ident,shots=shots,layout=layout,**fields)); circuits.append(c)
    for i,(c,p,q,k) in enumerate(cal): add(c,f'cal_{i:03d}',2000,kind='calibration',position=p,local_qubit=q,state_label=k)
    for shots in GRID:
        for i,c in enumerate(tests): add(c,f'test_{shots}_{i:02d}',shots,kind='test',test_shots=shots,trial=0,amino_acid=AMINO_ACIDS[i],codeword=words[i])
    require(len(cal)==3*w*s.K and len(tests)==20,'Unexpected circuit count')
    resources=resource_accounting(len(cal),20,2000,GRID,1)
    paths=['benchmark_width_hardware.py','benchmark_width.py','src/tqeb/hardware_checkpoint.py','src/tqeb/encoding.py','src/tqeb/decoding.py','src/tqeb/codebooks.py','src/tqeb/width_config.py','src/tqeb/backends/lqcloud.py','src/tqeb/width_mapping.py','scripts/verify_width_hardware_mapping.py']
    meta=dict(format='day3c2a-width-v1',scheme=scheme,block=block,backend=dict(backend='lqcloud_mq02',device='MQ02',simulator=False,layout=layout,qubit_mapping=layout,batch=False,n_qubits=3*w,counts_source='lqcloud_sdk_counts_unverified'),calibration_mode='isolate',binary_reference='5Q+cal' if w==5 else None,positions=3,K=s.K,qubits_per_pos=w,active_qubits=3*w,cal_shots=2000,test_shots=GRID,trials=1,seed=None,layers=layers,post_encoding=resolved[1],layers_note='explicit fixed local rotations',codebook={aa:dict(level_indices=list(s.indices(aa)),probabilities=list(s.probabilities(aa)),circuit_codeword=s.circuit_codeword(aa)) for aa in AMINO_ACIDS},resources=resources,mapping_evidence=f,source_hashes={p:file_sha(ROOT/p) for p in paths},plan=plan)
    return meta,circuits


def summarize(m,records):
    from tqeb.decoding import calibrate_hc,expected_centroids,evaluate_recovery
    from tqeb.encoding import AMINO_ACIDS
    require(set(records)=={r['id'] for r in m['plan']},'Incomplete block')
    cal=[]; tests=[]
    for r in m['plan']:
        counts=records[r['id']]; marginals(counts,m['active_qubits'],r['shots'])
        if r['kind']=='calibration': cal.append({k:r[k] for k in ('position','local_qubit','state_label')}|{'counts':counts})
        else: tests.append({k:r[k] for k in ('test_shots','trial','amino_acid','codeword')}|{'counts':counts})
    w=m['qubits_per_pos']; K=m['K']; words=[m['codebook'][aa]['circuit_codeword'] for aa in AMINO_ACIDS]
    hc=calibrate_hc([(r['position'],r['local_qubit'],r['state_label'],r['counts']) for r in cal],3,2000,K=K,qubits_per_pos=w)
    ec=expected_centroids(m['layers'],3,K=K,qubits_per_pos=w)
    summary=[]
    for shots in GRID:
        group=[(AMINO_ACIDS.index(r['amino_acid']),0,r['counts']) for r in tests if r['test_shots']==shots]
        metrics=evaluate_recovery(group,words,3,hc,ec,K=K,qubits_per_pos=w)
        require(metrics['n_trials']==20 and metrics['n_skipped']==0,'Invalid recovery coverage')
        summary.append(dict(test_shots=shots,metrics=metrics))
    return {**m,'calibration':cal,'test_results':tests,'hc_centroids':hc,'ec_centroids':ec,'summary':summary}


def audit(out,m):
    for name in ('run.json','summary.csv'):
        (out/name).unlink(missing_ok=True)
    records,ambiguous=replay(out/'hardware_tasks.jsonl',m['plan'],normalize)
    complete=len(records)==len(m['plan']) and not ambiguous
    write(out/'checkpoint.json',dict(completed=sorted(records),ambiguous=ambiguous))
    report=dict(expected=len(m['plan']),completed=len(records),ambiguous=ambiguous,complete=complete,passed=False,valid_circuit_shots=sum(r['shots'] for r in m['plan'] if r['id'] in records))
    write(out/'audit_summary.json',report)
    if complete:
        run=summarize(m,records); write(out/'run.json',run)
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            fields=['scheme','test_shots','decoder','all_position_recovery','codeword_recovery','per_qubit_accuracy','n_trials']; writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for item in run['summary']:
                for name,v in item['metrics']['decoders'].items(): writer.writerow(dict(scheme=m['scheme'],test_shots=item['test_shots'],decoder=name,n_trials=item['metrics']['n_trials'],**{k:v[k] for k in fields[3:6]}))
        report.update(passed=True,run_sha256=file_sha(out/'run.json'),journal_sha256=file_sha(out/'hardware_tasks.jsonl'))
        write(out/'audit_summary.json',report)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--scheme',choices=SCHEMES,required=True); p.add_argument('--block',type=int,choices=range(3),required=True); p.add_argument('--mapping',type=Path,default=ROOT/'results/width/day3c1_mq02/validated_mapping.json'); p.add_argument('--width-config',type=Path,default=ROOT/'configs/encoding_width/prespecified_post_encoding_parameters.json'); p.add_argument('--output',type=Path,required=True); p.add_argument('--timeout',type=int,default=1800)
    mode=p.add_mutually_exclusive_group(); mode.add_argument('--dry-run',action='store_true'); mode.add_argument('--execute',action='store_true'); mode.add_argument('--audit-only',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args(argv)
    if a.resume and not a.execute: p.error('--resume requires --execute')
    m,circuits=prepare_block(a.scheme,a.block,a.mapping,a.width_config)
    print(m['scheme'],len(circuits),m['resources']['total_circuit_shots_actual'])
    if not (a.execute or a.audit_only): return 0
    out=a.output
    with locked(out):
        mp=out/'block_manifest.json'
        software=dict(python=sys.version,qiskit=version('qiskit'),lqcloud=version('lqcloud'))
        if mp.exists():
            require(read(mp)==m,'Block manifest mismatch'); require(a.resume or a.audit_only,'Existing block'); require(read(out/'software.json')==software,'Software changed')
        else:
            require(not(a.resume or a.audit_only) and all(x.name=='.execution.lock' for x in out.iterdir()),'Expected fresh output'); write(mp,m); write(out/'software.json',software)
        if a.execute:
            records,ambiguous=replay(out/'hardware_tasks.jsonl',m['plan'],normalize)
            require(not ambiguous,'Ambiguous tasks; reconcile manually')
            if len(records)!=len(circuits):
                from tqeb.backends.lqcloud import make_lqcloud_backend
                sampler,_=make_lqcloud_backend('lqcloud_mq02',shots=2000,timeout=a.timeout,n_qubits=m['active_qubits'],layout=m['backend']['layout'],batch=False,strict_counts=True)
                collect(out,m['plan'],circuits,sampler,normalize)
        report=audit(out,m); print(report); return 0 if report['passed'] else 1

if __name__=='__main__': raise SystemExit(main())
