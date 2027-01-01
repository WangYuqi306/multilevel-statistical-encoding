"""Frozen matched-width batch driver. Run from repository root."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import random
import subprocess
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
SCHEMES = {'1q20p': (1,20), '2q5p': (2,5), '3q3p': (3,3), '5qbinary': (5,2)}
AA = 'ACDEFGHIKLMNPQRSTVWY'

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def load_protocol(path):
    p=read(path)
    expected=dict(protocol_version='day3b2b-v1',base_commit='ba42999',schemes=list(SCHEMES),conditions=['identity','post-encoding'],backend='aer',preset='none',positions=3,cal_shots=2000,test_shots=[100,500,1000,2000],trials=1,n_blocks_per_condition=10,master_seed=20260909,calibration_reuse='within_block',test_sampling='independent_batches',primary_decoder='HC',reference_decoders=['EC','fixed'],primary_metric='all_position_recovery',recovery_target=.95,width_config='configs/encoding_width/prespecified_post_encoding_parameters.json')
    for k,v in expected.items(): require(p.get(k)==v, f'protocol mismatch: {k}')
    from tqeb.width_config import load_width_config
    cfg,digest=load_width_config(ROOT/p['width_config'])
    require(canonical(cfg)==p['width_config_canonical_sha256'],'frozen config content mismatch')
    return p,cfg,digest

def derive_job_seeds(seed):
    rng=random.Random(seed)
    return [rng.randrange(2**32) for _ in range(5)]

def build_block_plan(p):
    rng=random.Random(p['master_seed']); plan=[]
    for scheme in p['schemes']:
        for condition in p['conditions']:
            for i in range(p['n_blocks_per_condition']):
                seed=rng.randrange(2**32)
                plan.append(dict(scheme=scheme,condition=condition,index=i,seed=seed,job_seeds=derive_job_seeds(seed),block_id=f'{scheme}/{condition}/block_{i:03d}'))
    seeds=[b['seed'] for b in plan]; jobs=[s for b in plan for s in b['job_seeds']]
    require(len(set(seeds))==len(seeds) and len(set(jobs))==len(jobs),'seed collision')
    return plan

def estimate_resources(plan,p):
    cal=sum(3*SCHEMES[b['scheme']][0]*SCHEMES[b['scheme']][1] for b in plan)
    test=len(plan)*20*len(p['test_shots'])*p['trials']
    return dict(blocks=len(plan),groups=len(plan)*len(p['test_shots']),jobs=len(plan)*5,calibration_circuits=cal,test_circuits=test,circuit_shots=cal*p['cal_shots']+len(plan)*20*p['trials']*sum(p['test_shots']))

def build_command(b,p,folder):
    cmd=[sys.executable,str(ROOT/'benchmark_width.py'),'--scheme',b['scheme'],'--condition',b['condition'],'--backend','aer','--preset','none','--positions','3','--cal-shots',str(p['cal_shots']),'--test-shots',*map(str,p['test_shots']),'--trials','1','--seed',str(b['seed']),'--output',str(folder)]
    if b['condition']=='post-encoding': cmd+=['--width-config',str(ROOT/p['width_config'])]
    return cmd

def check_counts(counts,n,shots):
    require(isinstance(counts,dict) and bool(counts),'empty counts')
    require(all(isinstance(k,str) and len(k)==n and set(k)<=set('01') and type(v) is int and v>=0 for k,v in counts.items()),'invalid counts')
    require(sum(counts.values())==shots,'shot sum mismatch')

def audit_block(folder,b,p,cfg,digest):
    from tqeb.codebooks import get_encoding_scheme
    from tqeb.encoding import state_labels
    from tqeb.decoding import calibrate_hc,expected_centroids,evaluate_recovery
    from benchmark_width import resource_accounting
    files=list(folder.rglob('run.json')); require(len(files)==1,'expected exactly one run.json')
    f=files[0]; d=read(f); w,k=SCHEMES[b['scheme']]; n=3*w
    expected=dict(format='day3a3-width-v1',scheme=b['scheme'],positions=3,K=k,qubits_per_pos=w,active_qubits=n,cal_shots=p['cal_shots'],test_shots=p['test_shots'],trials=1,seed=b['seed'],calibration_mode='isolate')
    for key,val in expected.items(): require(d.get(key)==val,f'run mismatch: {key}')
    meta=d['backend']; require(meta['backend']=='aer-none' and meta['noise_preset']=='none' and meta['seed_simulator']==b['seed'] and meta['n_qubits']==n and meta['simulator'] is True,'backend mismatch')
    pe=d['post_encoding']; post=b['condition']=='post-encoding'; layers=cfg['architectures'][b['scheme']]['layers_per_qubit'] if post else [[] for _ in range(w)]
    require(pe['condition']==b['condition'] and pe['architecture']==b['scheme'] and pe['parameter_source']==('unified_width_config' if post else 'none'),'condition mismatch')
    require(pe['config_sha256']==(digest if post else None),'config hash mismatch')
    require(d['layers']==pe['layers_per_qubit']==layers and pe['selected_layers_sha256']==canonical(layers),'layer mismatch')
    if post: require(pe['gate_order']==cfg['gate_order'],'gate order mismatch')
    scheme=get_encoding_scheme(b['scheme']); words=[scheme.circuit_codeword(a) for a in AA]
    book={a:dict(level_indices=list(scheme.indices(a)),probabilities=list(scheme.probabilities(a)),circuit_codeword=scheme.circuit_codeword(a)) for a in AA}
    require(d['codebook']==book,'codebook mismatch')
    cal=d['calibration']; keys=[(r['position'],r['local_qubit'],r['state_label']) for r in cal]
    require(Counter(keys)==Counter((i,j,l) for i in range(3) for j in range(w) for l in state_labels(k)),'calibration coverage mismatch')
    for r in cal: check_counts(r['counts'],n,p['cal_shots'])
    hc=calibrate_hc([(*key,r['counts']) for key,r in zip(keys,cal)],3,p['cal_shots'],K=k,qubits_per_pos=w)
    ec=expected_centroids(layers,3,K=k,qubits_per_pos=w)
    require(hc==d['hc_centroids'] and ec==d['ec_centroids'],'centroid mismatch')
    raw=d['test_results']; require(Counter((r['test_shots'],r['trial'],r['amino_acid']) for r in raw)==Counter((s,0,a) for s in p['test_shots'] for a in AA),'test coverage mismatch')
    for r in raw:
        check_counts(r['counts'],n,r['test_shots']); require(r['codeword']==book[r['amino_acid']]['circuit_codeword'],'test codeword mismatch')
    summaries=[]
    for s in p['test_shots']:
        group=[(AA.index(r['amino_acid']),r['trial'],r['counts']) for r in raw if r['test_shots']==s]
        summaries.append(dict(test_shots=s,metrics=evaluate_recovery(group,words,3,hc,ec,K=k,qubits_per_pos=w)))
    require(summaries==d['summary'],'recovery mismatch')
    require(d['resources']==resource_accounting(len(cal),20,p['cal_shots'],p['test_shots'],1),'resource mismatch')
    with (f.parent/'summary.csv').open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    expected_rows=[]
    for item in summaries:
        for decoder,m in item['metrics']['decoders'].items():
            expected_rows.append(dict(scheme=b['scheme'],test_shots=str(item['test_shots']),decoder=decoder,n_trials=str(item['metrics']['n_trials']),**{key:str(m[key]) for key in ('all_position_recovery','codeword_recovery','per_qubit_accuracy')}))
    require(rows==expected_rows,'summary CSV mismatch')
    return dict(run=str(f.relative_to(folder)),run_sha256=sha(f),summary_sha256=sha(f.parent/'summary.csv'))

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--protocol',type=Path,default=ROOT/'configs/encoding_width/width_comparison_protocol.json'); ap.add_argument('--output',type=Path,required=True)
    modes=ap.add_mutually_exclusive_group(required=True)
    for mode in ('dry-run','pilot','resume','audit-only'): modes.add_argument('--'+mode,action='store_true')
    a=ap.parse_args(argv); p,cfg,digest=load_protocol(a.protocol); plan=build_block_plan(p); print(json.dumps(estimate_resources(plan,p),indent=2))
    if a.dry_run: return 0
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'benchmark_width.py',Path(__file__).resolve(),*sorted((ROOT/'src/tqeb').rglob('*.py'))]
    git=lambda *args: subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    commit=git('rev-parse','HEAD'); subprocess.run(['git','merge-base','--is-ancestor',p['base_commit'],commit],cwd=ROOT,check=True)
    manifest=dict(protocol=p,protocol_sha256=sha(a.protocol),config_sha256=digest,config_canonical_sha256=canonical(cfg),git_commit=commit,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in sources},python=platform.python_version(),versions={x:md.version(x) for x in ('numpy','qiskit','qiskit-aer')},job_seed_rule='random.Random(block_seed).randrange(2**32), five successive draws; predicted, not observed',plan=plan)
    mf=out/'experiment_manifest.json'
    if mf.exists(): require(read(mf)==manifest,'experiment provenance changed; use a new output directory')
    else:
        require(not a.audit_only and not any(out.iterdir()),'missing manifest or nonempty output')
        write(mf,manifest)
    with (out/'block_plan.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(plan[0])); writer.writeheader(); writer.writerows(plan)
    selected=[b for b in plan if not a.pilot or b['index']==0]; results=[]; missing=[]; failed=[]
    for b in selected:
        folder=out/'blocks'/b['block_id']; receipt=folder/'audit_receipt.json'
        try:
            if not folder.exists():
                if a.audit_only: missing.append(b['block_id']); continue
                folder.mkdir(parents=True)
                with (folder/'execution.log').open('w',encoding='utf-8') as log: subprocess.run(build_command(b,p,folder),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            record=audit_block(folder,b,p,cfg,digest)
            if receipt.exists(): require(read(receipt)==record,'previously audited output changed')
            elif not a.audit_only: write(receipt,record)
            else: require(False,'missing audit receipt')
            results.append(dict(block_id=b['block_id'],**record))
        except Exception as exc:
            failed.append(dict(block_id=b['block_id'],error=str(exc)))
            if not a.audit_only: print(f'FAILED {b["block_id"]}: {exc}',file=sys.stderr); break
        finally:
            with (out/'execution_log.jsonl').open('a',encoding='utf-8') as log: log.write(json.dumps(dict(block_id=b['block_id'],status='failed' if failed and failed[-1]['block_id']==b['block_id'] else 'missing' if b['block_id'] in missing else 'passed'))+'\n')
    summary=dict(passed=len(results),expected=len(plan),selected=len(selected),missing=missing,failed=failed,complete=len(results)==len(plan),blocks=results)
    write(out/'audit_summary.json',summary); print(json.dumps({k:v for k,v in summary.items() if k!='blocks'},indent=2)); return int(bool(failed) or (a.audit_only and not summary['complete']))

if __name__=='__main__': raise SystemExit(main())
