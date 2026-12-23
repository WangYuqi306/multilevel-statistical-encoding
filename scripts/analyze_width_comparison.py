"""Day 3B-2C: read-only analysis of audited matched-width runs."""
import argparse, csv, hashlib, json, platform
from pathlib import Path
from collections import defaultdict
import numpy as np

SCHEMES={'1q20p':(1,20),'2q5p':(2,5),'3q3p':(3,3),'5qbinary':(5,2)}
CONDITIONS=('identity','post-encoding'); SHOTS=(100,500,1000,2000)
DECODERS=('HC','EC','fixed'); AA='ACDEFGHIKLMNPQRSTVWY'
METRICS=('all_position_recovery','codeword_recovery','per_qubit_accuracy')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p,rows):
    require(bool(rows),f'empty table {p}')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def p1(counts,n,shots):
    require(sum(counts.values())==shots and all(len(k)==n and set(k)<=set('01') and type(v)==int and v>=0 for k,v in counts.items()),'invalid counts')
    return [sum(v for k,v in counts.items() if k[-1-q]=='1')/shots for q in range(n)]
def fixed(p,labels):
    t=[(i+.5)/(len(labels)-1) for i in range(len(labels)-1)]
    if p<t[0]: return labels[0]
    if p>t[-1]: return labels[-1]
    for i in range(len(t)-1):
        if t[i]<=p<=t[i+1]: return labels[i+1]
    return labels[-1]
def predict(p,centroids,decoder):
    return fixed(p,list(centroids)) if decoder=='fixed' else min(centroids,key=lambda k:abs(p-centroids[k]))
def stats(x,indices):
    x=np.asarray(x,float); boot=x[indices].mean(axis=1); lo,hi=np.quantile(boot,[.025,.975])
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),ci_low=float(lo),ci_high=float(hi),degenerate=bool(lo==hi))
def threshold(values,target=.95):
    for s,v in sorted(values.items()):
        if v>=target: return s,'left_censored' if s==min(values) else 'first_tested_pass'
    return None,'right_censored'
def load_blocks(root):
    mf=read(root/'experiment_manifest.json'); audit=read(root/'audit_summary.json'); p=mf['protocol']; plan=mf['plan']
    require(p['protocol_version']=='day3b2b-v1' and p['test_shots']==list(SHOTS) and p['positions']==3 and p['cal_shots']==2000 and p['trials']==1 and p['recovery_target']==.95,'unexpected protocol')
    expected={f'{s}/{c}/block_{i:03d}' for s in SCHEMES for c in CONDITIONS for i in range(10)}
    require(len(plan)==80 and {b['block_id'] for b in plan}==expected,'plan coverage')
    require(audit['complete'] and audit['passed']==80 and not audit['missing'] and not audit['failed'],'incomplete audit')
    records={b['block_id']:b for b in audit['blocks']}; require(len(audit['blocks'])==80 and set(records)==expected,'audit coverage')
    require(len(list((root/'blocks').rglob('run.json')))==80,'unexpected run count')
    hashes={}; blocks=[]; labels=[]
    for b in sorted(plan,key=lambda x:x['block_id']):
        folder=root/'blocks'/b['block_id']; receipt=read(folder/'audit_receipt.json'); record=records[b['block_id']]
        require(receipt=={k:v for k,v in record.items() if k!='block_id'},'receipt mismatch')
        f=folder/receipt['run'].replace('\\','/'); require(f.resolve().is_relative_to(folder.resolve()),'unsafe path')
        for path,key in [(f,'run_sha256'),(f.parent/'summary.csv','summary_sha256')]:
            digest=sha(path); require(digest==receipt[key],'hash mismatch: '+str(path)); hashes[path.relative_to(root).as_posix()]=digest
        d=read(f); s,c,i=b['scheme'],b['condition'],b['index']; w,k=SCHEMES[s]; n=3*w
        require(d['scheme']==s and d['seed']==b['seed'] and d['post_encoding']['condition']==c and d['active_qubits']==n and d['K']==k,'run identity mismatch')
        require(len(d['calibration'])==n*k and len(d['test_results'])==80,'record count')
        for r in d['calibration']:
            pos,q=r['position'],r['local_qubit']; v=p1(r['counts'],n,2000)[pos*w+q]
            require(v==d['hc_centroids'][pos][q][r['state_label']],'HC centroid mismatch')
        for shot in SHOTS:
            raw=[r for r in d['test_results'] if r['test_shots']==shot]; require(len(raw)==20 and {r['amino_acid'] for r in raw}==set(AA),'label coverage')
            saved=next(r['metrics'] for r in d['summary'] if r['test_shots']==shot)
            for dec in DECODERS:
                local=[]
                for r in raw:
                    word=d['codebook'][r['amino_acid']]['circuit_codeword']; require(word==r['codeword'],'codeword mismatch')
                    probs=p1(r['counts'],n,shot); cent=d['hc_centroids' if dec=='HC' else 'ec_centroids']; pred=[predict(v,cent[q//w][q%w],dec) for q,v in enumerate(probs)]
                    ok=[pred[j*w:(j+1)*w]==list(word) for j in range(3)]
                    row=dict(scheme=s,condition=c,block=i,test_shots=shot,decoder=dec,amino_acid=r['amino_acid'],all_position_recovery=int(all(ok)),codeword_recovery=sum(ok)/3,per_qubit_accuracy=sum(a==z for a,z in zip(pred,word*3))/n)
                    local.append(row); labels.append(row)
                row=dict(scheme=s,condition=c,block=i,test_shots=shot,decoder=dec,successes=sum(r[METRICS[0]] for r in local),n_trials=20)
                for metric in METRICS:
                    row[metric]=sum(r[metric] for r in local)/20
                    require(abs(row[metric]-saved['decoders'][dec][metric])<1e-12,'recovery mismatch')
                blocks.append(row)
    for name in ('experiment_manifest.json','audit_summary.json','block_plan.csv'): hashes[name]=sha(root/name)
    return blocks,labels,hashes,mf

def analyze(root,out,theory=None,repeats=10000,seed=20260910):
    require(not out.resolve().is_relative_to(root.resolve()),'output must be outside input directory'); require(repeats>=1000,'at least 1000 bootstrap draws'); require(not out.exists() or not any(out.iterdir()),'output must be empty')
    blocks,labels,hashes,mf=load_blocks(root); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed); indices=rng.integers(0,10,size=(repeats,10)); groups=defaultdict(list)
    for r in blocks: groups[tuple(r[k] for k in ('scheme','condition','test_shots','decoder'))].append(r)
    summary=[]; lookup={}; contrasts=[]; thresholds=[]; costs=[]; amort=[]
    for key,rows in sorted(groups.items()):
        rows.sort(key=lambda r:r['block']); base=dict(zip(('scheme','condition','test_shots','decoder'),key)); row=dict(base,n_blocks=10,n_trials=200,successes=sum(r['successes'] for r in rows),passing_blocks=sum(r[METRICS[0]]>=.95 for r in rows))
        for metric in METRICS: row.update({metric+'_'+k:v for k,v in stats([r[metric] for r in rows],indices).items()})
        summary.append(row); lookup[key]=row
    for s in SCHEMES:
        w,k=SCHEMES[s]; cal=3*w*k*2000
        for c in CONDITIONS:
            for shot in SHOTS:
                for ref in ('EC','fixed'):
                    a=groups[s,c,shot,'HC']; b=groups[s,c,shot,ref]
                    contrasts.append(dict(scheme=s,condition=c,test_shots=shot,contrast='HC-'+ref,**stats([x[METRICS[0]]-y[METRICS[0]] for x,y in zip(a,b)],indices)))
            for dec in DECODERS:
                vals={shot:lookup[s,c,shot,dec][METRICS[0]+'_mean'] for shot in SHOTS}; hit,status=threshold(vals)
                thresholds.append(dict(scheme=s,condition=c,decoder=dec,first_tested_pass=hit,status=status,observed_recovery=vals[hit or max(SHOTS)],passing_blocks=lookup[s,c,hit or max(SHOTS),dec]['passing_blocks']))
                if dec!='HC': continue
                costs.append(dict(scheme=s,condition=c,active_qubits=3*w,levels=k,capacity=k**w,calibration_circuits=3*w*k,calibration_shots=cal,first_tested_pass=hit,status=status,test_circuit_shots=20*hit if hit else None,total_circuit_shots=cal+20*hit if hit else None))
                if hit:
                    for R in (1,2,5,10,20,50,100): amort.append(dict(scheme=s,condition=c,reuse=R,circuit_shots=cal/R+20*hit))
    label_groups=defaultdict(list)
    for r in labels: label_groups[tuple(r[k] for k in ('scheme','condition','test_shots','decoder','amino_acid'))].append(r)
    per_label=[dict(zip(('scheme','condition','test_shots','decoder','amino_acid'),key),n_blocks=10,**{m:sum(r[m] for r in rows)/10 for m in METRICS}) for key,rows in sorted(label_groups.items())]
    tables={'block_metrics':blocks,'recovery_summary':summary,'per_label_recovery':per_label,'label_block_metrics':labels,'decoder_comparison':contrasts,'threshold_summary':thresholds,'resource_tradeoff':costs,'amortization':amort}
    if theory:
        with theory.open(newline='',encoding='utf-8-sig') as f: tr=list(csv.DictReader(f))
        tr=[r for r in tr if r['scheme']=='20P']; require(len(tr)==8 and {(r['condition'],int(r['shots'])) for r in tr}=={(c,s) for c in ('Identity','V4-large-q0') for s in SHOTS},'theory coverage')
        result=[]
        for r in tr:
            c='identity' if r['condition']=='Identity' else 'post-encoding'; shot=int(r['shots']); require(int(r['cal_shots'])==2000,'theory cal shots')
            for dec,col in [('HC','hc_all3_independent_cal'),('EC','exact_all3')]:
                v=float(r[col]); obs=lookup['1q20p',c,shot,dec][METRICS[0]+'_mean']; result.append(dict(condition=c,test_shots=shot,decoder=dec,theory=v,aer=obs,aer_minus_theory=obs-v,theory_repeats=r['repeats']))
        tables['theory_validation_1q']=result
    for name,rows in tables.items(): write_csv(out/(name+'.csv'),rows)
    plot(out,lookup,costs,amort)
    manifest=dict(version='day3b2c-v1',source_commit=mf['git_commit'],input_hashes=hashes,theory_sha256=sha(theory) if theory else None,analysis_script_sha256=sha(Path(__file__)),bootstrap_seed=seed,bootstrap_repeats=repeats,bootstrap_unit='whole calibration block; fixed label panel; shared indices across budgets and decoders',interval='pointwise percentile; degenerate at unanimous outcomes',python=platform.python_version(),numpy=np.__version__,matplotlib=__import__('matplotlib').__version__,output_hashes={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8'); print({k:len(v) for k,v in tables.items()})

def plot(out,lookup,costs,amort):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    folder=out/'figures'; folder.mkdir(); names=['1Q-20P','2Q-5P','3Q-3P','5Q-Binary']
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','svg','png'): fig.savefig(folder/f'{name}.{ext}',dpi=300)
        plt.close(fig)
    for c in CONDITIONS:
        fig,ax=plt.subplots(figsize=(5.4,3.6))
        for s,name in zip(SCHEMES,names):
            rows=[lookup[s,c,t,'HC'] for t in SHOTS]; m=METRICS[0]; y=np.array([r[m+'_mean'] for r in rows]); lo=np.array([r[m+'_ci_low'] for r in rows]); hi=np.array([r[m+'_ci_high'] for r in rows]); ax.errorbar(SHOTS,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],marker='o',capsize=3,label=name)
        ax.axhline(.95,ls='--',color='gray'); ax.set(xscale='log',xticks=SHOTS,xticklabels=SHOTS,ylim=(-.03,1.05),xlabel='Test shots per circuit',ylabel='All-position recovery'); ax.legend(fontsize=8); save(fig,'recovery_'+c)
    rows=[r for r in costs if r['condition']=='post-encoding']; valid=[r for r in rows if r['first_tested_pass']]; fig,ax=plt.subplots(figsize=(5,3.6)); x=np.arange(len(rows)); cal=[r['calibration_shots'] for r in rows]; test=[r['test_circuit_shots'] or 0 for r in rows]; ax.bar(x,cal,label='Calibration'); ax.bar(x,test,bottom=cal,label='Test at first pass'); ax.text(0,cal[0], 'No pass',ha='center',va='bottom'); ax.set(xticks=x,xticklabels=names,ylabel='Circuit-shots',ylim=(0,140000)); ax.legend(fontsize=8); save(fig,'resource_cost')
    fig,ax=plt.subplots(figsize=(4.8,3.5));
    for r in valid: ax.scatter(r['active_qubits'],r['total_circuit_shots'],label=r['scheme'])
    ax.set(xlabel='Active qubits (3 residues)',ylabel='Circuit-shots at first pass'); ax.legend(); save(fig,'width_cost_tradeoff')
    fig,ax=plt.subplots(figsize=(5,3.5));
    for s in SCHEMES:
        rr=[r for r in amort if r['scheme']==s and r['condition']=='post-encoding'];
        if rr: ax.plot([r['reuse'] for r in rr],[r['circuit_shots'] for r in rr],marker='o',label=s)
    ax.set(xscale='log',xlabel='Calibration reuse (panels)',ylabel='Amortized circuit-shots'); ax.legend(); save(fig,'amortization')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--theory',type=Path); p.add_argument('--bootstrap-repeats',type=int,default=10000); p.add_argument('--seed',type=int,default=20260910); a=p.parse_args(); analyze(a.input,a.output,a.theory,a.bootstrap_repeats,a.seed)
if __name__=='__main__': main()
