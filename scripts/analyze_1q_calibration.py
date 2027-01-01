"""Monte Carlo calibration, exact binomial test recovery."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import binom
try:
    from . import analyze_1q_binomial as base
except ImportError:
    import analyze_1q_binomial as base


def decision_labels(ref, n, calibration_shots=None):
    """Original label order; exact integer ties for sampled references."""
    x = np.arange(n+1, dtype=np.int64)[:, None]
    if calibration_shots is not None:
        distances = np.abs(x*calibration_shots - np.asarray(ref, dtype=np.int64)*n)
        return distances.argmin(axis=1)
    intervals = base.decision_intervals(ref, n)
    labels = np.empty(n+1, dtype=int)
    for j, (lo, hi) in intervals.items():
        labels[max(0,lo):min(n,hi)+1] = j
    return labels


def exact_matrix(pmf, labels, k):
    return np.stack([pmf[:, labels == j].sum(axis=1) for j in range(k)], axis=1)


def analyze(source, out, shots=(100,500,1000,2000), cal_shots=2000, repeats=1000, seed=20260907):
    if min(shots)<1 or cal_shots<1 or repeats<2 or seed<0:
        raise ValueError('positive shots, repeats >=2, nonnegative seed required')
    groups=base.load_centroids(source)
    rng=np.random.default_rng(seed)
    summary=[]; classes=[]; cells=[]; geometry=[]
    for scheme in base.SCHEMES:
        for condition in base.CONDITIONS:
            probs, aas=groups[scheme,condition]; p=np.array(probs); k=len(p)
            counts=rng.binomial(cal_shots,p,size=(repeats,k)); refs=counts/cal_shots
            i,j=np.triu_indices(k,1)
            diff=counts[:,i]-counts[:,j]; truth=p[i]-p[j]
            geometry.append(dict(scheme=scheme,condition=condition,cal_shots=cal_shots,repeats=repeats,
                rmse=float(np.sqrt(np.mean((refs-p)**2))),mean_inverted_pairs=float(np.mean(np.sum(diff*truth<0,axis=1))),
                mean_tied_pairs=float(np.mean(np.sum(diff==0,axis=1))),fraction_any_tie=float(np.mean(np.any(diff==0,axis=1))),
                fraction_any_inversion=float(np.mean(np.any(diff*truth<0,axis=1)))))
            for n in shots:
                pmf=binom.pmf(np.arange(n+1)[None,:],n,p[:,None])
                exact=exact_matrix(pmf,decision_labels(probs,n),k)
                mats=np.array([exact_matrix(pmf,decision_labels(c,n,cal_shots),k) for c in counts])
                if not np.allclose(mats.sum(axis=2),1,atol=1e-10,rtol=0): raise ArithmeticError('non-normalized matrix')
                avg=mats.mean(axis=0); diag=np.diagonal(mats,axis1=1,axis2=2); d=diag.mean(axis=0); e=exact.diagonal()
                key=dict(scheme=scheme,condition=condition,shots=n,cal_shots=cal_shots,repeats=repeats)
                # Independent calibration at each position: average first, then cube per label.
                macro=diag.mean(axis=1); delta=macro-e.mean()
                summary.append(dict(**key,exact_macro=float(e.mean()),hc_macro=float(macro.mean()),hc_minus_exact=float(delta.mean()),
                    hc_macro_mcse=float(macro.std(ddof=1)/np.sqrt(repeats)),hc_macro_q025=float(np.quantile(macro,.025)),hc_macro_q975=float(np.quantile(macro,.975)),
                    exact_worst=float(e.min()),hc_worst_of_mean=float(d.min()),exact_all3=float(np.mean(e**3)),hc_all3_independent_cal=float(np.mean(d**3)),
                    hc_all3_shared_cal=float(np.mean(diag**3))))
                for a in range(k):
                    classes.append(dict(**key,level=a,amino_acid=aas[a],centroid=p[a],exact_accuracy=e[a],hc_accuracy=d[a],hc_mcse=diag[:,a].std(ddof=1)/np.sqrt(repeats)))
                    for b in range(k): cells.append(dict(**key,true_level=a,pred_level=b,true_aa=aas[a],pred_aa=aas[b],exact_probability=exact[a,b],hc_probability=avg[a,b]))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('calibration_accuracy_summary',summary),('calibration_per_class_accuracy',classes),('calibration_confusion_matrix',cells),('calibration_geometry_summary',geometry)]:
        base.write_csv(out/(name+'.csv'),rows,list(rows[0]))
    (out/'analysis_manifest.json').write_text(json.dumps(dict(source_centroids=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),shots=list(shots),cal_shots=cal_shots,repeats=repeats,seed=seed,rng='PCG64',numpy=np.__version__,scipy=scipy.__version__,model='independent binomial calibration; exact binomial test; no device noise',ties='lower original label; integer arithmetic for sampled references',all3='same label at three positions; independent calibration primary; shared calibration sensitivity',quantiles='distribution over calibration realizations, not confidence interval'),indent=2)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--centroids',type=Path,default=Path('results/width/1q_geometry/centroids.csv'))
    parser.add_argument('--out',type=Path,default=Path('results/width/1q_calibration'))
    parser.add_argument('--shots',type=int,nargs='+',default=list(base.DEFAULT_SHOTS))
    parser.add_argument('--cal-shots',type=int,default=2000)
    parser.add_argument('--repeats',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20260907)
    a=parser.parse_args()
    if a.out.exists() and any(a.out.iterdir()): parser.error('output directory must be empty; choose a new --out')
    for r in analyze(a.centroids,a.out,tuple(dict.fromkeys(a.shots)),a.cal_shots,a.repeats,a.seed):
        print(f"{r['scheme']} {r['condition']} N={r['shots']} exact={r['exact_macro']:.5f} HC={r['hc_macro']:.5f} MCSE={r['hc_macro_mcse']:.5f}")

if __name__=='__main__': main()
