"""Exact binomial recovery for the single-qubit geometry centroids.

Requires scipy. Uses fixed nearest-theoretical-centroid classification, equal
class priors, independent shots, and no calibration/hardware noise.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from scipy.stats import binom

SCHEMES = ('20P', '20A', '20theta')
CONDITIONS = ('Identity', 'V4-large-q0')
DEFAULT_SHOTS = (100, 500, 1000, 2000)


def load_centroids(path):
    groups = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key = (row['scheme'], row['condition'])
            groups.setdefault(key, []).append(row)
    expected = {(s, c) for s in SCHEMES for c in CONDITIONS}
    if set(groups) != expected:
        raise ValueError(f'Expected six groups; got {set(groups)}')
    out = {}
    for key, rows in groups.items():
        rows.sort(key=lambda r: int(r['level']))
        if [int(r['level']) for r in rows] != list(range(20)):
            raise ValueError(f'Invalid level set for {key}')
        probs = [float(r['centroid_p1']) for r in rows]
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in probs):
            raise ValueError(f'Invalid probability for {key}')
        if len(set(probs)) != 20:
            raise ValueError(f'Exact centroid ties for {key}; define a tie policy first')
        out[key] = (probs, [r['amino_acid'] for r in rows])
    return out


def decision_intervals(probs, n):
    """Integer count ranges [lo,hi] per predicted label; ties go to lower label.

    A boundary between sorted centroids p<q is (p+q)/2. For x/n exactly
    on a boundary, the lower ORIGINAL label wins (not the smaller centroid).
    """
    if n < 1:
        raise ValueError('shots must be >=1')
    if len(set(probs)) != len(probs):
        raise ValueError('centroids must be distinct')
    order = sorted(range(len(probs)), key=lambda i: probs[i])
    ranges = {}
    lo = 0
    for pos, label in enumerate(order):
        if pos == len(order)-1:
            hi = n
        else:
            next_label = order[pos+1]
            edge = n * (probs[label] + probs[next_label]) / 2
            # Use a tiny tolerance only to recognize mathematical integer ties.
            near = round(edge)
            if abs(edge - near) <= 1e-9:
                hi = int(near) if label < next_label else int(near)-1
            else:
                hi = math.floor(edge)
        ranges[label] = (lo, hi)
        lo = hi+1
    return ranges


def binom_interval(n, p, lo, hi):
    if hi < lo:
        return 0.0
    lo = max(0, lo)
    hi = min(n, hi)
    if hi < lo:
        return 0.0
    if lo == 0:
        return float(binom.cdf(hi, n, p))
    if hi == n:
        return float(binom.sf(lo-1, n, p))
    # Pick the numerically better tail to avoid catastrophic cancellation.
    if hi < n*p:
        return max(0., float(binom.cdf(hi, n, p)-binom.cdf(lo-1, n, p)))
    return max(0., float(binom.sf(lo-1, n, p)-binom.sf(hi, n, p)))


def confusion(probs, n):
    intervals = decision_intervals(probs, n)
    matrix = [[binom_interval(n, p, *intervals[j]) for j in range(len(probs))] for p in probs]
    for i, row in enumerate(matrix):
        if abs(sum(row)-1) > 5e-9:
            raise ArithmeticError(f'Row {i} does not normalize: {sum(row)}')
    return matrix


def metrics(matrix):
    diagonal = [matrix[i][i] for i in range(len(matrix))]
    return {'macro_accuracy':sum(diagonal)/len(diagonal),
            'worst_class_accuracy':min(diagonal),
            'all3_accuracy':sum(x**3 for x in diagonal)/len(diagonal)}


def nearest_pair(probs):
    return min(((abs(p-q), i, j) for i,p in enumerate(probs)
                for j,q in enumerate(probs) if i < j), key=lambda x:(x[0],x[1],x[2]))


def pairwise_bayes_error(probs, n, i, j):
    """Exact equal-prior binary Bayes error for the specified pair."""
    p,q = probs[i],probs[j]
    if p == q:
        return .5
    if p > q:
        p,q = q,p
    if p == 0 and q == 1:
        return 0.
    # P_q(x)/P_p(x) increases in x; choose q for x > threshold.
    if p == 0:
        return .5 * float(binom.pmf(0,n,q))
    if q == 1:
        return .5 * float(binom.pmf(n,n,p))
    threshold = n * math.log((1-p)/(1-q)) / math.log(q*(1-p)/(p*(1-q)))
    k = math.floor(threshold)
    # Equal likelihood at the boundary: either decision has same Bayes risk.
    return .5 * (float(binom.sf(k,n,p)) + float(binom.cdf(k,n,q)))


def n95_search(probs, metric, target=.95, max_shots=100_000_000):
    """Binary-search estimate for the 95% crossing, NOT certified first N.

    Discrete nearest-centroid accuracies can oscillate with N due to integer
    decision boundaries. This locates a crossing but does not assert that all
    smaller N fail, or that all larger N pass.
    """
    def score(n):
        return metrics(confusion(probs,n))[metric]
    lo,hi = 0,1
    while hi <= max_shots and score(hi) < target:
        lo,hi = hi,hi*2
    if hi > max_shots:
        hi=max_shots
        if score(hi) < target:
            return None
    while hi-lo>1:
        mid=(hi+lo)//2
        if score(mid)>=target:
            hi=mid
        else:
            lo=mid
    return {'shots':hi, 'accuracy_at_shots':score(hi),
            'definition':'binary-search crossing estimate; discrete oscillations possible'}


def write_csv(path, rows, columns):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def analyze(centroids_path, output_dir, shots=DEFAULT_SHOTS, n95_max=100_000_000):
    groups=load_centroids(centroids_path)
    output_dir.mkdir(parents=True,exist_ok=True)
    summary=[]; cells=[]; per_class=[]; n95=[]
    for scheme in SCHEMES:
        for condition in CONDITIONS:
            probs,aas=groups[(scheme,condition)]
            gap,i,j=nearest_pair(probs)
            for n in shots:
                mat=confusion(probs,n)
                m=metrics(mat)
                summary.append(dict(scheme=scheme,condition=condition,shots=n,
                                    nearest_i=i,nearest_j=j,nearest_aa_i=aas[i],nearest_aa_j=aas[j],
                                    min_gap=gap,pair_bayes_error=pairwise_bayes_error(probs,n,i,j),**m))
                for a in range(20):
                    per_class.append(dict(scheme=scheme,condition=condition,shots=n,
                                          level=a,amino_acid=aas[a],centroid=probs[a],accuracy=mat[a][a]))
                    for b in range(20):
                        cells.append(dict(scheme=scheme,condition=condition,shots=n,
                                          true_level=a,pred_level=b,true_aa=aas[a],pred_aa=aas[b],probability=mat[a][b]))
            for metric in ('macro_accuracy','worst_class_accuracy','all3_accuracy'):
                result=n95_search(probs,metric,max_shots=n95_max)
                n95.append(dict(scheme=scheme,condition=condition,metric=metric,
                                shots=(result or {}).get('shots',''),
                                accuracy_at_shots=(result or {}).get('accuracy_at_shots',''),
                                status='crossing_estimate' if result else 'not_reached_within_limit'))
    write_csv(output_dir/'accuracy_summary.csv',summary,list(summary[0]))
    write_csv(output_dir/'confusion_matrix.csv',cells,list(cells[0]))
    write_csv(output_dir/'per_class_accuracy.csv',per_class,list(per_class[0]))
    write_csv(output_dir/'n95_estimates.csv',n95,list(n95[0]))
    (output_dir/'analysis_manifest.json').write_text(json.dumps({
        'source_centroids':str(centroids_path),'schemes':list(SCHEMES),'conditions':list(CONDITIONS),
        'shots':list(shots),'classifier':'nearest theoretical centroid by absolute frequency distance',
        'ties':'lower original class index','model':'independent Bernoulli shots; known centroids; no HC/hardware noise',
        'class_prior':'uniform across 20 amino acids','all3':'mean_i(C_ii**3) for three identical independent positions',
        'n95_target':0.95,'n95_search_max_shots':n95_max,
        'n95_warning':'binary-search crossing estimates are not certified first crossings due to discrete shot-count oscillations',
        'pair_bayes_error':'exact optimal equal-prior binary error for minimum-gap centroid pair; distinct from 20-class nearest-centroid accuracy'
    },indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return summary,n95


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--centroids',type=Path,default=Path('results/width/1q_geometry/centroids.csv'))
    p.add_argument('--out',type=Path,default=Path('results/width/1q_binomial'))
    p.add_argument('--shots',type=int,nargs='+',default=list(DEFAULT_SHOTS))
    p.add_argument('--n95-max',type=int,default=100_000_000)
    a=p.parse_args()
    if not a.shots or any(n<1 for n in a.shots) or a.n95_max<1:
        p.error('shots and n95-max must be positive integers')
    summary,n95=analyze(a.centroids,a.out,tuple(dict.fromkeys(a.shots)),a.n95_max)
    for row in summary:
        print(f"{row['condition']:12s} {row['scheme']:7s} N={row['shots']:>5} "
              f"macro={row['macro_accuracy']:.5f} worst={row['worst_class_accuracy']:.5f} "
              f"all3={row['all3_accuracy']:.5f} pair_error={row['pair_bayes_error']:.5f}")
    print('Saved:',a.out)

if __name__=='__main__':
    main()
