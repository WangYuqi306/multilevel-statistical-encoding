"""Day 3B-1A: deterministic, analytic 1Q geometry (NO sampling or tuning).

Run from repository root:
  python scripts/analyze_1q_geometry.py --layers configs/post_encoding_3q_v4_large.json

Outputs to results/width/day3b1a by default. Does not alter encoding.py or
benchmark_width.py. The 20theta clamp is a prespecified Tessa-inspired control,
not an assertion that all Tessa experiments use the same interval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Canonical codebook ordering, mirrored from tqeb.encoding.AMINO_ACIDS.
# Keeping this script stdlib-only permits offline analytic verification.
AMINO_ACIDS = tuple('ACDEFGHIKLMNPQRSTVWY')

SCHEMES = ('20P', '20A', '20theta')
EPS = 1e-14


def angles(scheme: str) -> list[float]:
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    if scheme == '20P':
        return [2 * math.asin(math.sqrt(i / 19)) for i in range(20)]
    if scheme == '20A':
        return [2 * math.asin(i / 19) for i in range(20)]
    return [math.pi * (0.2 + 0.6 * i / 19) for i in range(20)]


def matmul2(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def unitary(layers):
    u = [[1 + 0j, 0j], [0j, 1 + 0j]]
    for layer in layers:
        alpha, phi = float(layer['alpha']), float(layer['phi'])
        rz = [[complex(math.cos(-alpha / 2), math.sin(-alpha / 2)), 0j],
              [0j, complex(math.cos(alpha / 2), math.sin(alpha / 2))]]
        c, s = math.cos(phi / 2), math.sin(phi / 2)
        rx = [[c, -1j * s], [-1j * s, c]]
        u = matmul2(rx, matmul2(rz, u))
    return u


def centroid(theta, u):
    amp1 = u[1][0] * math.cos(theta / 2) + u[1][1] * math.sin(theta / 2)
    return abs(amp1) ** 2


def measurement_coefficients(u):
    # mu(theta) = (1 - a cos(theta) - b sin(theta))/2
    a = 1 - 2 * centroid(0, u)
    b = 1 - 2 * centroid(math.pi / 2, u)
    return a, b


def stationary_points(a, b):
    # d mu / d theta = (a sin(theta) - b cos(theta))/2.
    base = math.atan2(b, a)
    return sorted({round(base + k * math.pi, 15) for k in range(-3, 5)
                   if -EPS <= base + k * math.pi <= math.pi + EPS})


def bernoulli_hellinger_sq(p, q):
    return 1 - (math.sqrt(p * q) + math.sqrt((1 - p) * (1 - q)))


def bernoulli_kl(p, q):
    # D_KL(Bern(p) || Bern(q)), with endpoint conventions.
    out = 0.0
    for x, y in ((p, q), (1 - p, 1 - q)):
        if x == 0:
            continue
        if y == 0:
            return math.inf
        out += x * math.log(x / y)
    return out


def bhattacharyya(p, q):
    return math.sqrt(p * q) + math.sqrt((1 - p) * (1 - q))


def rows_for(scheme, condition, u, aa):
    result = []
    for i, (name, theta) in enumerate(zip(aa, angles(scheme))):
        result.append(dict(scheme=scheme, condition=condition, level=i, amino_acid=name,
                           theta_rad=theta, initial_p1=math.sin(theta / 2) ** 2,
                           centroid_p1=centroid(theta, u)))
    return result


def analyze(layers_path: Path, output_dir: Path):
    raw = layers_path.read_bytes()
    source = json.loads(raw)
    layers = source['layers_per_qubit']
    if len(layers) < 1 or not layers[0]:
        raise ValueError('V4 layers must include nonempty q0')
    for layer in layers[0]:
        if set(layer) != {'alpha', 'phi'}:
            raise ValueError('V4 q0 layer must have alpha and phi only')
        if not all(math.isfinite(float(layer[k])) for k in ('alpha', 'phi')):
            raise ValueError('non-finite V4 parameter')
    aa = AMINO_ACIDS
    assert len(aa) == 20
    identity = unitary([])
    v4 = unitary(layers[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    centroids, pairs, summaries = [], [], []
    for condition, u in (('Identity', identity), ('V4-large-q0', v4)):
        a, b = measurement_coefficients(u)
        extrema = stationary_points(a, b)
        for scheme in SCHEMES:
            data = rows_for(scheme, condition, u, aa)
            centroids.extend(data)
            vals = [r['centroid_p1'] for r in data]
            gaps = [vals[i + 1] - vals[i] for i in range(19)]
            closest = None
            for i in range(20):
                for j in range(i + 1, 20):
                    p, q = vals[i], vals[j]
                    d = abs(p - q)
                    if closest is None or d < closest[0]:
                        closest = (d, i, j)
                    pairs.append(dict(scheme=scheme, condition=condition,
                                      level_i=i, level_j=j, aa_i=aa[i], aa_j=aa[j],
                                      centroid_i=p, centroid_j=q,
                                      abs_gap=d, tv_distance=d,
                                      hellinger_sq=bernoulli_hellinger_sq(p, q),
                                      bhattacharyya=bhattacharyya(p, q),
                                      kl_i_to_j=bernoulli_kl(p, q),
                                      kl_j_to_i=bernoulli_kl(q, p),
                                      quantum_fidelity=math.cos((data[i]['theta_rad'] - data[j]['theta_rad']) / 2) ** 2))
            summaries.append(dict(scheme=scheme, condition=condition,
                                  min_pairwise_gap=closest[0],
                                  nearest_i=closest[1], nearest_j=closest[2],
                                  nearest_aa_i=aa[closest[1]], nearest_aa_j=aa[closest[2]],
                                  min_adjacent_abs_gap=min(abs(x) for x in gaps),
                                  min_adjacent_signed_gap=min(gaps),
                                  mean_adjacent_abs_gap=sum(abs(x) for x in gaps) / 19,
                                  monotonic_increasing=all(x > 0 for x in gaps),
                                  adjacent_reversals=sum(x < 0 for x in gaps),
                                  centroid_min=min(vals), centroid_max=max(vals),
                                  measurement_a=a, measurement_b=b,
                                  stationary_theta_rad=';'.join(map(str, extrema)),
                                  stationary_in_encoding_range=any(data[0]['theta_rad'] < t < data[-1]['theta_rad'] for t in extrema)))
    def write_csv(name, rows):
        path = output_dir / name
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write_csv('centroids.csv', centroids)
    write_csv('pairwise_distances.csv', pairs)
    write_csv('geometry_summary.csv', summaries)
    frozen = dict(stage='Day 3B-1A', source_layers=str(layers_path),
                  source_layers_sha256=hashlib.sha256(raw).hexdigest(),
                  v4_q0_layers=layers[0],
                  scheme_definitions={
                      '20P': 'theta_i = 2 asin(sqrt(i/19))',
                      '20A': 'theta_i = 2 asin(i/19)',
                      '20theta': 'theta_i = pi*(0.2 + 0.6*i/19)'},
                  levels=20, amino_acids=list(aa),
                  conditions=['Identity', 'V4-large-q0'],
                  interpretation='Analytic geometry only; no binomial classification or recovery claims.',
                  measurement_model='mu(theta)=(1-a*cos(theta)-b*sin(theta))/2',
                  summary=summaries)
    (output_dir / 'geometry_manifest.json').write_text(json.dumps(frozen, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=Path, default=ROOT / 'configs/post_encoding_3q_v4_large.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/width/day3b1a')
    args = parser.parse_args()
    for row in analyze(args.layers, args.out):
        print(f"{row['condition']:12s} {row['scheme']:7s} min_gap={row['min_pairwise_gap']:.9f} "
              f"nearest={row['nearest_aa_i']}/{row['nearest_aa_j']} "
              f"reversals={row['adjacent_reversals']} "
              f"stationary={row['stationary_theta_rad']}")
    print('Saved:', args.out)


if __name__ == '__main__':
    main()
