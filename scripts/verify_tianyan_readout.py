"""Save raw TianYan responses; do not infer exact count provenance."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from qiskit import QuantumCircuit
from tqeb.backends.tianyan import make_tianyan_backend


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', default='tianyan176')
    p.add_argument('--layout', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    layout = [int(x) for x in a.layout.split(',')]
    if len(layout) != 9 or len(set(layout)) != 9 or min(layout) < 0:
        p.error('layout must contain nine distinct nonnegative IDs')
    jobs = [(n, 'H', None, 2000) for n in (1, 2, 3, 5, 9)]
    jobs += [(9, 'zero', None, 100)]
    jobs += [(n, 'onehot', i, 100) for n in (2, 3, 5, 9) for i in range(n)]
    print(f'{len(jobs)} circuits, {sum(j[3] for j in jobs)} circuit-shots')
    if not a.execute:
        print('Dry run; add --execute to submit.')
        return
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as out:
        sampler, _ = make_tianyan_backend(a.backend)
        for n, kind, index, shots in jobs:
            sampler.fixed_mapping = dict(enumerate(layout[:n]))
            c = QuantumCircuit(n, n)
            if kind == 'H':
                for i in range(n): c.h(i)
            elif kind == 'onehot':
                c.x(index)
            c.measure(range(n), range(n))
            expected = None if kind == 'H' else format(0 if index is None else 1 << index, f'0{n}b')
            def save(record):
                record.update(width=n, kind=kind, excited_logical=index,
                              expected_msb=expected, timestamp=datetime.now(timezone.utc).isoformat())
                out.write(json.dumps(record, default=str) + '\n')
                out.flush()
            sampler.on_raw_result = save
            counts = sampler.run([c], shots=shots)[0]
            print(n, kind, index, 'count sum:', sum(counts.values()),
                  'expected:', expected, 'mode:', max(counts, key=counts.get), flush=True)

if __name__ == '__main__':
    main()
