"""Frozen nested layouts and logical readout diagnostics for Day 3C-1B."""
WIDTHS = (1, 2, 3, 5)


def validate_reference_mapping(layout, capacity=24):
    layout = list(layout)
    if len(layout) != 15 or any(type(q) is not int or not 0 <= q < capacity for q in layout) or len(set(layout)) != 15:
        raise ValueError('Expected 15 distinct physical IDs within device capacity')
    return layout


def derive_nested_mapping(layout, width, capacity=24):
    layout = validate_reference_mapping(layout, capacity)
    if width not in WIDTHS:
        raise ValueError('Unsupported width')
    return [layout[5*p+q] for p in range(3) for q in range(width)]


def build_nested_mappings(layout, capacity=24):
    return {str(w): derive_nested_mapping(layout, w, capacity) for w in WIDTHS}


def validate_nested_mappings(layout, mappings, capacity=24):
    if mappings != build_nested_mappings(layout, capacity):
        raise ValueError('Non-nested or inconsistent mapping')


def diagnostic_plan(layout):
    return [dict(id=f'{w}q_{kind}', width=int(w), layout=m, kind=kind, target=target,
                 expected=format((1<<len(m))-1 if kind=='one' else 0 if kind=='zero' else 1<<target, f'0{len(m)}b'))
            for w,m in build_nested_mappings(layout).items()
            for kind,target in [('zero',None),('one',None)]+[(f'walk_{i:02d}',i) for i in range(len(m))]]


def build_circuit(row):
    from qiskit import QuantumCircuit
    n=len(row['layout']); c=QuantumCircuit(n,n)
    if row['kind']=='one':
        for i in range(n): c.x(i)
    elif row['target'] is not None: c.x(row['target'])
    for i in range(n): c.measure(i,i)
    return c


def marginals(counts, n, shots):
    if not isinstance(counts,dict) or not counts or any(not isinstance(k,str) or len(k)!=n or set(k)-{'0','1'} or type(v) is not int or v<0 for k,v in counts.items()) or sum(counts.values())!=shots:
        raise ValueError('Invalid logical counts')
    return [sum(v for k,v in counts.items() if k[-1-i]=='1')/shots for i in range(n)]


def analyze(plan, records, shots=500):
    if set(records)!= {r['id'] for r in plan}: raise ValueError('Incomplete or extra records')
    summary=[]; readout=[]; matrices={}
    for w in WIDTHS:
        rows=[r for r in plan if r['width']==w]; n=3*w
        probs={r['id']:marginals(records[r['id']],n,shots) for r in rows}
        zero=probs[f'{w}q_zero']; one=probs[f'{w}q_one']
        matrix=[]
        for r in rows:
            p=probs[r['id']]; j=r['target']; expected=r['expected']
            ok=all(v<=.2 for v in p) if r['kind']=='zero' else all(v>=.8 for v in p) if r['kind']=='one' else p[j]>=.8 and all(v<=.2 for i,v in enumerate(p) if i!=j) and all(p[j]>v for i,v in enumerate(p) if i!=j)
            summary.append(dict(id=r['id'],width=w,passed=ok,exact_string_rate=records[r['id']].get(expected,0)/shots))
            if j is not None: matrix.append([v-z for v,z in zip(p,zero)])
            for i,v in enumerate(p): readout.append(dict(id=r['id'],width=w,logical=i,physical=r['layout'][i],p1=v,baseline_p1=zero[i],all_one_p1=one[i]))
        matrices[w]=[dict(logical=i,physical=rows[0]['layout'][i],**{f'X{j}':matrix[j][i] for j in range(n)}) for i in range(n)]
    return summary,readout,matrices
