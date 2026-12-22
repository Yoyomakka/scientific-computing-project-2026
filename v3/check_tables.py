"""Compare 44 printed table entries against recomputed numerical records."""
import csv, re, statistics, json
from pathlib import Path
root = Path('paper/src')
source = (root / 'paper.typ').read_text()

def tab(idx):
    block = source.split('#tbl((')[idx].split('#tab(')[0]
    return [re.findall('"([0-9][.0-9 /]*)"', x) for x in block.splitlines()[1:] if x.strip()]

def records(name):
    with (root / 'data' / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))

def check(table, row, col, actual, target):
    places = len(target.split('.')[1]) if '.' in target else 0
    match = f'{actual:.{places}f}' == target
    rows.append([table, row, col, actual, target, match])
fixed = records('fixed_steps')
equal = records('equal_budget')
data = records('paired')
rows = []
for method, published in zip(('uniform_euler', 'local_pilot', 'goal_pilot', 'uniform_heun'), tab(1), strict=True):
    for case, shown in zip(('decay_a1', 'rate_b9', 'logistic_r10'), published[:3], strict=True):
        val, = [float(r['endpoint_error']) for r in fixed if r['case'] == case and r['method'] == method and (r['steps'] == '128')]
        check(1, method, case, val, shown)
    val, = [float(r['endpoint_error']) for r in equal if r['case'] == 'rate_b9' and r['method'] == method and (r['budget'] == '256') and (r['cost_model'] == 'rhs_plus_jacobian') and (r['pilot_steps'] in ('0', '32'))]
    check(1, method, 'rate_b9_equal_work', val, published[-1])
for (m, p), pub in zip([('sd15', 'A'), ('sd15', 'B'), ('sdxl', 'A'), ('sdxl', 'B')], tab(2), strict=True):
    n = len({r['case_id'] for r in data if r['model'] == m})
    check(2, m + '/' + p, 'K', n, pub[0])
    for i, (method, shown) in enumerate(zip(('local_15', 'fullcost_local', 'propagation_15', 'fullcost_propagation'), [pub[1], pub[3], pub[4], pub[5]], strict=True)):
        sample = [r for r in data if r['model'] == m and r['panel'] == p and (r['method'] == method)]
        check(2, m + '/' + p, method, statistics.mean((float(r['latent_mse']) for r in sample)), shown)
        if i in (1, 3):
            steps, = {int(r['nfe']) for r in sample}
            check(2, m + '/' + p, method + '_nfe', steps, pub[2].split(' / ')[i // 2])
with open('typeset-tables.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow(['table', 'method_or_panel', 'column', 'computed', 'printed', 'agrees_at_printed_precision'])
    w.writerows(rows)
print('Table entries verified', sum((r[-1] for r in rows)), len(rows))
print('Disagreements', [r for r in rows if not r[-1]])
assert len(rows) == 44 and all((r[-1] for r in rows))
