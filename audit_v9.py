"""Offline audit only. Compare v8, v9a and a reference-aware pick in the same pool."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
import run_eval as ev
from iccad2026_evaluate import SHAPELY_AVAILABLE, evaluate_solution, compute_total_score


def cases(evaluator):
    evaluator._load_dataset()
    for idx in range(len(evaluator.dataset)):
        sample = evaluator.dataset[idx]
        area, b2b, p2b, pins, cons = sample["input"]
        n = int((area != -1).sum())
        base, gt = evaluator._extract_baseline(idx, sample["label"], b2b, p2b, pins, n)
        tgt = torch.full((n, 4), -1.)
        for i in range(n):
            if cons[i,1]:
                tgt[i] = torch.tensor(gt[i])
            elif cons[i,0]:
                tgt[i,2:] = torch.tensor(gt[i][2:])
        yield idx, (n, area, b2b, p2b, pins, cons, tgt), (base, cons, b2b, p2b, pins, area, gt)


def main():
    assert SHAPELY_AVAILABLE
    evaluator = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    opt = evaluator._load_optimizer(str(ev.WORK/'optimizers/v9a_rerank.py'))
    opt.capture = True
    original, result = [json.loads((ev.VERSIONS/(s+'.json')).read_text())['cases']
                        for s in ('v8_repeat', 'v9a')]
    rows, layouts = [], []
    for idx, inputs, scoring in cases(evaluator):
        opt.last_pool = None
        output = opt.solve(*inputs)
        d = opt.last_pool
        assert d is not None and np.array_equal(d['positions'][d['chosen']], output)
        ref = scoring[0]
        gh = d['hpwl']/ref['hpwl_baseline'] - 1
        ga = d['bbox']/ref['area_baseline'] - 1
        q = 1+.5*(gh.clip(min=0) + ga.clip(min=0))
        costs = np.where(d['valid'], np.minimum(9.999999, q*np.exp(2*d['v_rel'])), 10.)
        a, b, c = int(d['original']), int(d['chosen']), int(costs.argmin())
        for j, case in [(a, original[idx]), (b, result[idx])]:
            assert case['feasible'] and abs(case['cost']-costs[j]) < 1e-7, (idx, case['cost'], costs[j])
            for key in ('v_boundary','v_mib','v_grouping'):
                assert d[key][j] == case[key], (idx, key)
        m = evaluate_solution(dict(positions=d['positions'][c].tolist(), runtime=1.),
                              *scoring, median_runtime=1.)
        assert m.is_feasible and abs(m.cost-costs[c]) < 1e-7, (idx,m.cost,costs[c])
        rows.append(dict(idx=idx, n=inputs[0], candidates=len(costs), valid=int(sum(d['valid'])),
                         v8_id=a, v9a_id=b, offline_id=c, v8=float(costs[a]), v9a=float(costs[b]),
                         offline=m.cost, min_v=float(d['v_rel'][d['valid']].min()),
                         offline_v=m.violations_relative, offline_h=m.hpwl_gap, offline_a=m.area_gap))
        layouts.append(dict(idx=idx, positions=output))
        if idx%20==0:
            print(idx, rows[-1], flush=True)
    assert len(rows) == len(result) == len(original)
    rec = {'cases': rows}
    for k in ('v8', 'v9a', 'offline'):
        rec[k] = compute_total_score([r[k] for r in rows], [r['n'] for r in rows])
        print(k, rec[k])
    (ev.VERSIONS/'v9_pool.json').write_text(json.dumps(rec, indent=1))
    (ev.VERSIONS/'v9a_layouts.json').write_text(json.dumps(layouts))


if __name__ == '__main__':
    main()
