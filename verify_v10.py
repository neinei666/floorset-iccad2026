"""Recheck v9c and v10b on the same inputs, alternating solve order by case.
Save layouts for inspection, and wall/CPU time of solve() only, excluding evaluation.
"""
import json
import time
from audit_v9 import cases, ev, evaluate_solution, SHAPELY_AVAILABLE


def main():
    assert SHAPELY_AVAILABLE
    loader = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    models = [loader._load_optimizer(str(ev.WORK/'optimizers'/file))
              for file in ('v9c_shared.py', 'v10_rows.py')]
    records = [json.loads((ev.VERSIONS/(v+'.json')).read_text())['cases']
               for v in ('v9c', 'v10b')]
    rows = []
    for idx, inputs, scoring in cases(loader):
        res = dict(idx=idx, constraints=inputs[5][:inputs[0]].int().tolist())
        for j in (idx%2, 1-idx%2):
            start = time.perf_counter()
            cpu = time.process_time()
            pos = models[j].solve(*inputs)
            rt, ct = time.perf_counter()-start, time.process_time()-cpu
            m = evaluate_solution(dict(positions=pos, runtime=1.), *scoring, median_runtime=1.)
            ref = records[j][idx]
            assert m.is_feasible and abs(m.cost-ref['cost']) < 1e-7, (idx,j,m.cost)
            assert (m.boundary_violations, m.grouping_violations, m.mib_violations) == (
                ref['v_boundary'], ref['v_grouping'], ref['v_mib'])
            res[['v9c','v10b'][j]] = dict(positions=pos, runtime=rt, cpu=ct)
        rows.append(res)
        if idx%20==0:
            print(idx, flush=True)
    assert len(rows)==100
    for k in ('v9c','v10b'):
        print(k, 'avg ms', sum(r[k]['runtime'] for r in rows)*10)
    (ev.VERSIONS/'v10_paired.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
