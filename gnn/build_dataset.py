"""Build the training set for the relation GNN from floorset_lite.

For every sampled ground-truth layout we store

    node   (n, 21)  float32   node features
    edge   (E, 2)   int32     b2b edges (both ways) followed by kNN edges
    efeat  (E, 3)   float32   [weight, weight, is_b2b] / [1/d, d, 0]
    cls    (P,)     int8      4-class relation label for the P = n(n-1)/2 pairs
    wgt    (P,)     float16   importance weight of that pair
    aux    (P, 2)   float16   [b2b weight, common neighbours / n]

The canonical pair order is np.triu_indices(n, 1), so no index arrays are stored.

Usage:
    python work/gnn/build_dataset.py --start 0 --count 12000 --out data/train
    python work/gnn/build_dataset.py --start 900000 --count 600 --out data/val
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import features as F  # noqa: E402
import labels as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--max-n", type=int, default=120)
    args = ap.parse_args()

    ds = C.train_dataset()
    out = C.GNN_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)

    samples = []
    stats = dict(cycle=0, ok=0, n=[], cls=np.zeros(4, dtype=np.int64), wsum=[])
    t0 = time.time()
    shard_id = 0

    def flush():
        nonlocal shard_id, samples
        if not samples:
            return
        p = out / f"part_{args.start:07d}_{shard_id:04d}.pt"
        torch.save(samples, p)
        shard_id += 1
        samples = []

    import torch
    for k in range(args.count):
        idx = args.start + k
        try:
            s = ds[idx]
        except Exception:
            continue
        area, b2b, p2b, pins, cons = s["input"]
        _tree, fp, _met = s["label"]
        fp = np.asarray(fp, dtype=np.float64)
        n = int((np.asarray(area) != -1).sum())
        if n < 3 or n > args.max_n or fp.shape[0] < n:
            continue
        w, h, x, y = C.rects_from_fp(fp, n)
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(h)):
            continue
        lab = L.case_labels(x, y, w, h, np.asarray(cons)[:n], return_sp=True)
        if lab is None:
            stats["cycle"] += 1
            continue
        feats = F.case_features(area, b2b, p2b, pins, cons)
        aux = F.pair_aux(feats, lab["I"], lab["J"])
        samples.append(dict(
            n=n,
            node=feats["node"],
            edge=feats["edge"].astype(np.int32),
            efeat=feats["efeat"].astype(np.float16),
            cls=lab["cls"].astype(np.int8),
            wgt=lab["weight"].astype(np.float16),
            aux=np.stack([aux[:, 0], aux[:, 1]], axis=1).astype(np.float16),
            kind=lab["kind"].astype(np.int8),
            clu=feats["clu"].astype(np.int16),
            mib=feats["mib"].astype(np.int16),
        ))
        stats["ok"] += 1
        stats["n"].append(n)
        stats["cls"] += np.bincount(lab["cls"], minlength=4)
        stats["wsum"].append(float(lab["weight"].sum()))
        if len(samples) >= args.shard:
            flush()
        if (k + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{args.count} ok={stats['ok']} cycle={stats['cycle']} "
                  f"{el:.0f}s ({1000*el/max(stats['ok'],1):.1f} ms/sample)", flush=True)
    flush()

    ns = stats["n"]
    print(f"\nwrote {stats['ok']} samples in {shard_id} shards to {out}")
    print(f"cycles {stats['cycle']}")
    if ns:
        print(f"n: min {min(ns)} median {int(np.median(ns))} max {max(ns)}")
        tot = stats["cls"].sum()
        names = ["left", "below", "above", "right"]
        print("class balance: " + "  ".join(
            f"{nm} {100.0*v/tot:.1f}%" for nm, v in zip(names, stats["cls"])))
        print(f"mean pair weight sum per case: {np.mean(stats['wsum']):.0f}")


if __name__ == "__main__":
    main()
