"""Train the relation GNN on the extracted sequence-pair labels.

Usage:
    python work/gnn/train.py --data data/train --epochs 8 --out ckpt/gnn.pt
    python work/gnn/train.py --layers 0 --out ckpt/mlp.pt      # ablation: no MP
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import model as M  # noqa: E402


def load_shards(pattern):
    files = sorted(glob.glob(str(C.GNN_DIR / pattern / "part_*.pt")))
    if not files:
        raise SystemExit(f"no shards under {pattern}")
    out = []
    for f in files:
        out.extend(torch.load(f, weights_only=False))
    return out


def make_batches(ns, batch_size, rng, bucket=8):
    """Group samples of similar size so each batch has a predictable footprint."""
    order = np.argsort(ns, kind="stable")
    chunks = [order[k:k + batch_size] for k in range(0, len(order), batch_size)]
    if bucket > 1:                     # shuffle within a window of buckets
        win = [chunks[k:k + bucket] for k in range(0, len(chunks), bucket)]
        rng.shuffle(win)
        for w in win:
            rng.shuffle(w)
        chunks = [c for w in win for c in w]
    else:
        rng.shuffle(chunks)
    return [[int(i) for i in c] for c in chunks]


@torch.no_grad()
def evaluate(net, data, batches, device, max_batches=None):
    net.eval()
    tot, nb = 0.0, 0
    agg = {}
    for b in batches[:max_batches] if max_batches else batches:
        s = [data[i] for i in b]
        bt = M.collate(s, device)
        logits = net(bt["node"], bt["edge"], bt["efeat"], bt["pairs"],
                     bt["aux"], bt["clu"], bt["mib"])
        tot += float(M.loss_fn(logits, bt["cls"], bt["wgt"])) * len(b)
        a = M.accuracy(logits, bt["cls"], bt["kind"], bt["wgt"])
        for k, v in a.items():
            agg[k] = agg.get(k, 0.0) + v * len(b)
        nb += len(b)
    return tot / max(nb, 1), {k: v / max(nb, 1) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--out", default="ckpt/gnn.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    data = load_shards(args.data)
    if args.limit:
        data = data[:args.limit]
    rng.shuffle(data)
    nval = max(1, int(len(data) * args.val_frac))
    val, train = data[:nval], data[nval:]
    print(f"train {len(train)}  val {len(val)}  nodes/sample median "
          f"{int(np.median([d['n'] for d in data]))}")

    net = M.RelationGNN(hidden=args.hidden, layers=args.layers,
                        dropout=args.dropout).to(args.device)
    print(f"params {sum(p.numel() for p in net.parameters())/1e3:.1f}k  "
          f"layers {args.layers}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, math.ceil(len(train) / args.batch))
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.15)

    ns = [d["n"] for d in train]
    val_batches = make_batches([d["n"] for d in val], args.batch, np.random.default_rng(0), bucket=1)
    best = 1e9
    hist = []
    out = C.GNN_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(args.epochs):
        t0 = time.time()
        batches = make_batches(ns, args.batch, rng)
        if args.max_batches:
            batches = batches[:args.max_batches]
        net.train()
        run, nb = 0.0, 0
        acc = {}
        for bi, b in enumerate(batches):
            s = [train[i] for i in b]
            bt = M.collate(s, args.device)
            logits = net(bt["node"], bt["edge"], bt["efeat"], bt["pairs"],
                         bt["aux"], bt["clu"], bt["mib"])
            loss = M.loss_fn(logits, bt["cls"], bt["wgt"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss.detach()) * len(b)
            nb += len(b)
            a = M.accuracy(logits, bt["cls"], bt["kind"], bt["wgt"])
            for k, v in a.items():
                acc[k] = acc.get(k, 0.0) + v * len(b)
            if (bi + 1) % 50 == 0:
                print(f"  ep{ep} {bi+1}/{len(batches)} loss {run/nb:.4f} "
                      f"acc {acc.get('acc',0)/nb:.4f} imp {acc.get('acc_imp',0)/nb:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
        vl, va = evaluate(net, val, val_batches, args.device)
        rec = dict(epoch=ep, train_loss=run / max(nb, 1),
                   train_acc=acc.get("acc", 0) / max(nb, 1),
                   train_imp=acc.get("acc_imp", 0) / max(nb, 1),
                   val_loss=vl, **{f"val_{k}": v for k, v in va.items()},
                   secs=time.time() - t0)
        hist.append(rec)
        print(f"[ep {ep}] train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} "
              f"| val loss {vl:.4f} acc {va.get('acc',0):.4f} "
              f"imp {va.get('acc_imp',0):.4f} diag {va.get('acc_diag',0):.4f} "
              f"({rec['secs']:.0f}s)", flush=True)
        if vl < best:
            best = vl
            torch.save(dict(state=net.state_dict(),
                            cfg=dict(hidden=args.hidden, layers=args.layers,
                                     dropout=args.dropout),
                            epoch=ep, val=va, hist=hist), out)
            print(f"  saved {out} (val loss {vl:.4f})", flush=True)
    (out.parent / (out.stem + "_history.json")).write_text(json.dumps(hist, indent=1))


if __name__ == "__main__":
    main()
