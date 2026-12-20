"""v8: Stage-2 solver -- relation GNN -> sequence pair -> legal layout.

Pipeline
    pins / connectivity / constraints
        -> 21 node features + kNN graph                (gnn/features.py)
        -> 3-layer message passing, pairwise 4-class head (gnn/model.py)
        -> Gamma+ / Gamma- by Borda order + boundary repair (gnn/spbuild.py)
        -> row-fill legalisation with pinned obstacles    (gnn/place.py)

Weights come from `gnn/ckpt/gnn.pt`, trained on sequence pairs extracted from
ground-truth layouts of floorset_lite (see gnn/build_dataset.py).
"""
import sys
from pathlib import Path

import numpy as np
import torch

_WORK = Path(__file__).resolve().parents[1]
_GNN = _WORK / "gnn"
for _p in (str(_GNN), str(_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import __main__ as _main

    FloorplanOptimizer = _main.FloorplanOptimizer
except (AttributeError, ImportError):
    from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402

import common as C  # noqa: E402  (also puts FloorSet on sys.path)
import features as F  # noqa: E402
import model as M  # noqa: E402
import place as PL  # noqa: E402
import spbuild as SB  # noqa: E402

CKPT = _GNN / "ckpt" / "gnn.pt"
_NET = None


def _load(verbose=False):
    global _NET
    if _NET is not None:
        return _NET
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3),
                        dropout=0.0)
    net.load_state_dict(ck["state"])
    net.eval()
    _NET = net
    if verbose:
        print(f"[v8] loaded {CKPT} (epoch {ck.get('epoch')})")
    return net


@torch.no_grad()
def predict_pair_probs(net, area, b2b, p2b, pins, cons):
    feats = F.case_features(area, b2b, p2b, pins, cons)
    n = feats["n"]
    P = n * (n - 1) // 2
    aux = F.pair_aux(feats, *np.triu_indices(n, 1))[:, :2]
    sample = dict(n=n, node=feats["node"], edge=feats["edge"].astype(np.int32),
                  efeat=feats["efeat"].astype(np.float16),
                  aux=aux.astype(np.float16),
                  cls=np.zeros(P, np.int8), wgt=np.ones(P, np.float16),
                  kind=np.zeros(P, np.int8),
                  clu=feats["clu"].astype(np.int16), mib=feats["mib"].astype(np.int16))
    bt = M.collate([sample], "cpu")
    logits = net(bt["node"], bt["edge"], bt["efeat"], bt["pairs"], bt["aux"],
                 bt["clu"], bt["mib"])
    return torch.softmax(logits, dim=-1).numpy()


class GNNOptimizer(FloorplanOptimizer):
    select_pool = None  # v8 keeps its single-candidate selection
    row_order = None
    share_shapes = None

    def __init__(self, verbose=False, dens=0.96, lam=3.0, boundary_repair=True):
        super().__init__(verbose)
        self.dens = dens
        self.lam = lam
        self.boundary_repair = boundary_repair
        self.net = _load(verbose)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        n = block_count
        cons = constraints[:n].cpu().numpy() if constraints is not None else np.zeros((n, 5))
        area = np.asarray(area_targets[:n], dtype=float)
        wl = np.sqrt(np.maximum(area, 1e-6))
        hl = wl.copy()
        pre_xy = {}
        if target_positions is not None:
            tp = target_positions
            for i in range(n):
                tw, th = float(tp[i][2]), float(tp[i][3])
                if tw > 0 and th > 0:
                    wl[i], hl[i] = tw, th
                    if cons.shape[1] > 1 and cons[i, 1] != 0:
                        pre_xy[i] = (float(tp[i][0]), float(tp[i][1]))

        if n <= 2:                    # degenerate: fall back to a plain shelf
            x = 0.0
            out = []
            for i in range(n):
                out.append((x, 0.0, wl[i], hl[i]))
                x += wl[i]
            return out

        probs = predict_pair_probs(self.net, area_targets, b2b_connectivity,
                                   p2b_connectivity, pins_pos, constraints[:n])
        I, J = np.triu_indices(n, 1)
        Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, probs)
        gp = SB.order_from_probs(Pp)
        gm = SB.order_from_probs(Pm)
        if self.boundary_repair and cons.shape[1] > 4:
            gm = SB.boundary_repair(gm, gp, cons[:, 4].astype(int))

        pos = PL.place(gp, gm, area, cons, wl, hl, pre_xy, dens=self.dens,
                       b2b=b2b_connectivity, p2b=p2b_connectivity, pins=pins_pos,
                       lam=self.lam, select_pool=self.select_pool, row_order=self.row_order,
                       share_shapes=self.share_shapes)
        return pos
