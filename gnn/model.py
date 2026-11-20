"""Relation GNN: message passing over the connection graph, then a pairwise head.

Pure PyTorch (no torch_geometric): each sample is a flat graph, so batching is
simple concatenation with offset indices.

The output is a 4-class distribution per unordered pair, i.e. exactly the
relative placement of the two blocks in a sequence pair:

    0 i left of j | 1 i below j | 2 j below i | 3 j left of i
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as nnf

NODE_DIM = 21
EDGE_DIM = 3
AUX_DIM = 2
NCLS = 4


def mlp(d_in, d_hid, d_out, act=nn.GELU):
    return nn.Sequential(nn.Linear(d_in, d_hid), act(), nn.Linear(d_hid, d_out))


class RelationGNN(nn.Module):
    def __init__(self, node_dim=NODE_DIM, edge_dim=EDGE_DIM, aux_dim=AUX_DIM,
                 hidden=128, layers=3, dropout=0.0):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(node_dim, hidden), nn.GELU(),
                                      nn.Linear(hidden, hidden))
        self.edge_enc = mlp(edge_dim, hidden, hidden)
        self.msg = nn.ModuleList([mlp(3 * hidden, hidden, hidden) for _ in range(layers)])
        self.upd = nn.ModuleList([mlp(2 * hidden, hidden, hidden) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        pair_in = 3 * hidden + node_dim + aux_dim + 2
        self.pair = nn.Sequential(nn.Linear(pair_in, hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(),
                                  nn.Linear(hidden // 2, NCLS))

    def encode(self, node, edge, efeat):
        h = self.node_enc(node)
        if edge.numel():
            src, dst = edge[:, 0], edge[:, 1]
            e = self.edge_enc(efeat.float())
            cnt = torch.zeros(node.shape[0], 1, dtype=h.dtype, device=h.device)
            cnt.index_add_(0, src, torch.ones(edge.shape[0], 1, dtype=h.dtype, device=h.device))
            cnt.clamp_(min=1.0)
            for l in range(len(self.msg)):
                m = self.msg[l](torch.cat([h[src], h[dst], e], dim=-1))
                agg = torch.zeros_like(h)
                agg.index_add_(0, src, m)
                agg = agg / cnt
                h = h + self.drop(self.upd[l](torch.cat([h, agg], dim=-1)))
                h = self.norm[l](h)
        return h

    def forward(self, node, edge, efeat, pairs, aux, clu, mib):
        h = self.encode(node, edge, efeat)
        i, j = pairs[:, 0], pairs[:, 1]
        hi, hj = h[i], h[j]
        same = torch.stack([(clu[i] == clu[j]) & (clu[i] > 0),
                            (mib[i] == mib[j]) & (mib[i] > 0)], dim=-1).float()
        feat = torch.cat([hi, hj, hi * hj, torch.abs(node[i] - node[j]),
                          aux.float(), same], dim=-1)
        return self.pair(feat)


# ------------------------------------------------------------------ batching
def collate(samples, device="cpu"):
    """Concatenate variable-size graphs into one flat batch."""
    node, edge, efeat, pairs, aux, cls, wgt, kind, clu, mib = [], [], [], [], [], [], [], [], [], []
    noff = 0
    for s in samples:
        n = int(s["n"])
        node.append(torch.as_tensor(s["node"], dtype=torch.float32))
        e = torch.as_tensor(s["edge"], dtype=torch.long) + noff
        edge.append(e)
        efeat.append(torch.as_tensor(s["efeat"], dtype=torch.float32))
        ii, jj = torch.triu_indices(n, n, 1)
        pairs.append(torch.stack([ii + noff, jj + noff], dim=1))
        aux.append(torch.as_tensor(s["aux"], dtype=torch.float32))
        cls.append(torch.as_tensor(s["cls"], dtype=torch.long))
        wgt.append(torch.as_tensor(s["wgt"], dtype=torch.float32))
        kind.append(torch.as_tensor(s["kind"], dtype=torch.long))
        clu.append(torch.as_tensor(s["clu"], dtype=torch.long))
        mib.append(torch.as_tensor(s["mib"], dtype=torch.long))
        noff += n
    cat = lambda xs, d=None: torch.cat(xs, dim=0).to(device)  # noqa: E731
    out = dict(node=cat(node), edge=cat(edge).reshape(-1, 2), efeat=cat(efeat),
               pairs=cat(pairs).reshape(-1, 2), aux=cat(aux), cls=cat(cls),
               wgt=cat(wgt), kind=cat(kind), clu=cat(clu), mib=cat(mib))
    out["nnode"] = int(out["node"].shape[0])
    return out


def loss_fn(logits, cls, wgt):
    ce = nnf.cross_entropy(logits, cls, reduction="none")
    return (ce * wgt).sum() / wgt.sum().clamp(min=1e-6)


@torch.no_grad()
def accuracy(logits, cls, kind=None, wgt=None):
    pred = logits.argmax(dim=-1)
    out = dict(acc=float((pred == cls).float().mean()))
    if kind is not None:
        imp = kind > 0
        if imp.any():
            out["acc_imp"] = float((pred[imp] == cls[imp]).float().mean())
        if (~imp).any():
            out["acc_diag"] = float((pred[~imp] == cls[~imp]).float().mean())
    if wgt is not None:
        w = wgt.clamp(min=0)
        out["acc_w"] = float(((pred == cls).float() * w).sum() / w.sum().clamp(min=1e-6))
    return out
