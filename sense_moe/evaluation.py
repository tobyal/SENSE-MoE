"""Seven graph settings and the three main comparisons (Section IV-B)."""

import csv
from decimal import Decimal
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from .data import FlowGraph, graph

PROTOCOLS = (
    "P0_IID",
    "P1_StatDrift",
    "P2_ScaleDown",
    "P3_JointDrift",
    "P4_Unseen_MultScale",
    "P5_IndepBG",
    "P6_IndepBG",
)


def background(val):
    """Only benign validation flows can supply background features."""
    pool = np.concatenate([g.X[g.y == 0] for g in val])
    if not len(pool):
        raise ValueError("No benign validation flows for graph expansion")
    if len(pool) > 50_000:
        pool = pool[np.random.default_rng(12345).choice(len(pool), 50_000, replace=False)]
    return pool


def _drop(g, x, rng):
    rate = rng.uniform(0.15, 0.35)
    keep = rng.random(len(x)) <= rate
    if keep.sum() < 50:
        keep[:50] = True
    return graph(g.src[keep], g.dst[keep], x[keep], g.y[keep])


def _expand(g, x, pool, rng, shift=None):
    n, d = x.shape
    extra = (int(rng.integers(3, 6)) - 1) * n
    context = pool[rng.integers(0, len(pool), size=extra)]
    if shift is None:
        context = context + rng.normal(0, 0.10, size=(extra, d)).astype(np.float32)
    else:
        scale, bias = shift
        context = context * scale + bias + rng.normal(0, 0.35, size=(extra, d)).astype(np.float32)
    # Attach to existing pairs by activity, rewiring a fifth of destinations.
    pick = rng.integers(0, n, size=extra)
    dst = g.dst[pick]
    rewire = rng.random(extra) < 0.20
    dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
    return FlowGraph(
        np.concatenate([g.src, g.src[pick]]),
        np.concatenate([g.dst, dst]),
        np.concatenate([x, context]),
        np.concatenate([g.y, np.zeros(extra, dtype=np.int64)]),
        g.num_nodes,
        np.arange(n + extra) < n,
    )


def drift(g, protocol, rng, pool=None):
    x = g.X
    dims = (1, x.shape[1])
    if protocol == "P0_IID":
        return g
    if protocol in ("P1_StatDrift", "P3_JointDrift"):
        limit = 1.2 if protocol == "P1_StatDrift" else 1.0
        bias = rng.uniform(-limit, limit, size=dims).astype(np.float32)
        sigma = rng.uniform(0.2, limit, size=dims).astype(np.float32)
        x = x + bias + rng.normal(0, 1, size=x.shape).astype(np.float32) * sigma
    elif protocol in ("P4_Unseen_MultScale", "P6_IndepBG"):
        limit = 0.9 if protocol == "P4_Unseen_MultScale" else 0.8
        scale = np.exp(rng.uniform(-limit, limit, size=dims)).astype(np.float32)
        bias = rng.uniform(-0.8, 0.8, size=dims).astype(np.float32)
        x = x * scale + bias + rng.normal(0, 0.35, size=x.shape).astype(np.float32)
        if protocol == "P6_IndepBG":
            if rng.random() < 0.5:
                return _expand(g, x, pool, rng, (scale, bias))
            return _drop(g, x, rng)
    elif protocol == "P5_IndepBG":
        return _expand(g, x, pool, rng)
    elif protocol != "P2_ScaleDown":
        raise ValueError(protocol)
    if protocol in ("P2_ScaleDown", "P3_JointDrift"):
        return _drop(g, x, rng)
    return FlowGraph(g.src, g.dst, x, g.y, g.num_nodes, g.eval_mask)


@torch.no_grad()
def evaluate(model, val, test, device):
    """Pool retained original flows across graphs before computing each metric."""
    model.eval()
    pool = background(val)
    for i, protocol in enumerate(PROTOCOLS):
        rng = np.random.default_rng(2026 + 100 * i)
        labels, probs = [], []
        for original in test:
            g = drift(original, protocol, rng, pool)
            p = model(*g.tensors(device))[:, 1].cpu().numpy()
            labels.append(g.y[g.eval_mask])
            probs.append(p[g.eval_mask])
        y = np.concatenate(labels)
        p = np.nan_to_num(np.concatenate(probs), nan=0.5, posinf=1.0, neginf=0.0)
        pred = (p >= 0.5).astype(np.int64)
        f1 = f1_score(y, pred, average="macro", zero_division=0)
        yield protocol, round(float(f1), 4), round(float(accuracy_score(y, pred)), 4)


def report(rows, datasets, seeds):
    expected = {(d, s, p) for d in datasets for s in seeds for p in PROTOCOLS}
    if len(rows) != len(expected) or {(d, s, p) for d, s, p, _, _ in rows} != expected:
        raise ValueError("Incomplete or duplicate test settings")
    single = len(datasets) == 1
    name = f"{datasets[0]}_{seeds[0]}" if single else "results"
    path = Path("outputs") / f"{name}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "seed", "protocol", "macro_f1", "acc"])
        for d, s, p, f1, acc in rows:
            writer.writerow([d, s, p, f"{f1:.4f}", f"{acc:.4f}"])
    if single:
        print(f"{name}  Macro-F1  ACC")
        for _, _, p, f1, acc in rows:
            print(f"{p}  {f1:.4f}  {acc:.4f}")
        return

    # Average the recorded four-decimal values exactly, including rounding ties.
    def avg(settings, subset=datasets):
        return mean(Decimal(str(f1)) for d, _, p, f1, _ in rows if d in subset and p in settings)

    def show(table, values):
        print(f"Table {table} | SENSE-MoE | " + " | ".join(f"{v:.4f}" for v in values))

    unseen = PROTOCOLS[4:]
    show(
        "I",
        [
            avg(PROTOCOLS[:1]),
            avg(PROTOCOLS[1:4]),
            avg(unseen),
            avg(PROTOCOLS),
            mean(Decimal(str(acc)) for _, _, _, _, acc in rows),
        ],
    )
    show("II", [avg(unseen, [d]) for d in datasets] + [avg(unseen)])
    show("III", [avg([p]) for p in unseen] + [avg(unseen)])
