"""Chronological flow graphs with training-set feature scaling."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATASETS = (
    "unsw_nb15",
    "ton_iot",
    "cic_ids2018",
    "bot_iot_strict",
    "cic_infiltration",
    "ton_iot_crossday",
)
SEEDS = (42, 100, 202)


@dataclass
class FlowGraph:
    src: np.ndarray
    dst: np.ndarray
    X: np.ndarray
    y: np.ndarray
    num_nodes: int
    eval_mask: np.ndarray

    def tensors(self, device):
        return tuple(torch.as_tensor(a, device=device) for a in (self.src, self.dst, self.X)) + (
            self.num_nodes,
        )


def graph(src, dst, x, y):
    """Assign contiguous node IDs in a window, including after edge removal."""
    nodes, indices = np.unique(np.concatenate([src, dst]), return_inverse=True)
    s, t = np.split(indices.astype(np.int64), 2)
    return FlowGraph(s, t, x, y, len(nodes), np.ones(len(y), dtype=bool))


def load_graphs(dataset, scaler=None):
    path = Path("data/processed") / f"{dataset}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python prepare.py first.")
    with np.load(path) as data:
        x, src, dst, y = data["X"], data["src"], data["dst"], data["y"].astype(np.int64)
        size = int(data["graph_size"])
        split = data["split_per_graph"]
    if len(x) != size * len(split) or x.shape[1] != 42 or set(split) != {0, 1, 2}:
        raise ValueError(f"Unexpected graph layout in {path}")
    if scaler is None:
        train = x[np.repeat(split == 0, size)]
        mu = train.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = train.std(axis=0, dtype=np.float64).astype(np.float32)
        scaler = (torch.from_numpy(mu), torch.from_numpy(np.where(std < 1e-6, 1.0, std)))
    mu, std = (v.numpy() for v in scaler)
    x = np.clip((x - mu) / std, -10, 10).astype(np.float32)
    groups = ([], [], [])
    for i, group in enumerate(split):
        idx = slice(i * size, (i + 1) * size)
        groups[group].append(graph(src[idx], dst[idx], x[idx], y[idx]))
    return (*groups, scaler)
