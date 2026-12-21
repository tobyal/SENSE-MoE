"""Expert selection, temperature calibration and router training (Section III-D)."""

import math
from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from .evaluation import drift
from .experts import expert_inputs
from .model import SENSEMoE


def _class_weights(train_graphs, device):
    ys = np.concatenate([g.y for g in train_graphs])
    n0 = max(int((ys == 0).sum()), 1)
    n1 = max(int((ys == 1).sum()), 1)
    w0 = math.sqrt((n0 + n1) / (2.0 * n0))
    w1 = math.sqrt((n0 + n1) / (2.0 * n1))
    return torch.tensor(
        [min(max(w0, 0.5), 4.0), min(max(w1, 0.5), 4.0)], device=device, dtype=torch.float32
    )


def _augment_s1(src, dst, X, y, num_nodes):
    device = X.device
    E = X.shape[0]
    X_aug = X + torch.randn_like(X) * 0.15
    a = float(torch.empty(1).uniform_(0.6, 1.0).item())
    if a < 0.99:
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[: min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes


def _augment_s2(src, dst, X, y, num_nodes):
    """Sample a bias/noise shift, edge removal, both, or neither."""
    device = X.device
    E, D = X.shape
    mode = int(np.random.randint(0, 4))
    X_aug = X
    if mode in (0, 2):
        b = (torch.rand((1, D), device=device) * 2.0 - 1.0) * 1.2
        sig = torch.rand((1, D), device=device) * 1.0
        X_aug = X + b + torch.randn_like(X) * sig
    if mode in (1, 2):
        a = float(torch.empty(1).uniform_(0.2, 1.0).item())
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[: min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes


def _validation(val):
    bundle = [val]
    for seed, setting in ((777, "P1_StatDrift"), (778, "P2_ScaleDown")):
        rng = np.random.default_rng(seed)
        bundle.append([drift(g, setting, rng) for g in val])
    return bundle


@torch.no_grad()
def _scores(model, bundle, device, *, experts):
    """Give clean, perturbed and reduced validation graphs equal weight."""
    model.eval()
    scores = []
    for graphs in bundle:
        predictions = []
        labels = []
        for g in graphs:
            inputs = g.tensors(device)
            if experts:
                logits = model.expert_logits(expert_inputs(*inputs))
                pred = torch.stack([z[:, 1] > z[:, 0] for z in logits], dim=1)
            else:
                pred = model(*inputs)[:, 1:] >= 0.5
            labels.append(g.y[g.eval_mask])
            predictions.append(pred.cpu().numpy()[g.eval_mask])
        y = np.concatenate(labels)
        scores.append(
            [
                f1_score(y, p, average="macro", zero_division=0)
                for p in np.concatenate(predictions).astype(np.int64).T
            ]
        )
    return np.mean(scores, axis=0)


def _train_experts(model, train, bundle, cw, device):
    params = list(model.experts.parameters())
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36)
    best = np.full(4, -1.0)
    states = [None] * 4
    for epoch in range(36):
        model.train()
        for i in np.random.permutation(len(train)):
            src, dst, x, y, n = _augment_s1(*train[i])
            opt.zero_grad()
            logits = model.expert_logits(expert_inputs(src, dst, x, n))
            loss = sum(F.cross_entropy(z, y, weight=cw) for z in logits)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        schedule.step()
        if (epoch + 1) % 2 == 0:
            for k, score in enumerate(_scores(model, bundle, device, experts=True)):
                if score > best[k]:
                    best[k] = score
                    states[k] = deepcopy(model.experts[k].state_dict())
    for expert, state in zip(model.experts, states):
        expert.load_state_dict(state)
    return best


def _calibrate(model, val, best, device):
    model.eval()
    with torch.no_grad():
        outputs = [model.expert_logits(expert_inputs(*g.tensors(device))) for g in val]
    y = torch.as_tensor(np.concatenate([g.y for g in val]), device=device)
    clean = []
    for k, parts in enumerate(zip(*outputs)):
        logits = torch.cat(parts)
        pred = logits.argmax(-1).cpu().numpy()
        clean.append(f1_score(y.cpu().numpy(), pred, average="macro", zero_division=0))
        log_t = torch.zeros((), device=device, requires_grad=True)
        opt = torch.optim.Adam([log_t], lr=0.1)
        for _ in range(50):
            opt.zero_grad()
            loss = F.cross_entropy(logits / log_t.exp().clamp(0.5, 5.0), y)
            loss.backward()
            opt.step()
        model.router.expert_temps[k] = log_t.detach().exp().clamp(0.5, 5.0)

    # Preserve the precision of the clean validation scores used for the prior.
    q = np.clip(
        0.5 * np.array(clean, dtype=np.float32).astype(np.float64) + 0.5 * best, 0.30, 0.992
    )
    prior = np.log(q / (1.0 - q))
    prior = np.clip(0.45 * (prior - prior.mean()), -2.0, 2.0)
    model.router.val_prior.copy_(torch.as_tensor(prior, dtype=torch.float32, device=device))


def _train_router(model, train, bundle, cw, device):
    model.experts.requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.router.parameters(), lr=0.02, weight_decay=0.0)
    # The initial router is also a candidate.
    best = _scores(model, bundle, device, experts=False)[0]
    state = deepcopy(model.router.state_dict())
    for epoch in range(12):
        model.router.train()
        for i in np.random.permutation(len(train)):
            src, dst, x, y, n = _augment_s2(*train[i])
            opt.zero_grad()
            probs = model(src, dst, x, n)
            loss = F.nll_loss(torch.log(probs.clamp(min=1e-7)), y, weight=cw)
            loss.backward()
            opt.step()
        if (epoch + 1) % 2 == 0:
            score = _scores(model, bundle, device, experts=False)[0]
            if score > best:
                best = score
                state = deepcopy(model.router.state_dict())
    model.router.load_state_dict(state)


def train_model(train, val, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SENSEMoE().to(device)
    model.router.fit_references(train, device)
    cw = _class_weights(train, device)
    bundle = _validation(val)
    batches = [
        (*g.tensors(device)[:3], torch.as_tensor(g.y, device=device), g.num_nodes) for g in train
    ]
    best = _train_experts(model, batches, bundle, cw, device)
    _calibrate(model, val, best, device)
    _train_router(model, batches, bundle, cw, device)
    return model.eval()
