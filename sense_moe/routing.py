"""Expert-specific drift estimation and shift-calibrated routing (Section III-C)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .experts import DIMS, expert_inputs


class Reference(nn.Module):
    """Training distributions of graph summaries and sampled flows for one expert."""

    def __init__(self, dim):
        super().__init__()
        for name in ("mu", "lstd", "edge"):
            self.register_buffer(name + "_mean", torch.zeros(dim))
            self.register_buffer(name + "_std", torch.ones(dim))

    @staticmethod
    def summary(x):
        return x.mean(0), torch.log(x.std(0, unbiased=False) + 0.05)

    def fit(self, means, log_stds, flows):
        for name, values, floor in (
            ("mu", torch.stack(means), 0.15),
            ("lstd", torch.stack(log_stds), 0.15),
            ("edge", torch.cat(flows), 0.35),
        ):
            getattr(self, name + "_mean").copy_(values.mean(0))
            getattr(self, name + "_std").copy_(values.std(0, unbiased=False).clamp(min=floor))

    def forward(self, x):
        mu, lstd = self.summary(x)
        z_mu = (mu - self.mu_mean).abs() / self.mu_std
        z_ls = (lstd - self.lstd_mean).abs() / self.lstd_std
        z = 0.5 * (z_mu + z_ls)
        tail = torch.topk(z, max(1, z.numel() // 4)).values.mean()
        graph_shift = 0.65 * z.mean() + 0.35 * tail
        flow_shift = (((x - self.edge_mean) / self.edge_std) ** 2).mean(dim=1)
        return graph_shift, flow_shift


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.references = nn.ModuleList(Reference(d) for d in DIMS)
        self.register_buffer("expert_temps", torch.ones(4))
        self.register_buffer("val_prior", torch.zeros(4))
        self.raw_lambda_g = nn.Parameter(torch.tensor(0.5))
        self.tau_g = nn.Parameter(torch.tensor(1.3))
        self.raw_eta_e = nn.Parameter(torch.tensor(-0.8))
        self.tau_e = nn.Parameter(torch.tensor(2.0))
        self.raw_alpha_c = nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def fit_references(self, train, device):
        samples = [([], [], []) for _ in DIMS]
        for g in train:
            for x, (means, log_stds, flows) in zip(expert_inputs(*g.tensors(device)), samples):
                mu, lstd = Reference.summary(x)
                means.append(mu)
                log_stds.append(lstd)
                flows.append(x[:: max(1, len(x) // 500)])
        for ref, sample in zip(self.references, samples):
            ref.fit(*sample)

    def forward(self, inputs, logits):
        shifts = [ref(x) for ref, x in zip(self.references, inputs)]
        dg = torch.stack([g for g, _ in shifts])
        de = torch.stack([e for _, e in shifts], dim=1)
        temps = self.expert_temps.clamp(0.5, 5.0)
        calibrated = torch.stack([z / t for z, t in zip(logits, temps)], dim=1)
        probs = F.softmax(calibrated, dim=-1)
        entropy = -(probs * torch.log(probs.clamp(min=1e-7))).sum(-1) / math.log(2.0)
        confidence = (1.0 - entropy).clamp(0, 1)

        # The graph penalty includes excess drift relative to the least shifted expert.
        absolute = F.softplus(dg - self.tau_g)
        relative = (dg - dg.min()).clamp(min=0.0)
        graph_penalty = (1.0 + F.softplus(self.raw_lambda_g)) * (0.5 * absolute + 0.5 * relative)
        flow_penalty = F.softplus(self.raw_eta_e) * F.softplus(
            torch.log1p(de.clamp(min=0.0)) - self.tau_e
        )
        score = self.val_prior + 1.5 * torch.sigmoid(self.raw_alpha_c) * confidence.detach()
        weights = F.softmax(score - graph_penalty - flow_penalty, dim=-1)
        return (weights.unsqueeze(-1) * probs).sum(dim=1).clamp(1e-7, 1.0 - 1e-7)
