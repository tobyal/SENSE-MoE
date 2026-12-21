"""Independent flow, neighborhood, relative and topology experts (Section III-B)."""

import torch
from torch import nn
from torch.nn import functional as F

# Initialization, calibration and routing all use Flow, Phys, Rel, Topo order.
DIMS = (42, 5 * 42, 5 * 42, 30)


def _gnorm(v, mask):
    if mask.any():
        vals = v[mask]
    else:
        vals = v
    mu = vals.mean()
    sd = vals.std(unbiased=False)
    if float(sd.item()) < 1e-4:
        return torch.zeros_like(v)
    return ((v - mu) / sd).clamp(-5.0, 5.0)


def compute_invariant_topology(src, dst, num_nodes):
    """Concatenate 12 structural features per endpoint and six per directed pair."""
    E = src.shape[0]
    device = src.device
    ones = torch.ones(E, device=device, dtype=torch.float32)

    d_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_out.index_add_(0, src, ones)
    d_in.index_add_(0, dst, ones)
    d_tot = d_out + d_in
    active = d_tot > 0
    n_active = float(active.sum().clamp(min=1).item())

    # Encode each ordered pair once to count repeated and reverse flows.
    N64 = int(num_nodes)
    fwd_key = src.to(torch.int64) * N64 + dst.to(torch.int64)
    uniq_keys, inv, counts = torch.unique(
        fwd_key, sorted=True, return_inverse=True, return_counts=True
    )
    m_fwd = counts[inv].to(torch.float32)

    # Reverse edge multiplicity lookup via sorted search
    rev_key = dst.to(torch.int64) * N64 + src.to(torch.int64)
    idx_rev = torch.searchsorted(uniq_keys, rev_key)
    idx_rev_clamped = idx_rev.clamp(max=max(len(uniq_keys) - 1, 0))
    has_rev = (idx_rev < len(uniq_keys)) & (uniq_keys[idx_rev_clamped] == rev_key)
    m_rev = torch.where(has_rev, counts[idx_rev_clamped].to(torch.float32), torch.zeros_like(m_fwd))

    # Unique in/out neighbor degree per node
    u_src = torch.div(uniq_keys, N64, rounding_mode="floor")
    u_dst = uniq_keys % N64
    u_ones = torch.ones(len(uniq_keys), device=device, dtype=torch.float32)
    q_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_out.index_add_(0, u_src, u_ones)
    q_in.index_add_(0, u_dst, u_ones)

    ld_out = torch.log1p(d_out)
    ld_in = torch.log1p(d_in)
    ld_tot = torch.log1p(d_tot)
    lq_out = torch.log1p(q_out)
    lq_in = torch.log1p(q_in)

    z_dout = _gnorm(ld_out, active)
    z_din = _gnorm(ld_in, active)
    z_dtot = _gnorm(ld_tot, active)
    z_qout = _gnorm(lq_out, active)
    z_qin = _gnorm(lq_in, active)

    asym_flow = (d_out - d_in) / (d_tot + 1.0)
    asym_peer = (q_out - q_in) / (q_out + q_in + 1.0)
    div_out = lq_out / (ld_out + 1e-4)
    div_in = lq_in / (ld_in + 1e-4)
    rel_share = torch.log1p(d_tot * (n_active / (2.0 * max(E, 1)))).clamp(max=6.0)

    # 1-hop neighbor mean of z_dtot and asym_flow (captures host structural role in neighborhood)
    neigh_z = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    neigh_a = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    neigh_z.index_add_(0, src, z_dtot[dst])
    neigh_z.index_add_(0, dst, z_dtot[src])
    neigh_a.index_add_(0, src, asym_flow[dst])
    neigh_a.index_add_(0, dst, asym_flow[src])
    dt_safe = d_tot.clamp(min=1.0)
    neigh_z = neigh_z / dt_safe
    neigh_a = neigh_a / dt_safe

    node_topo = torch.stack(
        [
            z_dout,
            z_din,
            z_dtot,
            z_qout,
            z_qin,
            asym_flow,
            asym_peer,
            div_out,
            div_in,
            rel_share,
            neigh_z,
            neigh_a,
        ],
        dim=1,
    )  # [N, 12]

    lm_fwd = torch.log1p(m_fwd)
    edge_topo = torch.stack(
        [
            lm_fwd / (ld_out[src] + 1e-4),
            lm_fwd / (ld_in[dst] + 1e-4),
            m_rev / (m_fwd + m_rev + 1.0),
            has_rev.to(torch.float32),
            (z_dout[src] - z_din[dst]).clamp(-5.0, 5.0),
            (z_qout[src] - z_qin[dst]).clamp(-5.0, 5.0),
        ],
        dim=1,
    )  # [E, 6]

    e_topo = torch.cat([node_topo[src], node_topo[dst], edge_topo], dim=1)  # [E, 30]
    return e_topo


def directed_1hop_means(src, dst, F_mat, num_nodes):
    """Compute separate directed outgoing and incoming 1-hop mean flow features per node."""
    E, D = F_mat.shape
    device = F_mat.device
    ones = torch.ones(E, device=device, dtype=F_mat.dtype)
    d_out = torch.zeros(num_nodes, device=device, dtype=F_mat.dtype)
    d_in = torch.zeros(num_nodes, device=device, dtype=F_mat.dtype)
    d_out.index_add_(0, src, ones)
    d_in.index_add_(0, dst, ones)

    s_out = torch.zeros((num_nodes, D), device=device, dtype=F_mat.dtype)
    s_in = torch.zeros((num_nodes, D), device=device, dtype=F_mat.dtype)
    s_out.index_add_(0, src, F_mat)
    s_in.index_add_(0, dst, F_mat)

    h_out = s_out / d_out.clamp(min=1.0).unsqueeze(1)
    h_in = s_in / d_in.clamp(min=1.0).unsqueeze(1)
    return h_out, h_in


def within_graph_affine_norm(X):
    """Standardize each feature within the current graph, zeroing constant dimensions."""
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, unbiased=False, keepdim=True)
    active = sd > 1e-4
    sd_safe = torch.where(active, sd, torch.ones_like(sd))
    X_hat = torch.where(active, (X - mu) / sd_safe, torch.zeros_like(X))
    return X_hat.clamp(-6.0, 6.0)


class ResMLP(nn.Module):
    def __init__(self, in_dim):
        hidden_dim = 128
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.gelu(h + self.block(h))
        return self.head(h)


def expert_inputs(src, dst, X, num_nodes):
    e_flow = X
    ho_p, hi_p = directed_1hop_means(src, dst, X, num_nodes)
    e_phys = torch.cat([X, ho_p[src], hi_p[dst], hi_p[src], ho_p[dst]], dim=1)

    Xh = within_graph_affine_norm(X)
    ho_r, hi_r = directed_1hop_means(src, dst, Xh, num_nodes)
    e_rel = torch.cat([Xh, ho_r[src], hi_r[dst], Xh - ho_r[src], Xh - hi_r[dst]], dim=1)

    e_topo = compute_invariant_topology(src, dst, num_nodes)
    return (e_flow, e_phys, e_rel, e_topo)
