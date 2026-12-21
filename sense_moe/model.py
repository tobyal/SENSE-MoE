"""SENSE-MoE binary flow classifier."""

from torch import nn

from .experts import DIMS, ResMLP, expert_inputs
from .routing import Router


class SENSEMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(ResMLP(d) for d in DIMS)
        self.router = Router()

    def expert_logits(self, inputs):
        return tuple(expert(x) for expert, x in zip(self.experts, inputs))

    def forward(self, src, dst, x, num_nodes):
        inputs = expert_inputs(src, dst, x, num_nodes)
        return self.router(inputs, self.expert_logits(inputs))
