"""Prior-anchored ADM for the frozen LIBERO FastWAM action expert."""

import torch
from torch import nn


PRIOR = (0.0, 0.0, 1.0, 0.0, 1.0)
DRAWER = "open_the_middle_drawer_of_the_cabinet"
ADAPTER_LAYERS = 4
ADAPTER_WIDTH = 1024


def belief_features(belief):
    """Encode a two-dimensional Gaussian by its mean, log variances and correlation."""
    mu0, mu1, p00, p01, p11 = belief.float().unbind(dim=-1)
    p00, p11 = p00.clamp_min(1e-12), p11.clamp_min(1e-12)
    rho = (p01 / (p00 * p11).sqrt()).clamp(-0.999999, 0.999999)
    return torch.stack((mu0, mu1, p00.log(), p11.log(), rho.atanh()), dim=-1)


def pack_belief(mean, covariance):
    """Extract the five raw belief values from a full Gain-HiP joint posterior."""
    return torch.stack((
        mean[..., -2], mean[..., -1], covariance[..., -2, -2],
        covariance[..., -2, -1], covariance[..., -1, -1],
    ), dim=-1)


class AnchoredADM(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        center = torch.as_tensor(center, dtype=torch.float32)
        scale = torch.as_tensor(scale, dtype=torch.float32)
        if (center.shape != (5,) or scale.shape != (5,) or not torch.isfinite(center).all()
                or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError("ADM requires five finite train-only offsets and positive scales")
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("prior", torch.tensor(PRIOR))
        self.encoder = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.heads = nn.ModuleList(nn.Linear(64, 2 * ADAPTER_WIDTH, bias=False) for _ in range(ADAPTER_LAYERS))
        for head in self.heads:
            nn.init.zeros_(head.weight)

    def forward(self, belief):
        if belief.ndim != 2 or belief.shape[1] != 5:
            raise ValueError("ADM belief must have shape [batch, 5]")
        belief = belief.to(device=self.center.device, dtype=torch.float32)
        current = (belief_features(belief) - self.center) / self.scale
        # Match the batch shape so the same FP32 operations make the prior exactly zero.
        prior = (belief_features(self.prior.expand_as(belief)) - self.center) / self.scale
        residual = self.encoder(current) - self.encoder(prior)
        return torch.stack([head(residual) for head in self.heads], dim=1).chunk(2, dim=-1)


def load_adm(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1 or payload["task"] != DRAWER:
        raise ValueError("Unsupported drawer ADM checkpoint")
    state = payload["adapter"]
    adapter = AnchoredADM(state["center"], state["scale"])
    adapter.load_state_dict(state)
    return adapter.to(device).eval().requires_grad_(False), payload["provenance"]
