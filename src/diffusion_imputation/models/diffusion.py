from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class AxialLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        options = dict(
            d_model=width,
            nhead=heads,
            dim_feedforward=4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.time = nn.TransformerEncoderLayer(**options)
        self.channel = nn.TransformerEncoderLayer(**options)

    def forward(self, x):
        batch, channels, patches, width = x.shape
        x = self.time(x.reshape(batch * channels, patches, width)).reshape(batch, channels, patches, width)
        x = self.channel(x.transpose(1, 2).reshape(batch * patches, channels, width))
        return x.reshape(batch, patches, channels, width).transpose(1, 2)


class VelocityNet(nn.Module):
    def __init__(self, channels: int, length: int, width: int, layers: int, heads: int, patch: int):
        super().__init__()
        self.patch, self.length = patch, length
        self.input = nn.Linear(3 * patch, width)
        self.channel = nn.Parameter(torch.randn(1, channels, 1, width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 1, math.ceil(length / patch), width) * 0.02)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.layers = nn.ModuleList([AxialLayer(width, heads) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, patch))
        self.width = width

    def forward(self, noisy, observed, mask, t):
        inputs = torch.stack([noisy * (1 - mask), observed * mask, mask], dim=2)
        inputs = F.pad(inputs, (0, (-self.length) % self.patch))
        batch, channels, _, length = inputs.shape
        inputs = inputs.reshape(batch, channels, 3, length // self.patch, self.patch)
        tokens = self.input(inputs.permute(0, 1, 3, 2, 4).flatten(-2))
        frequency = torch.exp(
            -math.log(10000.0) * torch.arange(self.width // 2, device=t.device) / (self.width // 2 - 1)
        )
        angles = 1000 * t[:, None] * frequency
        time = self.time(torch.cat([angles.sin(), angles.cos()], -1))
        value = tokens + self.channel + self.position + time[:, None, None]
        for layer in self.layers:
            value = layer(value)
        return self.output(value).flatten(-2)[..., : self.length]


class ConditionalDiffusion(nn.Module):
    def __init__(self, channels: int, length: int, config: dict):
        super().__init__()
        self.config = config
        if config.get("anchored"):
            self.register_buffer("anchor_scale", torch.ones(channels, 65))
        self.network = VelocityNet(
            channels, length, config["width"], config["layers"], config["heads"], config["patch_size"]
        )
        grid = torch.linspace(0, 1, config["diffusion_steps"] + 1, dtype=torch.float64)
        alpha = torch.cos((grid + 0.008) / 1.008 * math.pi / 2)
        alpha = alpha / alpha[0]
        alpha[-1] = 0
        self.register_buffer("alpha", alpha.float())
        self.register_buffer("sigma", torch.sqrt(1 - alpha.square()).float())

    def coordinates(self, observed, mask):
        if not self.config.get("anchored"):
            return 0.0, 1.0
        anchor, distance = interpolate(observed, mask)
        channels = torch.arange(mask.shape[1], device=mask.device)[None, :, None]
        scale = self.anchor_scale[channels, distance.clamp_max(64)]
        empty = ~mask.bool().any((1, 2), keepdim=True)
        return anchor, torch.where(empty, 1.0, scale)

    def loss(self, x, mask):
        time = torch.randint(1, len(self.alpha), (len(x),), device=x.device)
        a, s = self.alpha[time, None, None], self.sigma[time, None, None]
        noise = torch.randn_like(x)
        target = x
        if self.config.get("anchored"):
            anchor, scale = self.coordinates(x * mask, mask)
            target = (x - anchor) / scale
        z = a * target + s * noise
        velocity = a * noise - s * target
        prediction = self.network(z, x, mask, time.float() / (len(self.alpha) - 1))
        active = 1 - mask
        return ((prediction.float() - velocity).square() * active).sum() / active.sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, observed, mask, draws: int):
        if self.config.get("sample_fp32"):
            with torch.autocast(observed.device.type, enabled=False):
                return self._sample(observed.float(), mask.float(), draws)
        return self._sample(observed, mask, draws)

    def _sample(self, observed, mask, draws):
        batch, channels, length = observed.shape
        x = observed[:, None].expand(-1, draws, -1, -1).reshape(-1, channels, length)
        condition = mask[:, None].expand(-1, draws, -1, -1).reshape_as(x)
        current = torch.randn_like(x)
        total = len(self.alpha) - 1
        grid = torch.linspace(total, 0, min(self.config["sampling_steps"], total) + 1).round().long().tolist()
        for t, s in zip(grid[:-1], grid[1:]):
            time = torch.full((len(x),), t / total, device=x.device)
            velocity = self.network(current, x, condition, time)
            clean = self.alpha[t] * current - self.sigma[t] * velocity
            gamma = self.alpha[t] / self.alpha[s]
            bridge_b = gamma * self.sigma[s].square() / self.sigma[t].square()
            bridge_a = self.alpha[s] - bridge_b * self.alpha[t]
            variance = self.sigma[s].square() * (
                1 - gamma.square() * self.sigma[s].square() / self.sigma[t].square()
            )
            current = bridge_a * clean + bridge_b * current
            if s:
                current += variance.clamp_min(0).sqrt() * torch.randn_like(current)
            current = condition * x + (1 - condition) * current
        result = current.reshape(batch, draws, channels, length)
        if self.config.get("anchored"):
            anchor, scale = self.coordinates(observed * mask, mask)
            result = anchor[:, None] + scale[:, None] * result
        return torch.where(mask[:, None].bool(), observed[:, None], result)


def interpolate(observed, mask):
    """Piecewise linear anchor with constant extrapolation and zero for an absent channel."""
    visible = mask.bool()
    length = mask.shape[-1]
    t = torch.arange(length, device=mask.device).expand_as(mask)
    left = torch.where(visible, t, -length).cummax(-1).values
    right = torch.where(visible, t, 2 * length).flip(-1).cummin(-1).values.flip(-1)
    distance = torch.minimum(t - left, right - t)
    low = torch.where(left >= 0, left, right).clamp(0, length - 1)
    high = torch.where(right < length, right, left).clamp(0, length - 1)
    weight = (t - low).float() / (high - low).clamp_min(1)
    anchor = torch.lerp(observed.gather(-1, low), observed.gather(-1, high), weight.clamp(0, 1))
    return torch.where(visible.any(-1, keepdim=True), anchor, 0.0), distance


@torch.no_grad()
def fit_anchor_scale(train, device, batch_size, mask_source):
    """Estimate channel-by-distance RMS on train. Unseen bins inherit the closest populated bin."""
    channels = train.shape[1]
    count = torch.zeros(channels * 65, device=device, dtype=torch.float64)
    total = torch.zeros_like(count)
    base = 65 * torch.arange(channels, device=device)[None, :, None]
    for start in range(0, len(train), batch_size):
        x = torch.as_tensor(train[start : start + batch_size], device=device)
        mask = mask_source(x)
        anchor, distance = interpolate(x * mask, mask)
        weight = ((mask == 0) & mask.bool().any((1, 2), keepdim=True)).double()
        indices = (base + distance.clamp_max(64)).flatten()
        total.scatter_add_(0, indices, (weight * (x - anchor).square()).flatten())
        count.scatter_add_(0, indices, weight.flatten())
    rms = (total / count.clamp_min(1)).sqrt().view(channels, 65).float().clamp_min(1e-6)
    count = count.view(channels, 65)
    for c in range(channels):
        populated = torch.where(count[c] > 0)[0]
        if not len(populated):
            raise ValueError(f"No residual calibration data for channel {c}")
        closest = (torch.arange(65, device=device)[:, None] - populated).abs().argmin(1)
        rms[c] = rms[c, populated[closest]]
    rms[:, 0] = 1.0
    return rms, count


class BackboneRegressor(nn.Module):
    def __init__(self, channels, length, config):
        super().__init__()
        self.network = VelocityNet(
            channels, length, config["width"], config["layers"], config["heads"], config["patch_size"]
        )

    def forward(self, x, mask):
        time = torch.zeros(len(x), device=x.device)
        prediction = self.network(torch.zeros_like(x), x * mask, mask, time)
        return torch.where(mask.bool(), x, prediction.float())

    def loss(self, x, mask):
        return ((self(x, mask) - x).square() * (1 - mask)).sum() / (1 - mask).sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, observed, mask, draws):
        return self(observed, mask)[:, None]
