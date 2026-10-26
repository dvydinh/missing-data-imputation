from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..models.diffusion import ConditionalDiffusion


class MaskGuidance(nn.Module):
    def __init__(self, dimension: int, mask_count: int, width: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * dimension + 1, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, mask_count),
        )

    def forward(self, noisy, context_mask, time):
        inputs = torch.cat([noisy.flatten(1), context_mask.flatten(1), time[:, None]], dim=1)
        return self.network(inputs)


def fit_guidance(completed, masks, mask_ids, base, config, device, seed):
    torch.manual_seed(seed)
    values = torch.as_tensor(completed, device=device)
    mask_library = torch.as_tensor(masks, device=device)
    targets = torch.as_tensor(mask_ids, device=device, dtype=torch.long)
    model = MaskGuidance(int(np.prod(completed.shape[1:])), len(masks), config["guidance_width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    steps = len(base.alpha) - 1
    for _ in range(config["guidance_epochs"]):
        for indices in torch.randperm(len(values), device=device).split(config["guidance_batch_size"]):
            x = values[indices]
            mask = mask_library[torch.randint(len(masks), (len(indices),), device=device)]
            time = torch.randint(1, steps + 1, (len(indices),), device=device)
            a, s = base.alpha[time, None, None], base.sigma[time, None, None]
            noisy = a * x + s * torch.randn_like(x)
            partial = torch.where(mask.bool(), x, noisy)
            loss = F.cross_entropy(model(partial, mask, time.float() / steps), targets[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite mask-guidance loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def complete_calibration(base_sampler, observed, masks, mask_ids, config):
    selected = np.arange(min(len(observed), config["guidance_records"]))
    draws = base_sampler(observed[selected], masks[mask_ids[selected]], 1)
    return draws[:, 0], mask_ids[selected]


@torch.no_grad()
def guided_samples(base: ConditionalDiffusion, guide, observed, masks, mask_ids, draws, config, device):
    total = len(base.alpha) - 1
    grid = torch.linspace(total, 0, min(base.config["sampling_steps"], total) + 1).round().long().tolist()
    output = []
    for begin in range(0, len(observed), config["generation_batch_size"]):
        end = begin + config["generation_batch_size"]
        x = torch.as_tensor(observed[begin:end], device=device).repeat_interleave(draws, 0)
        visible = torch.as_tensor(masks[mask_ids[begin:end]], device=device).repeat_interleave(draws, 0)
        labels = torch.as_tensor(mask_ids[begin:end], device=device).repeat_interleave(draws)
        current = torch.where(visible.bool(), x, torch.randn_like(x))
        for t, s in zip(grid[:-1], grid[1:]):
            time = torch.full((len(x),), t / total, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                velocity = base.network(current, x, visible, time).float()
            clean = base.alpha[t] * current - base.sigma[t] * velocity
            if t < total:
                with torch.enable_grad():
                    state = current.detach().requires_grad_(True)
                    logits = guide(state, visible, time)
                    log_probability = logits.log_softmax(-1).gather(1, labels[:, None]).sum()
                    gradient = torch.autograd.grad(log_probability, state)[0] * (1 - visible)
                correction = base.sigma[t].square() / base.alpha[t] * gradient
                clean = clean + config["guidance_scale"] * correction.clamp(-2.0, 2.0)
            gamma = base.alpha[t] / base.alpha[s]
            bridge_b = gamma * base.sigma[s].square() / base.sigma[t].square()
            bridge_a = base.alpha[s] - bridge_b * base.alpha[t]
            variance = base.sigma[s].square() * (
                1 - gamma.square() * base.sigma[s].square() / base.sigma[t].square()
            )
            current = bridge_a * clean + bridge_b * current
            if s:
                current = current + variance.clamp_min(0).sqrt() * torch.randn_like(current)
            current = torch.where(visible.bool(), x, current)
        output.append(current.reshape(-1, draws, *observed.shape[1:]).cpu().numpy())
    return np.concatenate(output)
