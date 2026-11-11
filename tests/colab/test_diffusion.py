import numpy as np
import pytest
import torch

from diffusion_imputation.models.diffusion import ConditionalDiffusion


@pytest.fixture
def setup():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "width": 32,
        "layers": 1,
        "heads": 4,
        "patch_size": 4,
        "diffusion_steps": 8,
        "sampling_steps": 8,
    }
    model = ConditionalDiffusion(2, 8, config).to(device).eval()
    x = torch.randn(3, 2, 8, device=device)
    mask = torch.zeros_like(x)
    mask[:, :, :4] = 1
    return model, x, mask


def test_hidden_values_do_not_enter_the_observation_channel(setup):
    model, x, mask = setup
    altered = x + (1 - mask) * 100
    noise, time = torch.randn_like(x), torch.ones(len(x), device=x.device) * 0.5
    first = model.network(noise, x, mask, time)
    second = model.network(noise, altered, mask, time)
    assert torch.equal(first, second)


def test_samples_preserve_observations_exactly(setup):
    model, x, mask = setup
    output = model.sample(x * mask, mask, 3)
    active = mask[:, None].expand_as(output).bool()
    reference = x[:, None].expand_as(output)
    assert torch.equal(output[active], reference[active])
    assert torch.isfinite(output).all()


def test_velocity_parameterization_reconstructs_clean_values():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean, noise = torch.randn(128, device=device), torch.randn(128, device=device)
    for alpha in [0.0, 0.2, 0.8, 1.0]:
        sigma = np.sqrt(1 - alpha**2)
        noisy = alpha * clean + sigma * noise
        velocity = alpha * noise - sigma * clean
        assert torch.allclose(alpha * noisy - sigma * velocity, clean, atol=1e-5)
