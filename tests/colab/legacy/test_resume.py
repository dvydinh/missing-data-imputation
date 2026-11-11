import numpy as np
import pytest
import torch

from diffusion_imputation.common import require_colab
from diffusion_imputation.legacy import training


def test_interruption_resume_matches_the_same_training_schedule(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("The checkpoint integration test requires a Colab GPU.")
    pytest.importorskip("google.colab")
    require_colab()
    config = {
        "seed": 17,
        "width": 32,
        "layers": 1,
        "heads": 4,
        "patch_size": 4,
        "diffusion_steps": 8,
        "sampling_steps": 8,
        "min_vram_gb": 0,
        "baseline_width": 32,
        "autotune_batch": False,
        "batch_size": 4,
        "effective_batch_size": 4,
        "learning_rate": 0.001,
        "epochs": 2,
        "patience": 10,
        "num_workers": 0,
        "unconditional_probability": 0.15,
        "log_every": 100,
    }
    rng = np.random.default_rng(17)
    arrays = {
        "train": rng.normal(size=(8, 2, 8)).astype(np.float32),
        "validation": rng.normal(size=(8, 2, 8)).astype(np.float32),
    }
    library = np.ones((2, 2, 8), dtype=np.float32)
    library[0, :, :4], library[1, :, 4:] = 0, 0
    full, interrupted, resumed = [tmp_path / name for name in ("full", "interrupted", "resumed")]
    for path in (full, interrupted, resumed):
        path.mkdir()
    training.fit("diffusion", arrays, library, config, full, "reference")
    original = training.atomic_checkpoint

    def save_and_interrupt(path, state):
        original(path, state)
        if path.name == "diffusion_best.pt" and state["epoch"] == 0:
            raise RuntimeError("Controlled interruption")

    monkeypatch.setattr(training, "atomic_checkpoint", save_and_interrupt)
    with pytest.raises(RuntimeError, match="Controlled interruption"):
        training.fit("diffusion", arrays, library, config, interrupted, "reference")
    monkeypatch.setattr(training, "atomic_checkpoint", original)
    training.fit(
        "diffusion", arrays, library, config, resumed, "reference", interrupted / "diffusion_last.pt"
    )
    first = torch.load(full / "diffusion_last.pt", map_location="cpu", weights_only=False)
    second = torch.load(resumed / "diffusion_last.pt", map_location="cpu", weights_only=False)
    assert first["epoch"] == second["epoch"] == 1
    for key, value in first["weights"].items():
        assert torch.allclose(value, second["weights"][key], rtol=1e-4, atol=1e-5)
