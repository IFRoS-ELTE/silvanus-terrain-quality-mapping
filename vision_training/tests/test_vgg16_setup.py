"""CPU compatibility checks, with no optimizer steps or dataset predictions."""

import numpy as np
import pytest
import torch

from crackseg.engine import evaluate
from crackseg.inference import load_checkpoint, predict_logits
from crackseg.losses import BceDiceLoss
from crackseg.models import UNet, build_model
from crackseg.utils import PROJECT_ROOT


def test_existing_small_model_factory_is_preserved():
    assert isinstance(build_model({"name": "unet", "base_channels": 4}), UNet)


def test_released_vgg16_checkpoint_loads_with_frozen_encoder():
    path = PROJECT_ROOT / "models/khanhha_unet_vgg16_pretrained.pt"
    if not path.exists():
        pytest.skip("Download the optional pretrained checkpoint to run compatibility check")
    model, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert model.depth == 5
    assert checkpoint["provenance"]["fine_tuned_locally"] is False
    assert checkpoint["val_metrics"] == {}  # do not invent a source Dice score
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.final.parameters())
    with torch.inference_mode():
        output = predict_logits(model, torch.zeros(1, 3, 65, 97), multiple=32)
    assert output.shape == (1, 1, 65, 97)
    assert torch.isfinite(output).all()


class FixedLogits(torch.nn.Module):
    depth = 0

    def __init__(self):
        super().__init__()
        logits = torch.full((1, 1, 4, 4), -10.0)
        logits[..., 0, 0] = 10.0
        logits[..., 2:, :] = 10.0  # eight false detections on the ignored robot
        self.register_buffer("logits", logits)

    def forward(self, images):
        return self.logits


def test_evaluation_applies_roi_to_both_metrics_and_loss():
    model = FixedLogits()
    target = torch.zeros(1, 1, 4, 4)
    target[..., 0, 0] = 1
    valid = np.zeros((4, 4), dtype=bool)
    valid[:2] = True
    loader = [(torch.zeros(1, 3, 4, 4), target, ["synthetic"])]
    criterion = BceDiceLoss()
    full, full_loss, _ = evaluate(model, loader, torch.device("cpu"), criterion,
                                  thresholds=[0.5])
    masked, masked_loss, _ = evaluate(model, loader, torch.device("cpu"), criterion,
                                      thresholds=[0.5], valid_mask=valid)
    assert full.compute(0.5)["dice"] == pytest.approx(0.2)
    assert masked.compute(0.5)["dice"] == pytest.approx(1.0)
    assert masked_loss < 0.001
    assert full_loss > masked_loss


def test_evaluation_rejects_mismatched_roi():
    loader = [(torch.zeros(1, 3, 4, 4), torch.zeros(1, 1, 4, 4), ["synthetic"])]
    with pytest.raises(ValueError, match="dimensions"):
        evaluate(FixedLogits(), loader, torch.device("cpu"),
                 valid_mask=np.ones((3, 3), dtype=bool))
