from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from assembly_motion.training import run_epoch


def _train_once(batch_size: int, accumulation: int) -> float:
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    inputs = torch.tensor([[1.0], [2.0], [3.0]])
    targets = torch.tensor([[1.0], [1.0], [1.0]])
    identifiers = torch.arange(3)
    loader = DataLoader(TensorDataset(inputs, targets, identifiers), batch_size=batch_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    run_epoch(
        model,
        loader,
        torch.device("cpu"),
        nn.MSELoss(),
        optimizer=optimizer,
        scaler=scaler,
        accumulation=accumulation,
        amp=False,
    )
    return float(model.weight.detach())


def test_incomplete_gradient_accumulation_group_uses_its_actual_size():
    accumulated = _train_once(batch_size=1, accumulation=4)
    full_batch = _train_once(batch_size=3, accumulation=1)
    assert accumulated == pytest.approx(full_batch)


def test_frozen_backbone_batchnorm_statistics_do_not_change():
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.BatchNorm1d(2), nn.Dropout(0.5))
            self.head = nn.Linear(2, 1)

        def forward(self, inputs):
            return self.head(self.backbone(inputs))

    model = TinyModel()
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    initial_mean = model.backbone[0].running_mean.clone()
    loader = DataLoader(
        TensorDataset(torch.ones(4, 2), torch.ones(4, 1), torch.arange(4)),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    run_epoch(
        model,
        loader,
        torch.device("cpu"),
        nn.MSELoss(),
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
    )
    assert torch.equal(model.backbone[0].running_mean, initial_mean)
    assert model.backbone.training is False
