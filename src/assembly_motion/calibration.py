from __future__ import annotations

import numpy as np


def fit_temperature(logits, targets, max_steps: int = 50) -> float:
    import torch
    from torch.nn import functional

    logits = torch.as_tensor(logits, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.long)
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_steps)

    def closure():
        optimizer.zero_grad()
        loss = functional.cross_entropy(logits / log_temperature.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0).item())


def select_unknown_threshold(probabilities, targets, num_classes: int) -> float:
    """Select threshold on validation data, treating rejection as an extra unknown class."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    from .metrics import classification_metrics

    best_threshold, best_score = 0.5, -1.0
    for threshold in np.linspace(0.30, 0.90, 61):
        rejected = predictions.copy()
        rejected[confidence < threshold] = num_classes
        score = classification_metrics(targets, rejected, num_classes + 1)["macro_f1"]
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold
