"""Held-out Temperature Scaling Calibration & MSP/Energy OOD Rejection for PlantPathologist."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """Fit post-hoc temperature T > 0 on a held-out validation set minimizing NLL (Guo et al., ICML 2017)."""
    log_temp = nn.Parameter(torch.zeros(1, dtype=val_logits.dtype, device=val_logits.device))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.1, 10.0)
        loss = F.cross_entropy(val_logits / temp, val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(0.1, 10.0).item())


def evaluate_ood_rejection(
    id_logits: np.ndarray,
    ood_logits: np.ndarray,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute AUROC for Out-of-Distribution rejection using MSP and free-energy scores (Liu et al., NeurIPS 2020)."""
    id_t = torch.tensor(id_logits / temperature, dtype=torch.float32)
    ood_t = torch.tensor(ood_logits / temperature, dtype=torch.float32)

    id_msp = F.softmax(id_t, dim=-1).max(dim=-1).values.numpy()
    ood_msp = F.softmax(ood_t, dim=-1).max(dim=-1).values.numpy()

    # Negative free energy: higher for in-distribution
    id_energy = (temperature * torch.logsumexp(id_t, dim=-1)).numpy()
    ood_energy = (temperature * torch.logsumexp(ood_t, dim=-1)).numpy()

    y_true = np.concatenate([np.ones(len(id_msp)), np.zeros(len(ood_msp))])
    return {
        "msp_ood_auroc": round(float(roc_auc_score(y_true, np.concatenate([id_msp, ood_msp]))), 4),
        "energy_ood_auroc": round(
            float(roc_auc_score(y_true, np.concatenate([id_energy, ood_energy]))), 4
        ),
    }
