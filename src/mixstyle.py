from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn


# 4-1 MixStyle 구현
class MixStyle(nn.Module):
    """
    Feature-level domain generalization module.
    입력 shape: [B, C, H, W]
    """

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or (random.random() > self.p):
            return x

        if x.dim() != 4:
            raise ValueError(f"MixStyle 입력은 [B, C, H, W] 이어야 합니다. 현재 shape={tuple(x.shape)}")

        b = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_norm = (x - mu) / sig

        perm = torch.randperm(b, device=x.device)
        mu2 = mu[perm]
        sig2 = sig[perm]

        lmda = np.random.beta(self.alpha, self.alpha, size=(b, 1, 1, 1)).astype(np.float32)
        lmda = torch.from_numpy(lmda).to(device=x.device, dtype=x.dtype)

        mu_mix = lmda * mu + (1.0 - lmda) * mu2
        sig_mix = lmda * sig + (1.0 - lmda) * sig2

        return x_norm * sig_mix + mu_mix
