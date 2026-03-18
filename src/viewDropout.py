from __future__ import annotations

import random
from typing import Dict

import torch


# 5-1 ViewDropout 구현
class ViewDropout:
    """
    front 또는 top 한 view를 확률적으로 가립니다.
    crop branch도 같이 가려서 한 view에 과의존하지 않게 합니다.
    """

    def __init__(self, p: float = 0.1, fill_value: float = 0.0) -> None:
        self.p = p
        self.fill_value = fill_value

    def __call__(self, sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if random.random() > self.p:
            sample["view_mask"] = torch.tensor([1.0, 1.0], dtype=torch.float32)
            return sample

        drop_front = random.random() < 0.5
        key_prefix = "front" if drop_front else "top"

        for key in [f"{key_prefix}_full", f"{key_prefix}_crop"]:
            if key in sample:
                sample[key] = torch.full_like(sample[key], self.fill_value)

        sample["view_mask"] = torch.tensor(
            [0.0, 1.0] if drop_front else [1.0, 0.0],
            dtype=torch.float32,
        )
        return sample
