from __future__ import annotations

import random
from typing import List, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageEnhance


PILImage = Image.Image
ImageLike = Union[PILImage, np.ndarray]


def _to_pil(img: ImageLike) -> PILImage:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return Image.fromarray(img).convert("RGB")
    raise TypeError(f"지원하지 않는 이미지 타입입니다: {type(img)}")


#2-1 front / top에 같은 조명 변화 적용
class SharedLightingJitter:
    """front / top 두 view에 같은 조명 변화 파라미터를 적용합니다."""

    def __init__(
        self,
        p: float = 0.7,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.1,
        gamma: Tuple[float, float] = (0.85, 1.15),
    ) -> None:
        self.p = p
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.gamma = gamma

    def _sample_factor(self, strength: float) -> float:
        return random.uniform(max(0.0, 1.0 - strength), 1.0 + strength)

    def _apply_gamma(self, img: PILImage, gamma_value: float) -> PILImage:
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma_value)
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    def __call__(self, images: Sequence[ImageLike]) -> List[PILImage]:
        pil_images = [_to_pil(im) for im in images]
        if random.random() > self.p:
            return pil_images

        b = self._sample_factor(self.brightness)
        c = self._sample_factor(self.contrast)
        s = self._sample_factor(self.saturation)
        g = random.uniform(*self.gamma)

        out = []
        for img in pil_images:
            img = ImageEnhance.Brightness(img).enhance(b)
            img = ImageEnhance.Contrast(img).enhance(c)
            img = ImageEnhance.Color(img).enhance(s)
            img = self._apply_gamma(img, g)
            out.append(img)
        return out
