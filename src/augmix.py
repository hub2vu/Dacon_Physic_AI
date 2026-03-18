from __future__ import annotations

import random
from typing import Union

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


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


# 3-1 SafeAugMix 구현
def _int_parameter(level: float, maxval: int) -> int:
    return int(level * maxval / 10)


def _float_parameter(level: float, maxval: float) -> float:
    return float(level) * maxval / 10.0


def _sample_level(severity: int) -> float:
    return np.random.uniform(low=0.1, high=float(severity))


def op_autocontrast(img: PILImage, severity: int) -> PILImage:
    return ImageOps.autocontrast(img)


def op_equalize(img: PILImage, severity: int) -> PILImage:
    return ImageOps.equalize(img)


def op_brightness(img: PILImage, severity: int) -> PILImage:
    v = 1.0 + _float_parameter(_sample_level(severity), 0.6)
    return ImageEnhance.Brightness(img).enhance(v)


def op_contrast(img: PILImage, severity: int) -> PILImage:
    v = 1.0 + _float_parameter(_sample_level(severity), 0.6)
    return ImageEnhance.Contrast(img).enhance(v)


def op_color(img: PILImage, severity: int) -> PILImage:
    v = 1.0 + _float_parameter(_sample_level(severity), 0.5)
    return ImageEnhance.Color(img).enhance(v)


def op_sharpness(img: PILImage, severity: int) -> PILImage:
    v = 1.0 + _float_parameter(_sample_level(severity), 0.8)
    return ImageEnhance.Sharpness(img).enhance(v)


def op_blur(img: PILImage, severity: int) -> PILImage:
    radius = _float_parameter(_sample_level(severity), 1.2)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def op_posterize(img: PILImage, severity: int) -> PILImage:
    bits = max(3, 8 - _int_parameter(_sample_level(severity), 4))
    return ImageOps.posterize(img, bits)


def op_solarize(img: PILImage, severity: int) -> PILImage:
    threshold = max(64, 256 - _int_parameter(_sample_level(severity), 128))
    return ImageOps.solarize(img, threshold=threshold)


SAFE_AUGMIX_OPS = [
    op_autocontrast,
    op_equalize,
    op_brightness,
    op_contrast,
    op_color,
    op_sharpness,
    op_blur,
    op_posterize,
    op_solarize,
]


class SafeAugMix:
    """
    구조물 / 중력 방향을 크게 깨지 않는 AugMix 구현.
    rotate / shear / translate / flip 은 intentionally 제외합니다.
    """

    def __init__(
        self,
        p: float = 0.3,
        severity: int = 3,
        width: int = 3,
        depth: int = -1,
        alpha: float = 1.0,
    ) -> None:
        self.p = p
        self.severity = severity
        self.width = width
        self.depth = depth
        self.alpha = alpha

    def __call__(self, img: ImageLike) -> PILImage:
        img = _to_pil(img)
        if random.random() > self.p:
            return img

        ws = np.random.dirichlet([self.alpha] * self.width).astype(np.float32)
        m = np.float32(np.random.beta(self.alpha, self.alpha))

        base = np.asarray(img).astype(np.float32) / 255.0
        mix = np.zeros_like(base, dtype=np.float32)

        for i in range(self.width):
            img_aug = img.copy()
            depth = self.depth if self.depth > 0 else np.random.randint(1, 4)
            for _ in range(depth):
                op = random.choice(SAFE_AUGMIX_OPS)
                img_aug = op(img_aug, self.severity)
            mix += ws[i] * (np.asarray(img_aug).astype(np.float32) / 255.0)

        mixed = (1.0 - m) * base + m * mix
        return Image.fromarray(np.clip(mixed * 255.0, 0, 255).astype(np.uint8))
