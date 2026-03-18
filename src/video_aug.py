from __future__ import annotations

import random
from typing import List, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch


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


def _pil_to_tensor(img: PILImage) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def normalize_tensor(
    x: torch.Tensor,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    return (x - mean_t) / std_t


def resize_pil(img: PILImage, size: Union[int, Tuple[int, int]]) -> PILImage:
    if isinstance(size, int):
        size = (size, size)
    return img.resize(size, resample=Image.Resampling.BICUBIC)


# 6-1 TemporalConsistentVideoTransform 구현
class TemporalConsistentVideoTransform:
    """
    비디오 프레임 전체에 '같은' 파라미터를 적용하는 증강.

    입력: list[PIL.Image] 또는 list[np.ndarray]
    출력: [T, C, H, W] torch.Tensor

    포함된 것
    - shared crop / resize
    - shared brightness / contrast / saturation / gamma
    - optional shared blur

    포함하지 않은 것
    - frame별 랜덤 증강
    - temporal reverse
    - flip
    """

    def __init__(
        self,
        size: int = 224,
        crop_scale: Tuple[float, float] = (0.9, 1.0),
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.1,
        gamma: Tuple[float, float] = (0.85, 1.15),
        blur_p: float = 0.2,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.size = size
        self.crop_scale = crop_scale
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.gamma = gamma
        self.blur_p = blur_p
        self.mean = mean
        self.std = std

    def _sample_crop(self, w: int, h: int) -> Tuple[int, int, int, int]:
        scale = random.uniform(*self.crop_scale)
        crop_w = max(8, int(w * scale))
        crop_h = max(8, int(h * scale))
        left = random.randint(0, max(0, w - crop_w))
        top = random.randint(0, max(0, h - crop_h))
        return left, top, left + crop_w, top + crop_h

    def _apply_gamma(self, img: PILImage, gamma_value: float) -> PILImage:
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma_value)
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    def __call__(self, frames: Sequence[ImageLike]) -> torch.Tensor:
        if len(frames) == 0:
            raise ValueError("frames가 비어 있습니다.")

        pil_frames = [_to_pil(fr) for fr in frames]
        w, h = pil_frames[0].size

        crop_box = self._sample_crop(w, h)
        b = random.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
        c = random.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
        s = random.uniform(max(0.0, 1.0 - self.saturation), 1.0 + self.saturation)
        g = random.uniform(*self.gamma)
        use_blur = random.random() < self.blur_p
        blur_radius = random.uniform(0.1, 1.2)

        out_frames: List[torch.Tensor] = []
        for frame in pil_frames:
            frame = frame.crop(crop_box)
            frame = resize_pil(frame, self.size)
            frame = ImageEnhance.Brightness(frame).enhance(b)
            frame = ImageEnhance.Contrast(frame).enhance(c)
            frame = ImageEnhance.Color(frame).enhance(s)
            frame = self._apply_gamma(frame, g)
            if use_blur:
                frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            frame_t = normalize_tensor(_pil_to_tensor(frame), self.mean, self.std)
            out_frames.append(frame_t)

        return torch.stack(out_frames, dim=0)  # [T, C, H, W]
