from __future__ import annotations

from typing import Tuple, Union

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None


PILImage = Image.Image
ImageLike = Union[PILImage, np.ndarray]
BBox = Tuple[int, int, int, int]


def _to_pil(img: ImageLike) -> PILImage:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return Image.fromarray(img).convert("RGB")
    raise TypeError(f"지원하지 않는 이미지 타입입니다: {type(img)}")


#1-1 구조물 bbox 추정 및 crop
def estimate_structure_bbox(
    img: ImageLike,
    center_radius: float = 0.28,
    min_component_area: int = 10,
) -> BBox:
    """
    구조물 bbox를 대략적으로 추정합니다.

    아이디어:
    - 코너/테두리의 배경 색을 배경 프로토타입으로 사용
    - 배경과 색이 다른 픽셀, 채도가 있는 픽셀, edge가 있는 픽셀을 후보로 선택
    - 화면 중심에 가까운 component를 우선 선택
    - 실패하면 중앙 crop으로 fallback
    """
    pil = _to_pil(img)
    arr = np.asarray(pil).astype(np.int16)
    h, w, _ = arr.shape

    s = max(12, min(h, w) // 20)
    patches = [
        arr[:s, :s].reshape(-1, 3),
        arr[:s, -s:].reshape(-1, 3),
        arr[-s:, :s].reshape(-1, 3),
        arr[-s:, -s:].reshape(-1, 3),
        arr[h // 2 - s:h // 2 + s, :s].reshape(-1, 3),
        arr[h // 2 - s:h // 2 + s, -s:].reshape(-1, 3),
        arr[:s, w // 2 - s:w // 2 + s].reshape(-1, 3),
        arr[-s:, w // 2 - s:w // 2 + s].reshape(-1, 3),
    ]
    prototypes = np.stack([np.median(p, axis=0) for p in patches], axis=0)

    diff = ((arr[:, :, None, :] - prototypes[None, None, :, :]) ** 2).sum(axis=-1)
    bg_dist = np.sqrt(diff.min(axis=-1))

    arr_f = arr.astype(np.float32) / 255.0
    mx = arr_f.max(axis=-1)
    mn = arr_f.min(axis=-1)
    sat = (mx - mn) / (mx + 1e-6)

    gray = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    edge = np.sqrt(gx * gx + gy * gy)

    score = bg_dist + 40.0 * sat + 30.0 * edge

    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(h, w)

    mask = score > max(np.percentile(score, 94.5), 18.0) #  94.5% 점 이상이면 박스
    mask &= rr < center_radius

    if ndi is not None:
        mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
        mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
        labels, n = ndi.label(mask)
    else:
        labels = mask.astype(np.int32)
        n = 1 if mask.any() else 0

    best_bbox = None
    best_score = -1e18

    if n > 0 and ndi is not None:
        for lab in range(1, n + 1):
            ys, xs = np.where(labels == lab)
            area = len(xs)
            if area < min_component_area:
                continue
            comp_cx = xs.mean()
            comp_cy = ys.mean()
            dist = ((comp_cx - cx) ** 2 + (comp_cy - cy) ** 2) ** 0.5
            comp_score = area - 2.0 * dist
            if comp_score > best_score:
                best_score = comp_score
                best_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    elif mask.any():
        ys, xs = np.where(mask)
        best_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    if best_bbox is None:
        side = int(min(h, w) * 0.25)
        x1 = max(0, int(cx - side / 2))
        y1 = max(0, int(cy - side / 2))
        x2 = min(w - 1, x1 + side)
        y2 = min(h - 1, y1 + side)
        best_bbox = (x1, y1, x2, y2)

    return best_bbox


def expand_bbox(
    bbox: BBox,
    image_size: Tuple[int, int],
    scale: float = 1.6,
    min_size: int = 64,
) -> BBox:
    x1, y1, x2, y2 = bbox
    w_img, h_img = image_size

    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    side = max(bw, bh) * scale
    side = max(side, min_size)

    nx1 = int(round(cx - side / 2.0))
    ny1 = int(round(cy - side / 2.0))
    nx2 = int(round(cx + side / 2.0))
    ny2 = int(round(cy + side / 2.0))

    nx1 = max(0, nx1)
    ny1 = max(0, ny1)
    nx2 = min(w_img - 1, nx2)
    ny2 = min(h_img - 1, ny2)

    return nx1, ny1, nx2, ny2


def crop_with_bbox(
    img: ImageLike,
    bbox: BBox,
    scale: float = 1.6,
    min_size: int = 64,
) -> PILImage:
    pil = _to_pil(img)
    ex_bbox = expand_bbox(bbox, pil.size, scale=scale, min_size=min_size)
    x1, y1, x2, y2 = ex_bbox
    return pil.crop((x1, y1, x2 + 1, y2 + 1))


def draw_bbox(img: ImageLike, bbox: BBox) -> PILImage:
    pil = _to_pil(img).copy()
    arr = np.array(pil)
    x1, y1, x2, y2 = bbox
    arr[y1:y1+3, x1:x2+1] = [255, 0, 0]
    arr[y2-2:y2+1, x1:x2+1] = [255, 0, 0]
    arr[y1:y2+1, x1:x1+3] = [255, 0, 0]
    arr[y1:y2+1, x2-2:x2+1] = [255, 0, 0]
    return Image.fromarray(arr)
