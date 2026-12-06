from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from scipy import ndimage

from ghost.config import IMG_HEIGHT, IMG_WIDTH


@dataclass(frozen=True)
class Graphometrics:
    ink_density: float
    aspect_ratio: float
    slant_deg: float
    centroid_x: float
    centroid_y: float
    components: int
    hu_log: np.ndarray


def _otsu_threshold(gray: np.ndarray) -> float:
    hist, bin_edges = np.histogram(gray.ravel(), bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if between_var.size == 0 or np.max(between_var) <= 0:
        return 0.5
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def load_grayscale(source: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Load an image source into a float32 [0, 1] grayscale array (1=white, 0=black)."""
    if isinstance(source, (str, Path)):
        img = Image.open(source).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    elif isinstance(source, Image.Image):
        arr = np.asarray(source.convert("L"), dtype=np.float32) / 255.0
    elif isinstance(source, np.ndarray):
        arr = source.astype(np.float32)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                rgb = arr[..., :3]
                alpha = arr[..., 3:4] / (255.0 if arr.max() > 1.5 else 1.0)
                arr = rgb.mean(axis=2) * alpha[..., 0] + (1.0 - alpha[..., 0]) * (
                    255.0 if arr.max() > 1.5 else 1.0
                )
            else:
                arr = arr[..., :3].mean(axis=2)
        if arr.max() > 1.5:
            arr = arr / 255.0
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")
    return np.clip(arr, 0.0, 1.0)


def normalize_signature(
    source: Union[str, Path, Image.Image, np.ndarray],
    target_height: int = IMG_HEIGHT,
    target_width: int = IMG_WIDTH,
    padding: int = 8,
) -> np.ndarray:
    """
    Extract ink foreground, crop to tight bounding box, aspect-preserve resize,
    and center inside a (target_height, target_width) float32 array where ink=1.0.
    """
    gray = load_grayscale(source)

    # Auto-detect whether ink is dark on light paper (standard) or light on dark
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_estimate = float(np.median(border_vals))
    if bg_estimate < 0.5:
        ink_raw = gray
    else:
        ink_raw = 1.0 - gray

    # Suppress paper grain below adaptive Otsu threshold
    if float(ink_raw.max() - ink_raw.min()) < 0.05:
        return np.zeros((target_height, target_width), dtype=np.float32)

    thresh = _otsu_threshold(ink_raw)
    floor = max(0.08, thresh * 0.65)
    mask = ink_raw > floor
    if not np.any(mask):
        return np.zeros((target_height, target_width), dtype=np.float32)

    # Clean isolated 1-px speckles while keeping thin strokes intact
    cleaned = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
    if np.any(cleaned):
        mask = cleaned

    ink = np.where(mask, (ink_raw - floor) / max(1.0 - floor, 1e-5), 0.0)
    ink = np.clip(ink, 0.0, 1.0).astype(np.float32)

    ys, xs = np.where(ink > 0.08)
    if ys.size == 0:
        return np.zeros((target_height, target_width), dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = ink[y0:y1, x0:x1]

    avail_h = max(8, target_height - 2 * padding)
    avail_w = max(8, target_width - 2 * padding)
    ch, cw = cropped.shape
    scale = min(avail_h / ch, avail_w / cw)
    new_h = max(1, int(round(ch * scale)))
    new_w = max(1, int(round(cw * scale)))

    pil_crop = Image.fromarray((cropped * 255.0).astype(np.uint8), mode="L")
    resized = np.asarray(
        pil_crop.resize((new_w, new_h), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Contrast stretch after resize so anti-aliased strokes retain peak intensity
    peak = float(resized.max())
    if peak > 1e-4:
        resized = np.clip(resized / peak, 0.0, 1.0)

    canvas = np.zeros((target_height, target_width), dtype=np.float32)
    off_y = (target_height - new_h) // 2
    off_x = (target_width - new_w) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return canvas


def to_model_tensor(ink_norm: np.ndarray) -> np.ndarray:
    """Convert (H, W) normalized ink image to (H, W, 1) float32 tensor."""
    if ink_norm.ndim == 2:
        return ink_norm[..., np.newaxis].astype(np.float32)
    return ink_norm.astype(np.float32)


def _compute_hu_moments(img: np.ndarray) -> np.ndarray:
    """Compute log-scaled Hu moments (7,) from a normalized foreground image."""
    total = float(img.sum())
    if total <= 1e-6:
        return np.zeros(7, dtype=np.float32)

    h, w = img.shape
    y_idx, x_idx = np.mgrid[0:h, 0:w].astype(np.float64)
    xc = float((x_idx * img).sum() / total)
    yc = float((y_idx * img).sum() / total)
    dx = x_idx - xc
    dy = y_idx - yc

    def eta(p: int, q: int) -> float:
        mu_pq = float(((dx ** p) * (dy ** q) * img).sum())
        return mu_pq / (total ** (1.0 + (p + q) / 2.0))

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n12, n21, n03 = eta(3, 0), eta(1, 2), eta(2, 1), eta(0, 3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4.0 * n11 ** 2
    h3 = (n30 - 3.0 * n12) ** 2 + (3.0 * n21 - n03) ** 2
    h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2
    h5 = (n30 - 3.0 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2) + (
        3.0 * n21 - n03
    ) * (n21 + n03) * (3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2)
    h6 = (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4.0 * n11 * (n30 + n12) * (n21 + n03)
    h7 = (3.0 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2) - (
        n30 - 3.0 * n12
    ) * (n21 + n03) * (3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2)

    raw = np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logged = -np.sign(raw) * np.log10(np.maximum(np.abs(raw), 1e-18))
    return np.nan_to_num(logged, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_graphometrics(ink_norm: np.ndarray) -> Graphometrics:
    """Measure structural handwriting indicators on a normalized (H, W) ink array."""
    mask = ink_norm > 0.15
    density = float(mask.mean())
    ys, xs = np.where(mask)
    if ys.size < 4:
        return Graphometrics(
            ink_density=0.0,
            aspect_ratio=1.0,
            slant_deg=0.0,
            centroid_x=0.5,
            centroid_y=0.5,
            components=0,
            hu_log=np.zeros(7, dtype=np.float32),
        )

    span_h = max(1, int(ys.max() - ys.min() + 1))
    span_w = max(1, int(xs.max() - xs.min() + 1))
    aspect = float(span_w / span_h)

    h, w = ink_norm.shape
    weights = ink_norm[ys, xs]
    w_sum = float(weights.sum()) + 1e-8
    cx = float((xs * weights).sum() / w_sum) / w
    cy = float((ys * weights).sum() / w_sum) / h

    # Dominant local stroke slant from Sobel gradients
    gx = ndimage.sobel(ink_norm, axis=1)
    gy = ndimage.sobel(ink_norm, axis=0)
    mag = np.hypot(gx, gy)
    strong = mag > np.percentile(mag, 85)
    if np.any(strong):
        # Tangent is perpendicular to gradient
        tx = -gy[strong]
        ty = gx[strong]
        # Align tangents into upper half-plane before averaging
        flip = ty < 0
        tx[flip] = -tx[flip]
        ty[flip] = -ty[flip]
        angle_rad = float(np.arctan2(np.mean(tx), np.mean(ty) + 1e-8))
        slant = float(np.degrees(angle_rad))
    else:
        slant = 0.0

    _, num_comp = ndimage.label(mask)
    hu = _compute_hu_moments(ink_norm)

    return Graphometrics(
        ink_density=density,
        aspect_ratio=aspect,
        slant_deg=slant,
        centroid_x=cx,
        centroid_y=cy,
        components=int(num_comp),
        hu_log=hu,
    )


def compute_ink_overlay(ref_norm: np.ndarray, probe_norm: np.ndarray) -> np.ndarray:
    """
    Build an RGB alignment diagnostic image (H, W, 3) uint8:
    - Matched strokes: bright cyan-white
    - Missing reference strokes (in ref only): amber
    - Extra probe strokes (in probe only): crimson
    """
    h, w = ref_norm.shape
    out = np.full((h, w, 3), 18, dtype=np.float32)  # dark slate backdrop

    r_ink = np.clip(ref_norm, 0.0, 1.0)
    p_ink = np.clip(probe_norm, 0.0, 1.0)
    overlap = np.minimum(r_ink, p_ink)
    only_ref = np.clip(r_ink - overlap, 0.0, 1.0)
    only_probe = np.clip(p_ink - overlap, 0.0, 1.0)

    # Overlap -> crisp cyan-white (110, 235, 245)
    out[..., 0] += overlap * 100.0
    out[..., 1] += overlap * 225.0
    out[..., 2] += overlap * 235.0

    # Ref-only -> amber (245, 165, 45)
    out[..., 0] += only_ref * 230.0
    out[..., 1] += only_ref * 150.0
    out[..., 2] += only_ref * 30.0

    # Probe-only -> crimson (240, 75, 95)
    out[..., 0] += only_probe * 225.0
    out[..., 1] += only_probe * 60.0
    out[..., 2] += only_probe * 80.0

    return np.clip(out, 0, 255).astype(np.uint8)
