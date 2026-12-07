"""
GHOST — Graphometric Holistic Offline Signature Tomography
=========================================================
Complete Self-Contained Standalone Executable Implementation.

This single file consolidates the entire GHOST Artificial Neural Networks &
Deep Learning pipeline with zero internal package imports (`no ghost.*`):
  1. Configuration & Hyperparameters (ModelConfig)
  2. Six-Stage Otsu Signature Preprocessing, Graphometrics & RGB Ink Overlay
  3. Parametric Catmull-Rom + Tremor Synthetic Signature & Forgery Generator
  4. Weight-Tied Siamese CNN Architectures (ResNet-SE & SigNet), Metric Losses,
     Siamese Grad-CAM Explainability & CNN Feature Map Extraction
  5. Biometric Verification Metrics (ROC-AUC, EER, FAR, FRR, Confidence)
  6. Persistent Biometric Signer Vault & 1:N Open-Set Identification
  7. Signer-Disjoint Training Pipeline, Checkpointing & Artifact I/O
  8. Executable CLI (`--mode demo`, `--mode train`, `--mode test`)

Usage:
  python ghost_complete_standalone.py --mode demo
  python ghost_complete_standalone.py --mode train --backbone resnet_se --epochs 8
  python ghost_complete_standalone.py --mode test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf
from keras import layers, regularizers
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from sklearn.metrics import auc, confusion_matrix, roc_curve


# =============================================================================
# 1. CONFIGURATION & GEOMETRY
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
VAULT_DIR = PROJECT_ROOT / "vault"

IMG_HEIGHT = 96
IMG_WIDTH = 144
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1)

DEFAULT_WEIGHTS_PATH = ARTIFACTS_DIR / "ghost_siamese.weights.h5"
DEFAULT_METADATA_PATH = ARTIFACTS_DIR / "model_meta.json"
DEFAULT_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
DEFAULT_EVAL_PATH = ARTIFACTS_DIR / "eval_cache.npz"

RENDER_W = 320
RENDER_H = 200


@dataclass
class ModelConfig:
    """Hyperparameters and calibrated operating threshold for Siamese GHOST models."""

    backbone: str = "resnet_se"
    embedding_dim: int = 128
    loss_type: str = "contrastive"
    margin: float = 1.15
    dropout_rate: float = 0.25
    learning_rate: float = 8e-4
    threshold: float = 0.55

    def to_dict(self) -> dict:
        return {
            "backbone": self.backbone,
            "embedding_dim": self.embedding_dim,
            "loss_type": self.loss_type,
            "margin": self.margin,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


# =============================================================================
# 2. SIX-STAGE PREPROCESSING, GRAPHOMETRICS & RGB INK OVERLAY
# =============================================================================


@dataclass(frozen=True)
class Graphometrics:
    """Classical physical handwriting descriptors extracted from a normalized signature."""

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

    # Auto-detect polarity: dark ink on light paper vs. light ink on dark backdrop
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_estimate = float(np.median(border_vals))
    ink_raw = gray if bg_estimate < 0.5 else (1.0 - gray)

    if float(ink_raw.max() - ink_raw.min()) < 0.05:
        return np.zeros((target_height, target_width), dtype=np.float32)

    thresh = _otsu_threshold(ink_raw)
    floor = max(0.08, thresh * 0.65)
    mask = ink_raw > floor
    if not np.any(mask):
        return np.zeros((target_height, target_width), dtype=np.float32)

    # Suppress isolated 1-px speckles while keeping thin strokes intact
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
    resized = (
        np.asarray(pil_crop.resize((new_w, new_h), resample=Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )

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
        mu_pq = float(((dx**p) * (dy**q) * img).sum())
        return mu_pq / (total ** (1.0 + (p + q) / 2.0))

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n12, n21, n03 = eta(3, 0), eta(1, 2), eta(2, 1), eta(0, 3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4.0 * n11**2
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

    gx = ndimage.sobel(ink_norm, axis=1)
    gy = ndimage.sobel(ink_norm, axis=0)
    mag = np.hypot(gx, gy)
    strong = mag > np.percentile(mag, 85)
    if np.any(strong):
        tx = -gy[strong]
        ty = gx[strong]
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
      - Reference-only strokes: amber
      - Probe-only strokes: crimson
    """
    h, w = ref_norm.shape
    out = np.full((h, w, 3), 18, dtype=np.float32)

    r_ink = np.clip(ref_norm, 0.0, 1.0)
    p_ink = np.clip(probe_norm, 0.0, 1.0)
    overlap = np.minimum(r_ink, p_ink)
    only_ref = np.clip(r_ink - overlap, 0.0, 1.0)
    only_probe = np.clip(p_ink - overlap, 0.0, 1.0)

    out[..., 0] += overlap * 100.0 + only_ref * 230.0 + only_probe * 225.0
    out[..., 1] += overlap * 225.0 + only_ref * 150.0 + only_probe * 60.0
    out[..., 2] += overlap * 235.0 + only_ref * 30.0 + only_probe * 80.0
    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# 3. PARAMETRIC SYNTHETIC SIGNATURE & SKILLED FORGERY GENERATOR
# =============================================================================


@dataclass
class SignerBlueprint:
    """Parametric kinematic blueprint representing a synthetic signer's signature style."""

    signer_id: int
    strokes: List[np.ndarray]
    base_slant: float
    stroke_width: float
    has_underline: bool


def _catmull_rom_chain(points: np.ndarray, samples_per_seg: int = 14) -> np.ndarray:
    """Interpolate control points into a smooth C1 cursive trajectory."""
    n = len(points)
    if n < 2:
        return points
    if n == 2:
        t = np.linspace(0.0, 1.0, samples_per_seg)[:, None]
        return points[0] * (1.0 - t) + points[1] * t

    padded = np.vstack([points[0:1], points, points[-1:]])
    out = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t

    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(seg)
    out.append(points[-1:])
    return np.vstack(out)


def create_signer_blueprint(signer_id: int, rng: np.random.Generator) -> SignerBlueprint:
    """Synthesize a unique biometric signature blueprint for a synthetic signer."""
    strokes: List[np.ndarray] = []

    baseline_y = rng.uniform(0.48, 0.60)
    slope = rng.uniform(-0.10, 0.06)
    base_slant = float(rng.uniform(-0.22, 0.28))

    # 1) Initial monogram / capital flourish
    mono_pts = []
    x_start = rng.uniform(0.10, 0.18)
    cap_height = rng.uniform(0.22, 0.34)
    n_cap = int(rng.integers(5, 8))
    for k in range(n_cap):
        frac = k / max(1, n_cap - 1)
        px = x_start + frac * rng.uniform(0.08, 0.14) + rng.normal(0.0, 0.025)
        py = baseline_y - cap_height * np.sin(np.pi * frac * rng.uniform(0.8, 1.6)) + rng.normal(0.0, 0.04)
        mono_pts.append([px, py])
    strokes.append(np.array(mono_pts, dtype=np.float32))

    # 2) Main cursive body loops
    num_bodies = int(rng.choice([1, 2], p=[0.65, 0.35]))
    cur_x = mono_pts[-1][0] + rng.uniform(-0.01, 0.03)
    for _ in range(num_bodies):
        n_loops = int(rng.integers(7, 14))
        body_pts = []
        span_x = rng.uniform(0.32, 0.54) / num_bodies
        amp_y = rng.uniform(0.06, 0.14)
        freq = rng.uniform(2.2, 4.5)
        phase = rng.uniform(0.0, np.pi)
        for k in range(n_loops):
            frac = k / max(1, n_loops - 1)
            px = cur_x + frac * span_x + 0.015 * np.sin(2.0 * np.pi * freq * frac + phase)
            py = (
                baseline_y
                + slope * (px - x_start)
                - amp_y * np.sin(2.0 * np.pi * freq * frac + phase)
                + rng.normal(0.0, 0.02)
            )
            if k in (n_loops // 3, (2 * n_loops) // 3) and rng.random() < 0.55:
                py += rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.17)
            body_pts.append([px, py])
        strokes.append(np.array(body_pts, dtype=np.float32))
        cur_x = body_pts[-1][0] + rng.uniform(0.02, 0.05)

    # 3) Terminal underline flourish or crossbar accent
    has_underline = bool(rng.random() < 0.45)
    if has_underline:
        y_under = baseline_y + rng.uniform(0.11, 0.19)
        u_pts = np.array(
            [
                [rng.uniform(0.18, 0.32), y_under + rng.uniform(-0.02, 0.02)],
                [rng.uniform(0.45, 0.58), y_under + rng.uniform(-0.03, 0.01)],
                [rng.uniform(0.72, 0.88), y_under + rng.uniform(-0.04, 0.02)],
            ],
            dtype=np.float32,
        )
        strokes.append(u_pts)
    elif rng.random() < 0.5:
        cx = rng.uniform(0.30, 0.65)
        cy = baseline_y - rng.uniform(0.14, 0.24)
        strokes.append(
            np.array([[cx, cy], [cx + rng.uniform(0.08, 0.16), cy + rng.uniform(-0.03, 0.02)]], dtype=np.float32)
        )

    return SignerBlueprint(
        signer_id=signer_id,
        strokes=strokes,
        base_slant=base_slant,
        stroke_width=float(rng.uniform(2.6, 4.4)),
        has_underline=has_underline,
    )


def _render_strokes(
    strokes: List[np.ndarray],
    slant: float,
    scale_x: float,
    scale_y: float,
    shift_x: float,
    shift_y: float,
    base_width: float,
    tremor_amp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    img = Image.new("L", (RENDER_W, RENDER_H), color=255)
    draw = ImageDraw.Draw(img)

    for s_idx, pts in enumerate(strokes):
        dense = _catmull_rom_chain(pts, samples_per_seg=14)
        if tremor_amp > 0.0:
            t_param = np.linspace(0.0, 1.0, len(dense))
            freq = rng.uniform(14.0, 26.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            dense[:, 0] += tremor_amp * np.sin(2.0 * np.pi * freq * t_param + phase) * 0.6
            dense[:, 1] += tremor_amp * np.cos(2.0 * np.pi * (freq * 1.17) * t_param + phase)
            dense += rng.normal(0.0, tremor_amp * 0.45, size=dense.shape)

        cx, cy = 0.5, 0.5
        dx = (dense[:, 0] - cx) * scale_x
        dy = (dense[:, 1] - cy) * scale_y
        dx = dx - slant * dy
        px = (dx + cx + shift_x) * RENDER_W
        py = (dy + cy + shift_y) * RENDER_H

        n_pts = len(px)
        for i in range(n_pts - 1):
            frac = i / max(1, n_pts - 2)
            taper = 0.65 + 0.45 * np.sin(np.pi * frac)
            if s_idx == len(strokes) - 1 and len(strokes) >= 3:
                taper *= 0.85
            w = max(1, int(round(base_width * taper)))
            ink_val = int(np.clip(rng.normal(24, 10), 5, 55))
            draw.line([(float(px[i]), float(py[i])), (float(px[i + 1]), float(py[i + 1]))], fill=ink_val, width=w)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.55))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    return normalize_signature(arr, target_height=IMG_HEIGHT, target_width=IMG_WIDTH)


def render_genuine(blueprint: SignerBlueprint, rng: np.random.Generator) -> np.ndarray:
    """Render an authentic signature sample with natural intra-signer motor variation."""
    perturbed: List[np.ndarray] = []
    for pts in blueprint.strokes:
        drift = rng.normal(0.0, 0.013, size=pts.shape).astype(np.float32)
        perturbed.append(pts + drift)

    return _render_strokes(
        strokes=perturbed,
        slant=blueprint.base_slant + float(rng.normal(0.0, 0.045)),
        scale_x=float(rng.uniform(0.93, 1.07)),
        scale_y=float(rng.uniform(0.92, 1.08)),
        shift_x=float(rng.normal(0.0, 0.015)),
        shift_y=float(rng.normal(0.0, 0.015)),
        base_width=blueprint.stroke_width * float(rng.uniform(0.90, 1.12)),
        tremor_amp=0.0,
        rng=rng,
    )


def render_skilled_forgery(blueprint: SignerBlueprint, rng: np.random.Generator) -> np.ndarray:
    """Render a skilled forgery exhibiting motor tracing tremor and proportion distortion."""
    forged: List[np.ndarray] = []
    for idx, pts in enumerate(blueprint.strokes):
        if idx == len(blueprint.strokes) - 1 and len(blueprint.strokes) >= 3 and rng.random() < 0.35:
            altered = pts.copy()
            altered[:, 1] += rng.uniform(-0.09, 0.09)
            altered[:, 0] *= rng.uniform(0.75, 1.15)
            forged.append(altered)
        else:
            warp = pts.copy()
            warp[:, 0] += rng.normal(0.0, 0.028, size=len(pts))
            warp[:, 1] += rng.normal(0.0, 0.036, size=len(pts))
            mean_y = np.mean(warp[:, 1])
            warp[:, 1] = mean_y + (warp[:, 1] - mean_y) * rng.uniform(0.72, 0.90)
            forged.append(warp)

    return _render_strokes(
        strokes=forged,
        slant=blueprint.base_slant + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.11, 0.24)),
        scale_x=float(rng.uniform(0.84, 1.16)),
        scale_y=float(rng.uniform(0.80, 1.15)),
        shift_x=float(rng.normal(0.0, 0.02)),
        shift_y=float(rng.normal(0.0, 0.02)),
        base_width=blueprint.stroke_width * float(rng.uniform(0.78, 1.32)),
        tremor_amp=float(rng.uniform(0.010, 0.022)),
        rng=rng,
    )


def generate_siamese_dataset(
    num_signers: int = 50,
    genuine_per_signer: int = 10,
    skilled_per_signer: int = 8,
    pairs_per_signer: int = 24,
    skilled_ratio: float = 0.65,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[SignerBlueprint]]:
    """Generate paired (X1, X2) signature tensors and labels (1=genuine, 0=forgery)."""
    rng = np.random.default_rng(seed)
    blueprints = [create_signer_blueprint(i, rng) for i in range(num_signers)]

    genuine_bank: List[List[np.ndarray]] = []
    skilled_bank: List[List[np.ndarray]] = []
    for bp in blueprints:
        genuine_bank.append([render_genuine(bp, rng) for _ in range(genuine_per_signer)])
        skilled_bank.append([render_skilled_forgery(bp, rng) for _ in range(skilled_per_signer)])

    x1_list, x2_list, y_list, type_list, sid_list = [], [], [], [], []
    half = pairs_per_signer // 2

    for sid in range(num_signers):
        g_imgs = genuine_bank[sid]
        f_imgs = skilled_bank[sid]

        for _ in range(half):
            i, j = rng.choice(len(g_imgs), size=2, replace=False)
            x1_list.append(g_imgs[i])
            x2_list.append(g_imgs[j])
            y_list.append(1.0)
            type_list.append(1)
            sid_list.append(sid)

        n_neg = pairs_per_signer - half
        for _ in range(n_neg):
            g_idx = int(rng.integers(0, len(g_imgs)))
            x1_list.append(g_imgs[g_idx])
            if rng.random() < skilled_ratio:
                f_idx = int(rng.integers(0, len(f_imgs)))
                x2_list.append(f_imgs[f_idx])
                type_list.append(0)
            else:
                other_sid = int((sid + rng.integers(1, num_signers)) % num_signers)
                o_idx = int(rng.integers(0, len(genuine_bank[other_sid])))
                x2_list.append(genuine_bank[other_sid][o_idx])
                type_list.append(-1)
            y_list.append(0.0)
            sid_list.append(sid)

    perm = rng.permutation(len(y_list))
    x1 = np.asarray(x1_list, dtype=np.float32)[perm][..., np.newaxis]
    x2 = np.asarray(x2_list, dtype=np.float32)[perm][..., np.newaxis]
    y = np.asarray(y_list, dtype=np.float32)[perm]
    ptypes = np.asarray(type_list, dtype=np.int32)[perm]
    sids = np.asarray(sid_list, dtype=np.int32)[perm]
    return x1, x2, y, ptypes, sids, blueprints


# =============================================================================
# 4. SIAMESE DEEP LEARNING ARCHITECTURE, LOSSES & GRAD-CAM XAI
# =============================================================================


@keras.saving.register_keras_serializable(package="ghost")
class L2NormalizeLayer(layers.Layer):
    """Project embedding vectors onto the unit hypersphere."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.math.l2_normalize(inputs, axis=-1, epsilon=1e-7)

    def get_config(self) -> dict:
        return super().get_config()


@keras.saving.register_keras_serializable(package="ghost")
class EuclideanDistanceLayer(layers.Layer):
    """Numerically stable pairwise L2 distance between two embedding branches."""

    def call(self, inputs: List[tf.Tensor]) -> tf.Tensor:
        e1, e2 = inputs
        sq_diff = tf.reduce_sum(tf.square(e1 - e2), axis=-1, keepdims=True)
        return tf.sqrt(tf.maximum(sq_diff, 1e-7))

    def get_config(self) -> dict:
        return super().get_config()


@keras.saving.register_keras_serializable(package="ghost")
class ContrastiveLoss(keras.losses.Loss):
    """Hadsell et al. margin-based contrastive loss on Euclidean distance."""

    def __init__(self, margin: float = 1.15, name: str = "contrastive_loss"):
        super().__init__(name=name)
        self.margin = float(margin)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        if y_pred.shape.rank == 2 and y_true.shape.rank == 1:
            y_true = tf.expand_dims(y_true, axis=-1)
        pos_term = y_true * tf.square(y_pred)
        neg_term = (1.0 - y_true) * tf.square(tf.maximum(self.margin - y_pred, 0.0))
        return 0.5 * (pos_term + neg_term)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg["margin"] = self.margin
        return cfg


@keras.saving.register_keras_serializable(package="ghost")
class CosineMarginLoss(keras.losses.Loss):
    """Smooth angular margin loss derived from unit-sphere Euclidean distance."""

    def __init__(self, margin: float = 1.15, name: str = "cosine_margin_loss"):
        super().__init__(name=name)
        self.margin = float(margin)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        if y_pred.shape.rank == 2 and y_true.shape.rank == 1:
            y_true = tf.expand_dims(y_true, axis=-1)
        cos_sim = 1.0 - 0.5 * tf.square(y_pred)
        cos_margin = 1.0 - 0.5 * (self.margin**2)
        pos_loss = y_true * tf.square(1.0 - cos_sim)
        neg_loss = (1.0 - y_true) * tf.square(tf.maximum(cos_sim - cos_margin, 0.0))
        return pos_loss + neg_loss

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg["margin"] = self.margin
        return cfg


def _se_residual_block(
    x: tf.Tensor,
    filters: int,
    reduction: int = 8,
    block_name: str = "se_block",
) -> tf.Tensor:
    reg = regularizers.l2(2e-4)
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_proj"
        )(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_proj_bn")(shortcut)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_conv1"
    )(x)
    h = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_bn1")(h)
    h = layers.ReLU(name=f"{block_name}_relu1")(h)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_conv2"
    )(h)
    h = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_bn2")(h)

    se = layers.GlobalAveragePooling2D(name=f"{block_name}_se_gap")(h)
    se = layers.Dense(max(4, filters // reduction), activation="relu", name=f"{block_name}_se_fc1")(se)
    se = layers.Dense(filters, activation="sigmoid", name=f"{block_name}_se_fc2")(se)
    se = layers.Reshape((1, 1, filters), name=f"{block_name}_se_scale")(se)
    h = layers.Multiply(name=f"{block_name}_se_mul")([h, se])

    out = layers.Add(name=f"{block_name}_add")([shortcut, h])
    return layers.ReLU(name=f"{block_name}_out")(out)


def build_encoder(config: ModelConfig) -> keras.Model:
    """Build the shared convolutional signature encoder producing L2-normalized embeddings."""
    reg = regularizers.l2(2e-4)
    inp = layers.Input(shape=IMG_SHAPE, name="sig_input")

    if config.backbone == "signet_cnn":
        x = layers.Conv2D(20, 7, strides=2, padding="same", use_bias=False, kernel_regularizer=reg, name="stem_conv")(inp)
        x = layers.BatchNormalization(momentum=0.85, name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)
        x = layers.MaxPooling2D(pool_size=2, name="pool_1")(x)

        x = layers.Conv2D(40, 5, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_2")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_2")(x)
        x = layers.ReLU(name="relu_2")(x)
        x = layers.MaxPooling2D(pool_size=2, name="pool_2")(x)

        x = layers.Conv2D(64, 3, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_3")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_3")(x)
        x = layers.ReLU(name="relu_3")(x)

        x = layers.Conv2D(80, 3, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_4")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_4")(x)
        x = layers.ReLU(name="last_conv")(x)
    else:
        x = layers.Conv2D(20, 5, strides=2, padding="same", use_bias=False, kernel_regularizer=reg, name="stem_conv")(inp)
        x = layers.BatchNormalization(momentum=0.85, name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)

        x = _se_residual_block(x, 28, block_name="res_se_1")
        x = layers.MaxPooling2D(pool_size=2, name="pool_2")(x)

        x = _se_residual_block(x, 48, block_name="res_se_2")
        x = layers.MaxPooling2D(pool_size=2, name="pool_3")(x)

        x = _se_residual_block(x, 72, block_name="res_se_3")
        x = layers.Activation("linear", name="last_conv")(x)

    gap = layers.GlobalAveragePooling2D(name="dual_gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="dual_gmp")(x)
    feat = layers.Concatenate(name="dual_pool")([gap, gmp])

    feat = layers.Dense(160, activation="relu", kernel_regularizer=reg, name="fc_proj")(feat)
    feat = layers.Dropout(max(0.30, config.dropout_rate), name="fc_drop")(feat)
    raw_emb = layers.Dense(config.embedding_dim, name="raw_embedding")(feat)
    norm_emb = L2NormalizeLayer(name="l2_embedding")(raw_emb)

    return keras.Model(inputs=inp, outputs=norm_emb, name=f"ghost_encoder_{config.backbone}")


def build_siamese_model(config: ModelConfig, compile_model: bool = True) -> Tuple[keras.Model, keras.Model]:
    """Construct and optionally compile the weight-tied Siamese verification network."""
    encoder = build_encoder(config)

    ref_in = layers.Input(shape=IMG_SHAPE, name="reference_sig")
    probe_in = layers.Input(shape=IMG_SHAPE, name="probe_sig")

    emb_ref = encoder(ref_in)
    emb_probe = encoder(probe_in)

    dist = EuclideanDistanceLayer(name="embedding_distance")([emb_ref, emb_probe])
    siamese = keras.Model(inputs=[ref_in, probe_in], outputs=dist, name="ghost_siamese_verifier")

    if compile_model:
        loss_fn: keras.losses.Loss = (
            CosineMarginLoss(margin=config.margin)
            if config.loss_type == "cosine_margin"
            else ContrastiveLoss(margin=config.margin)
        )
        siamese.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
            loss=loss_fn,
        )
    return siamese, encoder


def compute_siamese_gradcam(
    encoder: keras.Model,
    ref_norm: np.ndarray,
    probe_norm: np.ndarray,
    mode: str = "divergence",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Siamese Grad-CAM spatial attribution maps (H, W) in [0, 1]."""
    grad_model = keras.Model(
        inputs=encoder.input,
        outputs=[encoder.get_layer("last_conv").output, encoder.output],
    )

    ref_batch = tf.convert_to_tensor(ref_norm[np.newaxis, ..., np.newaxis], dtype=tf.float32)
    probe_batch = tf.convert_to_tensor(probe_norm[np.newaxis, ..., np.newaxis], dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        conv_ref, emb_ref = grad_model(ref_batch, training=False)
        conv_probe, emb_probe = grad_model(probe_batch, training=False)
        tape.watch([conv_ref, conv_probe])

        if mode == "similarity":
            target = tf.reduce_sum(emb_ref * emb_probe, axis=-1)
        else:
            sq = tf.reduce_sum(tf.square(emb_ref - emb_probe), axis=-1)
            target = tf.sqrt(tf.maximum(sq, 1e-7))

    g_ref = tape.gradient(target, conv_ref)
    g_probe = tape.gradient(target, conv_probe)
    del tape

    def _to_heatmap(conv_out: tf.Tensor, grads: tf.Tensor) -> np.ndarray:
        if grads is None:
            return np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.reduce_sum(weights * conv_out, axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        peak = float(np.max(cam))
        if peak > 1e-7:
            cam = cam / peak
        else:
            alt = tf.reduce_sum(tf.abs(grads) * tf.abs(conv_out), axis=-1)[0].numpy()
            alt_peak = float(np.max(alt))
            cam = alt / alt_peak if alt_peak > 1e-7 else np.zeros_like(cam)
        pil_cam = Image.fromarray((np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        upsampled = (
            np.asarray(pil_cam.resize((IMG_WIDTH, IMG_HEIGHT), resample=Image.Resampling.BILINEAR), dtype=np.float32)
            / 255.0
        )
        return np.clip(upsampled, 0.0, 1.0)

    return _to_heatmap(conv_ref, g_ref), _to_heatmap(conv_probe, g_probe)


def extract_feature_maps(
    encoder: keras.Model,
    ink_norm: np.ndarray,
    max_channels: int = 12,
) -> Dict[str, np.ndarray]:
    """Extract top-energy intermediate CNN activation maps from early stem to last_conv."""
    target_names = [
        name
        for name in ("stem_relu", "res_se_1_out", "relu_2", "res_se_2_out", "relu_3", "last_conv")
        if any(layer.name == name for layer in encoder.layers)
    ]
    if not target_names:
        return {}

    probe_model = keras.Model(
        inputs=encoder.input,
        outputs=[encoder.get_layer(n).output for n in target_names],
    )
    batch = ink_norm[np.newaxis, ..., np.newaxis].astype(np.float32)
    outputs = probe_model(batch, training=False)
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]

    result: Dict[str, np.ndarray] = {}
    for name, act in zip(target_names, outputs):
        arr = act[0].numpy()
        energy = np.mean(arr**2, axis=(0, 1))
        top_idx = np.argsort(energy)[::-1][:max_channels]
        result[name] = arr[..., top_idx]
    return result


# =============================================================================
# 5. BIOMETRIC EVALUATION METRICS
# =============================================================================


@dataclass(frozen=True)
class BiometricMetrics:
    """ROC curve and Equal Error Rate summary for biometric verification."""

    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    roc_auc: float
    eer: float
    eer_threshold: float
    accuracy_at_eer: float
    far_at_eer: float
    frr_at_eer: float


def evaluate_at_threshold(y_true: np.ndarray, distances: np.ndarray, threshold: float) -> Dict[str, float]:
    """Compute FAR, FRR, Accuracy, Precision, F1 and confusion counts at distance <= threshold."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    distances = np.asarray(distances, dtype=np.float64).ravel()
    y_pred = (distances <= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = max(1, int(tn + fp + fn + tp))
    far = float(fp / max(1, fp + tn))
    frr = float(fn / max(1, fn + tp))
    acc = float((tp + tn) / total)
    prec = float(tp / max(1, tp + fp))
    rec = float(tp / max(1, tp + fn))
    f1 = float(2.0 * prec * rec / max(1e-9, prec + rec))

    return {
        "accuracy": acc,
        "far": far,
        "frr": frr,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_biometric_metrics(y_true: np.ndarray, distances: np.ndarray) -> BiometricMetrics:
    """Evaluate verification performance from binary labels (1=genuine, 0=forgery) and L2 distances."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    distances = np.asarray(distances, dtype=np.float64).ravel()

    scores = -distances
    fpr, tpr, neg_thresholds = roc_curve(y_true, scores, pos_label=1)
    roc_auc = float(auc(fpr, tpr))

    fnr = 1.0 - tpr
    diff = np.abs(fnr - fpr)
    eer_idx = int(np.nanargmin(diff))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))
    eer_threshold = float(-neg_thresholds[eer_idx])
    if not np.isfinite(eer_threshold):
        eer_threshold = float(np.median(distances))

    stats = evaluate_at_threshold(y_true, distances, eer_threshold)
    return BiometricMetrics(
        fpr=fpr,
        tpr=tpr,
        thresholds=-neg_thresholds,
        roc_auc=roc_auc,
        eer=eer,
        eer_threshold=eer_threshold,
        accuracy_at_eer=stats["accuracy"],
        far_at_eer=stats["far"],
        frr_at_eer=stats["frr"],
    )


def distance_to_confidence(distance: float, threshold: float, steepness: float = 4.5) -> float:
    """Scale-invariant logistic calibration mapping distance vs threshold into [0, 100]% confidence."""
    scale = max(0.12, float(threshold))
    z = steepness * (threshold - distance) / scale
    prob = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return float(prob * 100.0)


# =============================================================================
# 6. PERSISTENT BIOMETRIC SIGNER VAULT & 1:N IDENTIFICATION
# =============================================================================


@dataclass
class EnrolledSigner:
    signer_id: str
    display_name: str
    note: str
    created_at: str
    sample_paths: List[Path]
    samples_norm: List[np.ndarray]
    embeddings: Optional[np.ndarray] = None
    centroid: Optional[np.ndarray] = None


@dataclass
class IdentificationHit:
    signer_id: str
    display_name: str
    min_distance: float
    mean_distance: float
    confidence: float
    is_match: bool


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "signer"


class SignerVault:
    """Persistent local biometric vault for enrolled reference signatures and 1:N lookup."""

    def __init__(self, root: Path = VAULT_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._signers: Dict[str, EnrolledSigner] = {}

    def load_all(self, encoder: Optional[keras.Model] = None) -> List[EnrolledSigner]:
        self._signers.clear()
        if not self.root.exists():
            return []

        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir():
                continue
            meta_file = folder / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue

            sample_paths = sorted(folder.glob("sample_*.png"))
            if not sample_paths:
                continue

            samples = [normalize_signature(p) for p in sample_paths]
            signer = EnrolledSigner(
                signer_id=folder.name,
                display_name=str(meta.get("display_name", folder.name)),
                note=str(meta.get("note", "")),
                created_at=str(meta.get("created_at", "")),
                sample_paths=sample_paths,
                samples_norm=samples,
            )
            if encoder is not None:
                self._embed_signer(signer, encoder)
            self._signers[signer.signer_id] = signer

        return list(self._signers.values())

    def _embed_signer(self, signer: EnrolledSigner, encoder: keras.Model) -> None:
        if not signer.samples_norm:
            return
        batch = np.stack(signer.samples_norm, axis=0)[..., np.newaxis].astype(np.float32)
        embs = encoder.predict(batch, verbose=0)
        centroid = embs.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-7:
            centroid = centroid / norm
        signer.embeddings = embs
        signer.centroid = centroid

    def list_signers(self) -> List[EnrolledSigner]:
        return list(self._signers.values())

    def get_signer(self, signer_id: str) -> Optional[EnrolledSigner]:
        return self._signers.get(signer_id)

    def enroll_signer(
        self,
        display_name: str,
        samples_norm: List[np.ndarray],
        note: str = "",
        encoder: Optional[keras.Model] = None,
    ) -> EnrolledSigner:
        if not samples_norm:
            raise ValueError("At least one signature sample is required for enrollment.")

        base_slug = _slugify(display_name)
        signer_id = base_slug
        idx = 2
        while (self.root / signer_id).exists():
            signer_id = f"{base_slug}_{idx}"
            idx += 1

        folder = self.root / signer_id
        folder.mkdir(parents=True, exist_ok=True)

        saved_paths: List[Path] = []
        clean_samples: List[np.ndarray] = []
        for i, arr in enumerate(samples_norm, start=1):
            normed = normalize_signature(1.0 - arr) if arr.max() <= 1.0 and arr.mean() > 0.7 else arr
            if normed.max() <= 0.05:
                normed = arr
            out_path = folder / f"sample_{i:02d}.png"
            preview = ((1.0 - np.clip(normed, 0.0, 1.0)) * 255.0).astype(np.uint8)
            Image.fromarray(preview, mode="L").save(out_path)
            saved_paths.append(out_path)
            clean_samples.append(normed.astype(np.float32))

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        meta = {
            "display_name": display_name.strip(),
            "note": note.strip(),
            "created_at": created_at,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        signer = EnrolledSigner(
            signer_id=signer_id,
            display_name=display_name.strip(),
            note=note.strip(),
            created_at=created_at,
            sample_paths=saved_paths,
            samples_norm=clean_samples,
        )
        if encoder is not None:
            self._embed_signer(signer, encoder)
        self._signers[signer_id] = signer
        return signer

    def delete_signer(self, signer_id: str) -> None:
        folder = self.root / signer_id
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        self._signers.pop(signer_id, None)

    def identify_probe(
        self,
        probe_norm: np.ndarray,
        encoder: keras.Model,
        threshold: float,
    ) -> List[IdentificationHit]:
        """Rank all enrolled signers against a probe signature."""
        if not self._signers:
            return []

        probe_emb = encoder.predict(probe_norm[np.newaxis, ..., np.newaxis], verbose=0)[0]
        hits: List[IdentificationHit] = []
        for signer in self._signers.values():
            if signer.embeddings is None:
                self._embed_signer(signer, encoder)
            assert signer.embeddings is not None
            dists = np.linalg.norm(signer.embeddings - probe_emb[None, :], axis=1)
            min_d = float(np.min(dists))
            mean_d = float(np.mean(dists))
            conf = distance_to_confidence(min_d, threshold)
            hits.append(
                IdentificationHit(
                    signer_id=signer.signer_id,
                    display_name=signer.display_name,
                    min_distance=min_d,
                    mean_distance=mean_d,
                    confidence=conf,
                    is_match=(min_d <= threshold),
                )
            )
        hits.sort(key=lambda h: h.min_distance)
        return hits

    def seed_demo_signers(self, encoder: Optional[keras.Model] = None) -> None:
        """Populate initial demonstration signers when the vault is empty."""
        if any(self.root.iterdir()):
            self.load_all(encoder=encoder)
            return

        rng = np.random.default_rng(2026)
        demo_profiles: List[Tuple[str, str]] = [
            ("Ayesha Tariq", "Finance Director — Authorized Signatory"),
            ("Bilal Mahmood", "Lead Auditor — Vault Keyholder"),
            ("Dr. Sana Farooq", "Academic Registrar"),
            ("Hamza Qureshi", "Operations VP"),
            ("Zainab Raza", "Treasury Officer"),
        ]
        for idx, (name, note) in enumerate(demo_profiles):
            bp = create_signer_blueprint(1000 + idx, rng)
            samples = [render_genuine(bp, rng) for _ in range(4)]
            signer = self.enroll_signer(name, samples, note=note, encoder=encoder)
            forgery = render_skilled_forgery(bp, rng)
            forgery_preview = ((1.0 - np.clip(forgery, 0.0, 1.0)) * 255.0).astype(np.uint8)
            Image.fromarray(forgery_preview, mode="L").save(
                self.root / signer.signer_id / "probe_skilled_forgery.png"
            )


# =============================================================================
# 7. SIGNER-DISJOINT TRAINING PIPELINE & ARTIFACT PERSISTENCE
# =============================================================================


@dataclass
class TrainSpec:
    num_signers: int = 40
    pairs_per_signer: int = 20
    skilled_ratio: float = 0.65
    epochs: int = 12
    batch_size: int = 40
    val_fraction: float = 0.22
    seed: int = 42


class SiameseEpochCallback(keras.callbacks.Callback):
    """Stream epoch-level loss and biometric validation metrics (ROC-AUC, EER, Acc)."""

    def __init__(
        self,
        val_x1: np.ndarray,
        val_x2: np.ndarray,
        val_y: np.ndarray,
        on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ):
        super().__init__()
        self.val_x1 = val_x1
        self.val_x2 = val_x2
        self.val_y = val_y
        self.on_epoch = on_epoch
        self.history_records: List[Dict[str, float]] = []
        self.best_auc: float = -1.0
        self.best_weights = None

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        logs = logs or {}
        dists = self.model([self.val_x1, self.val_x2], training=False).numpy().ravel()
        bio = compute_biometric_metrics(self.val_y, dists)

        if bio.roc_auc > self.best_auc:
            self.best_auc = float(bio.roc_auc)
            self.best_weights = self.model.get_weights()

        record = {
            "epoch": float(epoch + 1),
            "loss": float(logs.get("loss", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "val_auc": float(bio.roc_auc),
            "val_eer": float(bio.eer),
            "val_acc": float(bio.accuracy_at_eer),
            "eer_threshold": float(bio.eer_threshold),
        }
        self.history_records.append(record)
        if self.on_epoch is not None:
            self.on_epoch(epoch + 1, record)


def split_by_signer(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    ptypes: np.ndarray,
    sids: np.ndarray,
    val_fraction: float = 0.22,
    seed: int = 42,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    """Split pairs strictly by signer identity so validation has zero identity leakage."""
    unique_sids = np.unique(sids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_sids)
    n_val = max(2, int(round(len(shuffled) * val_fraction)))
    val_set = set(shuffled[:n_val].tolist())

    val_mask = np.isin(sids, list(val_set))
    train_mask = ~val_mask

    train_split = (x1[train_mask], x2[train_mask], y[train_mask], ptypes[train_mask], sids[train_mask])
    val_split = (x1[val_mask], x2[val_mask], y[val_mask], ptypes[val_mask], sids[val_mask])
    return train_split, val_split


def save_model_artifacts(
    siamese: keras.Model,
    config: ModelConfig,
    history_records: List[Dict[str, float]],
    eval_bundle: dict,
    out_dir: Path = ARTIFACTS_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    siamese.save_weights(str(out_dir / DEFAULT_WEIGHTS_PATH.name))
    (out_dir / DEFAULT_METADATA_PATH.name).write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    (out_dir / DEFAULT_HISTORY_PATH.name).write_text(json.dumps(history_records, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / DEFAULT_EVAL_PATH.name,
        emb1=eval_bundle["emb1"],
        emb2=eval_bundle["emb2"],
        distances=eval_bundle["distances"],
        y_val=eval_bundle["y_val"],
        pair_types=eval_bundle["pair_types"],
        signer_ids=eval_bundle["signer_ids"],
    )


def load_saved_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Optional[Tuple[keras.Model, keras.Model, ModelConfig, List[Dict[str, float]], dict]]:
    weights_path = artifacts_dir / DEFAULT_WEIGHTS_PATH.name
    meta_path = artifacts_dir / DEFAULT_METADATA_PATH.name
    if not weights_path.exists() or not meta_path.exists():
        return None

    cfg_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(cfg_dict)
    siamese, encoder = build_siamese_model(config, compile_model=False)
    siamese.load_weights(str(weights_path))

    hist_path = artifacts_dir / DEFAULT_HISTORY_PATH.name
    history_records: List[Dict[str, float]] = (
        json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    )

    eval_bundle: dict = {}
    eval_path = artifacts_dir / DEFAULT_EVAL_PATH.name
    if eval_path.exists():
        data = np.load(eval_path)
        distances = data["distances"]
        y_val = data["y_val"]
        bio = compute_biometric_metrics(y_val, distances)
        stats = evaluate_at_threshold(y_val, distances, config.threshold)
        eval_bundle = {
            "emb1": data["emb1"],
            "emb2": data["emb2"],
            "distances": distances,
            "y_val": y_val,
            "pair_types": data["pair_types"],
            "signer_ids": data["signer_ids"],
            "roc_auc": float(bio.roc_auc),
            "eer": float(bio.eer),
            "eer_threshold": float(bio.eer_threshold),
            "accuracy": float(stats["accuracy"]),
        }

    return siamese, encoder, config, history_records, eval_bundle


def train_and_evaluate(
    config: ModelConfig,
    spec: TrainSpec,
    on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None,
    on_status: Optional[Callable[[str], None]] = None,
    save_artifacts: bool = True,
) -> Tuple[keras.Model, keras.Model, ModelConfig, List[Dict[str, float]], dict]:
    """Generate signer-disjoint dataset, train Siamese model, calibrate EER threshold, and cache evaluation."""
    if on_status:
        on_status(f"Synthesizing {spec.num_signers} signers ({spec.num_signers * spec.pairs_per_signer} pairs)...")

    x1, x2, y, ptypes, sids, _ = generate_siamese_dataset(
        num_signers=spec.num_signers,
        genuine_per_signer=10,
        skilled_per_signer=8,
        pairs_per_signer=spec.pairs_per_signer,
        skilled_ratio=spec.skilled_ratio,
        seed=spec.seed,
    )
    (tr_x1, tr_x2, tr_y, _, _), (va_x1, va_x2, va_y, va_ptypes, va_sids) = split_by_signer(
        x1, x2, y, ptypes, sids, val_fraction=spec.val_fraction, seed=spec.seed
    )

    if on_status:
        on_status(f"Building {config.backbone} Siamese CNN (emb={config.embedding_dim}, loss={config.loss_type})...")
    siamese, encoder = build_siamese_model(config)

    cb = SiameseEpochCallback(va_x1, va_x2, va_y, on_epoch=on_epoch)
    if on_status:
        on_status(f"Training on {len(tr_y)} pairs | Validating on {len(va_y)} unseen-signer pairs...")

    siamese.fit(
        x=[tr_x1, tr_x2],
        y=tr_y,
        validation_data=([va_x1, va_x2], va_y),
        epochs=spec.epochs,
        batch_size=spec.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[cb],
    )

    if cb.best_weights is not None:
        siamese.set_weights(cb.best_weights)
        if on_status:
            on_status(f"Restored best validation checkpoint (AUC={cb.best_auc:.4f}).")

    emb1 = encoder.predict(va_x1, batch_size=64, verbose=0)
    emb2 = encoder.predict(va_x2, batch_size=64, verbose=0)
    dists = np.linalg.norm(emb1 - emb2, axis=1)
    bio = compute_biometric_metrics(va_y, dists)
    stats = evaluate_at_threshold(va_y, dists, bio.eer_threshold)

    calibrated_cfg = ModelConfig(
        backbone=config.backbone,
        embedding_dim=config.embedding_dim,
        loss_type=config.loss_type,
        margin=config.margin,
        dropout_rate=config.dropout_rate,
        learning_rate=config.learning_rate,
        threshold=round(float(bio.eer_threshold), 4),
    )

    eval_bundle = {
        "emb1": emb1.astype(np.float32),
        "emb2": emb2.astype(np.float32),
        "distances": dists.astype(np.float32),
        "y_val": va_y.astype(np.int32),
        "pair_types": va_ptypes.astype(np.int32),
        "signer_ids": va_sids.astype(np.int32),
        "roc_auc": float(bio.roc_auc),
        "eer": float(bio.eer),
        "eer_threshold": float(bio.eer_threshold),
        "accuracy": float(stats["accuracy"]),
    }

    if save_artifacts:
        save_model_artifacts(siamese, calibrated_cfg, cb.history_records, eval_bundle)

    return siamese, encoder, calibrated_cfg, cb.history_records, eval_bundle


# =============================================================================
# 8. EXECUTABLE CLI (DEMO / TRAIN / SELF-TEST)
# =============================================================================


def run_demo() -> None:
    """Load trained Siamese model, report validation metrics, and run live vault tomography."""
    print("=" * 72)
    print("GHOST — Graphometric Holistic Offline Signature Tomography (Standalone)")
    print("=" * 72)

    loaded = load_saved_artifacts()
    if loaded is None:
        print("[GHOST] No pretrained artifacts found; running quick training...")
        cfg = ModelConfig(backbone="resnet_se", embedding_dim=128, loss_type="contrastive", margin=1.15)
        spec = TrainSpec(num_signers=40, pairs_per_signer=20, epochs=6, batch_size=40)
        _, encoder, config, _, eval_bundle = train_and_evaluate(cfg, spec, save_artifacts=True)
    else:
        _, encoder, config, _, eval_bundle = loaded

    print(
        f"\n[1] Encoder Summary: backbone={config.backbone} | "
        f"params={encoder.count_params():,} | layers={len(encoder.layers)} | "
        f"emb_dim={config.embedding_dim} | threshold tau={config.threshold:.4f}"
    )

    if "distances" in eval_bundle and "y_val" in eval_bundle:
        dists = eval_bundle["distances"]
        y_val = eval_bundle["y_val"]
        ptypes = eval_bundle["pair_types"]
        bio = compute_biometric_metrics(y_val, dists)
        stats = evaluate_at_threshold(y_val, dists, config.threshold)
        skilled_rej = float((dists[ptypes == 0] > config.threshold).mean())
        random_rej = float((dists[ptypes == -1] > config.threshold).mean())
        print(
            f"\n[2] Unseen-Signer Validation ({len(y_val)} pairs):"
            f"\n    ROC-AUC = {bio.roc_auc:.4f} | EER = {bio.eer * 100:.2f}% | "
            f"Accuracy = {stats['accuracy'] * 100:.2f}% | FAR = {stats['far'] * 100:.2f}% | "
            f"FRR = {stats['frr'] * 100:.2f}% | F1 = {stats['f1']:.3f}"
            f"\n    Mean Distances -> Genuine: {dists[ptypes == 1].mean():.3f}, "
            f"Skilled Forgery: {dists[ptypes == 0].mean():.3f} ({skilled_rej * 100:.2f}% rejected), "
            f"Random Forgery: {dists[ptypes == -1].mean():.3f} ({random_rej * 100:.2f}% rejected)"
        )

    vault = SignerVault(VAULT_DIR)
    vault.seed_demo_signers(encoder=encoder)
    signer = vault.list_signers()[0]
    ref_norm = signer.samples_norm[0]
    gen_norm = signer.samples_norm[1] if len(signer.samples_norm) > 1 else signer.samples_norm[0]
    forg_path = VAULT_DIR / signer.signer_id / "probe_skilled_forgery.png"
    forg_norm = normalize_signature(forg_path) if forg_path.exists() else vault.list_signers()[1].samples_norm[0]

    embs = encoder.predict(np.stack([ref_norm, gen_norm, forg_norm], axis=0)[..., None], verbose=0)
    d_gen = float(np.linalg.norm(embs[0] - embs[1]))
    d_forg = float(np.linalg.norm(embs[0] - embs[2]))
    c_gen = distance_to_confidence(d_gen, config.threshold)
    c_forg = distance_to_confidence(d_forg, config.threshold)

    cam_ref, cam_forg = compute_siamese_gradcam(encoder, ref_norm, forg_norm, mode="divergence")
    fmaps = extract_feature_maps(encoder, ref_norm, max_channels=12)
    g_ref = extract_graphometrics(ref_norm)
    g_gen = extract_graphometrics(gen_norm)
    g_forg = extract_graphometrics(forg_norm)

    print(f"\n[3] Live Vault Pair Verification ({signer.display_name}):")
    print(f"    Genuine Probe -> d={d_gen:.4f} | confidence={c_gen:.1f}% | verdict={'GENUINE' if d_gen <= config.threshold else 'FORGED'}")
    print(f"    Skilled Forgery -> d={d_forg:.4f} | confidence={c_forg:.1f}% | verdict={'GENUINE' if d_forg <= config.threshold else 'FORGED'}")
    print(f"    Siamese Grad-CAM energy -> ref_mean={cam_ref.mean():.3f}, forgery_mean={cam_forg.mean():.3f}")
    print(f"    Extracted CNN Feature Map layers -> {list(fmaps.keys())}")
    print(
        f"    Graphometrics (Ref / Gen / Forg): "
        f"components={g_ref.components}/{g_gen.components}/{g_forg.components} | "
        f"Hu_delta(Gen/Forg)={np.linalg.norm(g_ref.hu_log - g_gen.hu_log):.2f}/"
        f"{np.linalg.norm(g_ref.hu_log - g_forg.hu_log):.2f}"
    )

    hits = vault.identify_probe(gen_norm, encoder, config.threshold)
    print("\n[4] 1:N Vault Identification Ranking (Genuine Probe):")
    for rank, hit in enumerate(hits, start=1):
        print(
            f"    #{rank} {hit.display_name:<18} | min_d={hit.min_distance:.4f} | "
            f"conf={hit.confidence:5.1f}% | match={hit.is_match}"
        )


def run_train(args: argparse.Namespace) -> None:
    cfg = ModelConfig(
        backbone=args.backbone,
        embedding_dim=128,
        loss_type=args.loss,
        margin=1.15,
        learning_rate=1e-3,
    )
    spec = TrainSpec(
        num_signers=args.signers,
        pairs_per_signer=args.pairs,
        skilled_ratio=0.65,
        epochs=args.epochs,
        batch_size=48,
        seed=args.seed,
    )
    t0 = time.perf_counter()

    def on_epoch(ep: int, rec: dict) -> None:
        print(
            f"Epoch {ep:02d}/{spec.epochs:02d} | loss={rec['loss']:.4f} | "
            f"val_loss={rec['val_loss']:.4f} | AUC={rec['val_auc']:.4f} | "
            f"EER={rec['val_eer'] * 100:.2f}% | Acc={rec['val_acc'] * 100:.2f}%",
            flush=True,
        )

    _, encoder, calibrated_cfg, _, eval_bundle = train_and_evaluate(
        config=cfg,
        spec=spec,
        on_epoch=on_epoch,
        on_status=lambda msg: print(f"[GHOST] {msg}", flush=True),
        save_artifacts=True,
    )
    vault = SignerVault(VAULT_DIR)
    vault.seed_demo_signers(encoder=encoder)
    elapsed = time.perf_counter() - t0
    print(
        f"\nCompleted in {elapsed:.1f}s | AUC={eval_bundle['roc_auc']:.4f} | "
        f"EER={eval_bundle['eer'] * 100:.2f}% | Calibrated Threshold={calibrated_cfg.threshold:.4f}"
    )


def run_self_tests() -> None:
    """Verify preprocessing, split, both backbones, Grad-CAM, feature maps, vault, and metrics."""
    rng = np.random.default_rng(7)
    bp = create_signer_blueprint(0, rng)
    sig1 = render_genuine(bp, rng)
    sig2 = render_skilled_forgery(bp, rng)

    assert sig1.shape == (IMG_HEIGHT, IMG_WIDTH)
    assert sig1.dtype == np.float32
    white_bg = ((1.0 - sig1) * 255.0).astype(np.uint8)
    re_norm = normalize_signature(white_bg)
    assert re_norm.shape == (IMG_HEIGHT, IMG_WIDTH) and float(re_norm.max()) > 0.5

    g = extract_graphometrics(sig1)
    assert g.ink_density > 0.0 and g.components >= 1 and g.hu_log.shape == (7,)
    overlay = compute_ink_overlay(sig1, sig2)
    assert overlay.shape == (IMG_HEIGHT, IMG_WIDTH, 3) and overlay.dtype == np.uint8

    x1, x2, y, ptypes, sids, _ = generate_siamese_dataset(
        num_signers=12, genuine_per_signer=4, skilled_per_signer=3, pairs_per_signer=8, seed=11
    )
    (tr_x1, _, tr_y, _, tr_s), (_, _, va_y, _, va_s) = split_by_signer(x1, x2, y, ptypes, sids, val_fraction=0.25, seed=11)
    assert len(tr_y) + len(va_y) == len(y)
    assert set(tr_s.tolist()).isdisjoint(set(va_s.tolist()))
    assert tr_x1.shape[1:] == IMG_SHAPE

    for backbone, loss_type in [("resnet_se", "contrastive"), ("signet_cnn", "cosine_margin")]:
        cfg = ModelConfig(backbone=backbone, embedding_dim=64, loss_type=loss_type)
        siamese, encoder = build_siamese_model(cfg)
        dist = siamese.predict([sig1[None, ..., None], sig2[None, ..., None]], verbose=0)
        assert dist.shape == (1, 1) and 0.0 <= float(dist[0, 0]) <= 2.05
        cam_a, cam_b = compute_siamese_gradcam(encoder, sig1, sig2, mode="divergence")
        assert cam_a.shape == (IMG_HEIGHT, IMG_WIDTH) and cam_b.shape == (IMG_HEIGHT, IMG_WIDTH)
        fmaps = extract_feature_maps(encoder, sig1, max_channels=6)
        assert len(fmaps) >= 2

    _, encoder = build_siamese_model(ModelConfig(backbone="signet_cnn", embedding_dim=64))
    with tempfile.TemporaryDirectory() as tmp:
        vault = SignerVault(Path(tmp))
        bp0 = create_signer_blueprint(0, rng)
        bp1 = create_signer_blueprint(1, rng)
        vault.enroll_signer("Test Alice", [render_genuine(bp0, rng) for _ in range(3)], encoder=encoder)
        vault.enroll_signer("Test Bob", [render_genuine(bp1, rng) for _ in range(3)], encoder=encoder)
        reloaded = SignerVault(Path(tmp))
        assert len(reloaded.load_all(encoder=encoder)) == 2
        hits = reloaded.identify_probe(render_genuine(bp0, rng), encoder, threshold=0.65)
        assert len(hits) == 2

    bio = compute_biometric_metrics(np.array([1, 1, 1, 0, 0, 0]), np.array([0.2, 0.3, 0.4, 0.8, 1.0, 1.2]))
    assert bio.roc_auc == 1.0 and bio.eer == 0.0
    assert distance_to_confidence(0.2, 0.6) > 80.0
    print("ALL STANDALONE TESTS PASSED")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GHOST Standalone Executable ANN/DL Project")
    parser.add_argument("--mode", default="demo", choices=["demo", "train", "test"], help="Execution mode")
    parser.add_argument("--backbone", default="resnet_se", choices=["resnet_se", "signet_cnn"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--signers", type=int, default=48)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--loss", default="contrastive", choices=["contrastive", "cosine_margin"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "train":
        run_train(cli_args)
    elif cli_args.mode == "test":
        run_self_tests()
    else:
        run_demo()
