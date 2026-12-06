from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ghost.config import IMG_HEIGHT, IMG_WIDTH
from ghost.preprocess import normalize_signature

RENDER_W = 320
RENDER_H = 200


@dataclass
class SignerBlueprint:
    signer_id: int
    strokes: List[np.ndarray]  # Each (N_pts, 2) in [0, 1] x [0, 1]
    base_slant: float          # Shear factor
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

    # 2) Main cursive body loops (1 or 2 connected segments)
    num_bodies = int(rng.choice([1, 2], p=[0.65, 0.35]))
    cur_x = mono_pts[-1][0] + rng.uniform(-0.01, 0.03)
    for b in range(num_bodies):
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
            # Occasional tall ascender or descender
            if k in (n_loops // 3, (2 * n_loops) // 3) and rng.random() < 0.55:
                py += rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.17)
            body_pts.append([px, py])
        strokes.append(np.array(body_pts, dtype=np.float32))
        cur_x = body_pts[-1][0] + rng.uniform(0.02, 0.05)

    # 3) Optional terminal sweep or underline flourish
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
        # Quick crossbar / dot accent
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
            # Slow tracing hesitation tremor along stroke trajectory
            t_param = np.linspace(0.0, 1.0, len(dense))
            freq = rng.uniform(14.0, 26.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            dense[:, 0] += tremor_amp * np.sin(2.0 * np.pi * freq * t_param + phase) * 0.6
            dense[:, 1] += tremor_amp * np.cos(2.0 * np.pi * (freq * 1.17) * t_param + phase)
            dense += rng.normal(0.0, tremor_amp * 0.45, size=dense.shape)

        # Apply center-referenced affine slant + scaling
        cx, cy = 0.5, 0.5
        dx = (dense[:, 0] - cx) * scale_x
        dy = (dense[:, 1] - cy) * scale_y
        dx = dx - slant * dy
        px = (dx + cx + shift_x) * RENDER_W
        py = (dy + cy + shift_y) * RENDER_H

        n_pts = len(px)
        for i in range(n_pts - 1):
            frac = i / max(1, n_pts - 2)
            # Velocity-like taper: narrower at fast ends and flourishes
            taper = 0.65 + 0.45 * np.sin(np.pi * frac)
            if s_idx == len(strokes) - 1 and len(strokes) >= 3:
                taper *= 0.85
            w = max(1, int(round(base_width * taper)))
            ink_val = int(np.clip(rng.normal(24, 10), 5, 55))
            draw.line([(float(px[i]), float(py[i])), (float(px[i + 1]), float(py[i + 1]))], fill=ink_val, width=w)

    # Mild anti-aliasing blur + light paper grain
    img = img.filter(ImageFilter.GaussianBlur(radius=0.55))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    return normalize_signature(arr, target_height=IMG_HEIGHT, target_width=IMG_WIDTH)


def render_genuine(blueprint: SignerBlueprint, rng: np.random.Generator) -> np.ndarray:
    """Render an authentic sample of the signer's signature with natural intra-class variance."""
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
    """
    Render a skilled forgery mimicking the genuine blueprint while exhibiting
    motor tracing artifacts: hesitation tremor, proportion distortion, or altered flourish.
    """
    forged: List[np.ndarray] = []
    for idx, pts in enumerate(blueprint.strokes):
        if idx == len(blueprint.strokes) - 1 and len(blueprint.strokes) >= 3 and rng.random() < 0.35:
            # Forger alters or misplaces the secondary flourish
            altered = pts.copy()
            altered[:, 1] += rng.uniform(-0.09, 0.09)
            altered[:, 0] *= rng.uniform(0.75, 1.15)
            forged.append(altered)
        else:
            # Local proportion warp + control-point mismatch
            warp = pts.copy()
            warp[:, 0] += rng.normal(0.0, 0.028, size=len(pts))
            warp[:, 1] += rng.normal(0.0, 0.036, size=len(pts))
            # Slightly flatten vertical peaks (hesitant copying)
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
    """
    Generate paired (X1, X2) signature tensors and labels:
      - y = 1.0 for genuine-genuine pairs
      - y = 0.0 for skilled or random forgery pairs
      - pair_types: 1=genuine, 0=skilled_forgery, -1=random_forgery
      - signer_ids: reference signer id for each pair
    """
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

        # Positive (genuine-genuine) pairs
        for _ in range(half):
            i, j = rng.choice(len(g_imgs), size=2, replace=False)
            x1_list.append(g_imgs[i])
            x2_list.append(g_imgs[j])
            y_list.append(1.0)
            type_list.append(1)
            sid_list.append(sid)

        # Negative (skilled + random forgery) pairs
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
