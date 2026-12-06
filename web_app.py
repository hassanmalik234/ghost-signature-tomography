"""FastAPI web server for GHOST — Graphometric Holistic Offline Signature Tomography."""

from __future__ import annotations

import base64
import binascii
import io
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA

from ghost.config import IMG_HEIGHT, IMG_WIDTH, PROJECT_ROOT, VAULT_DIR, ModelConfig
from ghost.metrics import compute_biometric_metrics, distance_to_confidence, evaluate_at_threshold
from ghost.model import compute_siamese_gradcam, extract_feature_maps
from ghost.preprocess import compute_ink_overlay, extract_graphometrics, normalize_signature
from ghost.trainer import load_saved_artifacts
from ghost.vault import EnrolledSigner, SignerVault

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
matplotlib.use("Agg")

WEB_DIR = PROJECT_ROOT / "web"
INSPECTABLE_LAYER_NAMES = (
    "stem_relu",
    "res_se_1_out",
    "relu_2",
    "res_se_2_out",
    "relu_3",
    "last_conv",
)


class VerifyRequest(BaseModel):
    reference_image: str
    probe_image: str
    gradcam_mode: str = Field(default="divergence", pattern="^(divergence|similarity)$")
    threshold: Optional[float] = None


class IdentifyRequest(BaseModel):
    probe_image: str
    threshold: Optional[float] = None


class EnrollRequest(BaseModel):
    display_name: str
    note: str = ""
    samples: List[str]


class ThresholdRequest(BaseModel):
    threshold: float


class GhostWebState:
    """In-memory runtime state holding the loaded Siamese encoder, vault, and PCA manifold."""

    def __init__(self, vault_dir: Path = VAULT_DIR) -> None:
        self.lock = threading.Lock()
        self.vault_dir = Path(vault_dir)
        loaded = load_saved_artifacts()
        if loaded is None:
            raise RuntimeError(
                "Pretrained artifacts not found in artifacts/. Run train_baseline.py first."
            )
        self.siamese, self.encoder, self.config, self.history_records, self.eval_bundle = loaded

        self.vault = SignerVault(self.vault_dir)
        self.vault.seed_demo_signers(encoder=self.encoder)

        self.pca: Optional[PCA] = None
        self.pca_var_ratio: List[float] = [0.0, 0.0]
        self.last_pair: Optional[Dict[str, Any]] = None
        self.refit_pca()

    def refit_pca(self) -> None:
        fit_points: List[np.ndarray] = []
        if "emb1" in self.eval_bundle:
            fit_points.append(self.eval_bundle["emb1"][:250])
        for signer in self.vault.list_signers():
            if signer.embeddings is not None and len(signer.embeddings) > 0:
                fit_points.append(signer.embeddings)

        if not fit_points:
            self.pca = None
            self.pca_var_ratio = [0.0, 0.0]
            return

        stacked = np.vstack(fit_points)
        if stacked.shape[0] < 3:
            self.pca = None
            self.pca_var_ratio = [0.0, 0.0]
            return

        pca = PCA(n_components=2)
        pca.fit(stacked)
        self.pca = pca
        self.pca_var_ratio = [float(v) for v in pca.explained_variance_ratio_]


_state: Optional[GhostWebState] = None


def get_state() -> GhostWebState:
    if _state is None:
        raise RuntimeError("GHOST web state is not initialized.")
    return _state


def decode_image_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 image or data URL onto white paper and run GHOST ink normalization."""
    if not data_url or not isinstance(data_url, str):
        raise HTTPException(status_code=400, detail="Empty image payload.")

    payload = data_url.strip()
    if payload.startswith("data:"):
        if "," not in payload:
            raise HTTPException(status_code=400, detail="Malformed data URL.")
        payload = payload.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {exc}") from exc

    try:
        img: Image.Image = Image.open(io.BytesIO(raw_bytes))
        if img.mode == "P":
            img = img.convert("RGBA")
        if img.mode in ("RGBA", "LA"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, rgba).convert("L")
        else:
            img = img.convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    return normalize_signature(img)


def array_to_png_data_url(arr: np.ndarray) -> str:
    """Encode a uint8 grayscale (H, W) or RGB (H, W, 3) array as a PNG data URL."""
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    mode = "L" if clipped.ndim == 2 else "RGB"
    buf = io.BytesIO()
    Image.fromarray(clipped, mode=mode).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def norm_ink_to_preview_url(ink_norm: np.ndarray) -> str:
    """Render normalized ink (1=ink, 0=bg) as dark ink on crisp white paper."""
    preview = ((1.0 - np.clip(ink_norm, 0.0, 1.0)) * 255.0).astype(np.uint8)
    return array_to_png_data_url(preview)


def render_gradcam_overlay(
    ink_norm: np.ndarray,
    cam_norm: np.ndarray,
    mode: str = "divergence",
) -> np.ndarray:
    """Blend normalized ink strokes with a thermal/cyan Siamese Grad-CAM attribution heatmap."""
    cmap_name = "inferno" if mode == "divergence" else "viridis"
    cmap = matplotlib.colormaps[cmap_name]
    heat_rgba = np.asarray(cmap(np.clip(cam_norm, 0.0, 1.0)), dtype=np.float32)
    heat_rgb = heat_rgba[..., :3] * 255.0

    ink = np.clip(ink_norm, 0.0, 1.0)[..., None]
    cam_alpha = (0.18 + 0.72 * np.clip(cam_norm, 0.0, 1.0))[..., None]
    backdrop = np.full((*ink_norm.shape, 3), 16.0, dtype=np.float32)

    blended = backdrop * (1.0 - cam_alpha) + heat_rgb * cam_alpha
    stroke_color = np.array([245.0, 250.0, 255.0], dtype=np.float32)
    out = blended * (1.0 - 0.65 * ink) + stroke_color * (0.65 * ink)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_feature_map_png(channel_2d: np.ndarray) -> str:
    """Colorize a single 2D CNN activation map with magma and upsample to signature aspect."""
    arr = np.asarray(channel_2d, dtype=np.float32)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo > 1e-7:
        norm = (arr - lo) / (hi - lo)
    else:
        norm = np.zeros_like(arr)

    rgba = np.asarray(matplotlib.colormaps["magma"](np.clip(norm, 0.0, 1.0)), dtype=np.float32)
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(rgb, mode="RGB").resize(
        (IMG_WIDTH, IMG_HEIGHT), resample=Image.Resampling.BILINEAR
    )
    return array_to_png_data_url(np.asarray(pil_img, dtype=np.uint8))


def _serialize_signer(signer: EnrolledSigner) -> Dict[str, Any]:
    thumb = norm_ink_to_preview_url(signer.samples_norm[0]) if signer.samples_norm else ""
    forg_path = Path(signer.sample_paths[0]).parent / "probe_skilled_forgery.png" if signer.sample_paths else None
    return {
        "signer_id": signer.signer_id,
        "display_name": signer.display_name,
        "note": signer.note,
        "created_at": signer.created_at,
        "num_samples": len(signer.samples_norm),
        "has_forgery_probe": bool(forg_path and forg_path.exists()),
        "thumbnail_url": thumb,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _state
    _state = GhostWebState(vault_dir=VAULT_DIR)
    yield
    _state = None


app = FastAPI(
    title="GHOST — Graphometric Holistic Offline Signature Tomography",
    version="1.0.0",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web frontend not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    state = get_state()
    eval_bundle = state.eval_bundle or {}
    return {
        "status": "ok",
        "backbone": state.config.backbone,
        "embedding_dim": state.config.embedding_dim,
        "loss_type": state.config.loss_type,
        "threshold": float(state.config.threshold),
        "roc_auc": float(eval_bundle.get("roc_auc", 0.0)),
        "eer": float(eval_bundle.get("eer", 0.0)),
        "signers_count": len(state.vault.list_signers()),
        "total_params": int(state.encoder.count_params()),
    }


@app.get("/api/vault")
def api_vault_list() -> Dict[str, Any]:
    state = get_state()
    signers = [_serialize_signer(s) for s in state.vault.list_signers()]
    return {
        "signers": signers,
        "threshold": float(state.config.threshold),
    }


@app.get("/api/vault/{signer_id}/sample/{kind}")
def api_vault_sample(signer_id: str, kind: str) -> Dict[str, Any]:
    if kind not in {"reference", "genuine", "forgery"}:
        raise HTTPException(status_code=400, detail="kind must be reference, genuine, or forgery.")

    state = get_state()
    signer = state.vault.get_signer(signer_id)
    if signer is None or not signer.samples_norm:
        raise HTTPException(status_code=404, detail=f"Signer '{signer_id}' not found.")

    if kind == "reference":
        norm = signer.samples_norm[0]
    elif kind == "genuine":
        idx = 1 if len(signer.samples_norm) > 1 else 0
        norm = signer.samples_norm[idx]
    else:
        forg_path = state.vault.root / signer.signer_id / "probe_skilled_forgery.png"
        if forg_path.exists():
            norm = normalize_signature(forg_path)
        else:
            others = [s for s in state.vault.list_signers() if s.signer_id != signer.signer_id and s.samples_norm]
            if not others:
                raise HTTPException(status_code=404, detail="No forgery sample available for this signer.")
            norm = others[0].samples_norm[0]

    return {
        "signer_id": signer.signer_id,
        "display_name": signer.display_name,
        "kind": kind,
        "image_data_url": norm_ink_to_preview_url(norm),
    }


@app.post("/api/verify")
def api_verify(req: VerifyRequest) -> Dict[str, Any]:
    state = get_state()
    ref_norm = decode_image_data_url(req.reference_image)
    probe_norm = decode_image_data_url(req.probe_image)

    if float(ref_norm.max()) < 0.05 or float(probe_norm.max()) < 0.05:
        raise HTTPException(
            status_code=400,
            detail="Detected ink signal is too faint or blank. Draw or upload both signatures.",
        )

    tau = float(req.threshold) if req.threshold is not None else float(state.config.threshold)
    tau = float(np.clip(tau, 0.05, 1.60))

    with state.lock:
        batch = np.stack([ref_norm, probe_norm], axis=0)[..., np.newaxis].astype(np.float32)
        embs = state.encoder.predict(batch, verbose=0)
        emb_ref, emb_probe = embs[0], embs[1]
        dist = float(np.linalg.norm(emb_ref - emb_probe))
        cos_sim = float(np.dot(emb_ref, emb_probe))
        conf = distance_to_confidence(dist, tau)

        cam_ref, cam_probe = compute_siamese_gradcam(
            state.encoder, ref_norm, probe_norm, mode=req.gradcam_mode
        )

        if state.pca is not None:
            pts_2d = state.pca.transform(np.vstack([emb_ref, emb_probe]))
            state.last_pair = {
                "ref": [float(pts_2d[0, 0]), float(pts_2d[0, 1])],
                "probe": [float(pts_2d[1, 0]), float(pts_2d[1, 1])],
                "distance": dist,
            }

    band = max(0.035, 0.08 * tau)
    if dist <= tau - band:
        verdict, status = "GENUINE MATCH", "genuine"
        subtitle = "Within authentic biometric manifold"
    elif dist <= tau + band:
        verdict, status = "BORDERLINE", "borderline"
        subtitle = "Near decision boundary — review Grad-CAM"
    else:
        verdict, status = "FORGERY DETECTED", "forged"
        subtitle = "Exceeds calibrated divergence threshold"

    cam_ref_url = array_to_png_data_url(render_gradcam_overlay(ref_norm, cam_ref, mode=req.gradcam_mode))
    cam_probe_url = array_to_png_data_url(render_gradcam_overlay(probe_norm, cam_probe, mode=req.gradcam_mode))
    overlay_url = array_to_png_data_url(compute_ink_overlay(ref_norm, probe_norm))

    g_ref = extract_graphometrics(ref_norm)
    g_probe = extract_graphometrics(probe_norm)
    hu_delta = float(np.linalg.norm(g_ref.hu_log - g_probe.hu_log))

    return {
        "verdict": verdict,
        "status": status,
        "subtitle": subtitle,
        "confidence": float(conf),
        "distance": dist,
        "cosine_similarity": cos_sim,
        "threshold": tau,
        "backbone": state.config.backbone,
        "gradcam_mode": req.gradcam_mode,
        "cam_ref_url": cam_ref_url,
        "cam_probe_url": cam_probe_url,
        "ink_overlay_url": overlay_url,
        "ref_norm_url": norm_ink_to_preview_url(ref_norm),
        "probe_norm_url": norm_ink_to_preview_url(probe_norm),
        "telemetry": {
            "ink_density_ref": float(g_ref.ink_density * 100.0),
            "ink_density_probe": float(g_probe.ink_density * 100.0),
            "aspect_ratio_ref": float(g_ref.aspect_ratio),
            "aspect_ratio_probe": float(g_probe.aspect_ratio),
            "slant_deg_ref": float(g_ref.slant_deg),
            "slant_deg_probe": float(g_probe.slant_deg),
            "components_ref": int(g_ref.components),
            "components_probe": int(g_probe.components),
            "hu_delta": hu_delta,
        },
    }


@app.post("/api/vault/identify")
def api_vault_identify(req: IdentifyRequest) -> Dict[str, Any]:
    state = get_state()
    probe_norm = decode_image_data_url(req.probe_image)
    if float(probe_norm.max()) < 0.05:
        raise HTTPException(
            status_code=400,
            detail="Detected ink signal is too faint or blank. Draw or upload a probe signature.",
        )

    tau = float(req.threshold) if req.threshold is not None else float(state.config.threshold)
    tau = float(np.clip(tau, 0.05, 1.60))

    with state.lock:
        hits = state.vault.identify_probe(probe_norm, state.encoder, tau)

    serialized_hits = []
    for h in hits:
        signer = state.vault.get_signer(h.signer_id)
        thumb = norm_ink_to_preview_url(signer.samples_norm[0]) if signer and signer.samples_norm else ""
        serialized_hits.append(
            {
                "signer_id": h.signer_id,
                "display_name": h.display_name,
                "note": signer.note if signer else "",
                "min_distance": float(h.min_distance),
                "mean_distance": float(h.mean_distance),
                "confidence": float(h.confidence),
                "is_match": bool(h.is_match),
                "thumbnail_url": thumb,
            }
        )

    return {
        "threshold": tau,
        "probe_norm_url": norm_ink_to_preview_url(probe_norm),
        "hits": serialized_hits,
    }


@app.post("/api/vault/enroll")
def api_vault_enroll(req: EnrollRequest) -> Dict[str, Any]:
    name = req.display_name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Signer display name is required.")
    if not req.samples or len(req.samples) > 6:
        raise HTTPException(status_code=400, detail="Provide between 1 and 6 signature samples.")

    norm_samples: List[np.ndarray] = []
    for idx, sample_str in enumerate(req.samples, start=1):
        norm = decode_image_data_url(sample_str)
        if float(norm.max()) < 0.05:
            raise HTTPException(
                status_code=400, detail=f"Sample #{idx} has insufficient foreground ink."
            )
        norm_samples.append(norm)

    state = get_state()
    with state.lock:
        signer = state.vault.enroll_signer(
            display_name=name,
            samples_norm=norm_samples,
            note=req.note.strip(),
            encoder=state.encoder,
        )
        state.refit_pca()

    return {"signer": _serialize_signer(signer)}


@app.delete("/api/vault/{signer_id}")
def api_vault_delete(signer_id: str) -> Dict[str, Any]:
    state = get_state()
    if state.vault.get_signer(signer_id) is None:
        raise HTTPException(status_code=404, detail=f"Signer '{signer_id}' not found.")

    with state.lock:
        state.vault.delete_signer(signer_id)
        state.refit_pca()

    return {"deleted": signer_id}


@app.post("/api/threshold")
def api_set_threshold(req: ThresholdRequest) -> Dict[str, Any]:
    state = get_state()
    tau = float(np.clip(req.threshold, 0.05, 1.60))
    with state.lock:
        state.config = ModelConfig(
            backbone=state.config.backbone,
            embedding_dim=state.config.embedding_dim,
            loss_type=state.config.loss_type,
            margin=state.config.margin,
            dropout_rate=state.config.dropout_rate,
            learning_rate=state.config.learning_rate,
            threshold=round(tau, 4),
        )
    return {"threshold": float(state.config.threshold)}


@app.get("/api/analytics")
def api_analytics(threshold: Optional[float] = Query(default=None)) -> Dict[str, Any]:
    state = get_state()
    tau = float(threshold) if threshold is not None else float(state.config.threshold)
    tau = float(np.clip(tau, 0.05, 1.60))

    eval_bundle = state.eval_bundle or {}
    metrics_payload: Dict[str, Any] = {}
    roc_payload: Dict[str, Any] = {"fpr": [], "tpr": []}
    dist_payload: Dict[str, Any] = {
        "genuine": [],
        "skilled_forgery": [],
        "random_forgery": [],
    }

    if "distances" in eval_bundle and "y_val" in eval_bundle:
        dists = eval_bundle["distances"]
        y_val = eval_bundle["y_val"]
        bio = compute_biometric_metrics(y_val, dists)
        stats = evaluate_at_threshold(y_val, dists, tau)
        metrics_payload = {
            "roc_auc": float(bio.roc_auc),
            "eer": float(bio.eer),
            "eer_threshold": float(bio.eer_threshold),
            **stats,
        }
        roc_payload = {
            "fpr": [float(v) for v in bio.fpr],
            "tpr": [float(v) for v in bio.tpr],
        }
        ptypes = eval_bundle.get("pair_types")
        if ptypes is not None:
            dist_payload = {
                "genuine": [float(v) for v in dists[ptypes == 1]],
                "skilled_forgery": [float(v) for v in dists[ptypes == 0]],
                "random_forgery": [float(v) for v in dists[ptypes == -1]],
            }

    pca_bg: List[List[float]] = []
    pca_signers: List[Dict[str, Any]] = []
    if state.pca is not None:
        if "emb1" in eval_bundle:
            bg_2d = state.pca.transform(eval_bundle["emb1"][:220])
            pca_bg = [[float(x), float(y)] for x, y in bg_2d]
        for signer in state.vault.list_signers():
            if signer.embeddings is None or len(signer.embeddings) == 0:
                continue
            pts_2d = state.pca.transform(signer.embeddings)
            cx, cy = pts_2d.mean(axis=0)
            pca_signers.append(
                {
                    "signer_id": signer.signer_id,
                    "display_name": signer.display_name,
                    "points": [[float(x), float(y)] for x, y in pts_2d],
                    "centroid": [float(cx), float(cy)],
                }
            )

    layers_info = []
    for layer in state.encoder.layers:
        try:
            shape_str = str(layer.output.shape)
        except Exception:
            shape_str = "—"
        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": shape_str,
                "params": int(layer.count_params()),
            }
        )

    inspectable_layers = [
        name
        for name in INSPECTABLE_LAYER_NAMES
        if any(layer.name == name for layer in state.encoder.layers)
    ]

    return {
        "config": {
            "backbone": state.config.backbone,
            "embedding_dim": state.config.embedding_dim,
            "loss_type": state.config.loss_type,
            "margin": float(state.config.margin),
            "threshold": tau,
            "active_threshold": float(state.config.threshold),
            "total_params": int(state.encoder.count_params()),
            "num_layers": len(state.encoder.layers),
        },
        "metrics": metrics_payload,
        "roc_curve": roc_payload,
        "distributions": dist_payload,
        "pca": {
            "explained_variance_ratio": state.pca_var_ratio,
            "background": pca_bg,
            "signers": pca_signers,
            "last_pair": state.last_pair,
        },
        "training_history": state.history_records,
        "layers": layers_info,
        "inspectable_layers": inspectable_layers,
    }


@app.get("/api/feature-maps")
def api_feature_maps(
    signer_id: str = Query(...),
    layer: str = Query(default="last_conv"),
) -> Dict[str, Any]:
    state = get_state()
    signer = state.vault.get_signer(signer_id)
    if signer is None or not signer.samples_norm:
        raise HTTPException(status_code=404, detail=f"Signer '{signer_id}' not found.")

    with state.lock:
        fmaps = extract_feature_maps(state.encoder, signer.samples_norm[0], max_channels=12)

    if layer not in fmaps:
        available = list(fmaps.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Layer '{layer}' not available. Choose from: {available}",
        )

    arr = fmaps[layer]
    maps = []
    for idx in range(arr.shape[-1]):
        maps.append(
            {
                "rank": idx + 1,
                "image_url": render_feature_map_png(arr[..., idx]),
            }
        )

    return {
        "signer_id": signer.signer_id,
        "display_name": signer.display_name,
        "layer": layer,
        "shape": [int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])],
        "input_preview_url": norm_ink_to_preview_url(signer.samples_norm[0]),
        "maps": maps,
    }
