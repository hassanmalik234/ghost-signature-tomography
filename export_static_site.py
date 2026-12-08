"""Export folded ResNet-SE weights & precomputed analytics for 100% client-side static hosting."""

from __future__ import annotations

import base64
import io
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from ghost.config import ARTIFACTS_DIR, IMG_HEIGHT, IMG_WIDTH, PROJECT_ROOT, VAULT_DIR
from ghost.metrics import compute_biometric_metrics
from ghost.model import compute_siamese_gradcam
from ghost.preprocess import normalize_signature
from ghost.trainer import load_saved_artifacts
from ghost.vault import SignerVault

DOCS_DIR = PROJECT_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"


def _fold_conv_bn(conv_layer, bn_layer) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2D(use_bias=False) + BatchNormalization into (W_out_kh_kw_in, bias)."""
    w_conv = conv_layer.get_weights()[0].astype(np.float32)  # (kh, kw, cin, cout)
    gamma, beta, mean, var = [arr.astype(np.float32) for arr in bn_layer.get_weights()]
    scale = gamma / np.sqrt(var + np.float32(bn_layer.epsilon))
    w_fused = w_conv * scale[None, None, None, :]
    b_fused = beta - mean * scale
    # Transpose to [cout, kh, kw, cin] for cache-friendly JS convolution
    w_transposed = np.ascontiguousarray(np.transpose(w_fused, (3, 0, 1, 2)), dtype=np.float32)
    return w_transposed, np.ascontiguousarray(b_fused, dtype=np.float32)


def _dense_weights(dense_layer) -> tuple[np.ndarray, np.ndarray]:
    """Return Dense weights transposed to [out, in] and bias [out]."""
    w, b = [arr.astype(np.float32) for arr in dense_layer.get_weights()]
    return np.ascontiguousarray(w.T, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


def _conv2d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int, pad_top: int, pad_left: int, pad_bottom: int, pad_right: int) -> np.ndarray:
    """Pure-NumPy Conv2D matching TensorFlow 'same' padding for parity verification."""
    h, w_in, c_in = x.shape
    c_out, kh, kw, _ = w.shape
    h_out = (h + pad_top + pad_bottom - kh) // stride + 1
    w_out = (w_in + pad_left + pad_right - kw) // stride + 1
    xp = np.pad(x, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="constant")
    out = np.empty((h_out, w_out, c_out), dtype=np.float32)
    for oy in range(h_out):
        iy = oy * stride
        for ox in range(w_out):
            ix = ox * stride
            patch = xp[iy : iy + kh, ix : ix + kw, :]
            out[oy, ox, :] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
    return out


def _maxpool2x2_np(x: np.ndarray) -> np.ndarray:
    h, w, c = x.shape
    return x[: (h // 2) * 2, : (w // 2) * 2, :].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def _se_block_np(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    shortcut = x
    if f"{prefix}_proj_w" in weights:
        shortcut = _conv2d_np(x, weights[f"{prefix}_proj_w"], weights[f"{prefix}_proj_b"], 1, 0, 0, 0, 0)
    h = np.maximum(0.0, _conv2d_np(x, weights[f"{prefix}_c1_w"], weights[f"{prefix}_c1_b"], 1, 1, 1, 1, 1))
    h = _conv2d_np(h, weights[f"{prefix}_c2_w"], weights[f"{prefix}_c2_b"], 1, 1, 1, 1, 1)

    gap = h.mean(axis=(0, 1))
    se = np.maximum(0.0, weights[f"{prefix}_se1_w"] @ gap + weights[f"{prefix}_se1_b"])
    se = 1.0 / (1.0 + np.exp(-(weights[f"{prefix}_se2_w"] @ se + weights[f"{prefix}_se2_b"])))
    h = h * se[None, None, :]
    return np.maximum(0.0, shortcut + h)


def _forward_np(ink_norm: np.ndarray, weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    x = ink_norm[..., None].astype(np.float32)
    x = np.maximum(0.0, _conv2d_np(x, weights["stem_w"], weights["stem_b"], 2, 1, 1, 2, 2))
    x = _maxpool2x2_np(_se_block_np(x, weights, "b1"))
    x = _maxpool2x2_np(_se_block_np(x, weights, "b2"))
    last_conv = _se_block_np(x, weights, "b3")

    gap = last_conv.mean(axis=(0, 1))
    gmp = last_conv.max(axis=(0, 1))
    feat = np.concatenate([gap, gmp], axis=0)
    fc1 = np.maximum(0.0, weights["fc_proj_w"] @ feat + weights["fc_proj_b"])
    z = weights["raw_emb_w"] @ fc1 + weights["raw_emb_b"]
    norm = float(np.sqrt(max(float(np.sum(z * z)), 1e-7)))
    emb = (z / norm).astype(np.float32)
    return {"emb": emb, "z": z, "norm": np.array(norm, dtype=np.float32), "fc1": fc1, "last_conv": last_conv}


def _analytic_gradcam_np(
    out_ref: dict[str, np.ndarray],
    out_probe: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    e1, e2 = out_ref["emb"], out_probe["emb"]
    if mode == "similarity":
        g_e1, g_e2 = e2, e1
    else:
        diff = e1 - e2
        dist = float(np.sqrt(max(float(np.sum(diff * diff)), 1e-7)))
        g_e1 = diff / dist
        g_e2 = -diff / dist

    def _cam_one(out_d: dict[str, np.ndarray], g_e: np.ndarray) -> np.ndarray:
        e = out_d["emb"]
        norm = float(out_d["norm"])
        g_z = (g_e - float(np.dot(e, g_e)) * e) / norm
        g_fc1 = weights["raw_emb_w"].T @ g_z
        g_pre = g_fc1 * (out_d["fc1"] > 0.0)
        g_feat = weights["fc_proj_w"].T @ g_pre
        c = out_d["last_conv"].shape[-1]
        n_pix = float(out_d["last_conv"].shape[0] * out_d["last_conv"].shape[1])
        cam_weights = (g_feat[:c] + g_feat[c:]) / n_pix
        cam = np.maximum(0.0, np.tensordot(out_d["last_conv"], cam_weights, axes=([2], [0])))
        peak = float(cam.max())
        cam = cam / peak if peak > 1e-7 else np.zeros_like(cam)
        pil_cam = Image.fromarray((np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        up = np.asarray(pil_cam.resize((IMG_WIDTH, IMG_HEIGHT), resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return np.clip(up, 0.0, 1.0)

    return _cam_one(out_ref, g_e1), _cam_one(out_probe, g_e2)


def _norm_to_png_data_url(ink_norm: np.ndarray) -> str:
    preview = ((1.0 - np.clip(ink_norm, 0.0, 1.0)) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(preview, mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    loaded = load_saved_artifacts(ARTIFACTS_DIR)
    assert loaded is not None, "Pretrained artifacts missing in artifacts/"
    _, encoder, config, history_records, eval_bundle = loaded
    assert config.backbone == "resnet_se", f"Expected resnet_se, got {config.backbone}"

    layer_map = {layer.name: layer for layer in encoder.layers}
    weights: dict[str, np.ndarray] = {}

    weights["stem_w"], weights["stem_b"] = _fold_conv_bn(layer_map["stem_conv"], layer_map["stem_bn"])
    for idx, prefix in enumerate(("res_se_1", "res_se_2", "res_se_3"), start=1):
        tag = f"b{idx}"
        weights[f"{tag}_c1_w"], weights[f"{tag}_c1_b"] = _fold_conv_bn(
            layer_map[f"{prefix}_conv1"], layer_map[f"{prefix}_bn1"]
        )
        weights[f"{tag}_c2_w"], weights[f"{tag}_c2_b"] = _fold_conv_bn(
            layer_map[f"{prefix}_conv2"], layer_map[f"{prefix}_bn2"]
        )
        weights[f"{tag}_proj_w"], weights[f"{tag}_proj_b"] = _fold_conv_bn(
            layer_map[f"{prefix}_proj"], layer_map[f"{prefix}_proj_bn"]
        )
        weights[f"{tag}_se1_w"], weights[f"{tag}_se1_b"] = _dense_weights(layer_map[f"{prefix}_se_fc1"])
        weights[f"{tag}_se2_w"], weights[f"{tag}_se2_b"] = _dense_weights(layer_map[f"{prefix}_se_fc2"])

    weights["fc_proj_w"], weights["fc_proj_b"] = _dense_weights(layer_map["fc_proj"])
    weights["raw_emb_w"], weights["raw_emb_b"] = _dense_weights(layer_map["raw_embedding"])

    # Verify mathematical parity against TensorFlow / Keras
    vault = SignerVault(VAULT_DIR)
    vault.load_all(encoder=encoder)
    signer0 = vault.list_signers()[0]
    ref_norm = signer0.samples_norm[0]
    gen_norm = signer0.samples_norm[1]
    forg_norm = normalize_signature(VAULT_DIR / signer0.signer_id / "probe_skilled_forgery.png")

    tf_embs = encoder.predict(np.stack([ref_norm, gen_norm, forg_norm], axis=0)[..., None], verbose=0)
    np_ref = _forward_np(ref_norm, weights)
    np_gen = _forward_np(gen_norm, weights)
    np_forg = _forward_np(forg_norm, weights)

    emb_diff = max(
        float(np.max(np.abs(tf_embs[0] - np_ref["emb"]))),
        float(np.max(np.abs(tf_embs[1] - np_gen["emb"]))),
        float(np.max(np.abs(tf_embs[2] - np_forg["emb"]))),
    )
    print(f"[Parity] Max embedding abs diff vs TF: {emb_diff:.2e}")
    assert emb_diff < 1e-4, f"Embedding parity failed: {emb_diff}"

    for mode in ("divergence", "similarity"):
        tf_c1, tf_c2 = compute_siamese_gradcam(encoder, ref_norm, forg_norm, mode=mode)
        np_c1, np_c2 = _analytic_gradcam_np(np_ref, np_forg, weights, mode=mode)
        cam_diff = max(float(np.max(np.abs(tf_c1 - np_c1))), float(np.max(np.abs(tf_c2 - np_c2))))
        print(f"[Parity] Max Grad-CAM ({mode}) abs diff vs TF: {cam_diff:.2e}")
        assert cam_diff < 1e-4, f"Grad-CAM parity failed ({mode}): {cam_diff}"

    # Write weights.bin + weights_manifest.json
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    offset = 0
    with (ASSETS_DIR / "weights.bin").open("wb") as f:
        for name, arr in weights.items():
            raw = arr.tobytes(order="C")
            manifest[name] = {
                "offset": offset,
                "length": len(raw),
                "shape": list(arr.shape),
                "dtype": "float32",
            }
            f.write(raw)
            offset += len(raw)
    (ASSETS_DIR / "weights_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Fit 2D PCA exactly matching web_app.py
    fit_points = [eval_bundle["emb1"][:250]]
    for s in vault.list_signers():
        if s.embeddings is not None:
            fit_points.append(s.embeddings)
    pca = PCA(n_components=2)
    pca.fit(np.vstack(fit_points))
    bg_2d = pca.transform(eval_bundle["emb1"][:220])

    # Precompute ROC curve & layer topology
    dists = eval_bundle["distances"]
    y_val = eval_bundle["y_val"]
    ptypes = eval_bundle["pair_types"]
    bio = compute_biometric_metrics(y_val, dists)

    layers_info = []
    for layer in encoder.layers:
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

    luts = {}
    for cmap_name in ("inferno", "viridis", "magma"):
        cmap = matplotlib.colormaps[cmap_name]
        table = (np.asarray([cmap(i / 255.0)[:3] for i in range(256)], dtype=np.float32) * 255.0).round().astype(int)
        luts[cmap_name] = table.tolist()

    vault_payload = []
    for s in vault.list_signers():
        forg_path = VAULT_DIR / s.signer_id / "probe_skilled_forgery.png"
        forg_url = _norm_to_png_data_url(normalize_signature(forg_path)) if forg_path.exists() else ""
        vault_payload.append(
            {
                "signer_id": s.signer_id,
                "display_name": s.display_name,
                "note": s.note,
                "created_at": s.created_at,
                "samples": [_norm_to_png_data_url(arr) for arr in s.samples_norm],
                "forgery_url": forg_url,
                "embeddings": s.embeddings.tolist() if s.embeddings is not None else [],
            }
        )

    static_data = {
        "config": {
            **config.to_dict(),
            "total_params": int(encoder.count_params()),
            "num_layers": len(encoder.layers),
        },
        "eval": {
            "distances": [round(float(v), 6) for v in dists],
            "y_val": [int(v) for v in y_val],
            "pair_types": [int(v) for v in ptypes],
            "roc_auc": float(bio.roc_auc),
            "eer": float(bio.eer),
            "eer_threshold": float(bio.eer_threshold),
            "roc_curve": {
                "fpr": [round(float(v), 5) for v in bio.fpr],
                "tpr": [round(float(v), 5) for v in bio.tpr],
            },
        },
        "pca": {
            "mean": [round(float(v), 6) for v in pca.mean_],
            "components": [[round(float(x), 6) for x in row] for row in pca.components_],
            "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "background": [[round(float(x), 5), round(float(y), 5)] for x, y in bg_2d],
        },
        "training_history": history_records,
        "layers": layers_info,
        "inspectable_layers": ["stem_relu", "res_se_1_out", "res_se_2_out", "last_conv"],
        "luts": luts,
        "vault": vault_payload,
    }
    (ASSETS_DIR / "static_data.json").write_text(json.dumps(static_data), encoding="utf-8")

    w_kb = (ASSETS_DIR / "weights.bin").stat().st_size / 1024.0
    d_kb = (ASSETS_DIR / "static_data.json").stat().st_size / 1024.0
    print(f"[Export] weights.bin={w_kb:.1f} KB, static_data.json={d_kb:.1f} KB")


if __name__ == "__main__":
    main()
