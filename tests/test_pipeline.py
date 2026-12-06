from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from ghost.config import IMG_HEIGHT, IMG_WIDTH, ModelConfig
from ghost.metrics import compute_biometric_metrics, distance_to_confidence
from ghost.model import (
    build_siamese_model,
    compute_siamese_gradcam,
    extract_feature_maps,
)
from ghost.preprocess import (
    compute_ink_overlay,
    extract_graphometrics,
    normalize_signature,
)
from ghost.synth import (
    create_signer_blueprint,
    generate_siamese_dataset,
    render_genuine,
    render_skilled_forgery,
)
from ghost.trainer import split_by_signer
from ghost.vault import SignerVault


def test_preprocess_and_graphometrics() -> None:
    rng = np.random.default_rng(7)
    bp = create_signer_blueprint(0, rng)
    sig1 = render_genuine(bp, rng)
    sig2 = render_skilled_forgery(bp, rng)

    assert sig1.shape == (IMG_HEIGHT, IMG_WIDTH)
    assert sig1.dtype == np.float32
    assert 0.0 <= float(sig1.min()) <= float(sig1.max()) <= 1.0

    # Round-trip through white-paper RGB image
    white_bg = ((1.0 - sig1) * 255.0).astype(np.uint8)
    re_norm = normalize_signature(white_bg)
    assert re_norm.shape == (IMG_HEIGHT, IMG_WIDTH)
    assert float(re_norm.max()) > 0.5

    g = extract_graphometrics(sig1)
    assert g.ink_density > 0.0
    assert g.components >= 1
    assert g.hu_log.shape == (7,)

    overlay = compute_ink_overlay(sig1, sig2)
    assert overlay.shape == (IMG_HEIGHT, IMG_WIDTH, 3)
    assert overlay.dtype == np.uint8


def test_signer_disjoint_split() -> None:
    x1, x2, y, ptypes, sids, _ = generate_siamese_dataset(
        num_signers=12, genuine_per_signer=4, skilled_per_signer=3, pairs_per_signer=8, seed=11
    )
    (tr_x1, _, tr_y, _, tr_s), (va_x1, _, va_y, _, va_s) = split_by_signer(
        x1, x2, y, ptypes, sids, val_fraction=0.25, seed=11
    )
    assert len(tr_y) + len(va_y) == len(y)
    assert set(tr_s.tolist()).isdisjoint(set(va_s.tolist()))
    assert tr_x1.shape[1:] == (IMG_HEIGHT, IMG_WIDTH, 1)


def test_models_gradcam_and_feature_maps() -> None:
    rng = np.random.default_rng(19)
    bp = create_signer_blueprint(1, rng)
    sig_a = render_genuine(bp, rng)
    sig_b = render_skilled_forgery(bp, rng)

    for backbone, loss_type in [("resnet_se", "contrastive"), ("signet_cnn", "cosine_margin")]:
        cfg = ModelConfig(backbone=backbone, embedding_dim=64, loss_type=loss_type)
        siamese, encoder = build_siamese_model(cfg)
        dist = siamese.predict(
            [sig_a[None, ..., None], sig_b[None, ..., None]], verbose=0
        )
        assert dist.shape == (1, 1)
        assert 0.0 <= float(dist[0, 0]) <= 2.05

        cam_a, cam_b = compute_siamese_gradcam(encoder, sig_a, sig_b, mode="divergence")
        assert cam_a.shape == (IMG_HEIGHT, IMG_WIDTH)
        assert cam_b.shape == (IMG_HEIGHT, IMG_WIDTH)

        fmaps = extract_feature_maps(encoder, sig_a, max_channels=6)
        assert len(fmaps) >= 2


def test_vault_and_metrics() -> None:
    rng = np.random.default_rng(29)
    cfg = ModelConfig(backbone="signet_cnn", embedding_dim=64)
    _, encoder = build_siamese_model(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        vault = SignerVault(Path(tmp))
        bp0 = create_signer_blueprint(0, rng)
        bp1 = create_signer_blueprint(1, rng)
        s0 = [render_genuine(bp0, rng) for _ in range(3)]
        s1 = [render_genuine(bp1, rng) for _ in range(3)]

        vault.enroll_signer("Test Alice", s0, note="Tester", encoder=encoder)
        vault.enroll_signer("Test Bob", s1, note="Tester", encoder=encoder)

        reloaded = SignerVault(Path(tmp))
        signers = reloaded.load_all(encoder=encoder)
        assert len(signers) == 2

        probe = render_genuine(bp0, rng)
        hits = reloaded.identify_probe(probe, encoder, threshold=0.65)
        assert len(hits) == 2

    y_true = np.array([1, 1, 1, 0, 0, 0])
    dists = np.array([0.2, 0.3, 0.4, 0.8, 1.0, 1.2])
    bio = compute_biometric_metrics(y_true, dists)
    assert bio.roc_auc == 1.0
    assert bio.eer == 0.0
    assert distance_to_confidence(0.2, 0.6) > 80.0


def test_offscreen_gui_smoke() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_API", "pyside6")
    from PySide6.QtWidgets import QApplication
    from ghost.ui.main_window import GhostMainWindow

    app = QApplication.instance() or QApplication([])
    win = GhostMainWindow()
    win.tab_verify.run_verification()
    win.tab_latent.refresh_plots()
    win.tab_inspect.refresh_all()
    win.close()
    app.processEvents()


if __name__ == "__main__":
    test_preprocess_and_graphometrics()
    test_signer_disjoint_split()
    test_models_gradcam_and_feature_maps()
    test_vault_and_metrics()
    test_offscreen_gui_smoke()
    print("ALL TESTS PASSED")
