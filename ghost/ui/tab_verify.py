from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ghost.metrics import distance_to_confidence
from ghost.model import compute_siamese_gradcam
from ghost.preprocess import (
    compute_ink_overlay,
    extract_graphometrics,
    normalize_signature,
)
from ghost.ui.theme import PALETTE
from ghost.ui.widgets import (
    ImagePreviewLabel,
    MetricCard,
    SignatureCanvas,
    render_gradcam_overlay,
)
from ghost.vault import SignerVault


class VerificationTab(QWidget):
    """Tab 1: Interactive signature pair verification, Siamese Grad-CAM, and graphometrics."""

    pairVerified = Signal(object, object, float)  # (emb_ref, emb_probe, distance)

    def __init__(self, get_state_fn: Callable[[], dict], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.get_state = get_state_fn
        self._last_ref: Optional[np.ndarray] = None
        self._last_probe: Optional[np.ndarray] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Top split: Reference vs Probe canvases
        top_split = QSplitter(Qt.Orientation.Horizontal)

        # Reference group
        ref_box = QGroupBox("Reference Signature (Known Authentic)")
        ref_lay = QVBoxLayout(ref_box)
        ref_top = QHBoxLayout()
        self.cmb_vault_ref = QComboBox()
        self.cmb_vault_ref.setMinimumWidth(190)
        btn_load_vault_ref = QPushButton("Load Vault Sample")
        btn_load_vault_ref.clicked.connect(self._load_vault_reference)
        ref_top.addWidget(QLabel("Vault:"))
        ref_top.addWidget(self.cmb_vault_ref, 1)
        ref_top.addWidget(btn_load_vault_ref)
        ref_lay.addLayout(ref_top)

        self.canvas_ref = SignatureCanvas(330, 175)
        ref_lay.addWidget(self.canvas_ref)

        ref_btns = QHBoxLayout()
        b_ref_file = QPushButton("Open Image...")
        b_ref_file.clicked.connect(lambda: self._load_image_into(self.canvas_ref))
        b_ref_undo = QPushButton("Undo")
        b_ref_undo.clicked.connect(self.canvas_ref.undo)
        b_ref_clr = QPushButton("Clear")
        b_ref_clr.clicked.connect(self.canvas_ref.clear)
        ref_btns.addWidget(b_ref_file)
        ref_btns.addStretch(1)
        ref_btns.addWidget(b_ref_undo)
        ref_btns.addWidget(b_ref_clr)
        ref_lay.addLayout(ref_btns)

        # Probe group
        probe_box = QGroupBox("Questioned / Probe Signature")
        probe_lay = QVBoxLayout(probe_box)
        probe_top = QHBoxLayout()
        btn_demo_gen = QPushButton("Test Genuine Sample")
        btn_demo_gen.clicked.connect(self._load_demo_genuine)
        btn_demo_forg = QPushButton("Test Skilled Forgery")
        btn_demo_forg.clicked.connect(self._load_demo_forgery)
        probe_top.addWidget(btn_demo_gen)
        probe_top.addWidget(btn_demo_forg)
        probe_top.addStretch(1)
        probe_lay.addLayout(probe_top)

        self.canvas_probe = SignatureCanvas(330, 175)
        probe_lay.addWidget(self.canvas_probe)

        probe_btns = QHBoxLayout()
        b_probe_file = QPushButton("Open Image...")
        b_probe_file.clicked.connect(lambda: self._load_image_into(self.canvas_probe))
        b_probe_undo = QPushButton("Undo")
        b_probe_undo.clicked.connect(self.canvas_probe.undo)
        b_probe_clr = QPushButton("Clear")
        b_probe_clr.clicked.connect(self.canvas_probe.clear)
        probe_btns.addWidget(b_probe_file)
        probe_btns.addStretch(1)
        probe_btns.addWidget(b_probe_undo)
        probe_btns.addWidget(b_probe_clr)
        probe_lay.addLayout(probe_btns)

        top_split.addWidget(ref_box)
        top_split.addWidget(probe_box)
        root.addWidget(top_split)

        # Action bar
        action_bar = QHBoxLayout()
        self.btn_verify = QPushButton("Run Siamese Forensic Verification")
        self.btn_verify.setObjectName("PrimaryBtn")
        self.btn_verify.setMinimumHeight(36)
        self.btn_verify.clicked.connect(self.run_verification)

        self.cmb_cam_mode = QComboBox()
        self.cmb_cam_mode.addItem("Grad-CAM: Divergence (Forgery Focus)", "divergence")
        self.cmb_cam_mode.addItem("Grad-CAM: Similarity (Match Anchors)", "similarity")
        self.cmb_cam_mode.currentIndexChanged.connect(self._refresh_gradcam_only)

        action_bar.addWidget(self.btn_verify, 2)
        action_bar.addWidget(QLabel("Attribution Mode:"))
        action_bar.addWidget(self.cmb_cam_mode, 1)
        root.addLayout(action_bar)

        # KPI Cards
        cards_row = QHBoxLayout()
        self.card_verdict = MetricCard("Forensic Verdict", "READY", "Draw or load a signature pair")
        self.card_conf = MetricCard("Authenticity Confidence", "—", "Calibrated logistic probability")
        self.card_dist = MetricCard("Embedding Distance (L2)", "—", "Unit hypersphere metric")
        self.card_thresh = MetricCard("Decision Threshold (τ)", "—", "Calibrated at EER")
        for c in (self.card_verdict, self.card_conf, self.card_dist, self.card_thresh):
            cards_row.addWidget(c)
        root.addLayout(cards_row)

        # Bottom forensic tomography + telemetry
        bottom_split = QSplitter(Qt.Orientation.Horizontal)

        cam_ref_box = QGroupBox("Reference Grad-CAM")
        cr_lay = QVBoxLayout(cam_ref_box)
        self.view_cam_ref = ImagePreviewLabel("Run verification for Grad-CAM", min_h=145)
        cr_lay.addWidget(self.view_cam_ref)

        cam_probe_box = QGroupBox("Probe Grad-CAM")
        cp_lay = QVBoxLayout(cam_probe_box)
        self.view_cam_probe = ImagePreviewLabel("Run verification for Grad-CAM", min_h=145)
        cp_lay.addWidget(self.view_cam_probe)

        overlay_box = QGroupBox("Ink Alignment Overlay (Cyan=Match, Amber=Ref, Red=Probe)")
        ov_lay = QVBoxLayout(overlay_box)
        self.view_overlay = ImagePreviewLabel("Ink difference map", min_h=145)
        ov_lay.addWidget(self.view_overlay)

        telem_box = QGroupBox("Graphometric Telemetry")
        tm_lay = QVBoxLayout(telem_box)
        self.tbl_telemetry = QTableWidget(5, 3)
        self.tbl_telemetry.setHorizontalHeaderLabels(["Descriptor", "Reference", "Probe"])
        self.tbl_telemetry.verticalHeader().setVisible(False)
        self.tbl_telemetry.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_telemetry.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_telemetry.setAlternatingRowColors(True)
        for row_idx, name in enumerate(
            ["Ink Density", "Aspect Ratio (W/H)", "Dominant Slant", "Stroke Components", "Hu Shape Delta"]
        ):
            self.tbl_telemetry.setItem(row_idx, 0, QTableWidgetItem(name))
            self.tbl_telemetry.setItem(row_idx, 1, QTableWidgetItem("—"))
            self.tbl_telemetry.setItem(row_idx, 2, QTableWidgetItem("—"))
        tm_lay.addWidget(self.tbl_telemetry)

        bottom_split.addWidget(cam_ref_box)
        bottom_split.addWidget(cam_probe_box)
        bottom_split.addWidget(overlay_box)
        bottom_split.addWidget(telem_box)
        bottom_split.setSizes([240, 240, 240, 290])
        root.addWidget(bottom_split, 1)

    def refresh_vault_list(self) -> None:
        state = self.get_state()
        vault: SignerVault = state["vault"]
        current = self.cmb_vault_ref.currentData()
        self.cmb_vault_ref.clear()
        for signer in vault.list_signers():
            self.cmb_vault_ref.addItem(f"{signer.display_name} ({len(signer.samples_norm)} samples)", signer.signer_id)
        if current:
            idx = self.cmb_vault_ref.findData(current)
            if idx >= 0:
                self.cmb_vault_ref.setCurrentIndex(idx)

    def _load_image_into(self, canvas: SignatureCanvas) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Signature Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if not path:
            return
        try:
            norm = normalize_signature(path)
            if float(norm.max()) <= 0.05:
                QMessageBox.warning(self, "No Ink Detected", "Could not detect foreground ink strokes in that image.")
                return
            canvas.load_normalized(norm)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))

    def _load_vault_reference(self) -> None:
        sid = self.cmb_vault_ref.currentData()
        vault: SignerVault = self.get_state()["vault"]
        signer = vault.get_signer(sid) if sid else None
        if signer and signer.samples_norm:
            self.canvas_ref.load_normalized(signer.samples_norm[0])

    def _load_demo_genuine(self) -> None:
        sid = self.cmb_vault_ref.currentData()
        vault: SignerVault = self.get_state()["vault"]
        signer = vault.get_signer(sid) if sid else None
        if signer and signer.samples_norm:
            idx = 1 if len(signer.samples_norm) > 1 else 0
            self.canvas_probe.load_normalized(signer.samples_norm[idx])

    def _load_demo_forgery(self) -> None:
        sid = self.cmb_vault_ref.currentData()
        vault: SignerVault = self.get_state()["vault"]
        signer = vault.get_signer(sid) if sid else None
        if not signer:
            return
        forg_path = Path(vault.root / signer.signer_id / "probe_skilled_forgery.png")
        if forg_path.exists():
            self.canvas_probe.load_normalized(normalize_signature(forg_path))
        else:
            # Fallback to another signer's signature as random forgery
            others = [s for s in vault.list_signers() if s.signer_id != signer.signer_id]
            if others:
                self.canvas_probe.load_normalized(others[0].samples_norm[0])

    def preload_demo_pair(self) -> None:
        """Load an initial vault pair on startup so the studio is immediately interactive."""
        self.refresh_vault_list()
        if self.cmb_vault_ref.count() > 0:
            self._load_vault_reference()
            self._load_demo_genuine()

    def _refresh_gradcam_only(self) -> None:
        if self._last_ref is not None and self._last_probe is not None:
            self._update_gradcam(self._last_ref, self._last_probe)

    def _update_gradcam(self, ref_norm: np.ndarray, probe_norm: np.ndarray) -> None:
        encoder = self.get_state().get("encoder")
        if encoder is None:
            return
        mode = str(self.cmb_cam_mode.currentData() or "divergence")
        cam_ref, cam_probe = compute_siamese_gradcam(encoder, ref_norm, probe_norm, mode=mode)
        self.view_cam_ref.set_rgb_array(render_gradcam_overlay(ref_norm, cam_ref, mode=mode))
        self.view_cam_probe.set_rgb_array(render_gradcam_overlay(probe_norm, cam_probe, mode=mode))

    def run_verification(self) -> None:
        state = self.get_state()
        encoder = state.get("encoder")
        config = state.get("config")
        if encoder is None or config is None:
            QMessageBox.warning(self, "Model Not Loaded", "Please train or load a Siamese model in Training Lab first.")
            return

        if not self.canvas_ref.has_ink() or not self.canvas_probe.has_ink():
            QMessageBox.information(
                self, "Missing Signatures", "Please draw or load both a Reference and a Probe signature."
            )
            return

        ref_norm = self.canvas_ref.get_normalized()
        probe_norm = self.canvas_probe.get_normalized()
        if float(ref_norm.max()) < 0.05 or float(probe_norm.max()) < 0.05:
            QMessageBox.warning(self, "Empty Stroke", "Detected ink signal is too faint to verify.")
            return

        self._last_ref = ref_norm
        self._last_probe = probe_norm

        batch = np.stack([ref_norm, probe_norm], axis=0)[..., np.newaxis].astype(np.float32)
        embs = encoder.predict(batch, verbose=0)
        emb_ref, emb_probe = embs[0], embs[1]
        dist = float(np.linalg.norm(emb_ref - emb_probe))
        cos_sim = float(np.dot(emb_ref, emb_probe))
        tau = float(config.threshold)
        conf = distance_to_confidence(dist, tau)

        # Determine verdict band with borderline zone (+/- 8% around tau)
        band = max(0.035, 0.08 * tau)
        if dist <= tau - band:
            verdict, accent = "GENUINE MATCH", PALETTE["genuine"]
            sub = "Within authentic biometric manifold"
        elif dist <= tau + band:
            verdict, accent = "BORDERLINE", PALETTE["warn"]
            sub = "Near decision boundary — review Grad-CAM"
        else:
            verdict, accent = "FORGERY DETECTED", PALETTE["forged"]
            sub = "Exceeds calibrated divergence threshold"

        self.card_verdict.set_value(verdict, sub, accent=accent)
        self.card_conf.set_value(f"{conf:.1f}%", "Genuine likelihood", accent=accent)
        self.card_dist.set_value(f"{dist:.3f}", f"Cosine sim: {cos_sim:.3f}", accent=PALETTE["accent"])
        self.card_thresh.set_value(f"{tau:.3f}", f"Backbone: {config.backbone}", accent=PALETTE["text"])

        self._update_gradcam(ref_norm, probe_norm)
        self.view_overlay.set_rgb_array(compute_ink_overlay(ref_norm, probe_norm))

        # Populate graphometric telemetry
        g_ref = extract_graphometrics(ref_norm)
        g_probe = extract_graphometrics(probe_norm)
        hu_delta = float(np.linalg.norm(g_ref.hu_log - g_probe.hu_log))

        rows = [
            (f"{g_ref.ink_density * 100:.1f}%", f"{g_probe.ink_density * 100:.1f}%"),
            (f"{g_ref.aspect_ratio:.2f}", f"{g_probe.aspect_ratio:.2f}"),
            (f"{g_ref.slant_deg:+.1f}°", f"{g_probe.slant_deg:+.1f}°"),
            (f"{g_ref.components}", f"{g_probe.components}"),
            ("0.00 (baseline)", f"{hu_delta:.2f}"),
        ]
        for r_idx, (v_ref, v_probe) in enumerate(rows):
            self.tbl_telemetry.item(r_idx, 1).setText(v_ref)
            self.tbl_telemetry.item(r_idx, 2).setText(v_probe)

        self.pairVerified.emit(emb_ref, emb_probe, dist)
