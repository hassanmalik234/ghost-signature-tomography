from __future__ import annotations

import json
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
)

from ghost.config import ARTIFACTS_DIR, DEFAULT_METADATA_PATH, ModelConfig
from ghost.model import build_siamese_model
from ghost.trainer import load_saved_artifacts
from ghost.ui.tab_inspect import ArchitectureInspectTab
from ghost.ui.tab_latent import LatentExplorerTab
from ghost.ui.tab_train import TrainingLabTab
from ghost.ui.tab_vault import VaultTab
from ghost.ui.tab_verify import VerificationTab
from ghost.ui.theme import PALETTE
from ghost.vault import SignerVault


class GhostMainWindow(QMainWindow):
    """Main desktop shell coordinating the Siamese model, vault, and 5 studio tabs."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("GHOST — Graphometric Holistic Offline Signature Tomography")
        self.resize(1280, 820)
        self.setMinimumSize(1080, 700)

        self.vault = SignerVault()
        self.siamese = None
        self.encoder = None
        self.config = ModelConfig()
        self.history_records: List[Dict[str, float]] = []
        self.eval_bundle: dict = {}

        self._load_initial_state()

        # Central layout
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(8)

        # Header banner
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        lbl_brand = QLabel("GHOST  |  Siamese Forensic Signature Tomography")
        lbl_brand.setStyleSheet(f"color: {PALETTE['text']}; font-size: 17px; font-weight: 700; letter-spacing: 0.4px;")
        lbl_sub = QLabel(
            "Deep Metric Learning (ResNet-SE / SigNet) · Contrastive Hypersphere · Siamese Grad-CAM Explainability"
        )
        lbl_sub.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 11.5px;")
        title_col.addWidget(lbl_brand)
        title_col.addWidget(lbl_sub)

        self.lbl_badge = QLabel()
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addLayout(title_col, 1)
        header.addWidget(self.lbl_badge)
        root.addLayout(header)

        # Studio tabs
        self.tabs = QTabWidget()
        self.tab_verify = VerificationTab(self.get_state)
        self.tab_vault = VaultTab(self.get_state)
        self.tab_latent = LatentExplorerTab(self.get_state)
        self.tab_train = TrainingLabTab(self.get_state)
        self.tab_inspect = ArchitectureInspectTab(self.get_state)

        self.tabs.addTab(self.tab_verify, "1. Verification Studio")
        self.tabs.addTab(self.tab_vault, "2. Signer Vault (1:N)")
        self.tabs.addTab(self.tab_latent, "3. Latent Space & Threshold")
        self.tabs.addTab(self.tab_train, "4. Deep Learning Lab")
        self.tabs.addTab(self.tab_inspect, "5. Architecture & ROC")
        root.addWidget(self.tabs, 1)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())

        # Cross-tab wiring
        self.tab_verify.pairVerified.connect(self._on_pair_verified)
        self.tab_vault.vaultUpdated.connect(self._on_vault_updated)
        self.tab_latent.thresholdApplied.connect(self._on_threshold_applied)
        self.tab_train.modelTrained.connect(self._on_model_trained)

        # Initial UI sync
        self._update_header_badge()
        self.tab_verify.preload_demo_pair()
        self.tab_vault.refresh_table()
        self.tab_latent.sync_threshold_from_config()
        self.tab_latent.refresh_plots()
        self.tab_train.load_history(self.history_records)
        self.tab_inspect.refresh_all()

        # Run initial verification so the studio opens populated
        if self.tab_verify.canvas_ref.has_ink() and self.tab_verify.canvas_probe.has_ink():
            self.tab_verify.run_verification()

    def get_state(self) -> dict:
        return {
            "siamese": self.siamese,
            "encoder": self.encoder,
            "config": self.config,
            "vault": self.vault,
            "history": self.history_records,
            "eval_bundle": self.eval_bundle,
        }

    def _load_initial_state(self) -> None:
        loaded = load_saved_artifacts()
        if loaded is not None:
            self.siamese, self.encoder, self.config, self.history_records, self.eval_bundle = loaded
        else:
            self.siamese, self.encoder = build_siamese_model(self.config)

        self.vault.seed_demo_signers(encoder=self.encoder)

    def _update_header_badge(self) -> None:
        has_trained = bool(self.eval_bundle)
        if has_trained:
            auc = self.eval_bundle.get("roc_auc", 0.0)
            eer = self.eval_bundle.get("eer", 0.0) * 100.0
            txt = f"MODEL READY · {self.config.backbone} · AUC {auc:.3f} · EER {eer:.1f}% · τ={self.config.threshold:.3f}"
            col = PALETTE["genuine"]
        else:
            txt = f"UNTRAINED WEIGHTS · {self.config.backbone} · Open Tab 4 to Train"
            col = PALETTE["warn"]
        self.lbl_badge.setText(txt)
        self.lbl_badge.setStyleSheet(
            f"background-color: {PALETTE['surface_alt']}; color: {col}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 6px; padding: 6px 12px; font-weight: 700; font-size: 11.5px;"
        )

    def _on_pair_verified(self, emb_ref, emb_probe, dist: float) -> None:
        self.tab_latent.set_verified_pair(emb_ref, emb_probe, dist)
        self.statusBar().showMessage(
            f"Verified pair | L2 distance = {dist:.3f} | Active threshold τ = {self.config.threshold:.3f}",
            6000,
        )

    def _on_vault_updated(self) -> None:
        self.tab_verify.refresh_vault_list()
        self.tab_latent.refresh_plots()
        self.tab_inspect.refresh_all()
        self.statusBar().showMessage("Signer Vault updated and re-indexed.", 4000)

    def _on_threshold_applied(self, new_tau: float) -> None:
        self.config.threshold = round(float(new_tau), 4)
        meta_path = ARTIFACTS_DIR / DEFAULT_METADATA_PATH.name
        if meta_path.parent.exists():
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        self._update_header_badge()
        self.tab_inspect.refresh_all()
        if self.tab_verify.canvas_ref.has_ink() and self.tab_verify.canvas_probe.has_ink():
            self.tab_verify.run_verification()
        self.statusBar().showMessage(f"Applied calibrated threshold τ = {self.config.threshold:.3f}", 5000)

    def _on_model_trained(self, siamese, encoder, cal_cfg, history, eval_bundle) -> None:
        self.siamese = siamese
        self.encoder = encoder
        self.config = cal_cfg
        self.history_records = history
        self.eval_bundle = eval_bundle

        self.vault.refresh_embeddings(self.encoder)
        self._update_header_badge()
        self.tab_verify.refresh_vault_list()
        self.tab_vault.refresh_table()
        self.tab_latent.sync_threshold_from_config()
        self.tab_latent.refresh_plots()
        self.tab_inspect.refresh_all()
        if self.tab_verify.canvas_ref.has_ink() and self.tab_verify.canvas_probe.has_ink():
            self.tab_verify.run_verification()
        self.statusBar().showMessage("New Siamese model trained, calibrated, and activated.", 6000)
