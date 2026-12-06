from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ghost.metrics import compute_biometric_metrics, evaluate_at_threshold
from ghost.model import extract_feature_maps
from ghost.ui.theme import PALETTE, style_axes
from ghost.ui.widgets import MetricCard, PlotCanvas
from ghost.vault import SignerVault


class ArchitectureInspectTab(QWidget):
    """Tab 5: Siamese architecture summary, ROC/FAR-FRR curves, and CNN activation maps."""

    def __init__(self, get_state_fn: Callable[[], dict], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.get_state = get_state_fn

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Top KPIs
        kpi_row = QHBoxLayout()
        self.card_auc = MetricCard("Validation ROC-AUC", "—", "Unseen signer generalization")
        self.card_eer = MetricCard("Equal Error Rate (EER)", "—", "FAR = FRR crossing point")
        self.card_params = MetricCard("Encoder Parameters", "—", "Weight-tied Siamese branch")
        self.card_backbone = MetricCard("Active Backbone", "—", "Metric loss & dimension")
        for c in (self.card_auc, self.card_eer, self.card_params, self.card_backbone):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        main_split = QSplitter(Qt.Orientation.Horizontal)

        # Left: ROC + Confusion Matrix + Layer Table
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)

        roc_box = QGroupBox("Biometric Evaluation (ROC Curve & Confusion Matrix)")
        roc_lay = QVBoxLayout(roc_box)
        self.plot_eval = PlotCanvas(5.4, 3.6)
        roc_lay.addWidget(self.plot_eval)
        left_lay.addWidget(roc_box, 2)

        arch_box = QGroupBox("Shared Encoder Layer Topology")
        arch_lay = QVBoxLayout(arch_box)
        self.tbl_layers = QTableWidget(0, 4)
        self.tbl_layers.setHorizontalHeaderLabels(["Layer Name", "Type", "Output Shape", "Params"])
        self.tbl_layers.verticalHeader().setVisible(False)
        self.tbl_layers.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_layers.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_layers.setAlternatingRowColors(True)
        arch_lay.addWidget(self.tbl_layers)
        left_lay.addWidget(arch_box, 2)

        # Right: CNN Feature Map Inspector
        feat_box = QGroupBox("Internal CNN Feature Map Inspector (Top-12 Active Filters)")
        feat_lay = QVBoxLayout(feat_box)

        ctrl_row = QHBoxLayout()
        self.cmb_signer = QComboBox()
        self.cmb_layer = QComboBox()
        btn_render = QPushButton("Inspect Activations")
        btn_render.setObjectName("PrimaryBtn")
        btn_render.clicked.connect(self._render_feature_maps)
        ctrl_row.addWidget(QLabel("Signer Sample:"))
        ctrl_row.addWidget(self.cmb_signer, 1)
        ctrl_row.addWidget(QLabel("Layer:"))
        ctrl_row.addWidget(self.cmb_layer, 1)
        ctrl_row.addWidget(btn_render)
        feat_lay.addLayout(ctrl_row)

        self.plot_feats = PlotCanvas(5.6, 5.0)
        feat_lay.addWidget(self.plot_feats, 1)

        main_split.addWidget(left_w)
        main_split.addWidget(feat_box)
        main_split.setSizes([520, 480])
        root.addWidget(main_split, 1)

    def refresh_all(self) -> None:
        state = self.get_state()
        encoder = state.get("encoder")
        config = state.get("config")
        eval_bundle = state.get("eval_bundle") or {}
        vault: SignerVault = state["vault"]

        # Refresh vault signer dropdown
        self.cmb_signer.clear()
        for s in vault.list_signers():
            self.cmb_signer.addItem(s.display_name, s.signer_id)

        if encoder is None or config is None:
            return

        total_params = encoder.count_params()
        self.card_params.set_value(f"{total_params:,}", f"{len(encoder.layers)} layers (shared)", PALETTE["accent"])
        self.card_backbone.set_value(config.backbone, f"{config.embedding_dim}-D | {config.loss_type}", PALETTE["text"])

        # Populate layer table
        self.tbl_layers.setRowCount(len(encoder.layers))
        for r, layer in enumerate(encoder.layers):
            self.tbl_layers.setItem(r, 0, QTableWidgetItem(layer.name))
            self.tbl_layers.setItem(r, 1, QTableWidgetItem(layer.__class__.__name__))
            try:
                shape_str = str(layer.output.shape)
            except Exception:
                shape_str = "—"
            self.tbl_layers.setItem(r, 2, QTableWidgetItem(shape_str))
            self.tbl_layers.setItem(r, 3, QTableWidgetItem(f"{layer.count_params():,}"))

        # Populate inspectable conv layers
        self.cmb_layer.clear()
        for name in ("stem_relu", "res_se_1_out", "relu_2", "res_se_2_out", "relu_3", "last_conv"):
            if any(l.name == name for l in encoder.layers):
                self.cmb_layer.addItem(name, name)

        self._draw_eval_plots(eval_bundle, config.threshold)
        self._render_feature_maps()

    def _draw_eval_plots(self, eval_bundle: dict, threshold: float) -> None:
        fig = self.plot_eval.fig
        fig.clear()
        ax_roc = fig.add_subplot(121)
        ax_cm = fig.add_subplot(122)

        style_axes(ax_roc, "ROC Curve (Unseen Signers)", "False Acceptance Rate (FPR)", "True Acceptance Rate (TPR)")
        ax_cm.set_facecolor(PALETTE["bg"])

        if "distances" not in eval_bundle or "y_val" not in eval_bundle:
            ax_roc.text(0.5, 0.5, "No evaluation cache", color=PALETTE["muted"], ha="center", va="center")
            self.plot_eval.draw()
            return

        dists = eval_bundle["distances"]
        y_val = eval_bundle["y_val"]
        bio = compute_biometric_metrics(y_val, dists)
        stats = evaluate_at_threshold(y_val, dists, threshold)

        self.card_auc.set_value(f"{bio.roc_auc:.4f}", f"Acc @ τ: {stats['accuracy'] * 100:.1f}%", PALETTE["genuine"])
        self.card_eer.set_value(f"{bio.eer * 100:.2f}%", f"EER τ = {bio.eer_threshold:.3f}", PALETTE["warn"])

        ax_roc.plot(bio.fpr, bio.tpr, color=PALETTE["accent"], linewidth=2.2, label=f"AUC = {bio.roc_auc:.3f}")
        ax_roc.plot([0, 1], [0, 1], "--", color="#475569", linewidth=1.0)
        # Mark EER point
        ax_roc.scatter([bio.eer], [1.0 - bio.eer], color=PALETTE["warn"], s=55, zorder=5, label=f"EER ({bio.eer * 100:.1f}%)")
        ax_roc.legend(loc="lower right", fontsize=8, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])

        # Confusion matrix heatmap
        cm = np.array([[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]], dtype=np.int32)
        ax_cm.imshow(cm, cmap="Blues", aspect="auto")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred Forged", "Pred Genuine"], color=PALETTE["muted"], fontsize=8.5)
        ax_cm.set_yticklabels(["True Forged", "True Genuine"], color=PALETTE["muted"], fontsize=8.5)
        ax_cm.set_title(f"Confusion Matrix (τ={threshold:.2f})", color=PALETTE["text"], fontsize=9.5, fontweight="bold")
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                col = "#0f172a" if val > cm.max() * 0.55 else PALETTE["text"]
                ax_cm.text(j, i, str(val), ha="center", va="center", color=col, fontsize=12, fontweight="bold")

        fig.tight_layout()
        self.plot_eval.draw()

    def _render_feature_maps(self) -> None:
        state = self.get_state()
        encoder = state.get("encoder")
        vault: SignerVault = state["vault"]
        sid = self.cmb_signer.currentData()
        layer_name = self.cmb_layer.currentData()

        fig = self.plot_feats.fig
        fig.clear()

        if encoder is None or not sid or not layer_name:
            self.plot_feats.draw()
            return

        signer = vault.get_signer(sid)
        if not signer or not signer.samples_norm:
            self.plot_feats.draw()
            return

        maps = extract_feature_maps(encoder, signer.samples_norm[0], max_channels=12)
        arr = maps.get(layer_name)
        if arr is None:
            self.plot_feats.draw()
            return

        n_ch = arr.shape[-1]
        cols, rows = 3, 4
        for idx in range(min(n_ch, cols * rows)):
            ax = fig.add_subplot(rows, cols, idx + 1)
            fmap = arr[..., idx]
            ax.imshow(fmap, cmap="magma", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Filter #{idx + 1}", color=PALETTE["muted"], fontsize=8, pad=2)

        fig.suptitle(
            f"{signer.display_name} — {layer_name} ({arr.shape[0]}x{arr.shape[1]})",
            color=PALETTE["text"],
            fontsize=10,
            fontweight="bold",
        )
        fig.tight_layout()
        self.plot_feats.draw()
