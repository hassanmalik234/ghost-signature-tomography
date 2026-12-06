from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from sklearn.decomposition import PCA

from ghost.metrics import evaluate_at_threshold
from ghost.ui.theme import PALETTE, style_axes
from ghost.ui.widgets import MetricCard, PlotCanvas
from ghost.vault import SignerVault


class LatentExplorerTab(QWidget):
    """Tab 3: 2D PCA latent manifold visualization & interactive FAR/FRR threshold calibration."""

    thresholdApplied = Signal(float)

    def __init__(self, get_state_fn: Callable[[], dict], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.get_state = get_state_fn
        self._active_pair: Optional[tuple] = None  # (emb_ref, emb_probe, dist)
        self._pca: Optional[PCA] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # KPI Cards updated live by threshold slider
        kpi_row = QHBoxLayout()
        self.card_tau = MetricCard("Active Threshold (τ)", "0.550", "Euclidean hypersphere cutoff")
        self.card_acc = MetricCard("Validation Accuracy", "—", "Unseen signer pairs")
        self.card_far = MetricCard("FAR (False Accept)", "—", "Forgeries accepted", accent=PALETTE["forged"])
        self.card_frr = MetricCard("FRR (False Reject)", "—", "Genuine rejected", accent=PALETTE["warn"])
        for c in (self.card_tau, self.card_acc, self.card_far, self.card_frr):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Threshold slider bar
        ctrl_box = QGroupBox("Interactive Decision Boundary Calibration")
        ctrl_lay = QHBoxLayout(ctrl_box)
        self.slider_tau = QSlider(Qt.Orientation.Horizontal)
        self.slider_tau.setRange(5, 160)  # 0.05 to 1.60
        self.slider_tau.setValue(55)
        self.slider_tau.valueChanged.connect(self._on_slider_moved)

        self.lbl_slider = QLabel("τ = 0.550")
        self.lbl_slider.setMinimumWidth(85)
        self.lbl_slider.setStyleSheet(f"color: {PALETTE['accent']}; font-weight: 700;")

        btn_apply = QPushButton("Apply Threshold to Verifier")
        btn_apply.setObjectName("PrimaryBtn")
        btn_apply.clicked.connect(self._apply_threshold)

        ctrl_lay.addWidget(QLabel("Strict (Low FAR)"))
        ctrl_lay.addWidget(self.slider_tau, 1)
        ctrl_lay.addWidget(QLabel("Permissive (Low FRR)"))
        ctrl_lay.addWidget(self.lbl_slider)
        ctrl_lay.addWidget(btn_apply)
        root.addWidget(ctrl_box)

        # Two side-by-side plots
        plots_split = QSplitter(Qt.Orientation.Horizontal)

        pca_box = QGroupBox("Latent Embedding Manifold (2D PCA of 128-D Unit Sphere)")
        pca_lay = QVBoxLayout(pca_box)
        self.plot_pca = PlotCanvas(5.4, 4.2)
        pca_lay.addWidget(self.plot_pca)

        dist_box = QGroupBox("Pairwise Distance Distribution (Genuine vs Skilled vs Random)")
        dist_lay = QVBoxLayout(dist_box)
        self.plot_dist = PlotCanvas(5.4, 4.2)
        dist_lay.addWidget(self.plot_dist)

        plots_split.addWidget(pca_box)
        plots_split.addWidget(dist_box)
        root.addWidget(plots_split, 1)

    def set_verified_pair(self, emb_ref: np.ndarray, emb_probe: np.ndarray, dist: float) -> None:
        self._active_pair = (emb_ref, emb_probe, dist)
        self.refresh_plots()

    def sync_threshold_from_config(self) -> None:
        cfg = self.get_state().get("config")
        if cfg:
            val = int(np.clip(round(cfg.threshold * 100), 5, 160))
            self.slider_tau.blockSignals(True)
            self.slider_tau.setValue(val)
            self.slider_tau.blockSignals(False)
            self.lbl_slider.setText(f"τ = {cfg.threshold:.3f}")

    def _on_slider_moved(self, val: int) -> None:
        tau = val / 100.0
        self.lbl_slider.setText(f"τ = {tau:.3f}")
        self._update_threshold_stats(tau)
        self._draw_distance_hist(tau)

    def _apply_threshold(self) -> None:
        tau = self.slider_tau.value() / 100.0
        self.thresholdApplied.emit(tau)

    def _update_threshold_stats(self, tau: float) -> None:
        self.card_tau.set_value(f"{tau:.3f}", "Euclidean cutoff")
        eval_bundle = self.get_state().get("eval_bundle") or {}
        if "distances" in eval_bundle and "y_val" in eval_bundle:
            stats = evaluate_at_threshold(eval_bundle["y_val"], eval_bundle["distances"], tau)
            self.card_acc.set_value(f"{stats['accuracy'] * 100:.1f}%", f"F1: {stats['f1']:.3f}", PALETTE["genuine"])
            self.card_far.set_value(f"{stats['far'] * 100:.1f}%", f"FP: {stats['fp']} forgeries", PALETTE["forged"])
            self.card_frr.set_value(f"{stats['frr'] * 100:.1f}%", f"FN: {stats['fn']} genuine", PALETTE["warn"])

    def refresh_plots(self) -> None:
        tau = self.slider_tau.value() / 100.0
        self._update_threshold_stats(tau)
        self._draw_pca()
        self._draw_distance_hist(tau)

    def _draw_pca(self) -> None:
        fig = self.plot_pca.fig
        fig.clear()
        ax = fig.add_subplot(111)
        style_axes(ax, "Vault Signer Clusters & Live Probe Projection", "PC 1", "PC 2")

        state = self.get_state()
        vault: SignerVault = state["vault"]
        eval_bundle = state.get("eval_bundle") or {}

        # Fit PCA on combined vault embeddings + sample of validation embeddings
        fit_points = []
        if "emb1" in eval_bundle:
            fit_points.append(eval_bundle["emb1"][:250])
        vault_signers = [s for s in vault.list_signers() if s.embeddings is not None]
        for s in vault_signers:
            fit_points.append(s.embeddings)

        if not fit_points:
            ax.text(0.5, 0.5, "No embeddings available yet", color=PALETTE["muted"], ha="center", va="center")
            self.plot_pca.draw()
            return

        stacked = np.vstack(fit_points)
        if stacked.shape[0] < 3:
            self.plot_pca.draw()
            return

        self._pca = PCA(n_components=2)
        self._pca.fit(stacked)

        # Background validation cloud (subtle)
        if "emb1" in eval_bundle:
            bg_2d = self._pca.transform(eval_bundle["emb1"][:220])
            ax.scatter(bg_2d[:, 0], bg_2d[:, 1], s=14, color="#334155", alpha=0.35, label="Unseen Signers (Val)")

        # Enrolled Vault signer clusters
        colors = ["#22d3ee", "#10b981", "#f59e0b", "#a78bfa", "#fb7185", "#38bdf8", "#34d399", "#fbbf24"]
        for i, signer in enumerate(vault_signers):
            pts_2d = self._pca.transform(signer.embeddings)
            col = colors[i % len(colors)]
            ax.scatter(pts_2d[:, 0], pts_2d[:, 1], s=48, color=col, edgecolors="#0f172a", linewidths=0.8, label=signer.display_name)
            cx, cy = pts_2d.mean(axis=0)
            ax.annotate(
                signer.display_name.split()[0],
                (cx, cy),
                color=col,
                fontsize=8,
                fontweight="bold",
                xytext=(4, 4),
                textcoords="offset points",
            )

        # Overlay latest verified pair
        if self._active_pair is not None:
            e_ref, e_probe, dist = self._active_pair
            p2 = self._pca.transform(np.vstack([e_ref, e_probe]))
            ax.plot(p2[:, 0], p2[:, 1], linestyle="--", color="#f8fafc", linewidth=1.4, alpha=0.85)
            ax.scatter(p2[0, 0], p2[0, 1], marker="*", s=180, color="#10b981", edgecolors="white", zorder=6, label="Current Ref")
            ax.scatter(p2[1, 0], p2[1, 1], marker="*", s=180, color="#f43f5e", edgecolors="white", zorder=6, label=f"Current Probe (d={dist:.2f})")

        var = self._pca.explained_variance_ratio_
        ax.set_xlabel(f"PC 1 ({var[0] * 100:.1f}% var)", color=PALETTE["muted"], fontsize=8.5)
        ax.set_ylabel(f"PC 2 ({var[1] * 100:.1f}% var)", color=PALETTE["muted"], fontsize=8.5)
        ax.legend(loc="best", fontsize=7.5, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])
        fig.tight_layout()
        self.plot_pca.draw()

    def _draw_distance_hist(self, tau: float) -> None:
        fig = self.plot_dist.fig
        fig.clear()
        ax = fig.add_subplot(111)
        style_axes(ax, "Validation Embedding Distance Separation", "Euclidean Distance ||f(x₁) - f(x₂)||₂", "Pair Density")

        eval_bundle = self.get_state().get("eval_bundle") or {}
        if "distances" not in eval_bundle:
            ax.text(0.5, 0.5, "Train or load evaluation cache", color=PALETTE["muted"], ha="center", va="center")
            self.plot_dist.draw()
            return

        dists = eval_bundle["distances"]
        ptypes = eval_bundle.get("pair_types")
        if ptypes is not None:
            g_d = dists[ptypes == 1]
            s_d = dists[ptypes == 0]
            r_d = dists[ptypes == -1]
            bins = np.linspace(0.0, max(1.8, float(dists.max()) + 0.05), 26)
            if g_d.size:
                ax.hist(g_d, bins=bins, alpha=0.60, density=True, color=PALETTE["genuine"], label=f"Genuine ({len(g_d)})")
            if s_d.size:
                ax.hist(s_d, bins=bins, alpha=0.55, density=True, color=PALETTE["warn"], label=f"Skilled Forgery ({len(s_d)})")
            if r_d.size:
                ax.hist(r_d, bins=bins, alpha=0.45, density=True, color=PALETTE["forged"], label=f"Random Forgery ({len(r_d)})")

        ax.axvline(tau, color=PALETTE["accent"], linestyle="--", linewidth=2.0, label=f"Threshold τ = {tau:.3f}")
        if self._active_pair is not None:
            ax.axvline(self._active_pair[2], color="#ffffff", linestyle=":", linewidth=1.8, label=f"Live Probe d = {self._active_pair[2]:.3f}")

        ax.legend(loc="upper right", fontsize=8, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])
        fig.tight_layout()
        self.plot_dist.draw()
