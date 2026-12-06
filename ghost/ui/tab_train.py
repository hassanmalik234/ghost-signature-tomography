from __future__ import annotations

from typing import Callable, Dict, List, Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ghost.config import ModelConfig
from ghost.trainer import TrainSpec, train_and_evaluate
from ghost.ui.theme import PALETTE, style_axes
from ghost.ui.widgets import PlotCanvas


class TrainingWorker(QThread):
    epochUpdate = Signal(int, dict)
    statusMessage = Signal(str)
    finishedModel = Signal(object, object, object, object, object)
    failed = Signal(str)

    def __init__(self, config: ModelConfig, spec: TrainSpec):
        super().__init__()
        self.config = config
        self.spec = spec
        self._stop_flag = False

    def request_stop(self) -> None:
        self._stop_flag = True

    def run(self) -> None:
        try:
            siamese, encoder, cal_cfg, history, eval_bundle = train_and_evaluate(
                config=self.config,
                spec=self.spec,
                on_epoch=lambda ep, rec: self.epochUpdate.emit(ep, rec),
                on_status=lambda msg: self.statusMessage.emit(msg),
                should_stop=lambda: self._stop_flag,
                save_artifacts=True,
            )
            self.finishedModel.emit(siamese, encoder, cal_cfg, history, eval_bundle)
        except Exception as exc:
            self.failed.emit(str(exc))


class TrainingLabTab(QWidget):
    """Tab 4: Interactive Siamese network hyperparameter configuration & live epoch monitor."""

    modelTrained = Signal(object, object, object, object, object)

    def __init__(self, get_state_fn: Callable[[], dict], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.get_state = get_state_fn
        self._worker: Optional[TrainingWorker] = None
        self._live_records: List[Dict[str, float]] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter()

        # Left column: Hyperparameters & Controls
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)

        hp_box = QGroupBox("Network & Training Hyperparameters")
        form = QFormLayout(hp_box)

        self.cmb_backbone = QComboBox()
        self.cmb_backbone.addItem("ResNet + Squeeze-Excitation (resnet_se)", "resnet_se")
        self.cmb_backbone.addItem("SigNet Multi-Scale CNN (signet_cnn)", "signet_cnn")

        self.cmb_loss = QComboBox()
        self.cmb_loss.addItem("Contrastive Margin Loss", "contrastive")
        self.cmb_loss.addItem("Cosine Angular Margin Loss", "cosine_margin")

        self.cmb_dim = QComboBox()
        for d in (64, 128, 256):
            self.cmb_dim.addItem(f"{d}-D Unit Hypersphere", d)
        self.cmb_dim.setCurrentIndex(1)

        self.spn_margin = QDoubleSpinBox()
        self.spn_margin.setRange(0.50, 2.00)
        self.spn_margin.setSingleStep(0.05)
        self.spn_margin.setValue(1.15)

        self.spn_lr = QDoubleSpinBox()
        self.spn_lr.setDecimals(5)
        self.spn_lr.setRange(0.00005, 0.00500)
        self.spn_lr.setSingleStep(0.0001)
        self.spn_lr.setValue(0.00080)

        self.spn_epochs = QSpinBox()
        self.spn_epochs.setRange(3, 40)
        self.spn_epochs.setValue(8)

        self.spn_signers = QSpinBox()
        self.spn_signers.setRange(20, 140)
        self.spn_signers.setValue(48)

        self.spn_pairs = QSpinBox()
        self.spn_pairs.setRange(12, 48)
        self.spn_pairs.setSingleStep(4)
        self.spn_pairs.setValue(20)

        self.spn_skilled = QDoubleSpinBox()
        self.spn_skilled.setRange(0.25, 0.90)
        self.spn_skilled.setSingleStep(0.05)
        self.spn_skilled.setValue(0.65)

        form.addRow("Backbone:", self.cmb_backbone)
        form.addRow("Metric Loss:", self.cmb_loss)
        form.addRow("Embedding Dim:", self.cmb_dim)
        form.addRow("Margin (m):", self.spn_margin)
        form.addRow("Learning Rate:", self.spn_lr)
        form.addRow("Epochs:", self.spn_epochs)
        form.addRow("Synthetic Signers:", self.spn_signers)
        form.addRow("Pairs / Signer:", self.spn_pairs)
        form.addRow("Skilled Forgery Ratio:", self.spn_skilled)
        left_lay.addWidget(hp_box)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Train Siamese Model")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setMinimumHeight(36)
        self.btn_start.clicked.connect(self._start_training)

        self.btn_stop = QPushButton("Stop Early")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_training)

        btn_row.addWidget(self.btn_start, 2)
        btn_row.addWidget(self.btn_stop, 1)
        left_lay.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        left_lay.addWidget(self.progress)

        log_box = QGroupBox("Training Telemetry Log")
        log_lay = QVBoxLayout(log_box)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setStyleSheet("font-family: Consolas, monospace; font-size: 11.5px;")
        log_lay.addWidget(self.txt_log)
        left_lay.addWidget(log_box, 1)

        # Right column: Live epoch curves
        plot_box = QGroupBox("Live Training & Validation Trajectories")
        plot_lay = QVBoxLayout(plot_box)
        self.plot_curves = PlotCanvas(6.2, 5.4)
        plot_lay.addWidget(self.plot_curves)

        splitter.addWidget(left_w)
        splitter.addWidget(plot_box)
        splitter.setSizes([380, 620])
        root.addWidget(splitter)

    def load_history(self, records: List[Dict[str, float]]) -> None:
        self._live_records = list(records)
        self._redraw_curves()
        if records:
            last = records[-1]
            self.txt_log.appendPlainText(
                f"[Loaded Baseline] {len(records)} epochs | "
                f"AUC={last['val_auc']:.4f} | EER={last['val_eer'] * 100:.2f}% | "
                f"Acc={last['val_acc'] * 100:.2f}%"
            )

    def _start_training(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        cfg = ModelConfig(
            backbone=str(self.cmb_backbone.currentData()),
            embedding_dim=int(self.cmb_dim.currentData()),
            loss_type=str(self.cmb_loss.currentData()),
            margin=float(self.spn_margin.value()),
            learning_rate=float(self.spn_lr.value()),
        )
        spec = TrainSpec(
            num_signers=int(self.spn_signers.value()),
            pairs_per_signer=int(self.spn_pairs.value()),
            skilled_ratio=float(self.spn_skilled.value()),
            epochs=int(self.spn_epochs.value()),
            batch_size=48,
        )

        self._live_records.clear()
        self.txt_log.clear()
        self.progress.setRange(0, spec.epochs)
        self.progress.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self._worker = TrainingWorker(cfg, spec)
        self._worker.statusMessage.connect(lambda m: self.txt_log.appendPlainText(f"> {m}"))
        self._worker.epochUpdate.connect(self._on_epoch)
        self._worker.finishedModel.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _stop_training(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.txt_log.appendPlainText("> Early stop requested (completing current epoch)...")
            self.btn_stop.setEnabled(False)

    def _on_epoch(self, epoch: int, rec: Dict[str, float]) -> None:
        self._live_records.append(rec)
        self.progress.setValue(epoch)
        self.txt_log.appendPlainText(
            f"Epoch {epoch:02d} | loss={rec['loss']:.4f} | val_loss={rec['val_loss']:.4f} | "
            f"AUC={rec['val_auc']:.4f} | EER={rec['val_eer'] * 100:.2f}% | Acc={rec['val_acc'] * 100:.2f}%"
        )
        self._redraw_curves()

    def _on_finished(self, siamese, encoder, cal_cfg, history, eval_bundle) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress.setValue(self.progress.maximum())
        self.modelTrained.emit(siamese, encoder, cal_cfg, history, eval_bundle)

    def _on_failed(self, err: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.txt_log.appendPlainText(f"[ERROR] {err}")

    def _redraw_curves(self) -> None:
        fig = self.plot_curves.fig
        fig.clear()
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212)

        style_axes(ax1, "Contrastive / Margin Loss", "Epoch", "Loss")
        style_axes(ax2, "Unseen-Signer Biometric Performance", "Epoch", "Rate / AUC")

        if self._live_records:
            eps = [r["epoch"] for r in self._live_records]
            ax1.plot(eps, [r["loss"] for r in self._live_records], "-o", markersize=4, color=PALETTE["accent"], label="Train Loss")
            ax1.plot(eps, [r["val_loss"] for r in self._live_records], "-s", markersize=4, color=PALETTE["warn"], label="Val Loss")
            ax1.legend(loc="upper right", fontsize=8, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])

            ax2.plot(eps, [r["val_auc"] for r in self._live_records], "-o", markersize=4, color=PALETTE["genuine"], label="Val ROC-AUC")
            ax2.plot(eps, [r["val_acc"] for r in self._live_records], "--", linewidth=1.6, color=PALETTE["accent"], label="Val Accuracy")
            ax2.plot(eps, [r["val_eer"] for r in self._live_records], "-^", markersize=4, color=PALETTE["forged"], label="Equal Error Rate (EER)")
            ax2.set_ylim(0.0, 1.05)
            ax2.legend(loc="center right", fontsize=8, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])

        fig.tight_layout()
        self.plot_curves.draw()
