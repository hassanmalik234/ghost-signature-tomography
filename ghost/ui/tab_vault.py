from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ghost.preprocess import normalize_signature
from ghost.ui.theme import PALETTE
from ghost.ui.widgets import ImagePreviewLabel, SignatureCanvas
from ghost.vault import SignerVault


class VaultTab(QWidget):
    """Tab 2: Biometric signer enrollment and 1:N identification."""

    vaultUpdated = Signal()

    def __init__(self, get_state_fn: Callable[[], dict], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.get_state = get_state_fn
        self._staged_samples: List[np.ndarray] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Enrolled Signers Roster + Template Thumbnails
        roster_box = QGroupBox("Enrolled Signer Vault")
        roster_lay = QVBoxLayout(roster_box)

        self.tbl_signers = QTableWidget(0, 4)
        self.tbl_signers.setHorizontalHeaderLabels(["Signer Name", "Role / Note", "Samples", "Enrolled"])
        self.tbl_signers.verticalHeader().setVisible(False)
        self.tbl_signers.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_signers.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_signers.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_signers.setAlternatingRowColors(True)
        self.tbl_signers.itemSelectionChanged.connect(self._on_signer_selected)
        roster_lay.addWidget(self.tbl_signers, 2)

        thumb_row = QHBoxLayout()
        self._thumbs = [ImagePreviewLabel("Sample", min_h=78) for _ in range(3)]
        for t in self._thumbs:
            thumb_row.addWidget(t)
        roster_lay.addLayout(thumb_row)

        roster_btns = QHBoxLayout()
        btn_delete = QPushButton("Delete Selected Signer")
        btn_delete.setObjectName("DangerBtn")
        btn_delete.clicked.connect(self._delete_selected)
        roster_btns.addStretch(1)
        roster_btns.addWidget(btn_delete)
        roster_lay.addLayout(roster_btns)

        # Right: Enrollment & 1:N Identification
        right_col = QWidget()
        right_lay = QVBoxLayout(right_col)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        # Enroll New Signer
        enroll_box = QGroupBox("Enroll New Signer (Live Capture or File)")
        en_lay = QVBoxLayout(enroll_box)
        form_row = QHBoxLayout()
        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("Full name (e.g., Dr. Tariq Aziz)")
        self.txt_note = QLineEdit()
        self.txt_note.setPlaceholderText("Role / department (optional)")
        form_row.addWidget(QLabel("Name:"))
        form_row.addWidget(self.txt_name, 1)
        form_row.addWidget(QLabel("Note:"))
        form_row.addWidget(self.txt_note, 1)
        en_lay.addLayout(form_row)

        self.canvas_enroll = SignatureCanvas(320, 145)
        en_lay.addWidget(self.canvas_enroll)

        en_btns = QHBoxLayout()
        btn_en_file = QPushButton("Add From File...")
        btn_en_file.clicked.connect(self._add_file_sample)
        btn_capture = QPushButton("Capture Canvas Sample")
        btn_capture.clicked.connect(self._capture_canvas_sample)
        btn_clear_en = QPushButton("Clear Pad")
        btn_clear_en.clicked.connect(self.canvas_enroll.clear)
        self.lbl_staged = QLabel("Staged samples: 0 (recommend 3+)")
        self.lbl_staged.setStyleSheet(f"color: {PALETTE['muted']}; font-weight: 600;")
        self.btn_save_signer = QPushButton("Save Signer to Vault")
        self.btn_save_signer.setObjectName("PrimaryBtn")
        self.btn_save_signer.clicked.connect(self._commit_enrollment)

        en_btns.addWidget(btn_en_file)
        en_btns.addWidget(btn_capture)
        en_btns.addWidget(btn_clear_en)
        en_btns.addStretch(1)
        en_btns.addWidget(self.lbl_staged)
        en_btns.addWidget(self.btn_save_signer)
        en_lay.addLayout(en_btns)

        # 1:N Identification
        ident_box = QGroupBox("1:N Biometric Identification (Who Signed This?)")
        id_lay = QVBoxLayout(ident_box)
        id_top = QHBoxLayout()

        id_left = QVBoxLayout()
        self.canvas_ident = SignatureCanvas(260, 130)
        id_left.addWidget(self.canvas_ident)
        id_ctrl = QHBoxLayout()
        btn_id_file = QPushButton("Load File...")
        btn_id_file.clicked.connect(self._load_ident_file)
        btn_id_clr = QPushButton("Clear")
        btn_id_clr.clicked.connect(self.canvas_ident.clear)
        btn_id_run = QPushButton("Identify Signer")
        btn_id_run.setObjectName("PrimaryBtn")
        btn_id_run.clicked.connect(self._run_identification)
        id_ctrl.addWidget(btn_id_file)
        id_ctrl.addWidget(btn_id_clr)
        id_ctrl.addWidget(btn_id_run, 1)
        id_left.addLayout(id_ctrl)

        self.tbl_ident = QTableWidget(0, 5)
        self.tbl_ident.setHorizontalHeaderLabels(["Rank", "Signer", "Min L2", "Confidence", "Status"])
        self.tbl_ident.verticalHeader().setVisible(False)
        self.tbl_ident.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_ident.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_ident.setAlternatingRowColors(True)

        id_top.addLayout(id_left, 1)
        id_top.addWidget(self.tbl_ident, 1)
        id_lay.addLayout(id_top)

        right_lay.addWidget(enroll_box)
        right_lay.addWidget(ident_box, 1)

        splitter.addWidget(roster_box)
        splitter.addWidget(right_col)
        splitter.setSizes([390, 610])
        root.addWidget(splitter)

    def refresh_table(self) -> None:
        vault: SignerVault = self.get_state()["vault"]
        signers = vault.list_signers()
        self.tbl_signers.setRowCount(len(signers))
        for r, s in enumerate(signers):
            item_name = QTableWidgetItem(s.display_name)
            item_name.setData(Qt.ItemDataRole.UserRole, s.signer_id)
            self.tbl_signers.setItem(r, 0, item_name)
            self.tbl_signers.setItem(r, 1, QTableWidgetItem(s.note or "—"))
            self.tbl_signers.setItem(r, 2, QTableWidgetItem(str(len(s.samples_norm))))
            self.tbl_signers.setItem(r, 3, QTableWidgetItem(s.created_at or "—"))
        if signers and self.tbl_signers.currentRow() < 0:
            self.tbl_signers.selectRow(0)

    def _on_signer_selected(self) -> None:
        row = self.tbl_signers.currentRow()
        if row < 0:
            return
        item = self.tbl_signers.item(row, 0)
        if not item:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        vault: SignerVault = self.get_state()["vault"]
        signer = vault.get_signer(sid)
        for idx, thumb in enumerate(self._thumbs):
            if signer and idx < len(signer.samples_norm):
                thumb.set_grayscale_ink(signer.samples_norm[idx])
            else:
                thumb.clear()
                thumb.setText("—")

    def _capture_canvas_sample(self) -> None:
        if not self.canvas_enroll.has_ink():
            QMessageBox.information(self, "Empty Pad", "Draw a signature before capturing.")
            return
        norm = self.canvas_enroll.get_normalized()
        if float(norm.max()) < 0.05:
            return
        self._staged_samples.append(norm)
        self.canvas_enroll.clear()
        self.lbl_staged.setText(f"Staged samples: {len(self._staged_samples)}")
        self.lbl_staged.setStyleSheet(f"color: {PALETTE['genuine']}; font-weight: 600;")

    def _add_file_sample(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Signature Samples", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        for p in paths:
            norm = normalize_signature(p)
            if float(norm.max()) > 0.05:
                self._staged_samples.append(norm)
        self.lbl_staged.setText(f"Staged samples: {len(self._staged_samples)}")
        if self._staged_samples:
            self.lbl_staged.setStyleSheet(f"color: {PALETTE['genuine']}; font-weight: 600;")

    def _commit_enrollment(self) -> None:
        name = self.txt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Missing Name", "Please enter the signer's name.")
            return
        if not self._staged_samples and self.canvas_enroll.has_ink():
            self._staged_samples.append(self.canvas_enroll.get_normalized())
            self.canvas_enroll.clear()
        if not self._staged_samples:
            QMessageBox.warning(self, "No Samples", "Capture or load at least one signature sample first.")
            return

        state = self.get_state()
        vault: SignerVault = state["vault"]
        encoder = state.get("encoder")
        vault.enroll_signer(name, self._staged_samples, note=self.txt_note.text(), encoder=encoder)

        self._staged_samples.clear()
        self.txt_name.clear()
        self.txt_note.clear()
        self.lbl_staged.setText("Staged samples: 0 (recommend 3+)")
        self.lbl_staged.setStyleSheet(f"color: {PALETTE['muted']}; font-weight: 600;")

        self.refresh_table()
        self.vaultUpdated.emit()

    def _delete_selected(self) -> None:
        row = self.tbl_signers.currentRow()
        if row < 0:
            return
        item = self.tbl_signers.item(row, 0)
        if not item:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        vault: SignerVault = self.get_state()["vault"]
        vault.delete_signer(sid)
        self.refresh_table()
        self.vaultUpdated.emit()

    def _load_ident_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Probe Signature", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if path:
            norm = normalize_signature(path)
            if float(norm.max()) > 0.05:
                self.canvas_ident.load_normalized(norm)

    def _run_identification(self) -> None:
        state = self.get_state()
        encoder = state.get("encoder")
        config = state.get("config")
        vault: SignerVault = state["vault"]
        if encoder is None or config is None:
            QMessageBox.warning(self, "Model Unavailable", "Load or train a Siamese model first.")
            return
        if not self.canvas_ident.has_ink():
            QMessageBox.information(self, "Empty Probe", "Draw or load a signature to identify.")
            return

        probe = self.canvas_ident.get_normalized()
        hits = vault.identify_probe(probe, encoder, threshold=config.threshold)
        self.tbl_ident.setRowCount(len(hits))
        for r, h in enumerate(hits):
            self.tbl_ident.setItem(r, 0, QTableWidgetItem(f"#{r + 1}"))
            self.tbl_ident.setItem(r, 1, QTableWidgetItem(h.display_name))
            self.tbl_ident.setItem(r, 2, QTableWidgetItem(f"{h.min_distance:.3f}"))
            self.tbl_ident.setItem(r, 3, QTableWidgetItem(f"{h.confidence:.1f}%"))
            status_item = QTableWidgetItem("MATCH" if h.is_match else "NO MATCH")
            status_item.setForeground(Qt.GlobalColor.green if h.is_match else Qt.GlobalColor.red)
            self.tbl_ident.setItem(r, 4, status_item)
