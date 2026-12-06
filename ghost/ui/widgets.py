from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

os.environ.setdefault("QT_API", "pyside6")

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ghost.config import IMG_HEIGHT, IMG_WIDTH
from ghost.preprocess import normalize_signature
from ghost.ui.theme import PALETTE


class SignatureCanvas(QWidget):
    """Interactive freehand signature pad with velocity-modulated ink rendering."""

    inkChanged = Signal()

    def __init__(self, width: int = 360, height: int = 210, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(width, height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._strokes: List[List[Tuple[float, float, float]]] = []  # (nx, ny, pen_width)
        self._current_stroke: List[Tuple[float, float, float]] = []
        self._loaded_image: Optional[np.ndarray] = None  # float32 (H, W) ink=1
        self._last_pt: Optional[QPointF] = None
        self._last_ts: float = 0.0
        self._drawing = False

    def has_ink(self) -> bool:
        return bool(self._strokes) or (self._loaded_image is not None and float(self._loaded_image.max()) > 0.05)

    def clear(self) -> None:
        self._strokes.clear()
        self._current_stroke.clear()
        self._loaded_image = None
        self._drawing = False
        self.update()
        self.inkChanged.emit()

    def undo(self) -> None:
        if self._strokes:
            self._strokes.pop()
            self.update()
            self.inkChanged.emit()
        elif self._loaded_image is not None:
            self._loaded_image = None
            self.update()
            self.inkChanged.emit()

    def load_normalized(self, ink_norm: np.ndarray) -> None:
        self._strokes.clear()
        self._current_stroke.clear()
        self._loaded_image = np.clip(ink_norm.astype(np.float32), 0.0, 1.0)
        self.update()
        self.inkChanged.emit()

    def get_normalized(self) -> np.ndarray:
        """Render current canvas content and run the shared GHOST preprocessing pipeline."""
        if not self._strokes and self._loaded_image is not None:
            return self._loaded_image.copy()
        if not self._strokes:
            return np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)

        rw, rh = 360, 240
        qimg = QImage(rw, rh, QImage.Format.Format_Grayscale8)
        qimg.fill(255)
        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        for stroke in self._strokes:
            if len(stroke) == 1:
                nx, ny, w = stroke[0]
                pen = QPen(QColor(15, 15, 20), w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawPoint(QPointF(nx * rw, ny * rh))
                continue
            for i in range(len(stroke) - 1):
                x0, y0, w0 = stroke[i]
                x1, y1, w1 = stroke[i + 1]
                pen = QPen(
                    QColor(15, 15, 20),
                    0.5 * (w0 + w1),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(pen)
                painter.drawLine(QPointF(x0 * rw, y0 * rh), QPointF(x1 * rw, y1 * rh))

        if self._loaded_image is not None:
            preview = ((1.0 - self._loaded_image) * 255.0).astype(np.uint8)
            h, w = preview.shape
            bg_img = QImage(preview.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Darken)
            painter.drawImage(qimg.rect(), bg_img)

        painter.end()
        ptr = qimg.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=qimg.sizeInBytes()).reshape(rh, qimg.bytesPerLine())
        arr = arr[:, :rw].astype(np.float32) / 255.0
        return normalize_signature(arr, target_height=IMG_HEIGHT, target_width=IMG_WIDTH)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            pos = event.position()
            self._last_pt = pos
            self._last_ts = time.perf_counter()
            nx = float(np.clip(pos.x() / max(1, self.width()), 0.0, 1.0))
            ny = float(np.clip(pos.y() / max(1, self.height()), 0.0, 1.0))
            self._current_stroke = [(nx, ny, 3.4)]
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self._drawing:
            return
        pos = event.position()
        now = time.perf_counter()
        dt = max(1e-3, now - self._last_ts)
        if self._last_pt is not None:
            dist = float(np.hypot(pos.x() - self._last_pt.x(), pos.y() - self._last_pt.y()))
            vel = dist / dt  # px/sec
            width = float(np.clip(4.2 - 0.0022 * vel, 2.0, 4.4))
        else:
            width = 3.2

        nx = float(np.clip(pos.x() / max(1, self.width()), 0.0, 1.0))
        ny = float(np.clip(pos.y() / max(1, self.height()), 0.0, 1.0))
        self._current_stroke.append((nx, ny, width))
        self._last_pt = pos
        self._last_ts = now
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            if self._current_stroke:
                self._strokes.append(self._current_stroke)
                self._current_stroke = []
            self.update()
            self.inkChanged.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        # Crisp paper-like surface inside dark studio card
        painter.fillRect(0, 0, w, h, QColor("#f8fafc"))

        # Subtle forensic baseline guide
        guide_pen = QPen(QColor("#cbd5e1"), 1, Qt.PenStyle.DashLine)
        painter.setPen(guide_pen)
        painter.drawLine(18, int(h * 0.72), w - 18, int(h * 0.72))

        if self._loaded_image is not None:
            preview = ((1.0 - self._loaded_image) * 255.0).astype(np.uint8)
            ih, iw = preview.shape
            qimg = QImage(preview.data, iw, ih, iw, QImage.Format.Format_Grayscale8).copy()
            # Aspect-fit inside canvas
            scale = min((w - 24) / iw, (h - 24) / ih)
            dw, dh = int(iw * scale), int(ih * scale)
            ox, oy = (w - dw) // 2, (h - dh) // 2
            painter.drawImage(
                ox,
                oy,
                qimg.scaled(dw, dh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation),
            )

        all_strokes = self._strokes + ([self._current_stroke] if self._current_stroke else [])
        for stroke in all_strokes:
            if len(stroke) == 1:
                nx, ny, sw = stroke[0]
                painter.setPen(QPen(QColor("#0f172a"), sw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawPoint(QPointF(nx * w, ny * h))
                continue
            for i in range(len(stroke) - 1):
                x0, y0, w0 = stroke[i]
                x1, y1, w1 = stroke[i + 1]
                pen = QPen(
                    QColor("#0f172a"),
                    0.5 * (w0 + w1),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(pen)
                painter.drawLine(QPointF(x0 * w, y0 * h), QPointF(x1 * w, y1 * h))

        # Outer border
        painter.setPen(QPen(QColor(PALETTE["border"]), 2))
        painter.drawRect(0, 0, w - 1, h - 1)
        painter.end()


class ImagePreviewLabel(QLabel):
    """Aspect-preserving raster viewer for normalized signatures, Grad-CAM, and ink overlays."""

    def __init__(self, placeholder: str = "No image", min_h: int = 135, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(min_h)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            f"background-color: {PALETTE['bg']}; border: 1px solid {PALETTE['border']}; border-radius: 6px; color: {PALETTE['muted']};"
        )
        self.setText(placeholder)
        self._last_pixmap: Optional[QPixmap] = None

    def set_rgb_array(self, rgb: np.ndarray) -> None:
        rgb_u8 = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
        h, w, _ = rgb_u8.shape
        qimg = QImage(rgb_u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._apply_scaled()

    def set_grayscale_ink(self, ink_norm: np.ndarray, invert_for_paper: bool = False) -> None:
        arr = np.clip(ink_norm, 0.0, 1.0)
        if invert_for_paper:
            val = ((1.0 - arr) * 255.0).astype(np.uint8)
            rgb = np.stack([val, val, val], axis=-1)
        else:
            # Dark slate with luminous cyan-white ink
            rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
            rgb[..., 0] = np.clip(15 + arr * 225, 0, 255).astype(np.uint8)
            rgb[..., 1] = np.clip(22 + arr * 230, 0, 255).astype(np.uint8)
            rgb[..., 2] = np.clip(34 + arr * 221, 0, 255).astype(np.uint8)
        self.set_rgb_array(rgb)

    def _apply_scaled(self) -> None:
        if self._last_pixmap is not None and not self._last_pixmap.isNull():
            scaled = self._last_pixmap.scaled(
                max(64, self.width() - 8),
                max(48, self.height() - 8),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_scaled()


def render_gradcam_overlay(ink_norm: np.ndarray, cam_norm: np.ndarray, mode: str = "divergence") -> np.ndarray:
    """Blend normalized ink strokes with a thermal/cyan Siamese Grad-CAM attribution heatmap."""
    cmap_name = "inferno" if mode == "divergence" else "viridis"
    cmap = matplotlib.colormaps[cmap_name]
    heat_rgba = cmap(np.clip(cam_norm, 0.0, 1.0))
    heat_rgb = heat_rgba[..., :3] * 255.0

    # Emphasize heat near actual strokes while keeping background dark-slate
    ink = np.clip(ink_norm, 0.0, 1.0)[..., None]
    cam_alpha = (0.18 + 0.72 * np.clip(cam_norm, 0.0, 1.0))[..., None]
    backdrop = np.full((*ink_norm.shape, 3), 16.0, dtype=np.float32)

    blended = backdrop * (1.0 - cam_alpha) + heat_rgb * cam_alpha
    # Overlay crisp bright ink strokes so stroke geometry remains legible
    stroke_color = np.array([245.0, 250.0, 255.0], dtype=np.float32)
    out = blended * (1.0 - 0.65 * ink) + stroke_color * (0.65 * ink)
    return np.clip(out, 0, 255).astype(np.uint8)


class PlotCanvas(FigureCanvasQTAgg):
    """Embedded Matplotlib figure configured for dark-slate Qt layouts."""

    def __init__(self, width: float = 5.5, height: float = 3.8, dpi: int = 100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=PALETTE["surface"])
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


class MetricCard(QFrame):
    """Compact forensic KPI card."""

    def __init__(self, title: str, value: str = "—", subtitle: str = "", accent: str = PALETTE["accent"]):
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)

        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;")
        self.lbl_value = QLabel(value)
        self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 20px; font-weight: 700;")
        self.lbl_sub = QLabel(subtitle)
        self.lbl_sub.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 11px;")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)
        layout.addWidget(self.lbl_sub)

    def set_value(self, value: str, subtitle: str = "", accent: Optional[str] = None) -> None:
        self.lbl_value.setText(value)
        if subtitle:
            self.lbl_sub.setText(subtitle)
        if accent:
            self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 20px; font-weight: 700;")
