from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication

PALETTE = {
    "bg": "#0b111b",
    "surface": "#111a28",
    "surface_alt": "#172234",
    "border": "#243248",
    "text": "#e2e8f0",
    "muted": "#8da0ba",
    "accent": "#22d3ee",
    "accent_dark": "#0891b2",
    "genuine": "#10b981",
    "warn": "#f59e0b",
    "forged": "#f43f5e",
}

APP_QSS = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['bg']};
    color: {PALETTE['text']};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QTabWidget::pane {{
    border: 1px solid {PALETTE['border']};
    background-color: {PALETTE['bg']};
    border-radius: 6px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: {PALETTE['surface']};
    color: {PALETTE['muted']};
    border: 1px solid {PALETTE['border']};
    border-bottom: none;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background-color: {PALETTE['surface_alt']};
    color: {PALETTE['accent']};
    border-bottom: 2px solid {PALETTE['accent']};
}}

QTabBar::tab:hover:!selected {{
    color: {PALETTE['text']};
}}

QFrame#Card, QGroupBox {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
}}

QGroupBox {{
    margin-top: 12px;
    padding-top: 14px;
    font-weight: 600;
    color: {PALETTE['accent']};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}

QPushButton {{
    background-color: {PALETTE['surface_alt']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border']};
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}}

QPushButton:hover {{
    border-color: {PALETTE['accent']};
    background-color: #1d2b40;
}}

QPushButton:pressed {{
    background-color: #132033;
}}

QPushButton:disabled {{
    color: #52627a;
    border-color: #1b2638;
}}

QPushButton#PrimaryBtn {{
    background-color: {PALETTE['accent_dark']};
    border-color: {PALETTE['accent']};
    color: #ffffff;
}}

QPushButton#PrimaryBtn:hover {{
    background-color: #0e7490;
}}

QPushButton#DangerBtn {{
    background-color: #4c1121;
    border-color: {PALETTE['forged']};
    color: #ffe4e6;
}}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
    background-color: {PALETTE['bg']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border']};
    border-radius: 5px;
    padding: 5px 8px;
}}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {PALETTE['accent']};
}}

QTableWidget {{
    background-color: {PALETTE['bg']};
    alternate-background-color: {PALETTE['surface']};
    gridline-color: {PALETTE['border']};
    border: 1px solid {PALETTE['border']};
    border-radius: 6px;
}}

QHeaderView::section {{
    background-color: {PALETTE['surface_alt']};
    color: {PALETTE['muted']};
    border: none;
    border-bottom: 1px solid {PALETTE['border']};
    padding: 6px;
    font-weight: 600;
}}

QProgressBar {{
    background-color: {PALETTE['bg']};
    border: 1px solid {PALETTE['border']};
    border-radius: 5px;
    text-align: center;
    height: 18px;
}}

QProgressBar::chunk {{
    background-color: {PALETTE['accent_dark']};
    border-radius: 4px;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {PALETTE['border']};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {PALETTE['accent']};
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}}

QStatusBar {{
    background-color: {PALETTE['surface']};
    color: {PALETTE['muted']};
    border-top: 1px solid {PALETTE['border']};
}}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)


def style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    ax.grid(True, color="#1d2a3d", linestyle="--", linewidth=0.6, alpha=0.8)
    if title:
        ax.set_title(title, color=PALETTE["text"], fontsize=10, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=PALETTE["muted"], fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=PALETTE["muted"], fontsize=8.5)
