"""
style.py
--------
Dark Fusion stylesheet for LivelyAnimator.
Applied once at startup via app.setStyleSheet(DARK_STYLE).
"""

DARK_STYLE = """
QWidget {
    background-color: #1e1e1e;
    color: #d4d4d4;
    font-size: 12px;
}

QMainWindow, QDialog {
    background-color: #1e1e1e;
}

/* ── Tool / Menu bars ──────────────────────────────────────────── */
QToolBar {
    background-color: #252526;
    border-bottom: 1px solid #3c3c3c;
    spacing: 4px;
    padding: 3px 6px;
}
QToolBar QLabel {
    color: #888;
}

QMenuBar {
    background-color: #252526;
    color: #d4d4d4;
}
QMenuBar::item:selected {
    background-color: #094771;
}
QMenu {
    background-color: #2d2d30;
    border: 1px solid #3c3c3c;
}
QMenu::item:selected {
    background-color: #094771;
}

/* ── Buttons ───────────────────────────────────────────────────── */
QPushButton {
    background-color: #3a3a3c;
    color: #d4d4d4;
    border: 1px solid #555;
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 22px;
}
QPushButton:hover {
    background-color: #4a4a4f;
    border-color: #0078d4;
}
QPushButton:pressed {
    background-color: #094771;
}
QPushButton:disabled {
    color: #555;
    background-color: #2a2a2a;
    border-color: #3c3c3c;
}

/* ── Group boxes ───────────────────────────────────────────────── */
QGroupBox {
    border: 1px solid #3c3c3c;
    border-radius: 5px;
    margin-top: 8px;
    padding-top: 6px;
    font-weight: bold;
    color: #9cdcfe;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}

/* ── Inputs ────────────────────────────────────────────────────── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #3c3c3c;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 2px 5px;
    color: #d4d4d4;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #0078d4;
}
QComboBox::drop-down {
    border: none;
    padding-right: 4px;
}
QComboBox QAbstractItemView {
    background-color: #2d2d30;
    border: 1px solid #555;
    selection-background-color: #094771;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background-color: #4a4a4f;
    border: none;
    width: 14px;
}

/* ── List ──────────────────────────────────────────────────────── */
QListWidget {
    background-color: #252526;
    border: 1px solid #3c3c3c;
    border-radius: 3px;
}
QListWidget::item {
    padding: 4px 6px;
    border-radius: 2px;
}
QListWidget::item:selected {
    background-color: #094771;
    color: #ffffff;
}
QListWidget::item:hover:!selected {
    background-color: #2a2d2e;
}

/* ── Sliders ───────────────────────────────────────────────────── */
QSlider::groove:horizontal {
    height: 4px;
    background: #3c3c3c;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #0078d4;
    border: none;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #0078d4;
    border-radius: 2px;
}

/* ── Scroll bars ───────────────────────────────────────────────── */
QScrollBar:vertical {
    background: #1e1e1e;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #424242;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QScrollBar:horizontal {
    background: #1e1e1e;
    height: 10px;
}
QScrollBar::handle:horizontal {
    background: #424242;
    border-radius: 5px;
    min-width: 20px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ── Checkboxes ────────────────────────────────────────────────── */
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #555;
    border-radius: 3px;
    background: #3c3c3c;
}
QCheckBox::indicator:checked {
    background: #0078d4;
    border-color: #0078d4;
}

/* ── Progress dialog ───────────────────────────────────────────── */
QProgressBar {
    background-color: #3c3c3c;
    border: 1px solid #555;
    border-radius: 3px;
    text-align: center;
    color: #d4d4d4;
}
QProgressBar::chunk {
    background-color: #0078d4;
    border-radius: 3px;
}

/* ── Status bar ────────────────────────────────────────────────── */
QStatusBar {
    background-color: #007acc;
    color: #ffffff;
    font-size: 11px;
}

/* ── Frames / dividers ─────────────────────────────────────────── */
QFrame[frameShape="4"],
QFrame[frameShape="5"] {
    color: #3c3c3c;
}

/* ── Splitter handle ───────────────────────────────────────────── */
QSplitter::handle {
    background-color: #3c3c3c;
    width: 2px;
}

/* ── Graphics view ─────────────────────────────────────────────── */
QGraphicsView {
    background-color: #121212;
    border: 1px solid #3c3c3c;
}

/* ── Tooltips ──────────────────────────────────────────────────── */
QToolTip {
    background-color: #2d2d30;
    color: #d4d4d4;
    border: 1px solid #555;
    padding: 3px 6px;
}
"""
