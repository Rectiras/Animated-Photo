"""
preview_dialog.py  (v2 – fixed)
--------------------------------
Fixes vs v1:
  • Pre-render runs in a QThread so the UI never freezes
  • Loading indicator while rendering
  • Playback speed control
  • Frame counter shows real-time progress
"""

from __future__ import annotations

import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSlider, QSizePolicy, QProgressBar, QStackedWidget, QWidget
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal

from core.exporter import Exporter, Region


# ---------------------------------------------------------------------------
# Background pre-render worker
# ---------------------------------------------------------------------------
class RenderWorker(QThread):
    frame_ready = pyqtSignal(int, object)   # (index, bgr_ndarray)
    finished    = pyqtSignal()

    def __init__(self, exporter: Exporter, n_frames: int):
        super().__init__()
        self._exporter = exporter
        self._n_frames = n_frames
        self._abort    = False

    def run(self):
        for i in range(self._n_frames):
            if self._abort:
                break
            frame = self._exporter.render_frame(i / self._n_frames)
            self.frame_ready.emit(i, frame)
        self.finished.emit()

    def stop(self):
        self._abort = True


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------
class PreviewDialog(QDialog):
    def __init__(self, image_bgr: np.ndarray, regions: list[Region], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Animation Preview")
        self.setMinimumSize(780, 600)

        self._exporter  = Exporter(image_bgr, regions)
        self._n_frames  = 60
        self._fps       = 30
        self._frame_idx = 0
        self._playing   = False
        self._frames: list[np.ndarray | None] = [None] * self._n_frames

        layout = QVBoxLayout(self)

        # Stacked: loading page / display page
        self._stack = QStackedWidget()

        # Loading page
        loading_w = QLabel("Rendering preview frames…",
                            alignment=Qt.AlignmentFlag.AlignCenter)
        self._prog = QProgressBar()
        self._prog.setRange(0, self._n_frames)
        loading_lay = QVBoxLayout()
        loading_lay.addStretch()
        loading_lay.addWidget(loading_w)
        loading_lay.addWidget(self._prog)
        loading_lay.addStretch()
        loading_page = QWidget()
        loading_page.setLayout(loading_lay)
        self._stack.addWidget(loading_page)   # index 0

        # Display page
        display_page    = QWidget()
        display_lay     = QVBoxLayout(display_page)
        self._img_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._img_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        display_lay.addWidget(self._img_label, stretch=1)

        self._scrubber = QSlider(Qt.Orientation.Horizontal)
        self._scrubber.setRange(0, self._n_frames - 1)
        self._scrubber.valueChanged.connect(self._on_scrub)
        display_lay.addWidget(self._scrubber)

        ctrl = QHBoxLayout()
        self._play_btn = QPushButton("▶ Play")
        self._play_btn.clicked.connect(self._toggle_play)
        ctrl.addWidget(self._play_btn)

        ctrl.addWidget(QLabel("Speed:"))
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(10, 200)
        self._speed_slider.setValue(100)
        self._speed_slider.setFixedWidth(90)
        self._speed_slider.valueChanged.connect(self._update_timer_interval)
        ctrl.addWidget(self._speed_slider)

        self._frame_lbl = QLabel("Frame 0 / 0")
        ctrl.addWidget(self._frame_lbl)
        ctrl.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        ctrl.addWidget(close_btn)
        display_lay.addLayout(ctrl)
        self._stack.addWidget(display_page)   # index 1

        layout.addWidget(self._stack)
        self._stack.setCurrentIndex(0)

        # Playback timer
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next_frame)

        # Start background render
        self._worker = RenderWorker(self._exporter, self._n_frames)
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.finished.connect(self._on_render_done)
        self._worker.start()

    # ------------------------------------------------------------------
    def _on_frame_ready(self, idx: int, frame: np.ndarray):
        self._frames[idx] = frame
        self._prog.setValue(idx + 1)
        # Show first frame as soon as it arrives
        if idx == 0:
            self._stack.setCurrentIndex(1)
            self._show_frame(0)

    def _on_render_done(self):
        self._playing = True
        self._play_btn.setText("⏸ Pause")
        self._update_timer_interval()
        self._timer.start()

    def _show_frame(self, idx: int):
        frame = self._frames[idx]
        if frame is None:
            return
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pix  = QPixmap.fromImage(qimg).scaled(
            self._img_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._img_label.setPixmap(pix)
        self._frame_lbl.setText(
            f"Frame {idx + 1} / {self._n_frames}")

    def _next_frame(self):
        if not self._playing:
            return
        nxt = (self._frame_idx + 1) % self._n_frames
        if self._frames[nxt] is None:
            return   # not rendered yet – wait
        self._frame_idx = nxt
        self._scrubber.blockSignals(True)
        self._scrubber.setValue(nxt)
        self._scrubber.blockSignals(False)
        self._show_frame(nxt)

    def _on_scrub(self, val: int):
        self._frame_idx = val
        self._show_frame(val)

    def _toggle_play(self):
        self._playing = not self._playing
        self._play_btn.setText("⏸ Pause" if self._playing else "▶ Play")

    def _update_timer_interval(self):
        speed_pct = self._speed_slider.value() / 100.0
        ms = max(1, int(1000 / self._fps / speed_pct))
        self._timer.setInterval(ms)

    def closeEvent(self, event):
        self._timer.stop()
        self._worker.stop()
        self._worker.wait(500)
        super().closeEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._frames[self._frame_idx] is not None:
            self._show_frame(self._frame_idx)