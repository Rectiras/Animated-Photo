"""
canvas_widget.py  (v2 – fixed)
--------------------------------
Fixes / additions vs v1:
  • invert_region_mask(name)
  • rename_region(old, new)
  • set_overlay_alpha(value)  — live overlay opacity from slider
  • add_region(name, color)   — accepts explicit QColor so panel and canvas stay in sync
  • remove_region propagates properly
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import Optional

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor
from PyQt6.QtCore import Qt, QPointF, pyqtSignal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


def _mask_to_pixmap(mask: np.ndarray, color: QColor, alpha: int = 140) -> QPixmap:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    sel  = mask > 0
    rgba[sel, 0] = color.red()
    rgba[sel, 1] = color.green()
    rgba[sel, 2] = color.blue()
    rgba[sel, 3] = alpha
    img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(img)


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------
class CanvasWidget(QWidget):
    """
    Image display + multi-layer mask painting via QGraphicsView.

    Signals
    -------
    mask_painted(region_name, mask_ndarray)
    """

    mask_painted = pyqtSignal(str, object)

    PALETTE = [
        QColor(255,  80,  80),
        QColor( 80, 180, 255),
        QColor( 80, 255, 120),
        QColor(255, 200,  60),
        QColor(200,  80, 255),
        QColor(255, 140,  40),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)

        self.scene = QGraphicsScene(self)
        self.view  = QGraphicsView(self.scene, self)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.view.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)

        self._image_bgr:  Optional[np.ndarray]     = None
        self._image_item: Optional[QGraphicsPixmapItem] = None
        self._img_w = 0
        self._img_h = 0

        self._masks:    dict[str, np.ndarray]          = {}
        self._overlays: dict[str, QGraphicsPixmapItem] = {}
        self._colors:   dict[str, QColor]              = {}

        self._active:     Optional[str] = None
        self._mode:       str = "paint"
        self._brush_size: int = 20
        self._alpha:      int = 140
        self._drawing:    bool = False
        self._panning:    bool = False
        self._last_pt:    Optional[QPointF] = None
        self._pan_start:  Optional[QPointF] = None

        self.view.viewport().installEventFilter(self)
        self.view.viewport().setMouseTracking(True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load_image(self, bgr: np.ndarray):
        self._image_bgr = bgr
        self._img_h, self._img_w = bgr.shape[:2]

        self.scene.clear()
        self._overlays.clear()

        # Reset all masks to new image size
        for name in list(self._masks):
            self._masks[name] = np.zeros(
                (self._img_h, self._img_w), dtype=np.float32)

        pix = QPixmap.fromImage(_bgr_to_qimage(bgr))
        self._image_item = self.scene.addPixmap(pix)
        self._image_item.setZValue(0)

        for name in self._colors:
            self._add_overlay_item(name)

        self.scene.setSceneRect(0, 0, self._img_w, self._img_h)
        self.view.fitInView(self.scene.sceneRect(),
                            Qt.AspectRatioMode.KeepAspectRatio)

    def add_region(self, name: str, color: Optional[QColor] = None):
        if name in self._masks:
            return
        if color is None:
            color = self.PALETTE[len(self._masks) % len(self.PALETTE)]
        self._colors[name] = color
        h, w = (self._img_h, self._img_w) if self._img_w else (0, 0)
        self._masks[name] = np.zeros((h, w), dtype=np.float32)
        if self._img_w:
            self._add_overlay_item(name)

    def remove_region(self, name: str):
        if name in self._overlays:
            self.scene.removeItem(self._overlays.pop(name))
        self._masks.pop(name, None)
        self._colors.pop(name, None)
        if self._active == name:
            self._active = None

    def rename_region(self, old: str, new: str):
        if old not in self._masks:
            return
        self._masks[new]   = self._masks.pop(old)
        self._colors[new]  = self._colors.pop(old)
        if old in self._overlays:
            self._overlays[new] = self._overlays.pop(old)
        if self._active == old:
            self._active = new

    def set_active_region(self, name: str):
        self._active = name
        for n, item in self._overlays.items():
            item.setZValue(2 if n == name else 1)

    def set_mode(self, mode: str):
        self._mode = mode
        if mode == "pan":
            self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        else:
            self.view.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def set_brush_size(self, size: int):
        self._brush_size = max(1, size)

    def set_overlay_alpha(self, alpha: int):
        self._alpha = alpha
        # Refresh all overlays
        for name in list(self._overlays):
            self._refresh_overlay(name)

    def set_region_mask(self, name: str, mask: np.ndarray):
        if name not in self._masks:
            self.add_region(name)
        self._masks[name] = mask.astype(np.float32)
        self._refresh_overlay(name)
        self.mask_painted.emit(name, self._masks[name])

    def get_region_mask(self, name: str) -> Optional[np.ndarray]:
        return self._masks.get(name)

    def clear_active_mask(self):
        if self._active and self._active in self._masks:
            self._masks[self._active][:] = 0
            self._refresh_overlay(self._active)

    def invert_region_mask(self, name: str):
        if name in self._masks and self._masks[name].size:
            self._masks[name] = 1.0 - self._masks[name]
            self._refresh_overlay(name)

    def update_region_color(self, name: str, color: QColor):
        self._colors[name] = color
        self._refresh_overlay(name)

    # ------------------------------------------------------------------
    def _add_overlay_item(self, name: str):
        pix  = _mask_to_pixmap(self._masks[name], self._colors[name], self._alpha)
        item = self.scene.addPixmap(pix)
        item.setZValue(1)
        self._overlays[name] = item

    def _refresh_overlay(self, name: str):
        if name not in self._overlays or self._image_bgr is None:
            return
        pix = _mask_to_pixmap(
            self._masks[name], self._colors[name], self._alpha)
        self._overlays[name].setPixmap(pix)

    def _scene_pos(self, vp: QPointF) -> QPointF:
        return self.view.mapToScene(vp.toPoint())

    def _paint_circle(self, sp: QPointF, erase: bool):
        if not self._active or self._active not in self._masks:
            return
        mask = self._masks[self._active]
        if mask.size == 0:
            return
        cx, cy = int(sp.x()), int(sp.y())
        r      = self._brush_size // 2
        h, w   = mask.shape
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        mask[y0:y1, x0:x1][circle] = 0.0 if erase else 1.0
        self._refresh_overlay(self._active)

    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        from PyQt6.QtCore import QEvent

        if obj is not self.view.viewport():
            return super().eventFilter(obj, event)

        et = event.type()

        # Zoom
        if et == QEvent.Type.Wheel:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                d = event.angleDelta().y()
                f = 1.15 if d > 0 else 1 / 1.15
                self.view.scale(f, f)
                return True

        # Press
        if et == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.MiddleButton:
                self._panning  = True
                self._pan_start = event.position()
                self.view.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
            if (self._mode in ("paint", "erase")
                    and event.button() == Qt.MouseButton.LeftButton):
                self._drawing = True
                sp = self._scene_pos(event.position())
                self._paint_circle(sp, erase=(self._mode == "erase"))
                self._last_pt = sp
                return True

        # Move
        if et == QEvent.Type.MouseMove:
            if self._panning and self._pan_start is not None:
                d = event.position() - self._pan_start
                self._pan_start = event.position()
                self.view.horizontalScrollBar().setValue(
                    self.view.horizontalScrollBar().value() - int(d.x()))
                self.view.verticalScrollBar().setValue(
                    self.view.verticalScrollBar().value() - int(d.y()))
                return True
            if self._drawing:
                sp = self._scene_pos(event.position())
                if self._last_pt is not None:
                    steps = int(max(
                        abs(sp.x() - self._last_pt.x()),
                        abs(sp.y() - self._last_pt.y())
                    ) // max(1, self._brush_size // 4))
                    for k in range(steps + 1):
                        a  = k / max(1, steps)
                        ip = self._last_pt + (sp - self._last_pt) * a
                        self._paint_circle(ip, erase=(self._mode == "erase"))
                self._last_pt = sp
                return True

        # Release
        if et == QEvent.Type.MouseButtonRelease:
            if event.button() == Qt.MouseButton.MiddleButton:
                self._panning = False
                self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
                return True
            if self._drawing and event.button() == Qt.MouseButton.LeftButton:
                self._drawing = False
                self._last_pt = None
                if self._active:
                    self.mask_painted.emit(
                        self._active, self._masks[self._active].copy())
                return True

        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._image_item:
            self.view.fitInView(
                self.scene.sceneRect(),
                Qt.AspectRatioMode.KeepAspectRatio)
