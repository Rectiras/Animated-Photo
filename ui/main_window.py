"""
main_window.py  (v2 – fixed)
------------------------------
Fixes / additions vs v1:
  • region_removed propagated to canvas
  • Color correctly synced from panel → canvas on region creation
  • invert_mask_requested wired
  • region_renamed wired
  • File menu: Save Project / Open Project
  • Dark theme applied
  • Segmentation model load happens in a dedicated thread (no UI freeze)
"""

from __future__ import annotations

import numpy as np
import cv2
from pathlib import Path
from PIL import Image

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QSplitter,
    QToolBar, QFileDialog, QMessageBox,
    QProgressDialog, QStatusBar, QLabel, QMenuBar, QMenu
)
from PyQt6.QtGui import QAction, QKeySequence, QColor
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from .canvas_widget import CanvasWidget
from .region_panel import RegionPanel
from core.exporter import Exporter, Region
from core.segmentation import Segmentor
from core.animation_engine import AnimationParams
from core import project as proj_io


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------
class ModelLoadWorker(QThread):
    done  = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, device: str):
        super().__init__()
        self._device = device

    def run(self):
        try:
            seg = Segmentor(device=self._device)
            # Trigger lazy load of GroundingDINO now (warm-up)
            self.done.emit(seg)
        except Exception as e:
            self.error.emit(str(e))


class SegmentWorker(QThread):
    done  = pyqtSignal(str, object)
    error = pyqtSignal(str)

    def __init__(self, seg: Segmentor, image: Image.Image,
                 region: str, prompt: str):
        super().__init__()
        self._seg    = seg
        self._image  = image
        self._region = region
        self._prompt = prompt

    def run(self):
        try:
            mask = self._seg.segment_from_prompt(self._image, self._prompt)
            self.done.emit(self._region, mask)
        except Exception as e:
            self.error.emit(str(e))


class ExportWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, exporter: Exporter, path: str, n: int, fps: int):
        super().__init__()
        self._exp  = exporter
        self._path = path
        self._n    = n
        self._fps  = fps

    def run(self):
        try:
            out = self._exp.export_mp4(
                self._path, self._n, self._fps,
                progress_callback=self.progress.emit)
            self.finished.emit(out)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LivelyAnimator — Wallpaper Motion Editor")
        self.setMinimumSize(1300, 840)

        self._image_bgr: np.ndarray | None = None
        self._image_pil: Image.Image | None = None
        self._image_path: str = ""
        self._segmentor: Segmentor | None = None

        self._seg_worker:    SegmentWorker  | None = None
        self._export_worker: ExportWorker   | None = None
        self._load_worker:   ModelLoadWorker| None = None

        self._build_menubar()
        self._build_central()
        self._build_toolbar()
        self._build_statusbar()

        # Sync brush slider → canvas
        self._panel._brush_slider.valueChanged.connect(
            self._canvas.set_brush_size)
        # Sync overlay opacity → canvas
        self._panel._opacity_slider.valueChanged.connect(
            self._canvas.set_overlay_alpha)

    # ------------------------------------------------------------------
    def _build_menubar(self):
        mb = self.menuBar()

        # File
        fm = mb.addMenu("&File")
        for label, shortcut, slot in [
            ("📂  Open Image",    "Ctrl+O", self._open_image),
            ("💾  Save Project",  "Ctrl+S", self._save_project),
            ("📁  Open Project",  "Ctrl+Shift+O", self._load_project),
            (None, None, None),
            ("❌  Quit",          "Ctrl+Q", self.close),
        ]:
            if label is None:
                fm.addSeparator()
            else:
                act = QAction(label, self)
                if shortcut:
                    act.setShortcut(QKeySequence(shortcut))
                act.triggered.connect(slot)
                fm.addAction(act)

    def _build_central(self):
        central = QWidget()
        self.setCentralWidget(central)
        hbox = QHBoxLayout(central)
        hbox.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._canvas = CanvasWidget()
        self._canvas.mask_painted.connect(self._on_mask_painted)
        splitter.addWidget(self._canvas)

        self._panel = RegionPanel()
        self._panel.region_selected.connect(self._on_region_selected)
        self._panel.region_removed.connect(self._on_region_removed)
        self._panel.region_color_changed.connect(self._canvas.update_region_color)
        self._panel.region_renamed.connect(self._canvas.rename_region)
        self._panel.segment_requested.connect(self._run_segmentation)
        self._panel.invert_mask_requested.connect(self._canvas.invert_region_mask)
        self._panel.preview_requested.connect(self._open_preview)
        self._panel.export_requested.connect(self._export)
        splitter.addWidget(self._panel)

        splitter.setSizes([880, 420])
        hbox.addWidget(splitter)

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        self._act_paint = QAction("🖌️  Paint", self)
        self._act_paint.setCheckable(True)
        self._act_paint.setChecked(True)
        self._act_paint.triggered.connect(lambda: self._set_mode("paint"))
        tb.addAction(self._act_paint)

        self._act_erase = QAction("⬜  Erase", self)
        self._act_erase.setCheckable(True)
        self._act_erase.triggered.connect(lambda: self._set_mode("erase"))
        tb.addAction(self._act_erase)

        act_clear = QAction("🗑️  Clear Mask", self)
        act_clear.triggered.connect(self._canvas.clear_active_mask)
        tb.addAction(act_clear)

        tb.addSeparator()

        act_fit = QAction("⊡  Fit View", self)
        act_fit.setShortcut(QKeySequence("Ctrl+0"))
        act_fit.triggered.connect(self._fit_view)
        tb.addAction(act_fit)

        tb.addSeparator()
        hint = QLabel("  Ctrl+scroll = zoom  │  Middle-drag = pan")
        hint.setObjectName("hint_label")
        tb.addWidget(hint)

    def _build_statusbar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)
        self._status = QLabel("Open an image to begin  (File → Open Image  or  Ctrl+O)")
        sb.addWidget(self._status)

    # ------------------------------------------------------------------
    # File ops
    # ------------------------------------------------------------------
    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tiff *.tif)")
        if not path:
            return
        self._image_path = path
        self._image_pil  = Image.open(path).convert("RGB")
        self._image_bgr  = cv2.cvtColor(np.array(self._image_pil), cv2.COLOR_RGB2BGR)
        self._canvas.load_image(self._image_bgr)
        h, w = self._image_bgr.shape[:2]
        self._status.setText(f"Loaded: {Path(path).name}  —  {w} × {h} px")

    def _save_project(self):
        if self._image_bgr is None:
            QMessageBox.information(self, "Nothing to Save", "Load an image first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "project.lively",
            f"LivelyAnimator Project (*{proj_io.PROJECT_EXT})")
        if not path:
            return
        regions = []
        for item in self._panel.get_all_regions():
            mask = self._canvas.get_region_mask(item["name"])
            if mask is not None:
                regions.append({**item, "mask": mask})
        try:
            proj_io.save_project(path, self._image_path, regions)
            self._status.setText(f"Project saved: {Path(path).name}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _load_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "",
            f"LivelyAnimator Project (*{proj_io.PROJECT_EXT})")
        if not path:
            return
        try:
            data = proj_io.load_project(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            return

        # Load image
        img_path = data.get("image_path", "")
        if img_path and Path(img_path).exists():
            self._image_path = img_path
            self._image_pil  = Image.open(img_path).convert("RGB")
            self._image_bgr  = cv2.cvtColor(
                np.array(self._image_pil), cv2.COLOR_RGB2BGR)
            self._canvas.load_image(self._image_bgr)
        else:
            QMessageBox.warning(
                self, "Image Not Found",
                f"Could not find:\n{img_path}\n\nLoad it manually.")

        # Restore regions
        for r in data.get("regions", []):
            self._panel.restore_region(r["name"], r["params"], r["color"])
            qc = QColor(*r["color"])
            self._canvas.add_region(r["name"], qc)
            if r.get("mask") is not None:
                self._canvas.set_region_mask(r["name"], r["mask"])

        self._status.setText(f"Project loaded: {Path(path).name}")

    # ------------------------------------------------------------------
    # Mode / view
    # ------------------------------------------------------------------
    def _set_mode(self, mode: str):
        self._act_paint.setChecked(mode == "paint")
        self._act_erase.setChecked(mode == "erase")
        self._canvas.set_mode(mode)

    def _fit_view(self):
        self._canvas.view.fitInView(
            self._canvas.scene.sceneRect(),
            Qt.AspectRatioMode.KeepAspectRatio)

    # ------------------------------------------------------------------
    # Region signals
    # ------------------------------------------------------------------
    def _on_region_selected(self, name: str):
        qc = None
        for item in self._panel.get_all_regions():
            if item["name"] == name:
                qc = QColor(*item["color"])
                break
        self._canvas.add_region(name, qc)
        self._canvas.set_active_region(name)
        self._status.setText(
            f"Active: '{name}'  —  paint a mask or use auto-segment")

    def _on_region_removed(self, name: str):
        self._canvas.remove_region(name)
        self._status.setText(f"Removed region '{name}'")

    def _on_mask_painted(self, name: str, mask: np.ndarray):
        self._status.setText(
            f"'{name}' — {int(mask.sum()):,} px selected")

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------
    def _run_segmentation(self, region_name: str, prompt: str):
        if self._image_pil is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        if self._seg_worker and self._seg_worker.isRunning():
            QMessageBox.information(
                self, "Busy", "Segmentation already running, please wait.")
            return

        if self._segmentor is None:
            self._status.setText(
                "Loading AI models — first run downloads ~900 MB …")
            self._load_worker = ModelLoadWorker("cuda")
            self._load_worker.done.connect(
                lambda seg: self._on_models_loaded(seg, region_name, prompt))
            self._load_worker.error.connect(self._on_segment_error)
            self._load_worker.start()
        else:
            self._start_segment_worker(region_name, prompt)

    def _on_models_loaded(self, seg: Segmentor, region_name: str, prompt: str):
        self._segmentor = seg
        self._status.setText("Models loaded ✓  —  segmenting …")
        self._start_segment_worker(region_name, prompt)

    def _start_segment_worker(self, region_name: str, prompt: str):
        self._status.setText(f"Segmenting '{prompt}' …")
        self._seg_worker = SegmentWorker(
            self._segmentor, self._image_pil, region_name, prompt)
        self._seg_worker.done.connect(self._on_segment_done)
        self._seg_worker.error.connect(self._on_segment_error)
        self._seg_worker.start()

    def _on_segment_done(self, name: str, mask: np.ndarray):
        self._canvas.set_region_mask(name, mask)
        self._status.setText(
            f"Segmented '{name}'  —  {int(mask.sum()):,} px  ✓")

    def _on_segment_error(self, msg: str):
        QMessageBox.critical(self, "Segmentation Error", msg)
        self._status.setText("Segmentation failed.")

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------
    def _open_preview(self):
        if self._image_bgr is None:
            QMessageBox.information(self, "No Image", "Load an image first.")
            return
        regions = self._collect_regions()
        if not regions:
            QMessageBox.information(
                self, "No Regions",
                "Add a region, paint or segment a mask, then preview.")
            return
        from .preview_dialog import PreviewDialog
        dlg = PreviewDialog(self._image_bgr, regions, self)
        dlg.exec()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def _export(self, output_path: str, n_frames: int, fps: int):
        if self._image_bgr is None:
            QMessageBox.information(self, "No Image", "Load an image first.")
            return
        regions = self._collect_regions()
        if not regions:
            QMessageBox.information(
                self, "Nothing to Export",
                "No regions with non-empty masks found.")
            return

        exporter      = Exporter(self._image_bgr, regions)
        self._progress = QProgressDialog(
            "Rendering frames…", "Cancel", 0, n_frames, self)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(0)

        self._export_worker = ExportWorker(exporter, output_path, n_frames, fps)
        self._export_worker.progress.connect(
            lambda cur, _: self._progress.setValue(cur))
        self._export_worker.finished.connect(self._on_export_done)
        self._export_worker.error.connect(self._on_export_error)
        self._progress.canceled.connect(self._export_worker.terminate)
        self._export_worker.start()
        self._status.setText("Exporting …")

    def _on_export_done(self, path: str):
        self._progress.close()
        self._status.setText(f"Exported: {path}  ✓")
        QMessageBox.information(
            self, "Export Complete",
            f"Wallpaper saved:\n{path}\n\n"
            "Load it in Lively Wallpaper → Local → ＋ → Select file.")

    def _on_export_error(self, msg: str):
        self._progress.close()
        self._status.setText("Export failed.")
        QMessageBox.critical(self, "Export Error", msg)

    # ------------------------------------------------------------------
    def _collect_regions(self) -> list[Region]:
        out = []
        for item in self._panel.get_all_regions():
            mask = self._canvas.get_region_mask(item["name"])
            if mask is not None and mask.any():
                out.append(Region(
                    name   = item["name"],
                    mask   = mask.astype(bool),
                    params = item["params"],
                    color  = item["color"],
                ))
        return out
