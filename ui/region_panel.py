"""
region_panel.py  (v2 – fixed)
------------------------------
Fixes vs v1:
  • All spinbox valueChanged signals now wired to _update_params
  • Color picker button per region (emits region_color_changed)
  • region_removed(name) signal so canvas can clean up
  • Duplicate-name guard in _add_region
  • Double-click to rename a region
  • Invert-mask and overlay-opacity controls
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QComboBox, QSlider, QDoubleSpinBox, QCheckBox,
    QLineEdit, QGroupBox, QSpinBox, QFileDialog, QColorDialog,
    QFrame, QScrollArea, QInputDialog, QMessageBox
)
from PyQt6.QtGui import QColor
from PyQt6.QtCore import Qt, pyqtSignal

from core.animation_engine import AnimationType, AnimationParams, PRESETS


def _hr() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFrameShadow(QFrame.Shadow.Sunken)
    return f


class RegionItem(QListWidgetItem):
    PALETTE = [
        QColor(255,  80,  80),
        QColor( 80, 180, 255),
        QColor( 80, 255, 120),
        QColor(255, 200,  60),
        QColor(200,  80, 255),
        QColor(255, 140,  40),
    ]
    _counter = 0

    def __init__(self, name: str, color: QColor | None = None):
        super().__init__(name)
        if color is None:
            color = self.PALETTE[RegionItem._counter % len(self.PALETTE)]
        RegionItem._counter += 1
        self.region_name = name
        self.color       = color
        self.params      = AnimationParams()
        self.setForeground(color)


class RegionPanel(QWidget):
    region_selected       = pyqtSignal(str)
    region_removed        = pyqtSignal(str)
    region_color_changed  = pyqtSignal(str, QColor)
    region_renamed        = pyqtSignal(str, str)
    segment_requested     = pyqtSignal(str, str)
    invert_mask_requested = pyqtSignal(str)
    preview_requested     = pyqtSignal()
    export_requested      = pyqtSignal(str, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(360)
        self.setMaximumWidth(480)
        self._items: dict[str, RegionItem] = {}
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addWidget(self._build_region_list())
        root.addWidget(_hr())
        root.addWidget(self._build_seg_group())
        root.addWidget(_hr())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner     = QWidget()
        inner_lay = QVBoxLayout(inner)
        inner_lay.setContentsMargins(0, 0, 0, 0)
        inner_lay.addWidget(self._build_anim_group())
        inner_lay.addWidget(self._build_mask_tools())
        inner_lay.addStretch()
        scroll.setWidget(inner)
        root.addWidget(scroll, stretch=1)

        root.addWidget(_hr())
        root.addWidget(self._build_export_group())

    # ── Region list ────────────────────────────────────────────────
    def _build_region_list(self) -> QGroupBox:
        grp = QGroupBox("Regions  (double-click to rename)")
        lay = QVBoxLayout(grp)
        self._list = QListWidget()
        self._list.setMaximumHeight(140)
        self._list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._list.currentItemChanged.connect(self._on_item_changed)
        self._list.itemDoubleClicked.connect(self._rename_region)
        lay.addWidget(self._list)
        row = QHBoxLayout()
        for label, slot in [("＋ Add", self._add_region),
                             ("－ Remove", self._remove_region),
                             ("🎨 Color", self._pick_color)]:
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            row.addWidget(btn)
        lay.addLayout(row)
        return grp

    # ── Segmentation ───────────────────────────────────────────────
    def _build_seg_group(self) -> QGroupBox:
        grp = QGroupBox("Auto-Segment  (GroundingDINO + SAM 2)")
        lay = QVBoxLayout(grp)
        lay.addWidget(QLabel('Prompt – separate labels with  " . "'))
        self._prompt_edit = QLineEdit()
        self._prompt_edit.setPlaceholderText("cape . clouds . hair")
        lay.addWidget(self._prompt_edit)
        btn = QPushButton("🔍  Segment Active Region")
        btn.setToolTip("First call downloads ~900 MB of model weights")
        btn.clicked.connect(self._run_segment)
        lay.addWidget(btn)
        return grp

    # ── Animation parameters ───────────────────────────────────────
    def _build_anim_group(self) -> QGroupBox:
        grp = QGroupBox("Animation Parameters")
        lay = QVBoxLayout(grp)

        # Preset picker
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Preset:"))
        self._preset_combo = QComboBox()
        self._preset_combo.addItem("— choose a preset —", None)
        for p in PRESETS:
            self._preset_combo.addItem(f"{p.emoji}  {p.label}", p)
        self._preset_combo.setToolTip("Apply a ready-made parameter set")
        self._preset_combo.currentIndexChanged.connect(self._apply_preset)
        prow.addWidget(self._preset_combo, stretch=1)
        lay.addLayout(prow)
        lay.addWidget(_hr())

        # Type combo
        row = QHBoxLayout()
        row.addWidget(QLabel("Type:"))
        self._anim_combo = QComboBox()
        for key in AnimationType.ALL:
            label = AnimationType.DISPLAY[key]
            hint  = AnimationType.HINTS.get(key, "")
            self._anim_combo.addItem(label, key)
            self._anim_combo.setItemData(
                self._anim_combo.count() - 1, hint,
                role=Qt.ItemDataRole.ToolTipRole)
        self._anim_combo.currentIndexChanged.connect(self._update_params)
        row.addWidget(self._anim_combo, stretch=1)
        lay.addLayout(row)

        self._spn_speed     = self._dspin(lay, "Speed",            0.1, 5.0,   1.0,  0.1)
        self._spn_amplitude = self._dspin(lay, "Amplitude (px)",   1.0, 60.0,  10.0, 0.5)
        self._spn_turb      = self._dspin(lay, "Turbulence",       0.0, 1.0,   0.5,  0.05)
        self._spn_wind      = self._dspin(lay, "Wind / Drift",     0.0, 3.0,   1.0,  0.1)
        self._spn_dir       = self._dspin(lay, "Direction (°)",    0.0, 360.0, 0.0,  5.0)
        self._spn_secondary = self._dspin(lay, "Secondary param",  0.0, 30.0,  0.5,  0.5)
        self._spn_secondary.setToolTip(
            "Shimmer: spatial frequency scale\n"
            "Sparkle: number of sparkle layers\n"
            "Pulse: beat count (1=single, 2=heartbeat)")

        # Connect every spinbox
        for spn in (self._spn_speed, self._spn_amplitude, self._spn_turb,
                    self._spn_wind, self._spn_dir, self._spn_secondary):
            spn.valueChanged.connect(self._update_params)

        self._chk_fixed = QCheckBox("Fix top edge  (anchors cloth/cape at top)")
        self._chk_fixed.setChecked(True)
        self._chk_fixed.stateChanged.connect(self._update_params)
        lay.addWidget(self._chk_fixed)

        lay.addWidget(_hr())

        # Brush size
        brow = QHBoxLayout()
        brow.addWidget(QLabel("Brush:"))
        self._brush_slider = QSlider(Qt.Orientation.Horizontal)
        self._brush_slider.setRange(4, 150)
        self._brush_slider.setValue(20)
        self._brush_lbl = QLabel("20 px")
        self._brush_slider.valueChanged.connect(
            lambda v: self._brush_lbl.setText(f"{v} px"))
        brow.addWidget(self._brush_slider, stretch=1)
        brow.addWidget(self._brush_lbl)
        lay.addLayout(brow)

        # Mask overlay opacity
        orow = QHBoxLayout()
        orow.addWidget(QLabel("Overlay:"))
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(0, 255)
        self._opacity_slider.setValue(140)
        self._opacity_lbl = QLabel("55%")
        self._opacity_slider.valueChanged.connect(
            lambda v: self._opacity_lbl.setText(f"{round(v / 255 * 100)}%"))
        orow.addWidget(self._opacity_slider, stretch=1)
        orow.addWidget(self._opacity_lbl)
        lay.addLayout(orow)

        return grp

    # ── Mask tools ─────────────────────────────────────────────────
    def _build_mask_tools(self) -> QGroupBox:
        grp = QGroupBox("Mask Tools")
        lay = QHBoxLayout(grp)
        btn_inv   = QPushButton("⇄ Invert")
        btn_clear = QPushButton("✕ Clear")
        btn_inv.setToolTip("Swap selected / unselected pixels")
        btn_clear.setToolTip("Erase the whole mask for this region")
        btn_inv.clicked.connect(self._invert_mask)
        btn_clear.clicked.connect(self._request_clear)
        lay.addWidget(btn_inv)
        lay.addWidget(btn_clear)
        return grp

    # ── Export ─────────────────────────────────────────────────────
    def _build_export_group(self) -> QGroupBox:
        grp = QGroupBox("Export to MP4")
        lay = QVBoxLayout(grp)

        prow = QHBoxLayout()
        self._out_edit = QLineEdit()
        self._out_edit.setPlaceholderText("wallpaper.mp4")
        btn_browse = QPushButton("…")
        btn_browse.setFixedWidth(30)
        btn_browse.clicked.connect(self._browse_output)
        prow.addWidget(self._out_edit, stretch=1)
        prow.addWidget(btn_browse)
        lay.addLayout(prow)

        frow = QHBoxLayout()
        frow.addWidget(QLabel("Frames:"))
        self._spn_frames = QSpinBox()
        self._spn_frames.setRange(12, 600)
        self._spn_frames.setValue(120)
        self._spn_frames.setSuffix(" fr")
        frow.addWidget(self._spn_frames)
        frow.addSpacing(10)
        frow.addWidget(QLabel("FPS:"))
        self._spn_fps = QSpinBox()
        self._spn_fps.setRange(12, 60)
        self._spn_fps.setValue(30)
        frow.addWidget(self._spn_fps)
        lay.addLayout(frow)

        self._dur_lbl = QLabel()
        self._spn_frames.valueChanged.connect(self._update_dur_lbl)
        self._spn_fps.valueChanged.connect(self._update_dur_lbl)
        self._update_dur_lbl()
        lay.addWidget(self._dur_lbl)

        brow = QHBoxLayout()
        btn_prev = QPushButton("▶ Preview")
        btn_exp  = QPushButton("💾 Export MP4")
        btn_prev.clicked.connect(self.preview_requested.emit)
        btn_exp.clicked.connect(self._trigger_export)
        brow.addWidget(btn_prev)
        brow.addWidget(btn_exp)
        lay.addLayout(brow)
        return grp

    # ── Helpers ────────────────────────────────────────────────────
    def _dspin(self, layout, label: str, lo: float, hi: float,
               val: float, step: float) -> QDoubleSpinBox:
        row = QHBoxLayout()
        row.addWidget(QLabel(f"{label}:"))
        spn = QDoubleSpinBox()
        spn.setRange(lo, hi)
        spn.setValue(val)
        spn.setSingleStep(step)
        spn.setDecimals(2)
        row.addWidget(spn, stretch=1)
        layout.addLayout(row)
        return spn

    # ── Public API ─────────────────────────────────────────────────
    def get_all_regions(self) -> list[dict]:
        return [
            {"name": n, "params": i.params,
             "color": (i.color.red(), i.color.green(), i.color.blue())}
            for n, i in self._items.items()
        ]

    def get_brush_size(self) -> int:
        return self._brush_slider.value()

    def get_overlay_alpha(self) -> int:
        return self._opacity_slider.value()

    def restore_region(self, name: str, params: AnimationParams,
                       color: tuple[int, int, int]):
        qc   = QColor(*color)
        item = RegionItem(name, qc)
        item.params = params
        self._items[name] = item
        self._list.addItem(item)
        self._list.setCurrentItem(item)
    # ── Internal slots ─────────────────────────────────────────────
    def _add_region(self):
        n, base = len(self._items) + 1, "Region"
        name = f"{base} {n}"
        while name in self._items:
            n += 1
            name = f"{base} {n}"
        item = RegionItem(name)
        self._items[name] = item
        self._list.addItem(item)
        self._list.setCurrentItem(item)

    def _remove_region(self):
        item = self._list.currentItem()
        if not isinstance(item, RegionItem):
            return
        name = item.region_name
        self._list.takeItem(self._list.row(item))
        self._items.pop(name, None)
        self.region_removed.emit(name)

    def _rename_region(self, item: QListWidgetItem):
        if not isinstance(item, RegionItem):
            return
        old = item.region_name
        new, ok = QInputDialog.getText(self, "Rename", "New name:", text=old)
        if not ok or not new.strip() or new == old:
            return
        new = new.strip()
        if new in self._items:
            QMessageBox.warning(self, "Name Taken", f"'{new}' already exists.")
            return
        item.setText(new)
        item.region_name = new
        self._items[new] = self._items.pop(old)
        self.region_renamed.emit(old, new)

    def _pick_color(self):
        item = self._list.currentItem()
        if not isinstance(item, RegionItem):
            return
        c = QColorDialog.getColor(item.color, self, "Region Color")
        if not c.isValid():
            return
        item.color = c
        item.setForeground(c)
        self.region_color_changed.emit(item.region_name, c)

    def _on_item_changed(self, current, _previous):
        if not isinstance(current, RegionItem) or self._updating:
            return
        self._updating = True
        p = current.params
        self._anim_combo.setCurrentIndex(
            max(0, self._anim_combo.findData(p.anim_type)))
        self._spn_speed.setValue(p.speed)
        self._spn_amplitude.setValue(p.amplitude)
        self._spn_turb.setValue(p.turbulence)
        self._spn_wind.setValue(p.wind)
        self._spn_dir.setValue(p.direction)
        self._spn_secondary.setValue(p.secondary)
        self._chk_fixed.setChecked(p.edge_fixed)
        self._preset_combo.setCurrentIndex(0)
        self._updating = False
        self.region_selected.emit(current.region_name)

    def _update_params(self):
        if self._updating:
            return
        item = self._list.currentItem()
        if not isinstance(item, RegionItem):
            return
        p            = item.params
        p.anim_type  = self._anim_combo.currentData()
        p.speed      = self._spn_speed.value()
        p.amplitude  = self._spn_amplitude.value()
        p.turbulence = self._spn_turb.value()
        p.wind       = self._spn_wind.value()
        p.direction  = self._spn_dir.value()
        p.secondary  = self._spn_secondary.value()
        p.edge_fixed = self._chk_fixed.isChecked()

    def _apply_preset(self, idx: int):
        if self._updating or idx <= 0:
            return
        preset = self._preset_combo.itemData(idx)
        if preset is None:
            return
        item = self._list.currentItem()
        if not isinstance(item, RegionItem):
            return
        item.params = AnimationParams(
            anim_type  = preset.params.anim_type,
            speed      = preset.params.speed,
            amplitude  = preset.params.amplitude,
            direction  = preset.params.direction,
            turbulence = preset.params.turbulence,
            wind       = preset.params.wind,
            edge_fixed = preset.params.edge_fixed,
            secondary  = preset.params.secondary,
        )
        self._updating = True
        p = item.params
        self._anim_combo.setCurrentIndex(
            max(0, self._anim_combo.findData(p.anim_type)))
        self._spn_speed.setValue(p.speed)
        self._spn_amplitude.setValue(p.amplitude)
        self._spn_turb.setValue(p.turbulence)
        self._spn_wind.setValue(p.wind)
        self._spn_dir.setValue(p.direction)
        self._spn_secondary.setValue(p.secondary)
        self._chk_fixed.setChecked(p.edge_fixed)
        self._updating = False

    def _run_segment(self):
        item   = self._list.currentItem()
        prompt = self._prompt_edit.text().strip()
        if isinstance(item, RegionItem) and prompt:
            self._update_params()
            self.segment_requested.emit(item.region_name, prompt)

    def _invert_mask(self):
        item = self._list.currentItem()
        if isinstance(item, RegionItem):
            self.invert_mask_requested.emit(item.region_name)

    def _request_clear(self):
        item = self._list.currentItem()
        if isinstance(item, RegionItem):
            self.region_selected.emit(item.region_name)   # main window clears

    def _browse_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save MP4", "wallpaper.mp4", "Video (*.mp4)")
        if path:
            self._out_edit.setText(path)

    def _trigger_export(self):
        self._update_params()
        path = self._out_edit.text().strip() or "wallpaper.mp4"
        self.export_requested.emit(
            path, self._spn_frames.value(), self._spn_fps.value())

    def _update_dur_lbl(self):
        dur = self._spn_frames.value() / max(1, self._spn_fps.value())
        self._dur_lbl.setText(
            f"≈ {dur:.1f} s loop  "
            f"({self._spn_frames.value()} fr @ {self._spn_fps.value()} fps)")
