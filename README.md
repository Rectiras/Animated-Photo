# LivelyAnimator

**Take any photo and animate specific regions — capes, clouds, hair, fire, water — then export as a seamless looping MP4 wallpaper for [Lively Wallpaper](https://rocksdanister.github.io/lively/).**

![workflow: open image → paint / segment mask → set animation type → export MP4 → Lively Wallpaper]

---

## How it works

1. **Segment** — select which pixels to animate, either by typing a text prompt (AI does the work) or by painting a mask with a brush.
2. **Animate** — choose an animation style (cloth, cloud, fire, water, wave) and tune the parameters.
3. **Export** — render a seamless looping MP4 and drop it into Lively Wallpaper.

Regions you do **not** mask are left pixel-perfect and unchanged. Multiple regions can be animated simultaneously with independent settings.

---

## Prerequisites

### 1. Operating system
Windows 10 / 11 (64-bit). Linux works too; macOS is CPU-only (no CUDA).

### 2. Python 3.11 or 3.12
Download from https://www.python.org/downloads/  
During install tick **"Add Python to PATH"**.

Verify in a terminal:
```
python --version
```

### 3. NVIDIA GPU + CUDA (for AI segmentation and fast export)

> If you skip CUDA the app still works — segmentation just runs on CPU, which is 10–20× slower. All other features (painting, animation, export) are unaffected.

#### Step 3a — Install / update the NVIDIA driver
1. Open **NVIDIA GeForce Experience** or visit https://www.nvidia.com/drivers
2. Download and install the latest Game Ready or Studio driver for your GPU.
3. Reboot.

Verify the driver is working:
```
nvidia-smi
```
You should see your GPU name and a `CUDA Version` number (e.g. `12.4`).  
Note that `CUDA Version` shown by `nvidia-smi` is the *maximum supported* version, not what's installed.

#### Step 3b — Install the CUDA Toolkit
You only need the toolkit if you are building CUDA extensions yourself — **PyTorch ships with its own bundled CUDA libraries**, so for this app you can skip the standalone CUDA Toolkit installer.

If you want it anyway (useful for other projects):
- Download from https://developer.nvidia.com/cuda-downloads
- Choose: Windows → x86_64 → your Windows version → exe (local)
- The 12.x series is recommended.

#### Step 3c — Verify PyTorch can see the GPU (after install below)
```python
import torch
print(torch.cuda.is_available())   # True
print(torch.cuda.get_device_name(0))
```

### 4. ffmpeg (for H.264 re-encode — strongly recommended)
Lively Wallpaper requires H.264 + yuv420p. Without ffmpeg the export falls back to mp4v which may look washed out.

1. Download from https://www.gyan.dev/ffmpeg/builds/ → `ffmpeg-release-essentials.zip`
2. Extract and place `ffmpeg.exe` somewhere permanent, e.g. `C:\ffmpeg\bin\`
3. Add that folder to your **PATH**:
   - Search for **"Edit the system environment variables"**
   - Click **Environment Variables** → select **Path** → **Edit** → **New** → paste the path
4. Open a new terminal and confirm:
   ```
   ffmpeg -version
   ```

---

## Installation

```bat
REM 1. Clone or unzip the project
cd lively_animator

REM 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate

REM 3. Install PyTorch with CUDA 12.1 support
REM    Check https://pytorch.org/get-started/locally/ for the right command
REM    for your CUDA version. Example for CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

REM    For CUDA 11.8:
REM    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

REM    For CPU only (no GPU):
REM    pip install torch torchvision

REM 4. Install remaining dependencies
pip install -r requirements.txt
```

### Choosing the right PyTorch CUDA version

| nvidia-smi shows | Use `cu121` | Use `cu118` |
|---|---|---|
| CUDA 12.x | ✅ Recommended | ✅ Also works |
| CUDA 11.x | ❌ | ✅ Recommended |
| No NVIDIA GPU | CPU install | CPU install |

Find the exact command for your setup at: https://pytorch.org/get-started/locally/

---

## Running the app

```bat
REM Make sure the venv is active
.venv\Scripts\activate

python main.py
```

On first use the AI segmentation models are downloaded automatically (~900 MB total, stored in `~/.cache/huggingface`). This only happens once.

---

## Usage walkthrough

### Step 1 — Open an image
**File → Open Image** or `Ctrl+O`. Any PNG, JPG, WEBP, BMP, or TIFF works.

### Step 2 — Add a region
Click **＋ Add** in the Regions panel. A colour-coded entry appears.

### Step 3 — Define the mask

You have two methods and can combine them freely:

#### Auto-segment (AI)
1. Make sure the region is selected in the list.
2. Type a text description in the prompt box:
   - `cape` — selects a superhero's cape
   - `clouds . sky` — selects both clouds and sky (use ` . ` to separate multiple labels)
   - `hair . scarf` — selects hair and scarf together
3. Click **🔍 Segment Active Region**.
4. The AI runs GroundingDINO (detects bounding boxes) then SAM 2 (generates the pixel mask).

#### Manual brush
1. Select the **🖌️ Paint** tool in the toolbar.
2. Click and drag over the image to paint the mask.
3. Use **⬜ Erase** to remove parts.
4. Adjust **Brush size** with the slider.
5. Use **⇄ Invert** to flip selected/unselected pixels.

### Step 4 — Set animation type and parameters

| Parameter | What it does |
|---|---|
| **Type** | Animation style — see table below |
| **Speed** | How fast the animation cycles (0.1 = slow drift, 3.0 = rapid flutter) |
| **Amplitude (px)** | Maximum pixel displacement (8–15 px = subtle, 25+ px = dramatic) |
| **Turbulence** | How organic and chaotic the motion is (0 = pure sine, 1 = fully noisy) |
| **Wind / Drift** | Directional bias strength (clouds drifting right, cape blown sideways) |
| **Direction (°)** | Wave direction in degrees (Generic Wave only) |
| **Fix top edge** | Cloth: anchors the top of the mask so only the free end flaps |

**Animation types:**

| Type | Best for | Notes |
|---|---|---|
| 🎭 Cloth / Cape | Capes, flags, fabric, scarves, skirts | Fix top edge = top anchored like a hung fabric |
| ☁️ Cloud / Smoke | Clouds, fog, mist, smoke | Slow horizontal drift + organic turbulence |
| 🔥 Fire / Flame | Fire, energy auras, rising heat | Upward turbulent motion |
| 💧 Water / Ripple | Water surfaces, reflections, puddles | Ripple displacement map |
| 〰️ Generic Wave | Anything else (hair, grass, trees) | Directional sinusoidal wave |

**Good starting values:**

| Subject | Type | Speed | Amplitude | Turbulence |
|---|---|---|---|---|
| Cape (gentle) | Cloth | 0.8 | 10 | 0.3 |
| Cape (stormy) | Cloth | 1.8 | 20 | 0.6 |
| Clouds | Cloud | 0.4 | 8 | 0.6 |
| Flames | Fire | 1.5 | 15 | 0.8 |
| Water surface | Water | 1.0 | 6 | 0.2 |
| Hair | Wave | 1.2 | 12 | 0.4 |

### Step 5 — Preview
Click **▶ Preview** (or the button in the Export panel). A preview dialog opens that renders 60 frames in a background thread — the UI stays responsive. Use the scrubber to inspect individual frames, or let it play back in real time. Adjust parameters and re-preview as many times as needed.

### Step 6 — Export
1. Click **…** to choose an output path, or type one directly.
2. Set **Frames** and **FPS**:
   - 120 fr @ 30 fps = 4 s loop (default, good for most cases)
   - 240 fr @ 30 fps = 8 s loop (smoother, longer)
   - 60 fr @ 60 fps = 1 s loop (short, very smooth)
3. Click **💾 Export MP4**.

The renderer runs in a background thread. A progress bar shows frame count.

### Step 7 — Set as Lively Wallpaper
1. Open **Lively Wallpaper**.
2. Click **+** (Add Wallpaper) → **Local** → navigate to your exported `.mp4`.
3. Select it and click **OK**.

---

## Save / Load projects

**File → Save Project** saves a `.lively` file containing:
- The path to your original image
- All region masks (as compressed numpy arrays)
- All animation parameters and colors

**File → Open Project** restores everything to the exact state you saved.

---

## Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl+O` | Open image |
| `Ctrl+S` | Save project |
| `Ctrl+Shift+O` | Open project |
| `Ctrl+0` | Fit image to window |
| `Ctrl + scroll wheel` | Zoom in / out |
| `Middle mouse + drag` | Pan |
| Double-click region name | Rename region |

---

## Troubleshooting

### `torch.cuda.is_available()` returns `False`
- Make sure you installed the CUDA version of PyTorch, not the CPU-only build.
- Run `nvidia-smi` — if it fails, reinstall the NVIDIA driver.
- Confirm your `nvidia-smi` CUDA version matches the PyTorch build (e.g. `cu121`).

### Models fail to download (segmentation error on first use)
- Check your internet connection.
- HuggingFace models are stored in `~/.cache/huggingface`. If the folder is partial, delete it and retry.
- If you are behind a corporate proxy, set `HTTPS_PROXY` before running.

### Export produces a washed-out or green-tinted video in Lively
- ffmpeg is missing or not on PATH. Install it (see Prerequisites §4).
- Without ffmpeg the exporter falls back to `mp4v` which some players decode incorrectly.

### Segmentation selects the wrong area
- Be more specific in the prompt: `red superhero cape` rather than just `cape`.
- Use multiple labels: `cape . cloak` to catch both terms.
- Use the manual brush to refine the AI mask.
- Lower the `box_threshold` in `core/segmentation.py` if detections are being missed (default 0.30).

### The app is slow to start the first time
- The first time you click **🔍 Segment**, the AI models are downloaded (~900 MB). Subsequent starts load from cache in seconds.

### PyQt6 not found / import errors
- Make sure the virtual environment is activated: `.venv\Scripts\activate`
- Rerun `pip install -r requirements.txt`

---

## Project structure

```
lively_animator/
├── main.py                   Entry point
├── requirements.txt          Python dependencies
├── README.md                 This file
│
├── core/
│   ├── animation_engine.py   Displacement field generators (cloth, cloud, fire…)
│   ├── segmentation.py       GroundingDINO + SAM 2 pipeline
│   ├── exporter.py           Frame compositor + MP4 writer
│   └── project.py            Save / load .lively project files
│
└── ui/
    ├── main_window.py        Application shell, toolbar, menus, worker threads
    ├── canvas_widget.py      Image display + mask painting (QGraphicsView)
    ├── region_panel.py       Region list + animation parameters + export controls
    ├── preview_dialog.py     Threaded animated preview dialog
    └── style.py              Dark Fusion stylesheet
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` + `torchvision` | GPU tensor compute, model inference |
| `transformers` | GroundingDINO + SAM 2 model wrappers |
| `accelerate` | HuggingFace model loading helper |
| `PyQt6` | Desktop UI |
| `opencv-python` | Image warp, colour conversion, video writing |
| `Pillow` | Image loading |
| `numpy` | Array math |
| `scipy` | Distance transforms (cloth weight maps) |
| `imageio` / `imageio-ffmpeg` | Optional alternative video backend |
| `ffmpeg` (external binary) | H.264 re-encode for Lively compatibility |
