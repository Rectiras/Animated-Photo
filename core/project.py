"""
project.py
----------
Save and load the full editor state to / from a .lively project file.

Format: ZIP archive containing
  manifest.json   –  metadata, region list, animation params
  masks/<name>.npy  –  one float32 mask per region
"""

from __future__ import annotations

import json
import zipfile
import io
import numpy as np
from dataclasses import asdict
from pathlib import Path

from core.animation_engine import AnimationParams

PROJECT_EXT = ".lively"
MANIFEST    = "manifest.json"


# ---------------------------------------------------------------------------
def save_project(
    path: str,
    image_path: str,
    regions: list[dict],          # [{name, params, color, mask_array}, …]
):
    """
    Serialize project to *path* (should end in .lively).

    regions item keys:
      name   : str
      params : AnimationParams
      color  : (R, G, B) ints
      mask   : np.ndarray float32 H×W
    """
    manifest = {
        "version":    1,
        "image_path": str(image_path),
        "regions":    [],
    }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in regions:
            p_dict = {
                "anim_type":  r["params"].anim_type,
                "speed":      r["params"].speed,
                "amplitude":  r["params"].amplitude,
                "direction":  r["params"].direction,
                "turbulence": r["params"].turbulence,
                "wind":       r["params"].wind,
                "edge_fixed": r["params"].edge_fixed,
                "secondary":  r["params"].secondary,
            }
            manifest["regions"].append({
                "name":   r["name"],
                "color":  list(r["color"]),
                "params": p_dict,
            })

            # Save mask as .npy inside the ZIP
            buf = io.BytesIO()
            np.save(buf, r["mask"].astype(np.float32))
            zf.writestr(f"masks/{r['name']}.npy", buf.getvalue())

        zf.writestr(MANIFEST, json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
def load_project(path: str) -> dict:
    """
    Load project from *path*.

    Returns
    -------
    {
      "image_path": str,
      "regions": [{name, params, color, mask}, …]
    }
    """
    result = {"image_path": "", "regions": []}

    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST))
        result["image_path"] = manifest.get("image_path", "")

        for r in manifest.get("regions", []):
            # Reconstruct AnimationParams
            pd = r.get("params", {})
            params = AnimationParams(
                anim_type  = pd.get("anim_type",  "wave"),
                speed      = pd.get("speed",      1.0),
                amplitude  = pd.get("amplitude",  10.0),
                direction  = pd.get("direction",  0.0),
                turbulence = pd.get("turbulence", 0.5),
                wind       = pd.get("wind",       1.0),
                edge_fixed = pd.get("edge_fixed", True),
                secondary  = pd.get("secondary",  0.5),
            )

            # Load mask
            mask_key = f"masks/{r['name']}.npy"
            if mask_key in zf.namelist():
                buf  = io.BytesIO(zf.read(mask_key))
                mask = np.load(buf)
            else:
                mask = None

            result["regions"].append({
                "name":   r["name"],
                "color":  tuple(r.get("color", [255, 80, 80])),
                "params": params,
                "mask":   mask,
            })

    return result
