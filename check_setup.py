"""
check_setup.py
Run this first:  python check_setup.py
It will tell you exactly what is wrong and how to fix it.
"""
import sys
import os

here = os.path.dirname(os.path.abspath(__file__))
print(f"\n{'='*60}")
print(f"  LivelyAnimator Setup Check")
print(f"{'='*60}")
print(f"\n  Script location : {here}")
print(f"  Python          : {sys.executable}")
print(f"  sys.path[0]     : {sys.path[0]}")

print(f"\n--- Folder contents of {here} ---")
try:
    entries = os.listdir(here)
    for e in sorted(entries):
        full = os.path.join(here, e)
        kind = "DIR " if os.path.isdir(full) else "FILE"
        print(f"  [{kind}]  {e}")
except Exception as ex:
    print(f"  ERROR listing folder: {ex}")

print("\n--- Checking required structure ---")
required = [
    ("ui",                    "folder"),
    ("ui/__init__.py",        "file"),
    ("ui/main_window.py",     "file"),
    ("ui/canvas_widget.py",   "file"),
    ("ui/region_panel.py",    "file"),
    ("ui/preview_dialog.py",  "file"),
    ("ui/style.py",           "file"),
    ("core",                  "folder"),
    ("core/__init__.py",      "file"),
    ("core/animation_engine.py", "file"),
    ("core/segmentation.py",  "file"),
    ("core/exporter.py",      "file"),
    ("core/project.py",       "file"),
]

all_ok = True
for rel, kind in required:
    full = os.path.join(here, rel)
    exists = os.path.isdir(full) if kind == "folder" else os.path.isfile(full)
    status = "  OK" if exists else "MISSING"
    if not exists:
        all_ok = False
    print(f"  [{status}]  {rel}")

print("\n--- Checking installed packages ---")
packages = ["PyQt6", "cv2", "numpy", "PIL", "scipy", "torch"]
for pkg in packages:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "?")
        print(f"  [ OK ]  {pkg}  ({ver})")
    except ImportError:
        print(f"  [MISS]  {pkg}  <-- not installed")
        all_ok = False

print(f"\n{'='*60}")
if all_ok:
    print("  Everything looks good — try running main.py again.")
else:
    print("  Problems found — fix the MISSING items above, then retry.")
print(f"{'='*60}\n")