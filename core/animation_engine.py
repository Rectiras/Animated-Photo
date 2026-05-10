"""
animation_engine.py  (v3)
--------------------------
Displacement-field animation for arbitrary masked image regions.
All generators are phase-cyclic (frame 0 == frame N) for seamless MP4 loops.

Animation types
---------------
  CLOTH    – cape, flag, fabric, scarf, curtain
  CLOUD    – clouds, smoke, fog, mist, steam
  FIRE     – flames, dragon fire, energy beams, explosion edges
  WATER    – ocean surface, ripples, puddles, reflections
  WAVE     – trees, grass, hair, gentle hills (generic directional)
  SHIMMER  – dragon scales, aurora, magic auras, metallic surfaces, stained glass
  FLOW     – waterfalls, lava, rivers, rain curtains, aurora curtains
  SPARKLE  – stars, embers, fireflies, magic dust, snow glints
  PULSE    – glowing orbs, living creatures, heartbeats, magical circles, eyes
"""

from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass
from scipy.ndimage import distance_transform_edt, center_of_mass


# ---------------------------------------------------------------------------
# Animation type registry
# ---------------------------------------------------------------------------
class AnimationType:
    CLOTH   = "cloth"
    CLOUD   = "cloud"
    FIRE    = "fire"
    WATER   = "water"
    WAVE    = "wave"
    SHIMMER = "shimmer"
    FLOW    = "flow"
    SPARKLE = "sparkle"
    PULSE   = "pulse"

    ALL = [CLOTH, CLOUD, FIRE, WATER, WAVE, SHIMMER, FLOW, SPARKLE, PULSE]

    DISPLAY = {
        CLOTH:   "🎭  Cloth / Fabric",
        CLOUD:   "☁️  Cloud / Smoke",
        FIRE:    "🔥  Fire / Flame",
        WATER:   "💧  Water / Ripple",
        WAVE:    "〰️  Wind / Wave",
        SHIMMER: "✨  Shimmer / Aurora",
        FLOW:    "🌊  Flow / Waterfall",
        SPARKLE: "⭐  Sparkle / Stars",
        PULSE:   "💫  Pulse / Breathe",
    }

    # Tooltip shown in the UI for each type
    HINTS = {
        CLOTH:   "Cape, flag, fabric, scarf, curtain, banner",
        CLOUD:   "Clouds, smoke, fog, mist, dust clouds",
        FIRE:    "Flames, dragon fire, energy beams, explosions",
        WATER:   "Ocean surface, ripples, puddles, reflections",
        WAVE:    "Trees, grass, mountains, gentle hills, hair in wind",
        SHIMMER: "Dragon scales, aurora borealis, magic auras, stained glass, metal",
        FLOW:    "Waterfall, river, lava flow, rain curtain, aurora sheet",
        SPARKLE: "Stars, fireflies, embers, magic dust, snow glints, bokeh",
        PULSE:   "Glowing orb, dragon eye, heart, magical circle, living aura",
    }


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class AnimationParams:
    anim_type:  str   = AnimationType.WAVE
    speed:      float = 1.0    # Temporal frequency
    amplitude:  float = 10.0   # Max pixel displacement (px)
    direction:  float = 90.0   # Degrees: 0=right, 90=down, 180=left, 270=up
    turbulence: float = 0.5    # 0..1 organic noise mix
    wind:       float = 1.0    # Directional drift strength
    edge_fixed: bool  = True   # CLOTH: pin one edge (top by default)
    secondary:  float = 0.5    # Type-specific secondary parameter


# ---------------------------------------------------------------------------
# Preset library
# ---------------------------------------------------------------------------
@dataclass
class Preset:
    label:  str
    emoji:  str
    params: AnimationParams
    tip:    str = ""


PRESETS: list[Preset] = [
    # ── Fabric / cloth ────────────────────────────────────────────────
    Preset("Cape (gentle)",    "🦸",
           AnimationParams(AnimationType.CLOTH,   speed=0.8,  amplitude=10, turbulence=0.3, wind=0.8,  edge_fixed=True),
           "Superhero cape in a light breeze"),
    Preset("Cape (stormy)",    "💨",
           AnimationParams(AnimationType.CLOTH,   speed=2.0,  amplitude=22, turbulence=0.7, wind=1.5,  edge_fixed=True),
           "Cape whipping in strong wind"),
    Preset("Waving Flag",      "🚩",
           AnimationParams(AnimationType.CLOTH,   speed=1.2,  amplitude=14, turbulence=0.4, wind=1.2,  edge_fixed=True),
           "Flag on a pole"),
    Preset("Curtain",          "🪟",
           AnimationParams(AnimationType.CLOTH,   speed=0.5,  amplitude=8,  turbulence=0.6, wind=0.5,  edge_fixed=True),
           "Curtain blowing from a window"),

    # ── Clouds / smoke ────────────────────────────────────────────────
    Preset("Gentle Clouds",    "🌤️",
           AnimationParams(AnimationType.CLOUD,   speed=0.3,  amplitude=7,  turbulence=0.5, wind=0.5),
           "Slow-drifting clouds"),
    Preset("Storm Clouds",     "⛈️",
           AnimationParams(AnimationType.CLOUD,   speed=1.2,  amplitude=18, turbulence=0.9, wind=1.5),
           "Heavy storm clouds churning"),
    Preset("Mist / Fog",       "🌫️",
           AnimationParams(AnimationType.CLOUD,   speed=0.2,  amplitude=5,  turbulence=0.8, wind=0.3),
           "Low ground fog or mystical mist"),
    Preset("Dragon Smoke",     "🐲",
           AnimationParams(AnimationType.CLOUD,   speed=0.7,  amplitude=12, turbulence=0.9, wind=0.6),
           "Thick smoke from nostrils"),

    # ── Fire ──────────────────────────────────────────────────────────
    Preset("Campfire",         "🔥",
           AnimationParams(AnimationType.FIRE,    speed=1.2,  amplitude=12, turbulence=0.7),
           "Natural open flame"),
    Preset("Dragon Fire",      "🐉",
           AnimationParams(AnimationType.FIRE,    speed=2.0,  amplitude=25, turbulence=0.9, wind=1.8),
           "Intense dragon breath, wide and chaotic"),
    Preset("Magic Energy",     "⚡",
           AnimationParams(AnimationType.FIRE,    speed=2.5,  amplitude=18, turbulence=0.6),
           "Electric or magical energy beam"),
    Preset("Lava Surface",     "🌋",
           AnimationParams(AnimationType.FIRE,    speed=0.4,  amplitude=6,  turbulence=0.5),
           "Slow-moving lava pool surface"),

    # ── Water ─────────────────────────────────────────────────────────
    Preset("Ocean Surface",    "🌊",
           AnimationParams(AnimationType.WATER,   speed=1.0,  amplitude=8,  turbulence=0.3),
           "Open ocean with rolling waves"),
    Preset("Puddle",           "💧",
           AnimationParams(AnimationType.WATER,   speed=0.8,  amplitude=4,  turbulence=0.2),
           "Calm puddle with slight ripples"),
    Preset("Rough Sea",        "🚢",
           AnimationParams(AnimationType.WATER,   speed=1.8,  amplitude=18, turbulence=0.7),
           "Stormy sea with large swells"),

    # ── Wind / wave ───────────────────────────────────────────────────
    Preset("Tall Grass",       "🌾",
           AnimationParams(AnimationType.WAVE,    speed=1.0,  amplitude=8,  turbulence=0.4, direction=0.0),
           "Field of grass swaying in wind"),
    Preset("Forest Canopy",    "🌲",
           AnimationParams(AnimationType.WAVE,    speed=0.6,  amplitude=5,  turbulence=0.5, direction=10.0),
           "Treetops gently moving"),
    Preset("Mountain Haze",    "⛰️",
           AnimationParams(AnimationType.WAVE,    speed=0.2,  amplitude=3,  turbulence=0.6, direction=0.0),
           "Subtle atmospheric distortion on distant peaks"),
    Preset("Hair in Wind",     "💇",
           AnimationParams(AnimationType.WAVE,    speed=1.1,  amplitude=10, turbulence=0.5, direction=15.0),
           "Hair blowing sideways"),

    # ── Shimmer ───────────────────────────────────────────────────────
    Preset("Aurora Borealis",  "🌌",
           AnimationParams(AnimationType.SHIMMER, speed=0.4,  amplitude=14, turbulence=0.7, secondary=3.0),
           "Northern lights — vertical shimmering curtains"),
    Preset("Dragon Scales",    "🐉",
           AnimationParams(AnimationType.SHIMMER, speed=0.6,  amplitude=5,  turbulence=0.3, secondary=8.0),
           "Iridescent scale shimmer"),
    Preset("Magic Aura",       "🔮",
           AnimationParams(AnimationType.SHIMMER, speed=1.0,  amplitude=8,  turbulence=0.6, secondary=5.0),
           "Glowing magical aura around an object"),
    Preset("Stained Glass",    "🏛️",
           AnimationParams(AnimationType.SHIMMER, speed=0.3,  amplitude=3,  turbulence=0.2, secondary=12.0),
           "Subtle light-through-glass shimmer"),
    Preset("Metallic Surface", "⚔️",
           AnimationParams(AnimationType.SHIMMER, speed=0.5,  amplitude=4,  turbulence=0.1, secondary=15.0),
           "Glinting metal or armour"),

    # ── Flow ──────────────────────────────────────────────────────────
    Preset("Waterfall",        "💦",
           AnimationParams(AnimationType.FLOW,    speed=1.5,  amplitude=20, turbulence=0.4, direction=90.0,  wind=1.5),
           "Water rushing downward"),
    Preset("Lava Flow",        "🌋",
           AnimationParams(AnimationType.FLOW,    speed=0.3,  amplitude=10, turbulence=0.6, direction=90.0,  wind=0.5),
           "Slow viscous lava creeping down"),
    Preset("River Current",    "🏞️",
           AnimationParams(AnimationType.FLOW,    speed=1.0,  amplitude=12, turbulence=0.5, direction=0.0,   wind=1.0),
           "Horizontal river flow"),
    Preset("Aurora Sheet",     "🌠",
           AnimationParams(AnimationType.FLOW,    speed=0.4,  amplitude=18, turbulence=0.8, direction=270.0, wind=0.8),
           "Aurora rising upward like a curtain"),
    Preset("Rain Curtain",     "🌧️",
           AnimationParams(AnimationType.FLOW,    speed=2.0,  amplitude=15, turbulence=0.3, direction=100.0, wind=1.2),
           "Rain falling at a slight angle"),

    # ── Sparkle ───────────────────────────────────────────────────────
    Preset("Starfield",        "⭐",
           AnimationParams(AnimationType.SPARKLE, speed=0.5,  amplitude=3,  turbulence=0.9, secondary=20.0),
           "Stars twinkling in the night sky"),
    Preset("Fireflies",        "✨",
           AnimationParams(AnimationType.SPARKLE, speed=0.8,  amplitude=6,  turbulence=0.7, secondary=8.0),
           "Fireflies drifting around"),
    Preset("Embers",           "🔥",
           AnimationParams(AnimationType.SPARKLE, speed=1.5,  amplitude=10, turbulence=0.9, secondary=5.0),
           "Glowing embers rising from fire"),
    Preset("Magic Dust",       "🪄",
           AnimationParams(AnimationType.SPARKLE, speed=1.2,  amplitude=8,  turbulence=0.8, secondary=6.0),
           "Magical sparkle dust floating around"),
    Preset("Snow Glints",      "❄️",
           AnimationParams(AnimationType.SPARKLE, speed=0.3,  amplitude=2,  turbulence=0.5, secondary=15.0),
           "Snow or ice catching the light"),

    # ── Pulse ─────────────────────────────────────────────────────────
    Preset("Magic Orb",        "🔮",
           AnimationParams(AnimationType.PULSE,   speed=0.8,  amplitude=12, turbulence=0.3),
           "Glowing orb expanding and contracting"),
    Preset("Dragon Eye",       "👁️",
           AnimationParams(AnimationType.PULSE,   speed=0.5,  amplitude=6,  turbulence=0.2),
           "Slow, ominous eye pulsing"),
    Preset("Heartbeat",        "❤️",
           AnimationParams(AnimationType.PULSE,   speed=1.2,  amplitude=8,  turbulence=0.1, secondary=2.0),
           "Two-beat pulse like a heartbeat"),
    Preset("Breathing",        "😮‍💨",
           AnimationParams(AnimationType.PULSE,   speed=0.3,  amplitude=5,  turbulence=0.2),
           "Slow breathing motion for a creature"),
    Preset("Magical Circle",   "⭕",
           AnimationParams(AnimationType.PULSE,   speed=1.0,  amplitude=10, turbulence=0.5),
           "Pulsing magical summoning circle"),
]


# ---------------------------------------------------------------------------
# Organic noise  (no external libraries — sum of sinusoids, seamlessly loopable)
# ---------------------------------------------------------------------------
def _organic(h: int, w: int, t: float,
             freqs: tuple = ((3, 2), (7, 5), (11, 9), (13, 7)),
             amps:  tuple = (0.50, 0.30, 0.15, 0.05),
             phases: tuple = (0.00, 1.13, 2.47, 0.71)) -> np.ndarray:
    x  = np.linspace(0, 1, w, dtype=np.float32)
    y  = np.linspace(0, 1, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    tw  = 2 * np.pi * t
    out = np.zeros((h, w), dtype=np.float32)
    for a, ph, (fx, fy) in zip(amps, phases, freqs):
        out += a * np.sin(2 * np.pi * fx * xx + tw + ph) \
                 * np.cos(2 * np.pi * fy * yy + tw * 0.7 + ph)
    return out   # ~ [-1, 1]


def _fine_organic(h: int, w: int, t: float, scale: float = 1.0) -> np.ndarray:
    """Higher-frequency variant for shimmer and sparkle."""
    freqs  = ((17, 13), (23, 19), (31, 27), (37, 29))
    amps   = (0.45, 0.30, 0.15, 0.10)
    phases = (0.55, 2.10, 3.80, 1.25)
    return _organic(h, w, t * scale, freqs, amps, phases)


# ---------------------------------------------------------------------------
# Image warping
# ---------------------------------------------------------------------------
def warp_image(img: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    h, w   = img.shape[:2]
    base_y, base_x = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x  = np.clip(base_x + dx, 0, w - 1)
    map_y  = np.clip(base_y + dy, 0, h - 1)
    return cv2.remap(img, map_x, map_y,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


# ---------------------------------------------------------------------------
# Displacement generator
# ---------------------------------------------------------------------------
class DisplacementGenerator:
    """
    Generates (dx, dy) displacement arrays for one masked region per frame.
    t ∈ [0, 1) — normalised time.  t=0 and t=1 produce identical output.
    """

    def __init__(self, mask: np.ndarray, params: AnimationParams):
        self.mask   = mask.astype(np.float32)
        self.params = params
        self.h, self.w = mask.shape

        # Normalised coordinate grids
        self._gy, self._gx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self._gx_n = self._gx / max(1, self.w)
        self._gy_n = self._gy / max(1, self.h)

        # Pre-compute masks that depend only on geometry, not on time
        self._weight    = self._build_weight()
        self._centroid  = self._build_centroid()    # (cy_n, cx_n)
        self._radial_nx, self._radial_ny = self._build_radial()

    # ── Geometry precompute ───────────────────────────────────────────
    def _build_weight(self) -> np.ndarray:
        """Cloth: amplitude grows away from the fixed (top) edge."""
        if (self.params.anim_type == AnimationType.CLOTH
                and self.params.edge_fixed and self.mask.any()):
            d  = distance_transform_edt(self.mask)
            mx = d.max()
            return (d / mx if mx > 0 else d) * self.mask
        return self.mask.copy()

    def _build_centroid(self) -> tuple[float, float]:
        if self.mask.any():
            cy, cx = center_of_mass(self.mask)
            return cy / self.h, cx / self.w
        return 0.5, 0.5

    def _build_radial(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors pointing away from the centroid, within mask."""
        cy_n, cx_n = self._centroid
        dy = self._gy_n - cy_n
        dx = self._gx_n - cx_n
        dist = np.sqrt(dx * dx + dy * dy) + 1e-6
        return (dx / dist * self.mask).astype(np.float32), \
               (dy / dist * self.mask).astype(np.float32)

    # ── Frame dispatch ────────────────────────────────────────────────
    def generate_frame(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p     = self.params
        phase = 2 * np.pi * t * p.speed
        fn    = {
            AnimationType.CLOTH:   self._cloth,
            AnimationType.CLOUD:   self._cloud,
            AnimationType.FIRE:    self._fire,
            AnimationType.WATER:   self._water,
            AnimationType.WAVE:    self._wave,
            AnimationType.SHIMMER: self._shimmer,
            AnimationType.FLOW:    self._flow,
            AnimationType.SPARKLE: self._sparkle,
            AnimationType.PULSE:   self._pulse,
        }.get(p.anim_type, self._wave)
        return fn(phase, t)

    # ── Cloth / Fabric ────────────────────────────────────────────────
    def _cloth(self, phase, t):
        p, w = self.params, self._weight
        gy   = self._gy_n
        dx   = p.amplitude * w * (
            0.65 * np.sin(phase + gy * 4 * np.pi) * p.wind +
            0.25 * np.sin(2 * phase + gy * 7 * np.pi) +
            0.10 * np.sin(3 * phase + gy * 10 * np.pi)
        )
        noise = _organic(self.h, self.w, t * p.speed * 0.4)
        dy    = p.amplitude * 0.25 * w * (
            np.sin(phase * 1.3 + self._gx_n * 3 * np.pi) +
            p.turbulence * noise
        )
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Cloud / Smoke ─────────────────────────────────────────────────
    def _cloud(self, phase, t):
        p     = self.params
        drift = p.amplitude * 0.8 * p.wind * t
        nx    = _organic(self.h, self.w, t * p.speed)
        ny    = _organic(self.h, self.w, t * p.speed + 17.3)
        dx    = (drift + p.amplitude * p.turbulence * nx) * self.mask
        dy    = (p.amplitude * 0.3 * p.turbulence * ny)  * self.mask
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Fire / Flame ──────────────────────────────────────────────────
    def _fire(self, phase, t):
        p  = self.params
        nx = _organic(self.h, self.w, t * p.speed * 1.5,
                      freqs=((5,3),(9,7),(15,11),(3,13)))
        ny = _organic(self.h, self.w, t * p.speed * 1.5 + 31,
                      freqs=((4,6),(8,10),(12,4),(6,14)))
        uw = (1.0 - self._gy_n) * self.mask   # top pixels move most
        dx = p.amplitude * 0.6  * p.turbulence * nx * self.mask
        dy = (-p.amplitude * 0.9 * uw
              - p.amplitude * 0.4 * p.turbulence * np.abs(ny) * self.mask)
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Water / Ripple ────────────────────────────────────────────────
    def _water(self, phase, t):
        p    = self.params
        freq = 2 * np.pi * 4
        dx   = p.amplitude * 0.4 * np.sin(freq * self._gx_n + phase) * self.mask
        dy   = p.amplitude * (
            np.sin(freq * self._gy_n + phase * 0.8) *
            np.cos(freq * self._gx_n * 0.5 + phase * 0.3)
        ) * self.mask
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Wind / Wave ───────────────────────────────────────────────────
    def _wave(self, phase, t):
        p             = self.params
        ang           = np.deg2rad(p.direction)
        ca, sa        = float(np.cos(ang)), float(np.sin(ang))
        proj          = ca * self._gx_n + sa * self._gy_n
        wave          = np.sin(proj * 6 * np.pi + phase)
        noise         = _organic(self.h, self.w, t * p.speed * 0.5)
        combined_wave = (1 - p.turbulence) * wave + p.turbulence * noise
        dx = p.amplitude * ca * combined_wave * self._weight
        dy = p.amplitude * sa * combined_wave * self._weight
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Shimmer / Aurora ──────────────────────────────────────────────
    def _shimmer(self, phase, t):
        """
        Multi-directional fine-scale iridescent shimmer.
        secondary parameter controls spatial frequency (higher = finer scales).
        Works for: aurora, dragon scales, magic auras, stained glass, metal glints.
        """
        p    = self.params
        sf   = max(1.0, p.secondary)   # spatial frequency multiplier
        dx   = np.zeros((self.h, self.w), dtype=np.float32)
        dy   = np.zeros((self.h, self.w), dtype=np.float32)

        # Three interlocked wave directions create iridescence
        for i, (ang_offset, weight, t_lag) in enumerate([
            (0.0,   0.50, 0.0),
            (60.0,  0.30, 0.17),
            (120.0, 0.20, 0.31),
        ]):
            ang     = np.deg2rad(ang_offset)
            ca, sa  = float(np.cos(ang)), float(np.sin(ang))
            proj    = ca * self._gx_n * sf + sa * self._gy_n * sf
            wave    = np.sin(proj * 2 * np.pi + phase + t_lag * 2 * np.pi)

            # Slow organic envelope so brightness varies across the region
            env = _fine_organic(self.h, self.w,
                                t * p.speed * 0.25 + i * 0.3) * 0.4 + 0.6

            dx += weight * p.amplitude * ca * wave * env
            dy += weight * p.amplitude * sa * wave * env

        # Low-turbulence organic drift underneath
        drift_n = _organic(self.h, self.w, t * p.speed * 0.15)
        dx += p.turbulence * p.amplitude * 0.25 * drift_n
        dy += p.turbulence * p.amplitude * 0.25 * drift_n

        return (dx * self.mask).astype(np.float32), \
               (dy * self.mask).astype(np.float32)

    # ── Flow / Waterfall / Lava ───────────────────────────────────────
    def _flow(self, phase, t):
        """
        Continuous directional flow with organic speed variation.
        direction=90  → downward (waterfall, lava)
        direction=270 → upward   (aurora rising)
        direction=0   → rightward (river)
        secondary: not used (reserved).
        """
        p       = self.params
        ang     = np.deg2rad(p.direction)
        ca, sa  = float(np.cos(ang)), float(np.sin(ang))

        # Primary flow: linear in t so it wraps seamlessly each loop
        speed_var = _organic(self.h, self.w, t * p.speed * 0.4) * p.turbulence
        base_flow = p.amplitude * p.wind * t   # linear 0 → amplitude over loop

        # Cross-flow turbulence (perpendicular direction)
        cross_n = _organic(self.h, self.w, t * p.speed + 5.7)
        cross_x = -sa
        cross_y =  ca

        dx = ((base_flow + p.amplitude * speed_var) * ca
              + p.amplitude * 0.3 * p.turbulence * cross_n * cross_x) * self.mask
        dy = ((base_flow + p.amplitude * speed_var) * sa
              + p.amplitude * 0.3 * p.turbulence * cross_n * cross_y) * self.mask
        return dx.astype(np.float32), dy.astype(np.float32)

    # ── Sparkle / Stars / Embers ──────────────────────────────────────
    def _sparkle(self, phase, t):
        """
        Creates localised twinkling by overlaying many fine-scale oscillations
        with pseudo-random spatial offsets.  Each 'sparkle' appears and fades
        independently.  secondary = number of sparkle frequency layers (more = denser).
        Works for: stars, fireflies, embers, magic dust, snow glints.
        """
        p      = self.params
        layers = max(2, int(p.secondary))
        dx     = np.zeros((self.h, self.w), dtype=np.float32)
        dy     = np.zeros((self.h, self.w), dtype=np.float32)

        for i in range(layers):
            # Each layer uses prime-spaced frequencies so they don't align
            primes = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
                      43, 47, 53, 59, 61, 67, 71, 73, 79, 83]
            fx  = primes[i % len(primes)]
            fy  = primes[(i + 3) % len(primes)]
            ph  = i * 0.618 * 2 * np.pi   # golden angle offset — avoids clustering

            # Local position field
            proj = (self._gx_n * fx + self._gy_n * fy)
            amp  = np.sin(proj * 2 * np.pi + phase + ph)

            # Temporal gate: each layer fades in and out at its own rate
            t_gate = np.sin(2 * np.pi * t * p.speed * (1 + i * 0.15) + ph) ** 2

            weight = 1.0 / layers
            dx += weight * p.amplitude * amp * t_gate
            dy += weight * p.amplitude * amp * t_gate * np.cos(proj * 2 * np.pi + ph)

        # Slight drift keeps things feeling alive
        drift = _fine_organic(self.h, self.w, t * p.speed * 0.3) * p.turbulence
        dx   += p.amplitude * 0.15 * drift
        dy   += p.amplitude * 0.15 * drift

        return (dx * self.mask).astype(np.float32), \
               (dy * self.mask).astype(np.float32)

    # ── Pulse / Breathe ───────────────────────────────────────────────
    def _pulse(self, phase, t):
        """
        Radial expansion / contraction from the mask's centroid.
        secondary = 1 → single sine pulse
        secondary = 2 → double heartbeat pulse (two quick beats per cycle)
        secondary > 2 → increasingly complex multi-beat rhythm.
        Works for: orbs, glowing eyes, heartbeats, magical circles, auras.
        """
        p    = self.params
        beats = max(1, int(round(p.secondary))) if p.secondary > 0 else 1

        # Composite pulse waveform
        pulse_wave = np.sin(phase)
        if beats == 2:
            # Classic heartbeat: quick double-thump
            pulse_wave = (np.sin(phase) * 0.6
                          + np.sin(2 * phase + np.pi * 0.4) * 0.4)
        elif beats > 2:
            pulse_wave = sum(
                np.sin(k * phase) / k for k in range(1, beats + 1)
            ) / beats

        pulse_strength = p.amplitude * pulse_wave

        # Radial displacement (nx, ny are unit vectors away from centroid)
        dx = pulse_strength * self._radial_nx

        # Turbulence adds organic wobble
        noise_x = _organic(self.h, self.w, t * p.speed * 0.5)
        noise_y = _organic(self.h, self.w, t * p.speed * 0.5 + 7.3)
        dx += p.turbulence * p.amplitude * 0.3 * noise_x * self.mask
        dy  = (pulse_strength * self._radial_ny
               + p.turbulence * p.amplitude * 0.3 * noise_y * self.mask)

        return dx.astype(np.float32), dy.astype(np.float32)
