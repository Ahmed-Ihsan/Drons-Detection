"""Shared defaults, path resolution, and input validation for the CVrobot scripts.

Path rule (Stage 0): when an option is left at its default (``None`` on the
command line), the path resolves relative to the project directory, so the
scripts work from any working directory. When the user supplies a path
explicitly, a relative path keeps its usual meaning relative to the current
working directory.
"""

import math
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# One training run name shared by train_drone.py (which writes it) and the
# tracking scripts (which read its best.pt).
TRAIN_RUN_NAME = "drone_yolo26s_20k"

DEFAULT_MODEL = PROJECT_ROOT / "runs" / "drone" / TRAIN_RUN_NAME / "weights" / "best.pt"
DEFAULT_SOURCE = PROJECT_ROOT / "videos" / "drone.mp4"
DEFAULT_TRACKER = PROJECT_ROOT / "configs" / "botsort_drone.yaml"
DEFAULT_BASE_MODEL = PROJECT_ROOT / "models" / "yolo26s.pt"
DEFAULT_SEG_MODEL = PROJECT_ROOT / "models" / "yolo26s-seg.pt"
DEFAULT_SEG_SOURCE = PROJECT_ROOT / "videos" / "person-bicycle-car.mp4"
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "seraphim" / "seraphim.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"


def resolve_path(value, default):
    """Resolve a CLI path option.

    ``value is None`` means the user left the default: return ``default``
    (already anchored at the project directory). An explicit relative path
    resolves against the current working directory; an explicit absolute
    path is used as-is.
    """
    if value is None:
        return Path(default)
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path.cwd() / p


def require_file(path, label):
    """Return ``path`` if it is an existing file, else raise with a clear message."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def validate_range(name, value, lo, hi, *, lo_inclusive=True, hi_inclusive=True):
    """Raise ValueError unless ``value`` is a finite number inside the range."""
    if value is None or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    too_low = value < lo if lo_inclusive else value <= lo
    too_high = value > hi if hi_inclusive else value >= hi
    if too_low or too_high:
        left = "[" if lo_inclusive else "("
        right = "]" if hi_inclusive else ")"
        raise ValueError(f"{name} must be in {left}{lo}, {hi}{right}, got {value}")
    return value


def validate_positive(name, value):
    return validate_range(name, value, 0, math.inf, lo_inclusive=False, hi_inclusive=False)


def validate_non_negative(name, value):
    return validate_range(name, value, 0, math.inf, hi_inclusive=False)


def require_ffmpeg():
    """Return the ffmpeg path, or raise with install guidance."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError(
            "ffmpeg not found on PATH; track_hud.py needs it to re-encode the "
            "output video to H.264. Install it with your system package manager "
            "(e.g. 'sudo apt install ffmpeg' or 'sudo pacman -S ffmpeg')."
        )
    return path


def pointing_angles(center, frame_w, frame_h, hfov_deg):
    """Linear pan/tilt error in degrees for a target at ``center`` (pixels).

    Pan is positive to the right of frame centre, tilt positive above it.
    This is the existing linear approximation; a calibrated lens model is a
    later stage.
    """
    deg_per_px = hfov_deg / frame_w
    pan = (center[0] - frame_w / 2) * deg_per_px
    tilt = -(center[1] - frame_h / 2) * deg_per_px
    return pan, tilt, math.hypot(pan, tilt)


def forecast_label(lead_s):
    """HUD readout text for the forecast horizon."""
    return f"{lead_s:.1f} s ahead"
