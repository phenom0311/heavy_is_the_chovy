"""Symmetric horizontal calibration for strongly oblique head poses."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
PROFILE = Path(os.environ.get("HF_HOME", ROOT / "models" / "hf")).parent / "eyeview_side_yaw.json"


@dataclass(frozen=True)
class SideProfile:
    gain: float
    offset: float

    def __post_init__(self):
        # Positive derivative even where the offset ramps up near the centre.
        if not (.5 <= self.gain <= 1.5 and abs(self.offset) < 35*self.gain):
            raise ValueError("Invalid yaw response")

    def correct(self, raw, head, fallback):
        if raw * head <= 0 or not 25 < abs(head) <= 75:
            return fallback
        weight = min(1., (abs(head)-25.)/10.)
        # The tapered offset avoids a discontinuity or reversal around zero.
        adjusted = self.gain*raw + self.offset*max(-1., min(1., raw/35.))
        return fallback + weight*(adjusted-fallback)

    def save(self, path=PROFILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(asdict(self), allow_nan=False), encoding="utf8")
        temp.replace(path)

    @classmethod
    def load(cls, path=PROFILE):
        try:
            values = json.loads(path.read_text(encoding="utf8"))
            return cls(float(values["gain"]), float(values["offset"]))
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None


def fit_side_profile(pairs):
    """One (measured yaw, target yaw) pair per labelled fixation, in degrees.

    Off-axis spans are too narrow to estimate an unconstrained slope and
    intercept reliably. Average a gain-only fit and a bias-only fit with equal
    weight, using medians so longer fixations get no extra votes.
    """
    valid = [(abs(m), abs(t)) for m, t in pairs if math.isfinite(m) and math.isfinite(t)
             and 35 <= abs(m) <= 82 and m*t > 0 and abs(t) < 90]
    if len(valid) < 2:
        raise ValueError("Need two stable side fixations with known targets")
    gain = median(t/m for m, t in valid)
    offset = median(t-m for m, t in valid)
    return SideProfile((gain+1)/2, offset/2)
