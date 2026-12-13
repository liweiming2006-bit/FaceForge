"""Decoupled GTA Online UI mapping & manual-input card formatter.

Axis directions and slider polarities live strictly here so any polarity flip
discovered via in-game verification can be fixed without retraining models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from adapters.gta.config import FATHER_NAMES, MOTHER_NAMES


@dataclass(frozen=True)
class UIControlSpec:
    """Mapping from FiveM SetPedFaceFeature indices to an official GTA Online UI control."""

    name: str
    x_index: Optional[int]  # Horizontal slider/grid axis (-1 left .. +1 right)
    y_index: Optional[int]  # Vertical grid axis (-1 top .. +1 bottom), None for 1D sliders
    x_labels: tuple[str, str] = ("Left", "Right")
    y_labels: Optional[tuple[str, str]] = None
    x_invert: bool = False
    y_invert: bool = False


# Official GTA Online Features (11 items covering FiveM indices 0..18; index 19 is FiveM-only).
# Invert flags can be tuned after in-game A/B verification without touching model weights.
GTAO_UI_CONTROLS: tuple[UIControlSpec, ...] = (
    UIControlSpec("Brow", x_index=7, y_index=6, x_labels=("In", "Out"), y_labels=("Up", "Down")),
    UIControlSpec("Eyes", x_index=11, y_index=None, x_labels=("Wide", "Squint")),
    UIControlSpec("Nose", x_index=0, y_index=1, x_labels=("Narrow", "Wide"), y_labels=("Up", "Down")),
    UIControlSpec("Nose Profile", x_index=2, y_index=3, x_labels=("Short", "Long"), y_labels=("Crooked", "Curved")),
    UIControlSpec("Nose Tip", x_index=5, y_index=4, x_labels=("Left", "Right"), y_labels=("Tip Up", "Tip Down")),
    UIControlSpec("Cheekbones", x_index=9, y_index=8, x_labels=("In", "Out"), y_labels=("Up", "Down")),
    UIControlSpec("Cheeks", x_index=10, y_index=None, x_labels=("Gaunt", "Puffed")),
    UIControlSpec("Lips", x_index=12, y_index=None, x_labels=("Fat", "Thin")),
    UIControlSpec("Jaw", x_index=13, y_index=14, x_labels=("Narrow", "Wide"), y_labels=("Round", "Square")),
    UIControlSpec("Chin Profile", x_index=16, y_index=15, x_labels=("In", "Out"), y_labels=("Up", "Down")),
    UIControlSpec("Chin Shape", x_index=17, y_index=18, x_labels=("Pointed", "Square"), y_labels=("Simple", "Cleft")),
)

# Standard GTA V / FiveM convention: 0.0 = Mother (left), 1.0 = Father (right)
RESEMBLANCE_INVERT = False
SKIN_TONE_INVERT = False


def _apply_sign(val: float, invert: bool) -> float:
    return -val if invert else val


def _to_pct(val_minus1_to_1: float) -> int:
    """Convert [-1, 1] to [0, 100] percentage along a GTAO slider/grid axis."""
    clamped = max(-1.0, min(1.0, float(val_minus1_to_1)))
    return int(round((clamped + 1.0) * 50.0))


def format_gtao_card(params: dict) -> str:
    """Format predicted GTA parameters into a readable GTA Online manual-input card."""
    mother_id = int(params["mother"])
    father_id = int(params["father"])
    shape_mix = float(params["shape_mix"])
    skin_mix = float(params["skin_mix"])
    feats = [float(x) for x in params["face_features"]]

    resemblance = (1.0 - shape_mix) if RESEMBLANCE_INVERT else shape_mix
    skin_tone = (1.0 - skin_mix) if SKIN_TONE_INVERT else skin_mix

    lines = [
        "=== FaceForge -> GTA Online Character Creator Card ===",
        f"Mother      : {MOTHER_NAMES.get(mother_id, 'Unknown')} (ID {mother_id})",
        f"Father      : {FATHER_NAMES.get(father_id, 'Unknown')} (ID {father_id})",
        f"Resemblance : {int(round(resemblance * 100)):3d}% (0% Mother <-> 100% Father)",
        f"Skin Tone   : {int(round(skin_tone * 100)):3d}% (0% Mother <-> 100% Father)",
        "",
        "Features (0% = Left/Top, 50% = Center, 100% = Right/Bottom):",
    ]

    for spec in GTAO_UI_CONTROLS:
        if spec.y_index is None:
            xv = _apply_sign(feats[spec.x_index], spec.x_invert)
            lines.append(
                f"  - {spec.name:13s}: {spec.x_labels[0]}/{spec.x_labels[1]} = {_to_pct(xv):3d}% (raw {xv:+.3f})"
            )
        else:
            xv = _apply_sign(feats[spec.x_index], spec.x_invert)
            yv = _apply_sign(feats[spec.y_index], spec.y_invert)
            lines.append(
                f"  - {spec.name:13s}: X({spec.x_labels[0]}/{spec.x_labels[1]})={_to_pct(xv):3d}% ({xv:+.3f}), "
                f"Y({spec.y_labels[0]}/{spec.y_labels[1]})={_to_pct(yv):3d}% ({yv:+.3f})"
            )

    if len(feats) > 19:
        lines.append(f"  - [FiveM only] neck_thickness (idx 19): {feats[19]:+.3f}")

    return "\n".join(lines)
