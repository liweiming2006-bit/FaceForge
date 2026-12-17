"""Decoupled GTA Online UI mapping & manual-input card formatter.

Axis directions and slider polarities live strictly here so any polarity flip
discovered via in-game verification can be fixed without retraining models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from adapters.gta.config import FATHER_NAMES, FATHER_NAMES_ZH, MOTHER_NAMES, MOTHER_NAMES_ZH


@dataclass(frozen=True)
class UIControlSpec:
    """Mapping from FiveM SetPedFaceFeature indices to an official GTA Online UI control."""

    name: str
    name_zh: str
    x_index: Optional[int]  # Horizontal slider/grid axis (-1 left .. +1 right)
    y_index: Optional[int]  # Vertical grid axis (-1 top .. +1 bottom), None for 1D sliders
    x_labels: tuple[str, str] = ("Left", "Right")
    y_labels: Optional[tuple[str, str]] = None
    x_invert: bool = False
    y_invert: bool = False


# Official GTA Online Features (11 items covering FiveM indices 0..18; index 19 is FiveM-only).
# Calibrated 2026-12-14 against official GTA Online Character Creator UI screenshots
# + FiveM -1.0/+1.0 geometry reference sheet (5 inverted X axes corrected: Eyes, Nose Profile,
# Cheeks, Lips, Chin Shape).
GTAO_UI_CONTROLS: tuple[UIControlSpec, ...] = (
    UIControlSpec("Brow", "眉毛", x_index=7, y_index=6, x_labels=("进/In", "出/Out"), y_labels=("上/Up", "下/Down")),
    UIControlSpec("Eyes", "眼睛", x_index=11, y_index=None, x_labels=("眯眼/Squint", "圆睁/Wide"), x_invert=True),
    UIControlSpec("Nose", "鼻子", x_index=0, y_index=1, x_labels=("窄/Narrow", "宽/Wide"), y_labels=("上/Up", "下/Down")),
    UIControlSpec(
        "Nose Profile",
        "鼻形",
        x_index=2,
        y_index=3,
        x_labels=("短/Short", "长/Long"),
        y_labels=("外弯/Crooked", "内弯/Curved"),
        x_invert=True,
    ),
    UIControlSpec(
        "Nose Tip",
        "鼻尖",
        x_index=5,
        y_index=4,
        x_labels=("左歪/Left", "右歪/Right"),
        y_labels=("上倾斜/Tip Up", "下倾斜/Tip Down"),
    ),
    UIControlSpec(
        "Cheekbones",
        "颧骨",
        x_index=9,
        y_index=8,
        x_labels=("窄/In", "宽/Out"),
        y_labels=("上/Up", "下/Down"),
    ),
    UIControlSpec("Cheeks", "脸颊", x_index=10, y_index=None, x_labels=("消瘦/Gaunt", "肿胀/Puffed"), x_invert=True),
    UIControlSpec("Lips", "嘴唇", x_index=12, y_index=None, x_labels=("薄/Thin", "厚/Fat"), x_invert=True),
    UIControlSpec("Jaw", "下巴", x_index=13, y_index=14, x_labels=("窄/Narrow", "宽/Wide"), y_labels=("圆/Round", "方/Square")),
    UIControlSpec(
        "Chin Profile",
        "下巴轮廓",
        x_index=16,
        y_index=15,
        x_labels=("进/In", "出/Out"),
        y_labels=("上/Up", "下/Down"),
    ),
    UIControlSpec(
        "Chin Shape",
        "下巴形状",
        x_index=17,
        y_index=18,
        x_labels=("方/Square", "尖/Pointed"),
        y_labels=("肉感/Simple", "骨感/Cleft"),
        x_invert=True,
    ),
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


def build_gtao_card_payload(params: dict) -> dict:
    """Build a language-agnostic structured GTA Online UI payload (IDs + normalized UI coords)."""
    mother_id = int(params["mother"])
    father_id = int(params["father"])
    shape_mix = float(params["shape_mix"])
    skin_mix = float(params["skin_mix"])
    feats = [float(x) for x in params["face_features"]]

    resemblance = (1.0 - shape_mix) if RESEMBLANCE_INVERT else shape_mix
    skin_tone = (1.0 - skin_mix) if SKIN_TONE_INVERT else skin_mix

    features_payload: list[dict] = []
    for spec in GTAO_UI_CONTROLS:
        key = spec.name.lower().replace(" ", "_")
        xv = _apply_sign(feats[spec.x_index], spec.x_invert)
        if spec.y_index is None:
            features_payload.append(
                {
                    "key": key,
                    "is_2d": False,
                    "x_ui": round(float(max(-1.0, min(1.0, xv))), 4),
                    "x_pct": _to_pct(xv),
                    "y_ui": None,
                    "y_pct": None,
                }
            )
        else:
            yv = _apply_sign(feats[spec.y_index], spec.y_invert)
            features_payload.append(
                {
                    "key": key,
                    "is_2d": True,
                    "x_ui": round(float(max(-1.0, min(1.0, xv))), 4),
                    "x_pct": _to_pct(xv),
                    "y_ui": round(float(max(-1.0, min(1.0, yv))), 4),
                    "y_pct": _to_pct(yv),
                }
            )

    app_payload: Optional[dict] = None
    app = params.get("appearance")
    if isinstance(app, dict):
        hr = app.get("hair", {})
        eb = app.get("eyebrows", {})
        fh = app.get("facial_hair", {})
        ag = app.get("ageing", {})
        cx = app.get("complexion", {"style": 255, "opacity": 0.0})
        sd = app.get("sun_damage", {"style": 255, "opacity": 0.0})
        mf = app.get("moles_freckles", {"style": 255, "opacity": 0.0})
        hair_drawable = int(hr.get("drawable", 0))
        app_payload = {
            "eye_color_id": int(app.get("eye_color", 5)),
            "hair": {
                "drawable": hair_drawable,
                "color_id": int(hr.get("color", 0)),
                "requires_barbershop": hair_drawable >= 72,
            },
            "eyebrows": {
                "style_id": int(eb.get("style", 0)),
                "opacity_pct": int(round(float(eb.get("opacity", 1.0)) * 100)),
                "color_id": int(eb.get("color", 1)),
            },
            "facial_hair": {
                "style_id": int(fh.get("style", 255)),
                "opacity_pct": int(round(float(fh.get("opacity", 0.0)) * 100)),
                "color_id": int(fh.get("color", 1)),
            },
            "ageing": {
                "style_id": int(ag.get("style", 255)),
                "opacity_pct": int(round(float(ag.get("opacity", 0.0)) * 100)),
            },
            "complexion": {
                "style_id": int(cx.get("style", 255)),
                "opacity_pct": int(round(float(cx.get("opacity", 0.0)) * 100)),
            },
            "sun_damage": {
                "style_id": int(sd.get("style", 255)),
                "opacity_pct": int(round(float(sd.get("opacity", 0.0)) * 100)),
            },
            "moles_freckles": {
                "style_id": int(mf.get("style", 255)),
                "opacity_pct": int(round(float(mf.get("opacity", 0.0)) * 100)),
            },
        }

    return {
        "game": "gta",
        "gender": str(params.get("gender", "male")),
        "heritage": {
            "mother_id": mother_id,
            "father_id": father_id,
            "resemblance_pct": int(round(resemblance * 100)),
            "skin_tone_pct": int(round(skin_tone * 100)),
        },
        "features": features_payload,
        "appearance": app_payload,
    }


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
        "=== FaceForge -> GTA Online 角色制作器对照卡 ===",
        f"妈妈 (Mother)      : {MOTHER_NAMES_ZH.get(mother_id, '?')} / {MOTHER_NAMES.get(mother_id, 'Unknown')} (ID {mother_id})",
        f"爸爸 (Father)      : {FATHER_NAMES_ZH.get(father_id, '?')} / {FATHER_NAMES.get(father_id, 'Unknown')} (ID {father_id})",
        f"相似 (Resemblance) : {int(round(resemblance * 100)):3d}% (0% 妈妈 <-> 100% 爸爸)",
        f"肤色 (Skin Tone)   : {int(round(skin_tone * 100)):3d}% (0% 妈妈 <-> 100% 爸爸)",
        "",
        "容貌 (Features) — 0% = 最左/最上, 50% = 正中, 100% = 最右/最下:",
    ]

    for spec in GTAO_UI_CONTROLS:
        label = f"{spec.name_zh} ({spec.name})"
        if spec.y_index is None:
            xv = _apply_sign(feats[spec.x_index], spec.x_invert)
            lines.append(
                f"  - {label:22s}: {spec.x_labels[0]} <-> {spec.x_labels[1]} = {_to_pct(xv):3d}% (ui {xv:+.3f})"
            )
        else:
            xv = _apply_sign(feats[spec.x_index], spec.x_invert)
            yv = _apply_sign(feats[spec.y_index], spec.y_invert)
            lines.append(
                f"  - {label:22s}: 横X({spec.x_labels[0]}<->{spec.x_labels[1]})={_to_pct(xv):3d}% ({xv:+.3f}), "
                f"纵Y({spec.y_labels[0]}<->{spec.y_labels[1]})={_to_pct(yv):3d}% ({yv:+.3f})"
            )

    if len(feats) > 19:
        lines.append(f"  - [FiveM only] neck_thickness (idx 19): {feats[19]:+.3f}")

    app = params.get("appearance")
    if isinstance(app, dict):
        lines.append("")
        lines.append("Appearance (Recommended):")
        lines.append(f"  - Eye Color   : {app.get('eye_color_name', '?')} (ID {app.get('eye_color', 5)})")
        eb = app.get("eyebrows", {})
        lines.append(
            f"  - Eyebrows    : {eb.get('name', '?')} (ID {eb.get('style', 0)}, "
            f"opacity {int(round(float(eb.get('opacity', 1.0)) * 100))}%, color {eb.get('color_name', '?')})"
        )
        fh = app.get("facial_hair", {})
        lines.append(
            f"  - Facial Hair : {fh.get('name', '?')} (ID {fh.get('style', 255)}, "
            f"opacity {int(round(float(fh.get('opacity', 0.0)) * 100))}%, color {fh.get('color_name', '?')})"
        )
        ag = app.get("ageing", {})
        lines.append(
            f"  - Ageing (衰老)         : {ag.get('name', '?')} (ID {ag.get('style', 255)}, "
            f"opacity {int(round(float(ag.get('opacity', 0.0)) * 100))}%)"
        )
        cx = app.get("complexion")
        if isinstance(cx, dict):
            lines.append(
                f"  - Complexion (面色)     : {cx.get('name', '?')} (ID {cx.get('style', 255)}, "
                f"opacity {int(round(float(cx.get('opacity', 0.0)) * 100))}%)"
            )
        sd = app.get("sun_damage")
        if isinstance(sd, dict):
            lines.append(
                f"  - Sun Damage (晒伤肌理) : {sd.get('name', '?')} (ID {sd.get('style', 255)}, "
                f"opacity {int(round(float(sd.get('opacity', 0.0)) * 100))}%)"
            )
        mf = app.get("moles_freckles")
        if isinstance(mf, dict):
            lines.append(
                f"  - Moles/Freckles (痣斑) : {mf.get('name', '?')} (ID {mf.get('style', 255)}, "
                f"opacity {int(round(float(mf.get('opacity', 0.0)) * 100))}%)"
            )
        hr = app.get("hair", {})
        lines.append(
            f"  - Hair (发型)           : {hr.get('name', '?')} (drawable {hr.get('drawable', 0)}, "
            f"color {hr.get('color_name', '?')})"
        )

    return "\n".join(lines)
