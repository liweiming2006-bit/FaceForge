"""Official GTA Online parameter space definitions (strictly GTA-specific)."""

from __future__ import annotations

# Official GTA Online selectable parent IDs (24 fathers, 22 mothers)
FATHER_IDS: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 42, 43, 44,
)
MOTHER_IDS: tuple[int, ...] = (
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 45,
)

FATHER_ID_TO_IDX: dict[int, int] = {pid: i for i, pid in enumerate(FATHER_IDS)}
IDX_TO_FATHER_ID: dict[int, int] = {i: pid for i, pid in enumerate(FATHER_IDS)}

MOTHER_ID_TO_IDX: dict[int, int] = {pid: i for i, pid in enumerate(MOTHER_IDS)}
IDX_TO_MOTHER_ID: dict[int, int] = {i: pid for i, pid in enumerate(MOTHER_IDS)}

NUM_FATHERS = len(FATHER_IDS)  # 24
NUM_MOTHERS = len(MOTHER_IDS)  # 22
NUM_FACE_FEATURES = 20

# Standard GTA Online parent names (Note: 42 vs 44 Claude/John pending in-game verification)
FATHER_NAMES: dict[int, str] = {
    0: "Benjamin",
    1: "Daniel",
    2: "Joshua",
    3: "Noah",
    4: "Andrew",
    5: "Juan",
    6: "Alex",
    7: "Isaac",
    8: "Evan",
    9: "Ethan",
    10: "Vincent",
    11: "Angel",
    12: "Diego",
    13: "Adrian",
    14: "Gabriel",
    15: "Michael",
    16: "Santiago",
    17: "Kevin",
    18: "Louis",
    19: "Samuel",
    20: "Anthony",
    42: "Claude (verify 42/44)",
    43: "Niko",
    44: "John (verify 42/44)",
}

MOTHER_NAMES: dict[int, str] = {
    21: "Hannah",
    22: "Audrey",
    23: "Jasmine",
    24: "Giselle",
    25: "Amelia",
    26: "Isabella",
    27: "Zoe",
    28: "Ava",
    29: "Camila",
    30: "Violet",
    31: "Sophia",
    32: "Evelyn",
    33: "Nicole",
    34: "Ashley",
    35: "Gracie",
    36: "Brianna",
    37: "Natalie",
    38: "Olivia",
    39: "Elizabeth",
    40: "Charlotte",
    41: "Emma",
    45: "Misty",
}

# FiveM SetPedFaceFeature index 0..19 standard names
FACE_FEATURE_NAMES: tuple[str, ...] = (
    "nose_width",           # 0
    "nose_peak_height",     # 1
    "nose_peak_length",     # 2
    "nose_bone_height",     # 3
    "nose_peak_lowering",   # 4
    "nose_bone_twist",      # 5
    "eyebrow_height",       # 6
    "eyebrow_depth",        # 7
    "cheekbone_height",     # 8
    "cheekbone_width",      # 9
    "cheek_width",          # 10
    "eye_opening",          # 11
    "lip_thickness",        # 12
    "jaw_bone_width",       # 13
    "jaw_bone_length",      # 14
    "chin_bone_lowering",   # 15
    "chin_bone_length",     # 16
    "chin_bone_width",      # 17
    "chin_hole",            # 18
    "neck_thickness",       # 19 (FiveM only; not in official GTA Online UI)
)
