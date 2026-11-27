"""Set of 54 horse points (PFERD skeleton markers 1-31 + rear hoof markers 72, 75)
and the "far side" rule for hidden points.

Hooves: the SwRI 2025 work uses the side markers 73/76, but horse 3 (a pony) does not have them,
while the rear 72/75 exist on every PFERD horse we looked at (1, 3, 5). Choice made by the user on 2026-10-14."""
from __future__ import annotations

import numpy as np

CENTER = ["C_Poll_1", "C_Forehead_2", "C_Back_1_10", "C_Back_2_11", "C_Back_3_12", "C_Back_4_13",
          "C_Back_5_14", "C_Back_6_15", "C_Tail_1_16", "C_Tail_2_17", "C_Tail_3_18", "C_Chestpoint_19"]

# (name without side, left-side prefix, right-side prefix, body region)
SIDED = [
    ("Temple_3", "L_", "R_", "head"), ("Cheek_4", "L_", "R_", "head"), ("Jaw_5", "L_", "R_", "head"),
    ("Chin_6", "L_", "R_", "head"),
    ("Neck_1_7", "L_", "R_", "neck"), ("Neck_2_8", "L_", "R_", "neck"), ("Neck_3_9", "L_", "R_", "neck"),
    ("ShoulderBlade_20", "L_", "R_", "body"), ("ShoulderJoint_21", "L_", "R_", "body"),
    ("ElbowJoint_22", "L_", "R_", "body"),
    ("CarpalJoint_23", "L_", "R_", "lower_leg"), ("FetlockJoint_24", "LF_", "RF_", "lower_leg"),
    ("Hoof_Back_72", "LF_", "RF_", "lower_leg"),
    ("Pelvis_1_25", "L_", "R_", "body"), ("Pelvis_2_26", "L_", "R_", "body"), ("HipJoint_27", "L_", "R_", "body"),
    ("StifleJoint_28", "L_", "R_", "body"), ("PointOfHock_29", "L_", "R_", "lower_leg"),
    ("HockJoint_30", "L_", "R_", "lower_leg"), ("FetlockJoint_31", "LH_", "RH_", "lower_leg"),
    ("Hoof_Back_75", "LH_", "RH_", "lower_leg"),
]

POINTS: list[str] = CENTER + [p + n for n, l, r, _ in SIDED for p in (l, r)]
assert len(POINTS) == 54, len(POINTS)

SIDE = {}      # point -> 'L' / 'R' / None
REGION = {}    # point -> region
for n in CENTER:
    SIDE[n], REGION[n] = None, "center"
for n, l, r, reg in SIDED:
    SIDE[l + n], REGION[l + n] = "L", reg
    SIDE[r + n], REGION[r + n] = "R", reg

PAIRS = [(l + n, r + n) for n, l, r, _ in SIDED]          # for mirror flipping during training

# pairs that define the left-right axis of each region
AXIS_PAIRS = {
    "head": ["Temple_3", "Cheek_4", "Jaw_5"],
    "neck": ["Neck_1_7", "Neck_2_8", "Neck_3_9"],
    "body": ["ShoulderJoint_21", "ShoulderBlade_20", "HipJoint_27", "Pelvis_1_25", "Pelvis_2_26"],
}

SKELETON = [  # for DeepLabCut images only
    ["C_Poll_1", "C_Back_1_10"], ["C_Back_1_10", "C_Back_2_11"], ["C_Back_2_11", "C_Back_3_12"],
    ["C_Back_3_12", "C_Back_4_13"], ["C_Back_4_13", "C_Back_5_14"], ["C_Back_5_14", "C_Back_6_15"],
    ["C_Back_6_15", "C_Tail_1_16"], ["C_Tail_1_16", "C_Tail_2_17"], ["C_Tail_2_17", "C_Tail_3_18"],
] + [
    [s + a, s + b] for s in ("L_", "R_") for a, b in
    (("ShoulderBlade_20", "ShoulderJoint_21"), ("ShoulderJoint_21", "ElbowJoint_22"),
     ("ElbowJoint_22", "CarpalJoint_23"), ("HipJoint_27", "StifleJoint_28"), ("StifleJoint_28", "HockJoint_30"))
] + [
    ["L_CarpalJoint_23", "LF_FetlockJoint_24"], ["LF_FetlockJoint_24", "LF_Hoof_Back_72"],
    ["R_CarpalJoint_23", "RF_FetlockJoint_24"], ["RF_FetlockJoint_24", "RF_Hoof_Back_72"],
    ["L_HockJoint_30", "LH_FetlockJoint_31"], ["LH_FetlockJoint_31", "LH_Hoof_Back_75"],
    ["R_HockJoint_30", "RH_FetlockJoint_31"], ["RH_FetlockJoint_31", "RH_Hoof_Back_75"],
]


def lateral_axes(X: np.ndarray, labels: list[str]) -> dict:
    """Right -> left axes and region centres from the 3D markers of one frame. X: (132, 3)."""
    idx = {n: i for i, n in enumerate(labels)}
    out = {}
    for reg, names in AXIS_PAIRS.items():
        vecs, pts = [], []
        for n in names:
            for lp, rp in (("L_", "R_"),):
                a, b = idx.get(lp + n), idx.get(rp + n)
                if a is None or b is None:
                    continue
                if np.isfinite(X[a]).all() and np.isfinite(X[b]).all():
                    vecs.append(X[a] - X[b])
                    pts += [X[a], X[b]]
        if vecs:
            v = np.mean(vecs, axis=0)
            nv = np.linalg.norm(v)
            if nv > 1e-6:
                out[reg] = (v / nv, np.mean(pts, axis=0))
    if "neck" not in out and "body" in out:
        out["neck"] = out["body"]
    if "head" not in out and "neck" in out:
        out["head"] = out["neck"]
    return out


def far_side_hidden(axes: dict, cam_center: np.ndarray, region: str, side: str | None,
                    keep_lower_legs: bool, thr: float = 0.25) -> bool:
    """True if the point is on the side far from the camera and must be treated as hidden.
    Camera in front or behind (|cos| < thr): both sides are visible.
    Lower leg parts (carpus/hock and below) are not hidden by default: far legs are usually visible
    under the belly, and with 2-4 cameras the far legs could not be found at all without them."""
    if side is None or region == "center":
        return False
    if region == "lower_leg" and keep_lower_legs:
        return False
    reg = "body" if region == "lower_leg" else region
    if reg not in axes:
        return False
    axis, center = axes[reg]
    to_cam = cam_center - center
    s = float(np.dot(to_cam / (np.linalg.norm(to_cam) + 1e-9), axis))
    if s > thr:            # camera on the horse's left side -> right points hidden
        return side == "R"
    if s < -thr:           # camera on the right -> left points hidden
        return side == "L"
    return False
