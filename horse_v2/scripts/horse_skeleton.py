"""Horse skeleton for the solver: joints, hierarchy, and where each of the 54 network points sits on the skeleton.

Proportions are PFERD horse 1 (user decision of 15.10). Calibration from its 3D mocap:

    python horse_skeleton.py [--subject ID_1] [--out horse1_skeleton.json]

The result is stored next to the scripts (horse1_skeleton.json); the solver does not need PFERD data.

Skeleton coordinate system (as in Maya and in the user's rig): centimetres, Y up, the horse faces +Z,
left side is +X. The rest pose (frame 0 in the scene) is the "average stance" of horse 1: the position of each point
in the body frame, median over all frames of all its trials, left and right averaged mirror-wise.

Joints (what defines each joint):
  pelvis - midpoint between the hip markers (L/R HipJoint_27), the root, 6 degrees of freedom;
  spine_1, spine_2, spine_3 - back markers C_Back_5, C_Back_3, C_Back_1 (withers);
  neck_1..3 - midpoints of the neck marker pairs Neck_3 (base), Neck_2, Neck_1 (near the poll);
  head - midpoint of the temples (Temple_3), head_end - midpoint of the chin markers (Chin_6), end of the chain;
  tail_1..3 - tail markers C_Tail_1..3 (tail_3 is the end);
  front leg: scapula (top of the shoulder blade, ShoulderBlade_20) -> shoulder (ShoulderJoint_21) ->
    elbow (ElbowJoint_22) -> carpus ("knee" = wrist, CarpalJoint_23) ->
    fetlock_front (FetlockJoint_24) -> hoof_front (end, rear hoof marker 72);
  hind leg: hip (HipJoint_27) -> stifle (StifleJoint_28) ->
    hock (HockJoint_30) -> fetlock_back (FetlockJoint_31) -> hoof_back (end, marker 75).
Markers sit on the skin beside the joint. A leg joint centre = the marker shifted towards the body midline by MEDIAL_CM
(estimated from leg thickness, not measured). Back, neck, head and tail markers are on the skin, without a shift.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_FILE = HERE / "horse1_skeleton.json"

# (joint, parent). End joints (no rotation) are listed in END.
JOINTS = [
    ("pelvis", None),
    ("spine_1", "pelvis"), ("spine_2", "spine_1"), ("spine_3", "spine_2"),
    ("neck_1", "spine_3"), ("neck_2", "neck_1"), ("neck_3", "neck_2"), ("head", "neck_3"), ("head_end", "head"),
    ("tail_1", "pelvis"), ("tail_2", "tail_1"), ("tail_3", "tail_2"),
] + [
    (f"{s}_{n}", p.format(s=s)) for s in ("l", "r") for n, p in (
        ("scapula", "spine_3"), ("shoulder", "{s}_scapula"), ("elbow", "{s}_shoulder"), ("carpus", "{s}_elbow"),
        ("fetlock_front", "{s}_carpus"), ("hoof_front", "{s}_fetlock_front"),
        ("hip", "pelvis"), ("stifle", "{s}_hip"), ("hock", "{s}_stifle"), ("fetlock_back", "{s}_hock"),
        ("hoof_back", "{s}_fetlock_back"))
]
END = {"head_end", "tail_3", "l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back"}
NAMES = [j for j, _ in JOINTS]
PARENT = dict(JOINTS)
ROT = [j for j in NAMES if j not in END]                 # joints that rotate

# leg joint -> marker (the side is substituted)
LEG_MARKER = {"scapula": "{S}_ShoulderBlade_20", "shoulder": "{S}_ShoulderJoint_21", "elbow": "{S}_ElbowJoint_22",
              "carpus": "{S}_CarpalJoint_23", "fetlock_front": "{S}F_FetlockJoint_24", "hoof_front": "{S}F_Hoof_Back_72",
              "hip": "{S}_HipJoint_27", "stifle": "{S}_StifleJoint_28", "hock": "{S}_HockJoint_30",
              "fetlock_back": "{S}H_FetlockJoint_31", "hoof_back": "{S}H_Hoof_Back_75"}
# shift of the leg joint centre from the marker towards the body midline, cm (estimate: half the leg thickness at that level)
MEDIAL_CM = {"scapula": 6.0, "shoulder": 9.0, "elbow": 8.0, "carpus": 4.0, "fetlock_front": 3.0, "hoof_front": 3.0,
             "hip": 8.0, "stifle": 8.0, "hock": 4.0, "fetlock_back": 3.0, "hoof_back": 3.0}
# if the marker is missing in the horse's mocap, the offset from its joint is an estimate, cm (poll: above and behind the temples)
MISSING_GUESS = {"C_Poll_1": (0.0, 6.0, -6.0), "C_Forehead_2": (0.0, 2.0, 8.0)}
CENTER_JOINT = {"spine_1": ["C_Back_5_14"], "spine_2": ["C_Back_3_12"], "spine_3": ["C_Back_1_10"],
                "neck_1": ["L_Neck_3_9", "R_Neck_3_9"], "neck_2": ["L_Neck_2_8", "R_Neck_2_8"],
                "neck_3": ["L_Neck_1_7", "R_Neck_1_7"], "head": ["L_Temple_3", "R_Temple_3"],
                "head_end": ["L_Chin_6", "R_Chin_6"],
                "tail_1": ["C_Tail_1_16"], "tail_2": ["C_Tail_2_17"], "tail_3": ["C_Tail_3_18"]}

# which joint (segment) each network point sits on
MARKER_JOINT = {
    "C_Poll_1": "head", "C_Forehead_2": "head",
    "C_Back_1_10": "spine_3", "C_Back_2_11": "spine_2", "C_Back_3_12": "spine_2", "C_Back_4_13": "spine_1",
    "C_Back_5_14": "spine_1", "C_Back_6_15": "pelvis",
    "C_Tail_1_16": "tail_1", "C_Tail_2_17": "tail_2", "C_Tail_3_18": "tail_3", "C_Chestpoint_19": "spine_3",
}
for _s in ("L", "R"):
    _l = _s.lower()
    MARKER_JOINT.update({
        f"{_s}_Temple_3": "head", f"{_s}_Cheek_4": "head", f"{_s}_Jaw_5": "head", f"{_s}_Chin_6": "head",
        f"{_s}_Neck_1_7": "neck_3", f"{_s}_Neck_2_8": "neck_2", f"{_s}_Neck_3_9": "neck_1",
        f"{_s}_ShoulderBlade_20": f"{_l}_scapula", f"{_s}_ShoulderJoint_21": f"{_l}_shoulder",
        f"{_s}_ElbowJoint_22": f"{_l}_elbow", f"{_s}_CarpalJoint_23": f"{_l}_carpus",
        f"{_s}F_FetlockJoint_24": f"{_l}_fetlock_front", f"{_s}F_Hoof_Back_72": f"{_l}_hoof_front",
        f"{_s}_Pelvis_1_25": "pelvis", f"{_s}_Pelvis_2_26": "pelvis", f"{_s}_HipJoint_27": f"{_l}_hip",
        f"{_s}_StifleJoint_28": f"{_l}_stifle", f"{_s}_PointOfHock_29": f"{_l}_hock",
        f"{_s}_HockJoint_30": f"{_l}_hock", f"{_s}H_FetlockJoint_31": f"{_l}_fetlock_back",
        f"{_s}H_Hoof_Back_75": f"{_l}_hoof_back",
    })
assert set(MARKER_JOINT) == set(hp.POINTS), set(hp.POINTS) ^ set(MARKER_JOINT)


def mirror_name(n: str) -> str:
    for a, b in (("LF_", "RF_"), ("LH_", "RH_"), ("L_", "R_"), ("l_", "r_")):
        if n.startswith(a):
            return b + n[len(a):]
        if n.startswith(b):
            return a + n[len(b):]
    return n


# ------------------------------------------------------------------ calibration ---

def body_frames(P: dict) -> tuple[np.ndarray, np.ndarray]:
    """Body frame in each frame: origin - midpoint of the hip markers, Z - forward (towards the withers,
    horizontal), Y - up (world vertical), X - left. P: name -> (F, 3) in cm, Y up.
    -> (origin (F, 3), matrix (F, 3, 3) whose columns are the X, Y, Z axes)."""
    o = (P["L_HipJoint_27"] + P["R_HipJoint_27"]) / 2
    fwd = P["C_Back_1_10"] - o
    fwd[:, 1] = 0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), fwd.shape)
    x = np.cross(up, fwd)
    return o, np.stack([x, up, fwd], axis=-1)


def mocap_to_y_up(X: np.ndarray) -> np.ndarray:
    """PFERD: metres, Z up -> cm, Y up (rotation about X by -90 deg: (x, y, z) -> (x, z, -y))."""
    return np.stack([X[..., 0], X[..., 2], -X[..., 1]], axis=-1) * 100.0


def joint_positions(P: dict) -> dict:
    """Joint centres from the points (F, 3) in cm, Y up. Points are keyed by the names of the 54-point set."""
    o, R = body_frames(P)
    xaxis = R[:, :, 0]
    J = {"pelvis": o}
    for j, ms in CENTER_JOINT.items():
        J[j] = np.mean([P[m] for m in ms], axis=0)
    for s, sgn in (("l", 1.0), ("r", -1.0)):
        for n, m in LEG_MARKER.items():
            J[f"{s}_{n}"] = P[m.format(S=s.upper())] - sgn * MEDIAL_CM[n] * xaxis
    return J


def calibrate(trial_files: list[Path]) -> dict:
    from common import load_kp2d
    loc_m = {n: [] for n in hp.POINTS}          # points in the body frame
    loc_j = {n: [] for n in NAMES}               # joints in the body frame
    lens = {n: [] for n in NAMES if PARENT[n]}
    for f in trial_files:
        kp = load_kp2d(f)
        X = mocap_to_y_up(kp["mocap3d"])
        P = {n: (X[:, kp["labels"].index(n)] if n in kp["labels"] else np.full((len(X), 3), np.nan))
             for n in hp.POINTS}
        o, R = body_frames(P)
        J = joint_positions(P)
        to_local = lambda v: np.einsum("fji,fj->fi", R, v - o)            # noqa: E731
        for n in hp.POINTS:
            loc_m[n].append(to_local(P[n]))
        for n in NAMES:
            loc_j[n].append(to_local(J[n]))
            if PARENT[n]:
                lens[n].append(np.linalg.norm(J[n] - J[PARENT[n]], axis=1))
    med = lambda a: np.nanmedian(np.concatenate(a), axis=0)                 # noqa: E731
    mj = {n: med(loc_j[n]) for n in NAMES}
    mm = {n: med(loc_m[n]) for n in hp.POINTS}
    L = {n: float(np.nanmedian(np.concatenate(lens[n]))) for n in lens}

    # mirror symmetry: left and right are averaged, the body midline is at X = 0
    def sym(d):
        out = {}
        for n, v in d.items():
            m = mirror_name(n)
            w = d.get(m, v) * np.array([-1.0, 1.0, 1.0])
            a = (v + w) / 2 if m != n else np.array([0.0, v[1], v[2]])
            out[n] = a
        return out
    mj, mm = sym(mj), sym(mm)
    L = {n: (L[n] + L.get(mirror_name(n), L[n])) / 2 for n in L}

    # rest pose: bone directions from the mean pose, lengths are medians over frames
    rest = {"pelvis": mj["pelvis"]}
    for n in NAMES[1:]:
        p = PARENT[n]
        v = mj[n] - mj[p]
        rest[n] = rest[p] + v / max(np.linalg.norm(v), 1e-6) * L[n]
    # network point on a joint: offset in the rest pose (joints at rest have no rotation, so the offset is in world axes)
    moff, guessed = {}, []
    for m in hp.POINTS:
        j = MARKER_JOINT[m]
        v = mm[m] - mj[j]
        if not np.isfinite(v).all():                  # this horse lacks the marker (horse 1: C_Poll_1)
            v = np.array(MISSING_GUESS.get(m, (0.0, 0.0, 0.0)), float)
            guessed.append(m)
        moff[m] = v.tolist()
    # floor in the rest pose: under the hooves (the heel marker is about 3 cm above the ground)
    g = min(rest[n][1] for n in ("l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back")) - 3.0
    lift = -g
    rest_world = {n: (rest[n] + np.array([0.0, lift, 0.0])).tolist() for n in NAMES}
    return {
        "format": "horse-mocap-skeleton", "version": 1, "units": "cm", "up": "Y", "forward": "Z", "left": "X",
        "source": [Path(f).name for f in trial_files],
        "joints": [{"name": n, "parent": PARENT[n], "end": n in END,
                    "rest": [round(v, 3) for v in rest_world[n]],
                    "offset": [round(v, 3) for v in (np.array(rest_world[n]) - (np.array(rest_world[PARENT[n]])
                                                                                 if PARENT[n] else 0))]}
                   for n in NAMES],
        "bone_cm": {n: round(L[n], 2) for n in L},
        "markers": {m: {"joint": MARKER_JOINT[m], "offset": [round(v, 3) for v in moff[m]],
                        **({"guessed": True} if m in guessed else {})} for m in hp.POINTS},
        "medial_cm": MEDIAL_CM,
        "pelvis_height_cm": round(lift, 2),
    }


def load(path: Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_FILE).read_text(encoding="utf-8"))


def main() -> int:
    from common import data_root, trial_cameras, trials
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="ID_1")
    ap.add_argument("--files", nargs="*", help="PFERD 2D points files (instead of searching by horse)")
    ap.add_argument("--out", default=str(DEFAULT_FILE))
    args = ap.parse_args()
    if args.files:
        files = [Path(f) for f in args.files]
    else:
        sub = data_root() / "PFERD" / args.subject
        files = [trial_cameras(sub, t)[0][2] for t in trials(sub)]
    sk = calibrate(files)
    Path(args.out).write_text(json.dumps(sk, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Skeleton: {args.out}; trials {len(files)}; pelvis height {sk['pelvis_height_cm']} cm")
    for n, v in sk["bone_cm"].items():
        print(f"  {n:16s} {v:6.1f} cm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
