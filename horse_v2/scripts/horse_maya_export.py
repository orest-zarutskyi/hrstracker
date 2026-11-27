"""
HRStracker — horse skeleton into a Maya ASCII scene (.ma) that Maya opens by itself, without scripts.
A copy of app/maya_export.py from MoCap Studio (checked in Maya 2026 on a human skeleton on 30.09) with a horse caption.

Inside: joints (hierarchy and bone lengths), animation curves for the pelvis translation and joint rotations,
frame rate and playback range. Frame 0 is the horse's resting pose (rest pose), animation starts at frame 1.

The format is the same as Maya itself writes when saving: createNode / setAttr / connectAttr.
Keys are stored as in any saved .ma: setAttr -s N ".ktv[0:N-1]" time value …

v2: a hoof_tracks group (hidden) with a locator for each hoof track_<hoof>: rotateY — hoof heading (on stance
the pelvis heading at touchdown is held, in swing it blends smoothly to the next one), attributes contact (1 — stance) and
hoofHeight (hoof height above the floor, cm). The transfer to the rig uses them to place a "flat" hoof and keys by stride phase.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FPS_UNITS = {15: "game", 24: "film", 25: "pal", 30: "ntsc", 48: "show", 50: "palf", 60: "ntscf"}
AXES = ("X", "Y", "Z")
ORDERS = ["xyz", "yzx", "zxy", "xzy", "yxz", "zyx"]      # index = rotateOrder value in Maya


def _euler_filter(e):
    """Continuous angles without flips: in each frame, of the two equivalent sets (a, b, c) and
    (a+180, 180-b, c+180) plus whole turns, the one closest to the previous frame is taken (like Euler Filter in Maya).
    The first frame is the one closest to the T-pose (zeros)."""
    prev = np.zeros(3)
    out = np.empty_like(e)
    for i, c0 in enumerate(e):
        best, bd = None, None
        for c in (c0, np.array([c0[0] + 180.0, 180.0 - c0[1], c0[2] + 180.0])):
            c = c + 360.0 * np.round((prev - c) / 360.0)
            d = np.abs(c - prev).sum()
            if bd is None or d < bd:
                best, bd = c, d
        out[i] = prev = best
    return out


def joint_rotations(series_xyz_deg):
    """Angles from the file (order xyz, degrees) -> (rotateOrder index, angles on axes X, Y, Z).
    The rotation order is chosen per joint so that the middle axis is as far as possible from ±90° (gimbal lock),
    e.g. for the elbow. The pose in each frame is the same — only the way the angles are written changes."""
    rot = Rotation.from_euler("xyz", np.asarray(series_xyz_deg, float), degrees=True)
    scores = []
    for i, o in enumerate(ORDERS):
        mid = np.abs(np.sin(np.radians(rot.as_euler(o, degrees=True)[:, 1]))).max()
        scores.append(mid - (0.05 if o == "xyz" else 0.0))      # when nearly equal — the usual xyz
    idx = int(np.argmin(scores))
    o = ORDERS[idx]
    e = _euler_filter(rot.as_euler(o, degrees=True))
    xyz = np.zeros_like(e)
    for k, axis in enumerate(o):
        xyz[:, "xyz".index(axis)] = e[:, k]
    return idx, xyz


def _num(v: float) -> str:
    s = f"{float(v):.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _ktv(times, values) -> str:
    pairs = [f"{t} {_num(v)}" for t, v in zip(times, values)]
    lines = ["  ".join(pairs[i:i + 8]) for i in range(0, len(pairs), 8)]
    return "\n\t\t ".join(lines)


HOOVES = ["l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back"]
STANCE_SPEED = 30.0          # cm/s along the floor: slower — the hoof is planted
STANCE_HIGH = 12.0           # cm above the floor: higher — not stance
STANCE_MIN = 4               # stance no shorter than this many frames; gaps up to STANCE_GAP frames inside a stance are filled
STANCE_GAP = 2
HOOF_FLOOR_CM = 0.9          # the lowest hoof above the floor (as in the solver); with the 5th percentile the floor drifted by −14 cm


def _runs(mask):
    """Runs of True: [(start, end exclusive), …]."""
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def forward_kinematics(data: dict):
    """Joint positions (n, J, 3) and the pelvis rotation in the world (n, 3, 3) from the skeleton file data (cm)."""
    to_cm = {"cm": 1.0, "m": 100.0, "mm": 0.1}.get(data.get("units", "cm"), 1.0)
    joints = data["joints"]
    n = int(data["frames"])
    idx = {j["name"]: i for i, j in enumerate(joints)}
    pos = np.zeros((n, len(joints), 3))
    rw = np.zeros((n, len(joints), 3, 3))
    eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    for i, j in enumerate(joints):
        rl = (Rotation.from_euler("xyz", np.asarray(data["rotations"][j["name"]], float), degrees=True).as_matrix()
              if j["name"] in data["rotations"] else eye)
        if j["parent"] is None:
            pos[:, i] = np.asarray(data["root_translation"], float) * to_cm
            rw[:, i] = rl
        else:
            p = idx[j["parent"]]
            pos[:, i] = pos[:, p] + np.einsum("nij,j->ni", rw[:, p], np.asarray(j["offset"], float) * to_cm)
            rw[:, i] = rw[:, p] @ rl
    return pos, rw[:, 0], idx


def hoof_tracks(data: dict, fps: float) -> dict | None:
    """-> {hoof: (heading, °; stance 0/1; height, cm)} per animation frame, or None (no hooves in the file)."""
    if not all(h in {j["name"] for j in data["joints"]} for h in HOOVES):
        return None
    pos, r_root, idx = forward_kinematics(data)
    fwd = r_root @ np.array([0.0, 0.0, 1.0])
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])))          # pelvis heading: rotation about Y from +Z
    P = pos[:, [idx[h] for h in HOOVES]]                                     # (n, 4, 3)
    floor = float(np.median(P[..., 1].min(axis=1))) - HOOF_FLOOR_CM                  # the lowest hoof is on the floor
    height = P[..., 1] - floor
    v = np.gradient(P, axis=0) * fps
    speed = np.linalg.norm(v[..., [0, 2]], axis=-1)
    out = {}
    n = len(yaw)
    solver = data.get("stance")         # solver stances (video: the hoof is planted) — if present, instead of speed and height
    if solver is not None and (len(solver) != len(HOOVES) or any(len(x) != n for x in solver)):
        solver = None
    for k, h in enumerate(HOOVES):
        # 02.11, 239034: the near fore stands (by the video — stance from frame 424), but the hoof from one camera is 10–12 cm off — by height
        # the stance flickered, the transfer to Maya made the leg jerk FK <-> IK (frames 430–445)
        st = (np.asarray(solver[k], bool) if solver is not None
              else (speed[:, k] < STANCE_SPEED) & (height[:, k] < STANCE_HIGH))
        for a, b in _runs(~st):                                              # short gaps inside a stance
            if 0 < a and b < n and b - a <= STANCE_GAP:
                st[a:b] = True
        for a, b in _runs(st):
            if b - a < STANCE_MIN:
                st[a:b] = False
        runs = _runs(st)
        hold = [yaw[a] for a, _ in runs]                                     # heading at touchdown
        y = yaw.copy()
        for (a, b), hv in zip(runs, hold):
            y[a:b] = hv
        for (a0, b0), (a1, _), h0, h1 in zip(runs[:-1], runs[1:], hold[:-1], hold[1:]):
            s = (np.arange(b0, a1) - (b0 - 1)) / float(a1 - b0 + 1)          # swing: smoothly to the next stance
            s = s * s * (3 - 2 * s)
            y[b0:a1] = h0 + s * (h1 - h0)
        if runs and runs[-1][1] < n:                                         # after the last stance — without a jump
            b = runs[-1][1]
            y[b:] = hold[-1] + (yaw[b:] - yaw[b - 1])
        out[h] = (y, st.astype(float), height[:, k])
    return out


def skeleton_to_ma(data: dict, name: str = "take") -> str:
    """data — contents of *_horse_<2d|3d>.json (MoCap Studio skeleton format). Returns the .ma text."""
    if data.get("format") != "mocapstudio-skeleton":
        raise ValueError("this is not a MoCap Studio skeleton file")
    to_cm = {"cm": 1.0, "m": 100.0, "mm": 0.1}.get(data.get("units", "cm"), 1.0)
    fps = float(data.get("fps", 30))
    r = int(round(fps))
    tunit = FPS_UNITS.get(r, f"{r}fps")
    n = int(data["frames"])
    first = int(data.get("start_frame", 0)) + 1
    tpose = first - 1
    times = [tpose] + [first + i for i in range(n)]
    joints = data["joints"]
    root = joints[0]["name"]

    out = [
        "//Maya ASCII 2024 scene",
        f"//Name: {name}.ma",
        "//HRStracker: horse skeleton, frame 0 = rest stance, animation from frame 1",
        'requires maya "2024";',
        f"currentUnit -l centimeter -a degree -t {tunit};",
        'fileInfo "application" "maya";',
    ]
    rots = {jn: joint_rotations(series) for jn, series in data["rotations"].items()}
    for j in joints:
        par = f' -p "{j["parent"]}"' if j["parent"] else ""
        ox, oy, oz = [_num(v * to_cm) for v in j["offset"]]
        out += [f'createNode joint -n "{j["name"]}"{par};',
                f'\tsetAttr ".t" -type "double3" {ox} {oy} {oz} ;']
        if j["name"] in rots and rots[j["name"]][0]:
            out.append(f'\tsetAttr ".ro" {rots[j["name"]][0]};')
        out.append('\tsetAttr ".radi" 2;')

    conns = []

    def curve(ctype, cname, vals, dst):
        out.extend([f'createNode {ctype} -n "{cname}";',
                    '\tsetAttr ".wgt" no;',
                    f'\tsetAttr -s {len(times)} ".ktv[0:{len(times) - 1}]"  {_ktv(times, vals)};'])
        conns.append(f'connectAttr "{cname}.o" "{dst}";')

    rest = [v * to_cm for v in joints[0]["offset"]]
    tr = data["root_translation"]
    for a, ax in enumerate(AXES):
        curve("animCurveTL", f"{root}_translate{ax}", [rest[a]] + [p[a] * to_cm for p in tr], f"{root}.t{ax.lower()}")
    for jname, (_, xyz) in rots.items():
        for a, ax in enumerate(AXES):
            curve("animCurveTA", f"{jname}_rotate{ax}", [0.0] + xyz[:, a].tolist(), f"{jname}.r{ax.lower()}")

    tracks = hoof_tracks(data, fps)
    if tracks:
        pos0, _, idx0 = forward_kinematics({**data, "frames": 1, "root_translation": [joints[0]["offset"]],
                                            "rotations": {k: [[0.0, 0.0, 0.0]] for k in data["rotations"]}})
        floor0 = float(min(pos0[0, idx0[h], 1] for h in HOOVES))
        out += ['createNode transform -n "hoof_tracks";', '\tsetAttr ".v" no;']
        for h, (y, st, hh) in tracks.items():
            t = f"track_{h}"
            out += [f'createNode transform -n "{t}" -p "hoof_tracks";',
                    '\taddAttr -ci true -sn "contact" -ln "contact" -min 0 -max 1 -at "double";',
                    '\taddAttr -ci true -sn "hoofHeight" -ln "hoofHeight" -at "double";',
                    '\tsetAttr -k on ".contact";',
                    '\tsetAttr -k on ".hoofHeight";',
                    f'createNode locator -n "{t}Shape" -p "{t}";',
                    '\tsetAttr -k off ".v";']
            curve("animCurveTA", f"{t}_rotateY", [0.0] + y.tolist(), f"{t}.ry")
            curve("animCurveTU", f"{t}_contact", [1.0] + st.tolist(), f"{t}.contact")
            curve("animCurveTU", f"{t}_hoofHeight", [pos0[0, idx0[h], 1] - floor0] + hh.tolist(), f"{t}.hoofHeight")

    if data.get("camera"):
        out += camera_ma(data["camera"], tpose)

    out += ['createNode script -n "sceneConfigurationScriptNode";',
            f'\tsetAttr ".b" -type "string" "playbackOptions -min {tpose} -max {times[-1]} '
            f'-ast {tpose} -aet {times[-1]} ";',
            '\tsetAttr ".st" 6;']
    out += conns
    out.append(f"// End of {name}.ma")
    return "\n".join(out) + "\n"


FILM_IN = 36.0 / 25.4          # width of the Maya camera frame, inches (36 mm — like a full frame)


def camera_maya(cam: dict) -> dict:
    """Video camera (solver: p_world = R·p_cam + t, cm; camera x right, y down, z forward; K — camera matrix, px)
    -> Maya camera: position, rotations (order xyz, °), focal length (mm), frame (inches), frame offset (inches).
    The Maya camera looks along −Z, Y is up: its axes in the world = R·diag(1, −1, −1)."""
    R, t, K = np.asarray(cam["R"], float), np.asarray(cam["t"], float), np.asarray(cam["K"], float)
    w, h = [float(v) for v in cam["size"]]
    M = R @ np.diag([1.0, -1.0, -1.0])
    rot = Rotation.from_matrix(M).as_euler("xyz", degrees=True)              # Rz·Ry·Rx — order xyz in Maya
    hfa, vfa = FILM_IN, FILM_IN * h / w
    return {"t": t.tolist(), "r": rot.tolist(), "fl": float(K[0, 0] * 36.0 / w), "hfa": hfa, "vfa": vfa,
            "hfo": float((w / 2 - K[0, 2]) / w * hfa), "vfo": float((K[1, 2] - h / 2) / h * vfa),
            "w": int(w), "h": int(h)}


def camera_ma(cam: dict, frame0: int) -> list[str]:
    """Camera video_cam — where the video was shot from (look through it: the skeleton lies on the horse from the video).
    It also holds where the video and its 2D keypoints are and which scene frame is the first frame of the video (for a side-by-side playblast)."""
    c = camera_maya(cam)

    def s(v):
        return str(v).replace("\\", "/").replace('"', '\\"')
    lines = ['createNode transform -n "video_cam";',
             f'\tsetAttr ".t" -type "double3" {_num(c["t"][0])} {_num(c["t"][1])} {_num(c["t"][2])} ;',
             f'\tsetAttr ".r" -type "double3" {_num(c["r"][0])} {_num(c["r"][1])} {_num(c["r"][2])} ;']
    attrs = [("videoPath", s(cam.get("video", ""))), ("pointsPath", s(cam.get("points", "")))]
    for ln, v in attrs:
        lines += [f'\taddAttr -ci true -sn "{ln}" -ln "{ln}" -dt "string";',
                  f'\tsetAttr ".{ln}" -type "string" "{v}";']
    for ln, v in (("videoWidth", c["w"]), ("videoHeight", c["h"]), ("videoFrame0", int(frame0) + 1)):
        lines += [f'\taddAttr -ci true -sn "{ln}" -ln "{ln}" -at "long";', f'\tsetAttr ".{ln}" {v};']
    lines += ['createNode camera -n "video_camShape" -p "video_cam";',
              '\tsetAttr -k off ".v";',
              f'\tsetAttr ".cap" -type "double2" {_num(c["hfa"])} {_num(c["vfa"])} ;',
              f'\tsetAttr ".hfo" {_num(c["hfo"])};',
              f'\tsetAttr ".vfo" {_num(c["vfo"])};',
              '\tsetAttr ".ff" 1;',                                             # fit the frame to the width
              f'\tsetAttr ".fl" {_num(c["fl"])};',
              '\tsetAttr ".ncp" 1;',
              '\tsetAttr ".fcp" 1000000;',
              '\tsetAttr ".coi" 1000;',
              '\tsetAttr ".ovr" 1;',
              '\tsetAttr ".imn" -type "string" "video_cam";',
              '\tsetAttr ".den" -type "string" "video_cam_depth";',
              '\tsetAttr ".man" -type "string" "video_cam_mask";',
              '\tsetAttr ".dfg" yes;',                                          # video frame border in the viewport
              '\tsetAttr ".dgm" yes;']
    return lines


def write_ma(json_path, ma_path=None) -> Path:
    json_path = Path(json_path)
    ma_path = Path(ma_path) if ma_path else json_path.with_suffix(".ma")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ma_path.write_text(skeleton_to_ma(data, ma_path.stem), encoding="utf-8", newline="\n")
    return ma_path


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(write_ma(p))
