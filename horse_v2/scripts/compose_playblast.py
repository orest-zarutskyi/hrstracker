"""HRStracker: compositing a Maya playblast with the source video — frame for frame.

    python compose_playblast.py --video <video> --playblast <folder with pb.NNNN.jpg> --out <file.mp4>
                                [--points <.points2d.npz file>] [--thr 0.2] [--mode side|overlay|both]

Maya frame N = video frame N − 1 (scene frame "start − 1" is the rest pose), the Maya frame number comes from the playblast image name.
Modes:
  side    — video on the left (with 2D keypoints if --points is given), playblast on the right;
  overlay — one window: the rig over the video (the playblast background must be black — the Maya button shoots it that way);
  both    — video with keypoints on the left, the rig over the video on the right.
Each window is at most 1920 wide and 1080 px high. Launched by the "Playblast + video" button of the Maya transfer window
(maya\\horse_retarget_v2.py) — Python in Maya has no OpenCV, so the compositing is here, in the dlc_env environment.
Lines: "@@progress <frame> <frames>", "@@done <file>".
"""
from __future__ import annotations

import argparse
import re
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402

COL = {"L": (255, 163, 77), "R": (108, 92, 255), None: (196, 214, 61)}      # BGR: as in the HRStracker window
BG_LEVEL = 18                     # a brighter playblast pixel is the rig, a darker one is the background
OVER_ALPHA = 0.7                  # how opaque the rig is over the video
# bones for drawing — as in the HRStracker window: the neck is a chain of its own points, not a "poll — withers" line
BONES = [(hp.POINTS.index(a), hp.POINTS.index(b)) for a, b in hp.SKELETON if (a, b) != ("C_Poll_1", "C_Back_1_10")] + [
    (hp.POINTS.index(a), hp.POINTS.index(b)) for a, b in (
        ("C_Poll_1", "C_Forehead_2"),
        *[(f"{s}Neck_1_7", f"{s}Neck_2_8") for s in ("L_", "R_")],
        *[(f"{s}Neck_2_8", f"{s}Neck_3_9") for s in ("L_", "R_")],
        *[(f"{s}Neck_3_9", f"{s}ShoulderBlade_20") for s in ("L_", "R_")],
        *[("C_Poll_1", f"{s}Neck_1_7") for s in ("L_", "R_")],
        *[(f"{s}Jaw_5", f"{s}Chin_6") for s in ("L_", "R_")],
        *[(f"{s}Pelvis_2_26", f"{s}HipJoint_27") for s in ("L_", "R_")],
        *[(f"{s}StifleJoint_28", f"{s}PointOfHock_29") for s in ("L_", "R_")])]


def panel_size(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, 1920 / w, 1080 / h)
    return int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2


def draw_points(img, xy, conf, thr: float, k: float):
    import cv2
    vis = np.isfinite(xy).all(1) & (conf >= thr)
    p = np.nan_to_num(xy) * k
    r = max(2, int(round(img.shape[0] / 200)))
    for a, b in BONES:
        if vis[a] and vis[b]:
            cv2.line(img, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]),
                     COL[hp.SIDE[hp.POINTS[a]] or hp.SIDE[hp.POINTS[b]]], max(1, r // 2), cv2.LINE_AA)
    for j in np.flatnonzero(vis):
        cv2.circle(img, tuple(int(v) for v in p[j]), r, COL[hp.SIDE[hp.POINTS[j]]], -1, cv2.LINE_AA)


def overlay(video, pb):
    mask = pb.max(axis=2) > BG_LEVEL
    out = video.copy()
    out[mask] = (OVER_ALPHA * pb[mask] + (1 - OVER_ALPHA) * video[mask]).astype(np.uint8)
    return out


def label(img, text: str):
    import cv2
    s = img.shape[0] / 900
    cv2.putText(img, text, (int(14 * s) + 1, int(34 * s) + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (int(14 * s), int(34 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (235, 235, 235), 2, cv2.LINE_AA)


def main() -> int:
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--playblast", required=True, help="folder with playblast images <name>.<frame>.jpg|png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", default="")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--mode", choices=("side", "overlay", "both"), default="side")
    args = ap.parse_args()

    frames = {}
    for f in Path(args.playblast).iterdir():
        m = re.search(r"\.(\d+)\.(jpg|jpeg|png|tif|iff)$", f.name, re.I)
        if m:
            frames[int(m.group(1))] = f
    if not frames:
        raise RuntimeError(f"no playblast images in {args.playblast}")
    maya = sorted(frames)
    pts = None
    if args.points and Path(args.points).exists():
        d = np.load(args.points, allow_pickle=False)
        if [str(x) for x in d["points"]] == hp.POINTS:
            pts = (d["xy"], d["conf"])
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"video cannot be opened: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pw, ph = panel_size(vw, vh)
    W = pw * (1 if args.mode == "overlay" else 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, ph))
    if not writer.isOpened():
        out = out.with_suffix(".avi")
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, ph))
    first_video = maya[0] - 1                       # Maya frame N = video frame N − 1
    if first_video < 0:
        raise RuntimeError(f"the playblast starts at frame {maya[0]}: this is the rest pose, not a video frame")
    i = 0
    while i < first_video and cap.grab():
        i += 1
    n = 0
    try:
        for k, mf in enumerate(range(maya[0], maya[-1] + 1)):
            ok, vid = cap.read()
            if not ok:
                break
            vf = mf - 1
            vid = cv2.resize(vid, (pw, ph), interpolation=cv2.INTER_AREA)
            pb_img = cv2.imread(str(frames[mf])) if mf in frames else None
            pb = np.zeros_like(vid) if pb_img is None else cv2.resize(pb_img, (pw, ph), interpolation=cv2.INTER_AREA)
            left = vid.copy()
            if pts is not None and vf < len(pts[0]):
                draw_points(left, pts[0][vf], pts[1][vf], args.thr, pw / vw)
            label(left, f"video {vf}")
            if args.mode == "overlay":
                frame = overlay(vid, pb)
                label(frame, f"video {vf} / Maya {mf}")
            else:
                right = overlay(vid, pb) if args.mode == "both" else pb
                label(right, f"Maya {mf}")
                frame = np.concatenate([left, right], axis=1)
            writer.write(frame)
            n += 1
            if k % 10 == 0:
                print(f"@@progress {k + 1} {len(maya)}", flush=True)
    finally:
        writer.release()
        cap.release()
    if n == 0:
        raise RuntimeError("no frames were composited")
    print(f"Composited {n} frames (Maya {maya[0]}–{maya[0] + n - 1} = video {maya[0] - 1}–{maya[0] + n - 2}), "
          f"{fps:g} fps: {out}", flush=True)
    print(f"@@done {out}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nCompositing ERROR.", flush=True)
        sys.exit(1)
