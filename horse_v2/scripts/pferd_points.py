"""
2D points from PFERD markers, no neural network (26.11.2026).

Next to a PFERD video lies the 3D mocap (KP2D_DATA/<trial>/<video>_2Dkp.npz): 132 markers already projected
into that camera. The script takes our 54 points from them and writes a points file in the same format as video_2d.py
(<video>_<label>.pferd54.points2d.npz). Far-side points (not seen by the camera) get low confidence,
as with the v2 network, so the solver and the window treat them like network output.

Needs only numpy and OpenCV; DeepLabCut and a GPU are not needed, so the program can be shown on a PFERD recording
even if the DeepLabCut environment and models are not installed.

Lines for the window: "@@progress <video index> <frame> <frames>", "@@done <video index> <file>".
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
from common import load_kp2d  # noqa: E402
from video_2d import result_path  # noqa: E402

MODEL = "pferd54"
CONF_VISIBLE = 0.95
CONF_HIDDEN = 0.05          # below any threshold: "not visible", as with the v2 network


def pferd_files(video: Path):
    """(2D markers file, camera file) for a PFERD video ...\\ID_x\\VIDEO_DATA\\<trial>\\<trial>_Miqus_<n>_<camera>.avi."""
    video = Path(video)
    if video.parent.parent.name != "VIDEO_DATA":
        return None, None
    sub, trial = video.parents[2], video.parent.name
    kp = sub / "KP2D_DATA" / trial / f"{video.stem}_2Dkp.npz"
    m = re.search(r"Miqus_\d+_(\d+)", video.stem)
    cam = sub / "CAM_DATA" / f"Camera_Miqus_Video_{m.group(1)}.npz" if m else None
    return (kp if kp.exists() else None), (cam if cam and cam.exists() else None)


def convert(k: int, video: Path, out_dir: Path, start: int, end: int | None) -> Path:
    import cv2
    kp_file, cam_file = pferd_files(video)
    if kp_file is None:
        raise RuntimeError(f"not a PFERD video or no KP2D_DATA next to it: {video}")
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    kp = load_kp2d(kp_file)
    labels = kp["labels"]
    n_all = len(kp["kp2d"])
    L = max(total, n_all)
    a = max(0, int(start))
    b = min(n_all - 1, L - 1 if end is None else int(end))
    print(f"Video {k + 1}: {video.name} - {w}x{h}, {fps:.2f} fps, {total} frames; PFERD markers: {kp_file.name}",
          flush=True)
    cam_c = None
    if cam_file is not None:
        c = np.load(cam_file)
        R, T = c["R"].astype(float), c["T"].astype(float).reshape(3)
        cam_c = -R.T @ T                                   # camera centre, metres (same as mocap3d)
    idx = [labels.index(p) if p in labels else None for p in hp.POINTS]
    xy = np.full((L, len(hp.POINTS), 2), np.nan, np.float32)
    conf = np.zeros((L, len(hp.POINTS)), np.float32)
    box = np.full((L, 5), np.nan, np.float32)
    done = np.zeros(L, bool)
    n_hidden = n_vis = 0
    for f in range(a, b + 1):
        axes = hp.lateral_axes(kp["mocap3d"][f], labels) if cam_c is not None else {}
        for j, (name, i) in enumerate(zip(hp.POINTS, idx)):
            if i is None or not np.isfinite(kp["kp2d"][f, i]).all():
                continue
            x, y = kp["kp2d"][f, i]
            if not (0 <= x < w and 0 <= y < h):
                continue
            xy[f, j] = (x, y)
            hidden = cam_c is not None and hp.far_side_hidden(axes, cam_c, hp.REGION[name], hp.SIDE[name],
                                                              keep_lower_legs=True)
            conf[f, j] = CONF_HIDDEN if hidden else CONF_VISIBLE
            n_hidden += hidden
            n_vis += not hidden
        ok = np.isfinite(xy[f]).all(1)
        if ok.any():
            lo, hi = xy[f, ok].min(0), xy[f, ok].max(0)
            pad = 0.08 * (hi - lo)
            box[f] = (lo[0] - pad[0], lo[1] - pad[1], hi[0] - lo[0] + 2 * pad[0], hi[1] - lo[1] + 2 * pad[1], 1.0)
        done[f] = True
        if (f - a) % 20 == 0 or f == b:
            print(f"@@progress {k} {f - a + 1} {b - a + 1}", flush=True)
    out = result_path(out_dir, video, MODEL)
    old = None
    if out.exists() and (a > 0 or b < L - 1):                               # range: keep the rest as it was
        try:
            old = dict(np.load(out, allow_pickle=False))
        except Exception:  # noqa: BLE001
            old = None
    if old is not None and len(old.get("xy", [])) == L:
        keep = ~done
        xy[keep], conf[keep], box[keep] = old["xy"][keep], old["conf"][keep], old["box"][keep]
        done |= old["done"].astype(bool)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name.replace(".points2d.npz", ".tmp.npz"))
    np.savez(tmp, xy=xy, conf=conf, box=box, done=done, fps=fps, size=np.array([w, h]),
             points=np.array(hp.POINTS), model=MODEL, video=str(video), snapshot="PFERD markers",
             detector="PFERD markers")
    tmp.replace(out)
    tot = max(n_vis + n_hidden, 1)
    print(f"  frames {a}-{b}: visible points {100 * n_vis / tot:.0f} %, far side (hidden) {100 * n_hidden / tot:.0f} %",
          flush=True)
    print(f"@@done {k} {out}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()
    code = 0
    for k, v in enumerate(args.videos):
        try:
            convert(k, Path(v), Path(args.out), args.start, args.end)
        except Exception as ex:  # noqa: BLE001
            print(f"Error: {v}: {ex}", flush=True)
            traceback.print_exc()
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
