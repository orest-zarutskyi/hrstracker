"""Two own cameras: calibration from a chessboard and frame offset from claps.

    python two_cam_setup.py --name <name> --out <settings folder> --board 9x6 --cell-mm 100
        --lens1 <camera 1 board video> --lens2 <camera 2> --place1 <board in place, camera 1> --place2 <camera 2>
    python two_cam_setup.py --sync <video 1> <video 2>          - frame offset only

Calibration (folder <out>\\<name>): cam1.npz, cam2.npz with the same fields as the PFERD cameras (R, T - meters,
p_cam = R·X_world + T; K; D), plus undistort = 1: the solver removes lens distortion in the keypoints. The world here is the board,
origin at its center; only the relative position of the cameras is needed from it, the solver finds the floor from the hooves.

The board stands upright rather than lying on the floor: from tripod height the floor is seen at a sharp angle, the squares get squashed and the detector
does not find it (synthetic test 02.11: 4 m from the camera at 2 m height, 10 cm square - not a single frame). The board is symmetric under a
180° rotation: which corner is first may be decided differently by the detector on the two cameras. The solver checks this from the
horse keypoints (board_flip in horse_solver.py); it cannot be decided here.

Offset: frame f of camera 1 was shot together with frame f + offset of camera 2. Found from claps at the start of the take: isolated sharp sounds in
both tracks and the offset at which the most of them coincide. The horse motion is not used for this.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

LENS_FRAMES = 40           # frames with the board for lens calibration (the computation grows as a cube)
LENS_MIN = 12              # fewer - the lens cannot be computed
PLACE_FRAMES = 25
SYNC_SECONDS = 60.0        # how many seconds of audio from the start to look at
SYNC_RATE = 16000          # Hz
SYNC_ENV_RATE = 1000       # Hz: envelope
SYNC_HIGHPASS = 1000.0     # Hz: a clap is high-pitched, hum and voice are lower
SYNC_PEAK_SHARE = 0.3      # a sharp sound is not weaker than this share of the loudest
SYNC_PEAK_MAD = 10.0       # and above the noise by this many of its spreads
SYNC_PEAK_GAP = 0.1        # s: sounds closer than this are one sound
SYNC_MATCH = 0.008         # s: sounds coincided
SYNC_MIN_MATCH = 3         # this many matched claps - the offset is reliable


def parse_board(text: str) -> tuple[int, int]:
    """'9x6' - the number of inner corners. One even and one odd: this is how the detector tells the sides of the board apart."""
    a, b = (int(x) for x in text.lower().replace("×", "x").split("x"))     # also accepts "9×6"
    if a < 3 or b < 3:
        raise ValueError("board: at least 3 inner corners on each side")
    if (a + b) % 2 == 0:
        raise ValueError(f"board {a}x{b}: one even and one odd number of inner corners are needed, for example 9x6")
    return a, b


def board_points(board: tuple[int, int], cell_mm: float) -> np.ndarray:
    """Board corners in meters, origin at the board center, Z = 0."""
    a, b = board
    p = np.zeros((a * b, 3), np.float32)
    p[:, :2] = np.mgrid[0:a, 0:b].T.reshape(-1, 2)
    p[:, 0] -= (a - 1) / 2
    p[:, 1] -= (b - 1) / 2
    p[:, :2] *= cell_mm / 1000.0
    return p


def video_info(video: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 0.0, "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "size": (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))}
    cap.release()
    return info


def find_corners(video: Path, board: tuple[int, int], want: int, say=None) -> tuple[list, tuple[int, int]]:
    """Board corners per frame, evenly over the whole video: at most want frames. -> (frame corners, frame size)."""
    import cv2
    info = video_info(video)
    probes = min(max(want * 4, 20), max(info["frames"], 1))
    step = max(info["frames"] // probes, 1)
    cap = cv2.VideoCapture(str(video))
    found, i, tried = [], 0, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, c = cv2.findChessboardCornersSB(gray, board, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            tried += 1
            if ok:
                found.append(c.astype(np.float32))
            if say:
                say(tried, probes, len(found))
        i += 1
    cap.release()
    if len(found) > want:
        found = [found[k] for k in np.linspace(0, len(found) - 1, want).astype(int)]
    return found, info["size"]


def lens(video: Path, board: tuple[int, int], cell_mm: float, say=None) -> dict:
    """Camera lens from a video where the board is moved through the frame."""
    import cv2
    corners, size = find_corners(video, board, LENS_FRAMES, say)
    if len(corners) < LENS_MIN:
        raise RuntimeError(f"{Path(video).name}: board found in only {len(corners)} frames, at least {LENS_MIN} needed. "
                           "Check the board size (inner corners) and that it is fully visible and sharp.")
    objp = board_points(board, cell_mm)
    rms, K, D, _, _ = cv2.calibrateCamera([objp] * len(corners), corners, size, None, None)
    return {"K": K, "D": D.ravel()[:5], "rms": float(rms), "views": len(corners), "size": size}


def board_pose(video: Path, board: tuple[int, int], cell_mm: float, K, D, say=None) -> dict:
    """Camera pose relative to the fixed board: median over frames."""
    import cv2
    from scipy.spatial.transform import Rotation
    corners, size = find_corners(video, board, PLACE_FRAMES, say)
    if not corners:
        raise RuntimeError(f"{Path(video).name}: the fixed board was not found. It must be fully visible and sharp, "
                           "with squares at least 15-20 pixels in the frame: move the board closer to the cameras.")
    objp = board_points(board, cell_mm)
    rv, tv, errs = [], [], []
    for c in corners:
        ok, r, t = cv2.solvePnP(objp, c, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(objp, r, t, K, D)
        errs.append(float(np.median(np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1))))
        rv.append(r.ravel())
        tv.append(t.ravel())
    if not rv:
        raise RuntimeError(f"{Path(video).name}: could not determine the camera pose from the board.")
    return {"R": Rotation.from_rotvec(np.array(rv)).mean().as_matrix(), "T": np.median(np.array(tv), axis=0),
            "views": len(rv), "px": float(np.median(errs)), "size": size}


def audio_track(video: Path, seconds: float = SYNC_SECONDS) -> np.ndarray:
    """Video audio, mono, SYNC_RATE Hz. No audio -> an error with a clear message."""
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-t", f"{seconds:g}", "-vn",
                        "-ac", "1", "-ar", str(SYNC_RATE), "-f", "s16le", "-"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    a = np.frombuffer(r.stdout, np.int16).astype(np.float64)
    if len(a) < SYNC_RATE:
        raise RuntimeError(f"{Path(video).name}: the video has no audio, claps cannot be found. Set the frame offset manually.")
    return a


def _claps(a: np.ndarray) -> np.ndarray:
    """Times of sharp sounds in a track, s: above SYNC_HIGHPASS, well above the noise and not weaker than the loudest."""
    from scipy.signal import butter, find_peaks, sosfiltfilt
    sos = butter(4, SYNC_HIGHPASS, btype="highpass", fs=SYNC_RATE, output="sos")
    k = SYNC_RATE // SYNC_ENV_RATE
    h = np.abs(sosfiltfilt(sos, a))
    n = len(h) // k
    env = h[:n * k].reshape(n, k).max(axis=1)
    med = np.median(env)
    mad = np.median(np.abs(env - med)) * 1.4826
    thr = max(SYNC_PEAK_SHARE * env.max(), med + SYNC_PEAK_MAD * mad)
    peaks, _ = find_peaks(env, height=thr, distance=int(SYNC_PEAK_GAP * SYNC_ENV_RATE))
    return peaks / SYNC_ENV_RATE


def clap_offset(video1: Path, video2: Path, seconds: float = SYNC_SECONDS) -> dict:
    """Frame offset from claps: frame f of camera 1 was shot together with frame f + offset of camera 2."""
    i1, i2 = video_info(video1), video_info(video2)
    if abs(i1["fps"] - i2["fps"]) > 0.02:
        raise RuntimeError(f"different frame rates: {i1['fps']:.2f} and {i2['fps']:.2f}. The cameras must shoot at the same rate.")
    c1, c2 = _claps(audio_track(video1, seconds)), _claps(audio_track(video2, seconds))
    if len(c1) == 0 or len(c2) == 0:
        raise RuntimeError("no claps found: there are no sharp sounds in the track. Set the frame offset manually.")
    lags = np.sort((c2[:, None] - c1[None, :]).ravel())
    ends = np.searchsorted(lags, lags + 2 * SYNC_MATCH, side="right")
    best = int(np.argmax(ends - np.arange(len(lags))))
    near = lags[best:ends[best]]
    dt = float(np.median(near))
    far = np.abs(lags - dt) > 0.05
    rest = lags[far]
    second = int((np.searchsorted(rest, rest + 2 * SYNC_MATCH, side="right") - np.arange(len(rest))).max()) if len(rest) else 0
    return {"offset": int(round(dt * i1["fps"])), "seconds": dt, "matched": len(near), "second": second,
            "claps": [len(c1), len(c2)], "fps": i1["fps"], "sure": len(near) >= SYNC_MIN_MATCH and len(near) > second}


def calibrate(name: str, out: Path, board: tuple[int, int], cell_mm: float, lens1: Path, lens2: Path,
              place1: Path, place2: Path, say=None) -> dict:
    """Compute and save the calibration. -> summary (json next to the camera files)."""
    def stage(k, label):
        def f(tried, probes, n):
            if say:
                say(k, tried, probes, n, label)
        return f
    l1 = lens(lens1, board, cell_mm, stage(0, "camera 1 lens"))
    l2 = lens(lens2, board, cell_mm, stage(1, "camera 2 lens"))
    p1 = board_pose(place1, board, cell_mm, l1["K"], l1["D"], stage(2, "camera 1 position"))
    p2 = board_pose(place2, board, cell_mm, l2["K"], l2["D"], stage(3, "camera 2 position"))
    for k, (ln, pz) in enumerate(((l1, p1), (l2, p2))):
        if tuple(ln["size"]) != tuple(pz["size"]):
            raise RuntimeError(f"camera {k + 1}: frame size differs between the lens video and the position video: {ln['size']} and {pz['size']}")
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    for k, (ln, pz) in enumerate(((l1, p1), (l2, p2)), 1):
        np.savez(folder / f"cam{k}.npz", K=ln["K"], D=ln["D"], R=pz["R"], T=pz["T"].reshape(1, 3), T_ori=pz["T"].reshape(1, 3),
                 undistort=1, size=np.array(ln["size"]))
    c1, c2 = -p1["R"].T @ p1["T"], -p2["R"].T @ p2["T"]
    axis1, axis2 = p1["R"].T @ np.array([0, 0, 1.0]), p2["R"].T @ np.array([0, 0, 1.0])
    sumr = {"name": name, "board": list(board), "cell_mm": cell_mm, "folder": str(folder),
            "rms_px": [round(l1["rms"], 3), round(l2["rms"], 3)], "lens_views": [l1["views"], l2["views"]],
            "place_px": [round(p1["px"], 2), round(p2["px"], 2)],
            "between_cameras_m": round(float(np.linalg.norm(c1 - c2)), 2),
            "angle_deg": round(float(np.degrees(np.arccos(np.clip(axis1 @ axis2, -1, 1)))), 1),
            "f_px": [round(float(l1["K"][0, 0]), 1), round(float(l2["K"][0, 0]), 1)],
            "size": list(l1["size"]), "sources": {"lens1": str(lens1), "lens2": str(lens2), "place1": str(place1), "place2": str(place2)}}
    (folder / "calibration.json").write_text(json.dumps(sumr, ensure_ascii=False, indent=1), encoding="utf-8")
    return sumr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", nargs=2, help="frame offset from claps only: two videos")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--board", help="inner corners, for example 9x6")
    ap.add_argument("--cell-mm", type=float)
    for a in ("lens1", "lens2", "place1", "place2"):
        ap.add_argument(f"--{a}")
    args = ap.parse_args()
    try:
        if args.sync:
            print("@@sync " + json.dumps(clap_offset(Path(args.sync[0]), Path(args.sync[1])), ensure_ascii=False), flush=True)
            return 0
        board = parse_board(args.board)

        def say(k, tried, probes, n, label):
            print(f"@@progress {k} {tried} {probes} {n} {label}", flush=True)
        r = calibrate(args.name, Path(args.out), board, args.cell_mm, Path(args.lens1), Path(args.lens2),
                      Path(args.place1), Path(args.place2), say)
        print("@@done " + json.dumps(r, ensure_ascii=False), flush=True)
        return 0
    except (RuntimeError, ValueError, OSError) as e:
        print(f"@@error {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
