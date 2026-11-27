"""Shared helpers for the horse scripts: paths, logging, PFERD reading."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

HORSE_DIR = Path(__file__).resolve().parent.parent          # ...\MoCapStudio_portable\horse


def data_root() -> Path:
    """Data folder from horse\\paths.json (e.g. D:\\Horse_mo-cap). A relative path ("..\\data") is resolved
    against the horse_v2 folder, so a portable copy works on any PC."""
    cfg = json.loads((HORSE_DIR / "paths.json").read_text(encoding="utf-8"))
    p = Path(cfg["data_root"])
    return p if p.is_absolute() else (HORSE_DIR / p).resolve()


class Tee:
    """Prints to both the window and a log file (UTF-8)."""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(log_path, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()


def no_quick_edit() -> None:
    """Windows: a mouse click in the black console window enters "Select" mode and pauses the program.
    Turn that off for this window only while it is open (Windows settings are not changed)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-10)                        # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, (mode.value | 0x0080) & ~0x0040)   # +EXTENDED_FLAGS, -QUICK_EDIT
    except Exception:  # noqa: BLE001
        pass


def start_log(name: str) -> Path:
    no_quick_edit()
    log = HORSE_DIR / "logs" / name
    tee = Tee(log)
    sys.stdout = tee
    sys.stderr = tee
    return log


# ---------------------------------------------------------------- PFERD ---

def strip_subject(label: str) -> str:
    """'ID1_L_CarpalJoint_23' -> 'L_CarpalJoint_23'."""
    return re.sub(r"^ID\d+_", "", str(label))


def cam_id(name: str) -> str:
    """Camera number from a PFERD file name: '..._Miqus_65_20715_2Dkp' -> '20715'."""
    m = re.search(r"Miqus_\d+_(\d+)", name) or re.search(r"Video_(\d+)", name)
    if not m:
        raise ValueError(f"camera number not found in '{name}'")
    return m.group(1)


def load_camera(subject_dir: Path, cid: str) -> dict:
    """PFERD camera parameters. Verified on DEMO: x_cam = R·X + T (metres),
    projection = cv2.projectPoints(X, R, T, K, D) matches the dataset 2D points to 0.000 px."""
    d = np.load(subject_dir / "CAM_DATA" / f"Camera_Miqus_Video_{cid}.npz")
    return {"K": d["K"], "D": d["D"].ravel(), "R": d["R"], "T": d["T"].ravel()}


def trials(subject_dir: Path) -> list[str]:
    """Trial names ('20201128_ID_1_0007') that have both video and 2D points."""
    vid = subject_dir / "VIDEO_DATA"
    kp = subject_dir / "KP2D_DATA"
    out = []
    if vid.is_dir() and kp.is_dir():
        for d in sorted(vid.iterdir()):
            if d.is_dir() and (kp / d.name).is_dir():
                out.append(d.name)
    return out


def trial_cameras(subject_dir: Path, trial: str) -> list[tuple[str, Path, Path]]:
    """[(camera number, video .avi, 2D points .npz)] for one trial."""
    res = []
    for v in sorted((subject_dir / "VIDEO_DATA" / trial).glob(f"{trial}_*.avi")):
        k = subject_dir / "KP2D_DATA" / trial / f"{v.stem}_2Dkp.npz"
        if k.exists():
            res.append((cam_id(v.stem), v, k))
    return res


def load_kp2d(path: Path) -> dict:
    """PFERD 2D points: kp2d (frames, 132, 2) px; mocap3d (frames, 132, 3) m; labels without 'ID1_'."""
    d = np.load(path, allow_pickle=False)
    return {
        "kp2d": d["kp2d"].astype(np.float64),
        "mocap3d": d["mocap3d"].astype(np.float64),
        "labels": [strip_subject(x) for x in d["labels"]],
        "fps": int(d["videoFps"]),
        "nframes": int(d["videoFrameNum"]),
    }
