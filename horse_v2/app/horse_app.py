"""
HRStracker — markerless horse mocap from ordinary video, no calibration.
Version 0.1: 2D keypoints from the fine-tuned network on every frame + a video viewer with keypoints and skeleton.
0.4 (15.10): "Ours v2" model (second training run), each model has its own confidence threshold.
0.5 (15.10): horse skeleton 1 (solver horse_solver.py: one camera or PFERD 3D mocap) -> Maya scene .ma,
     keypoint and skeleton smoothing, 3D viewer with a camera around the horse (skeleton_view.py).
0.6 (30.10, v2): fine-tuning on your own video — frames to label (scripts\\label_frames.py), labeling window
     (app\\label_tool.py), fine-tuning and a before/after measurement (scripts\\finetune.py), "Fine-tuned" model.
0.7 (26.11): new interface — workflow steps in the header, sidebar of collapsible sections, full-window viewer,
     timeline as a separate panel; a video can be dragged into the window. "PFERD markers (no network)" model
     (scripts\\pferd_points.py): without the DeepLabCut environment the solver, Maya scenes and video run on the window's Python.
0.8 (26.11): design from the 0.8 mock-up — graphite without cards, color only for data, one light button —
     the next step; the open take in the header; cameras in the list and on frames; frame number and Maya frame large;
     hoof stance tracks at the sides and the gait derived from them.

The window runs on the MoCap Studio Python (it has PySide6), while the network is computed by a separate process
in the DeepLabCut environment: horse\\scripts\\video_2d.py.
Launch: horse\\HRStracker.bat
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

APP_DIR = Path(__file__).resolve().parent              # ...\MoCapStudio_portable\horse_v2\app
HORSE_DIR = APP_DIR.parent                             # ...\MoCapStudio_portable\horse_v2
ROOT_DIR = HORSE_DIR.parent                            # ...\MoCapStudio_portable
SCRIPTS = HORSE_DIR / "scripts"
DLC_PY = ROOT_DIR / "dlc_env" / "python" / ("python.exe" if os.name == "nt" else "bin/python")
HAS_DLC = DLC_PY.exists()


def _console_python() -> Path:
    """The window's Python for scripts without the network (solver, PFERD markers): pythonw.exe -> python.exe next to it."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return exe.parent / "python.exe"
    return exe


# solver, two cameras, frame selection — they don't need DeepLabCut: without dlc_env the window's Python runs them
SOLVER_PY = DLC_PY if HAS_DLC else _console_python()
STATE_FILE = HORSE_DIR / "logs" / "horse_app_state.json"
sys.path.insert(0, str(SCRIPTS))

import frame_doubt as fd  # noqa: E402
import horse_points as hp  # noqa: E402
import own_labels as ol  # noqa: E402
from video_2d import result_path  # noqa: E402

sys.path.insert(0, str(APP_DIR))
from skeleton_view import VIEWS, Skeleton3DView  # noqa: E402
from root_path import RootPath  # noqa: E402
from timeline import Timeline  # noqa: E402
from contact_track import ContactTrack, contacts_path  # noqa: E402
from two_cam_dialog import TwoCamDialog, find_setup  # noqa: E402

SOLVER = SCRIPTS / "horse_solver.py"
TWO_CAM_SETUP = SCRIPTS / "two_cam_setup.py"
GAIT_DEFAULT = False         # "far legs from near legs" in a new window (later — as the user left it)
FOOT_LOCK_DEFAULT = True     # "no hoof sliding" in a new window
HOOVES_LEVEL_DEFAULT = False # "hooves on one floor" in a new window
STRAIGHT_LEGS_DEFAULT = True # "straight legs in stance" in a new window (02.11: grazing 239034 "squatted")
CARPUS_LIMIT_DEFAULT = True  # v2: "carpus limit" in a new window
CARPUS_LIMIT_DEG = 5         # how many degrees the carpus may bend backward
BODY_FOLLOW_DEFAULT = 35     # "body follows neck", % of the neck bend (same as the solver's BODY_FOLLOW)
STIFF_DEFAULT = 100          # "stiffness" with one camera, % (same as the solver's STIFF_DEFAULT × 100)
DEPTH_SMOOTH_DEFAULT = 0.5   # pelvis depth smoothing with one camera, Hz (same as the solver's DEPTH_SMOOTH_HZ)
SKEL_MODES = [("One camera", "2d"), ("Two cameras", "2cam"),
              ("PFERD 3D mocap", "3d")]
SKEL_MODE_TEXT = {"2d": "one camera", "2cam": "two cameras", "3d": "3D mocap"}
VIEW_KEYS = ["left", "right", "front", "back", "front34", "back34", "top"]

Qt = QtCore.Qt
APP_NAME = "HRStracker"
APP_AUTHOR = "Orest Zarutskyi"
APP_VERSION = "0.8"
VIDEO_EXT = "*.mp4 *.mov *.avi *.mkv *.m4v *.webm *.mts *.wmv"
VIDEO_SUFFIXES = tuple(e[1:] for e in VIDEO_EXT.split())
MAX_VIDEOS = 2
PREVIEW_MAX = 1280                                     # the preview frame is downscaled to this size
# 02.11: 4K video (239034) seeking to an arbitrary frame took 300–550 ms — the timeline stuttered. A background thread
# reads the preview frames sequentially (~25 ms per frame) and keeps them in memory compressed (jpeg, ~0.26 MB: 808 frames — 213 MB, 20 s), timeline step is ~23 ms.
FRAME_CACHE_MB = 1024                                  # memory limit per video (~4000 frames of 1280×720)
FRAME_CACHE_NEAR = 30                                  # frame not ready yet — show the nearest ready one for now
DETECTORS = [("Generic (SuperAnimal)", "superanimal"), ("COCO \"horse\" (tells people apart)", "coco_horse"),
             ("Fine-tuned on PFERD", "pferd")]
NOISE = re.compile(r"Found invalid empty/null|UserWarning: Be careful|build_transforms\(v\)|Corrupt JPEG data")

# skeleton for the viewer: spine, neck, head and legs
BONES = [tuple(b) for b in hp.SKELETON] + [
    ("C_Poll_1", "C_Forehead_2"),
    *[(f"{s}Neck_1_7", f"{s}Neck_2_8") for s in ("L_", "R_")],
    *[(f"{s}Neck_2_8", f"{s}Neck_3_9") for s in ("L_", "R_")],
    *[(f"{s}Jaw_5", f"{s}Chin_6") for s in ("L_", "R_")],
    *[(f"{s}Pelvis_2_26", f"{s}HipJoint_27") for s in ("L_", "R_")],
    *[(f"{s}StifleJoint_28", f"{s}PointOfHock_29") for s in ("L_", "R_")],
]
# skeleton of the original SuperAnimal-Quadruped (39 common quadruped keypoints)
SA_BONES = [
    ("nose", "upper_jaw"), ("upper_jaw", "lower_jaw"), ("right_eye", "right_earbase"), ("left_eye", "left_earbase"),
    ("neck_end", "neck_base"), ("neck_base", "back_base"), ("back_base", "back_middle"), ("back_middle", "back_end"),
    ("back_end", "tail_base"), ("tail_base", "tail_end"), ("throat_base", "throat_end"),
    *[(f"front_{s}_thai", f"front_{s}_knee") for s in ("left", "right")],
    *[(f"front_{s}_knee", f"front_{s}_paw") for s in ("left", "right")],
    *[(f"back_{s}_thai", f"back_{s}_knee") for s in ("left", "right")],
    *[(f"back_{s}_knee", f"back_{s}_paw") for s in ("left", "right")],
]
POSE_MODELS = [("Ours v2 (PFERD + Horse-30)", "ours54v2"), ("Fine-tuned (own frames)", "ours54ft"),
               ("For this video (its frames)", "ours54vid"),
               ("Ours v1 (PFERD only)", "ours54"), ("SuperAnimal without fine-tuning (39)", "sa39"),
               ("PFERD markers (no network)", "pferd54")]
OURS = ("ours54", "ours54v2", "ours54ft", "ours54vid", "pferd54")   # 54 keypoints — the skeleton is built from them
NO_NET_MODELS = ("pferd54",)                                  # computed without DeepLabCut (scripts\\pferd_points.py)
FT_PROJECT = "horse54ft"
LABEL_N_DEFAULT = 50                              # frames to label at a time
TRAIN_EPOCHS_DEFAULT = 12
MIN_TRAIN_FRAMES = 10
# default confidence threshold: v2 confidence is lower — at 0.5 it hides the upper legs and neck,
# at 0.2 it separates visible from hidden keypoints better than v1 (measured on the 14.10 trial, eval_v2.py)
DEFAULT_THR = {"ours54v2": 0.2, "ours54ft": 0.2, "ours54vid": 0.2, "ours54": 0.5, "sa39": 0.5, "pferd54": 0.5}
COLORS = {"L": QtGui.QColor("#5AA9FF"), "R": QtGui.QColor("#FF6B7A"), None: QtGui.QColor("#43D9C6")}


def point_side(name: str):
    if name in hp.SIDE:
        return hp.SIDE[name]
    n = name.lower()
    return "L" if "left" in n else "R" if "right" in n else None


def skeleton_for(names: list[str]):
    """Index pairs of bones and the side of each keypoint for a keypoint set (ours or SuperAnimal)."""
    idx = {n: i for i, n in enumerate(names)}
    bones = BONES if names == hp.POINTS else SA_BONES
    return [(idx[a], idx[b]) for a, b in bones if a in idx and b in idx], [point_side(n) for n in names]


def data_root() -> Path:
    try:
        p = Path(json.loads((HORSE_DIR / "paths.json").read_text(encoding="utf-8"))["data_root"])
        return p if p.is_absolute() else (HORSE_DIR / p).resolve()             # relative — from horse_v2
    except Exception:  # noqa: BLE001
        return HORSE_DIR / "data"


OUT_NAME = "horse_mocap_v2"      # v2 writes only here (keypoints, skeletons, scenes, video); the v1 folder is left alone
V1_OUT_NAME = "horse_mocap"      # 2D keypoints computed in v1 are read from there until v2 has its own


def out_dir() -> Path:
    return data_root() / OUT_NAME


def v1_out_dir() -> Path:
    return data_root() / V1_OUT_NAME


def skel_dir() -> Path:
    return out_dir() / "skeleton"


def two_cam_dir() -> Path:
    """Own two-camera calibrations and settings of video pairs."""
    return data_root() / OUT_NAME / "two_cam"


def training_dir() -> Path:
    return out_dir() / "training"


def ft_model_exists(project: str = FT_PROJECT) -> bool:
    return any((data_root() / "dlc" / project / "dlc-models-pytorch").glob("iteration-*/*shuffle1/train/snapshot-*.pt"))


def pferd_files(video: Path):
    """Video from PFERD (…\\PFERD\\ID_x\\VIDEO_DATA\\<trial>\\<trial>_Miqus_<n>_<camera>.avi) ->
    (3D mocap file of this trial or None, camera file or None)."""
    try:
        video = Path(video)
        if video.parent.parent.name != "VIDEO_DATA":
            return None, None
        sub, trial = video.parents[2], video.parent.name
        mocap = sub / "KP2D_DATA" / trial / f"{video.stem}_2Dkp.npz"
        m = re.search(r"Miqus_\d+_(\d+)", video.stem)
        cam = sub / "CAM_DATA" / f"Camera_Miqus_Video_{m.group(1)}.npz" if m else None
        return (mocap if mocap.exists() else None), (cam if cam and cam.exists() else None)
    except Exception:  # noqa: BLE001
        return None, None


def skeleton_result(points_file: Path | None, video: Path, mode: str) -> Path | None:
    """Where the skeleton .npz for this video and mode is (or will be)."""
    if mode == "3d":
        mocap, _ = pferd_files(video)
        return skel_dir() / f"{mocap.name.replace('_2Dkp.npz', '')}_horse_3d.npz" if mocap else None
    if points_file is None:
        return None
    return skel_dir() / f"{points_file.name.replace('.points2d.npz', '')}_horse_{'2cam' if mode == '2cam' else '2d'}.npz"


def cam_id(video: Path) -> str:
    """PFERD/Qualisys camera number from the video name (…_Miqus_58_23604 -> 23604), otherwise the file name."""
    m = re.search(r"Miqus_\d+_(\d+)", Path(video).stem)
    return m.group(1) if m else Path(video).stem


def take_name(video: Path) -> str:
    """Take name: for PFERD — the trial folder (20201128_ID_1_0007), otherwise the video name."""
    video = Path(video)
    return video.parent.name if video.parent.parent.name == "VIDEO_DATA" else video.stem


BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def rename_results(old: Path, new: Path) -> list[str]:
    """Video old was renamed to new: results are moved to the new name (otherwise the window will not find them — file
    names are built from the video name and a tag of its path). -> what was renamed (for the log).
    The v1 folder (horse_mocap) is left alone — its keypoints are simply not picked up for the new name."""
    old_base, new_base = f"{old.stem}_{ol.video_tag(old)}", f"{new.stem}_{ol.video_tag(new)}"
    done = []

    def move(src: Path, dst: Path):
        if dst.exists():
            raise OSError(f"already exists: {dst.name}")
        src.rename(dst)
        done.append(f"{src.name} → {dst.name}")

    # keypoints (<base>[.model].points2d.npz), skeletons and scenes (<base>[.model]_horse_<mode>.*, *.orig.*, reports)
    for d in (out_dir(), skel_dir()):
        if d.is_dir():
            for f in sorted(d.iterdir()):
                rest = f.name[len(old_base):]
                if f.is_file() and f.name.startswith(old_base) and rest[:1] in (".", "_"):
                    move(f, d / (new_base + rest))
    # video with keypoints (<name>_<mode>[_a-b]_view.mp4)
    vd = out_dir() / "video"
    pat = re.compile(re.escape(old.stem) + r"(_(?:2d|2cam|3d|points)(?:_\d+-\d+)?_view\.(?:mp4|avi))$")
    if vd.is_dir():
        for f in sorted(vd.iterdir()):
            m = pat.fullmatch(f.name)
            if m:
                move(f, vd / (new.stem + m.group(1)))
    # the video camera in the skeleton (.json) and scene (.ma) remembers paths to the video and keypoints — for a playblast with stitching
    sd = skel_dir()
    if sd.is_dir():
        import horse_maya_export as hme
        for f in sorted(sd.glob(f"{new_base}*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            cam = data.get("camera")
            if not isinstance(cam, dict) or "R" not in cam:
                continue
            cam["video"] = str(new)
            if cam.get("points"):
                p = Path(cam["points"])
                cam["points"] = str(p.with_name(p.name.replace(old_base, new_base, 1)))
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            ma = f.with_suffix(".ma")
            if ma.exists():
                ma.write_text(hme.skeleton_to_ma(data, ma.stem), encoding="utf-8", newline="\n")
    # own labeling: the frames folder and the video link in labels.json
    fo, fn = ol.folder_for(training_dir(), old), ol.folder_for(training_dir(), new)
    if fo.is_dir():
        move(fo, fn)
        data = ol.load(fn)
        if data is not None:
            data["video"] = str(new)
            ol.save(fn, data)
    return done


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_state(state: dict) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


class WrapLabel(QtWidgets.QLabel):
    """Wrapping label that is not clipped: in a sidebar card (QScrollArea) the height of a wrapping QLabel is computed as
    one line — text overlapped the buttons. Minimum height — from the text at the current width."""

    def __init__(self, text: str = "", objectName: str = ""):
        super().__init__(text, objectName=objectName)
        self.setWordWrap(True)

    def _fit(self):
        w = self.width()
        if w > 0:
            self.setMinimumHeight(self.heightForWidth(w))

    def setText(self, text: str):
        super().setText(text)
        self._fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


def card(title: str | None = None, hint: str | None = None):
    frame = QtWidgets.QFrame(objectName="card")
    lay = QtWidgets.QVBoxLayout(frame)
    lay.setContentsMargins(18, 16, 18, 18)
    lay.setSpacing(10)
    if title:
        lay.addWidget(QtWidgets.QLabel(title, objectName="cardTitle"))
    if hint:
        lay.addWidget(WrapLabel(hint, objectName="hint"))
    return frame, lay


# ============================================================================
# Video and keypoints
# ============================================================================
class Clip:
    """One video: reads frames for the viewer + 2D keypoints, if already computed."""

    def __init__(self, path: Path):
        import cv2
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        self.ok = self.cap.isOpened()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pos = -1
        self._img: QtGui.QImage | None = None
        self._img_i = -1
        self.approx = False                    # the nearest ready frame is shown, the needed one is still being read
        self._jpg: dict[int, bytes] = {}       # frames for the viewer (jpeg), filled by the background thread
        self._want = 0                         # from which frame the thread reads next
        self._stop = threading.Event()
        self._reader = None
        if self.ok and self.n > 0:
            self._reader = threading.Thread(target=self._fill_cache, daemon=True)
            self._reader.start()
        self.xy = self.conf = None
        self.raw_xy = self.raw_conf = self.box = None
        self.done: np.ndarray | None = None
        self.model = "ours54v2"
        self.snapshot = ""
        self.bones, self.side = [], []
        self.smooth_on = False
        self.smooth_thr = 0.2
        self.load_points()

    def result(self, model: str | None = None) -> Path:
        p = result_path(out_dir(), self.path, model or self.model)
        if not p.exists():                                               # no own keypoints — take the v1 ones (read only)
            old = result_path(v1_out_dir(), self.path, model or self.model)
            if old.exists():
                return old
        return p

    def load_points(self, model: str | None = None) -> bool:
        if model:
            self.model = model
        self.xy = self.conf = self.done = None
        try:
            d = np.load(self.result(), allow_pickle=False)
            names = [str(x) for x in d["points"]]
            if self.model == "sa39" or names == hp.POINTS:
                self.raw_xy, self.raw_conf = d["xy"], d["conf"]
                self.xy, self.conf = self.raw_xy, self.raw_conf
                self.box = d["box"].astype(float) if "box" in d.files else None
                # where keypoints are computed (range computation); in old files — the whole clip
                self.done = d["done"].astype(bool) if "done" in d.files else np.ones(len(self.xy), bool)
                self.snapshot = str(d["snapshot"]) if "snapshot" in d.files else ""
                if self.smooth_on:
                    self.apply_smoothing(True, self.smooth_thr)
                self.bones, self.side = skeleton_for(names)
                self.n = max(self.n, len(self.xy))
        except Exception:  # noqa: BLE001
            pass
        return self.xy is not None

    def apply_smoothing(self, on: bool, thr: float) -> None:
        """Keypoint smoothing for viewing only: threshold "hysteresis" (appears from thr+0.05,
        disappears below thr-0.05), filling short gaps, 6 Hz filter."""
        self.smooth_on, self.smooth_thr = on, thr
        if self.raw_xy is None:
            return
        if not on:
            self.xy, self.conf = self.raw_xy, self.raw_conf
            return
        try:
            import point_filters
            self.xy, self.conf = point_filters.smooth_points(self.raw_xy, self.raw_conf, self.fps, 6.0,
                                                             on=thr + 0.05, off=max(thr - 0.05, 0.01))
        except Exception:  # noqa: BLE001
            self.xy, self.conf = self.raw_xy, self.raw_conf

    def info(self, thr: float = 0.5) -> str:
        if self.xy is None:
            return f"{self.w}×{self.h}, {self.fps:.0f} fps, {self.n} frames, no keypoints yet"
        horse = float((self.conf.max(1) > 0).mean())
        good = float((self.conf >= thr).mean())
        return f"horse in {100 * horse:.0f} % of frames, keypoints above threshold {100 * good:.0f} %"

    @staticmethod
    def _preview(img):
        import cv2
        s = min(1.0, PREVIEW_MAX / max(img.shape[:2]))
        if s < 1.0:
            img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        return img

    @staticmethod
    def _qimage(img) -> QtGui.QImage:
        import cv2
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return QtGui.QImage(img.data, img.shape[1], img.shape[0], img.strides[0],
                            QtGui.QImage.Format.Format_RGB888).copy()

    def _fill_cache(self):
        """Background thread: reads frames sequentially (its own VideoCapture) and stores jpeg in memory. Starts from the frame
        that is requested (_want), then the next unread ones; up to the FRAME_CACHE_MB limit."""
        import cv2
        cap = cv2.VideoCapture(str(self.path))
        n = self.n                                                  # self.n may grow because of keypoints
        have = np.zeros(n, bool)
        pos, want, cur, used = -1, -1, 0, 0
        try:
            while not self._stop.is_set() and used < FRAME_CACHE_MB * 2 ** 20:
                if self._want != want:
                    want = cur = min(max(self._want, 0), n - 1)
                while cur < n and have[cur]:
                    cur += 1
                if cur >= n:
                    rest = np.flatnonzero(~have)
                    if not len(rest):
                        break
                    cur = int(rest[0])
                if cur != pos + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
                ok, img = cap.read()
                pos = cur
                have[cur] = True
                if not ok:
                    continue
                ok, buf = cv2.imencode(".jpg", self._preview(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    self._jpg[cur] = buf.tobytes()
                    used += len(self._jpg[cur])
        finally:
            cap.release()

    def frame(self, i: int) -> QtGui.QImage | None:
        """Frame for viewing: from memory; not read yet — the nearest ready one (approx, the window will repaint), and if
        there is none nearby — it is read immediately (slow on 4K)."""
        import cv2
        self.approx = False
        if not self.ok:
            return None
        if i == self._img_i and self._img is not None:
            return self._img
        j = i
        if i not in self._jpg and self._reader is not None and self._reader.is_alive():
            self._want = i
            near = [k for k in range(i - FRAME_CACHE_NEAR, i + FRAME_CACHE_NEAR + 1) if k in self._jpg]
            if near:
                j = min(near, key=lambda k: abs(k - i))
                self.approx = True
        data = self._jpg.get(j)
        if data is not None:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            self._img = self._qimage(img)
            self._img_i = -1 if self.approx else i
            return self._img
        if i != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.cap.read()
        self._pos = i
        if not ok:
            self._img, self._img_i = None, -1
            return None
        self._img, self._img_i = self._qimage(self._preview(img)), i
        return self._img

    def close(self):
        self._stop.set()
        if self._reader is not None:
            self._reader.join(timeout=2.0)                          # Windows won't let you rename an open file
        try:
            self.cap.release()
        except Exception:  # noqa: BLE001
            pass


class OverlayView(QtWidgets.QWidget):
    """Frames of one or two videos side by side, keypoints and skeleton on top."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.clips: list[Clip] = []
        self.index = 0
        self.threshold = 0.5
        self.show_bones = True
        self.main = 0                       # main camera (selected in the list) — the "· main" label
        self.setMinimumHeight(240)

    @staticmethod
    def _label(p: QtGui.QPainter, tgt: QtCore.QRectF, text: str):
        """Camera number in the frame corner, as in the capture window."""
        p.save()
        f = QtGui.QFont("Cascadia Mono")
        f.setPointSizeF(8.5)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 12
        box = QtCore.QRectF(tgt.x() + 8, tgt.y() + 8, w, p.fontMetrics().height() + 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(14, 13, 12, 205))
        p.drawRect(box)
        p.setPen(QtGui.QColor("#ECE5D8"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        r = self.rect()
        p.fillRect(r, QtGui.QColor("#0E0D0C"))
        if not self.clips:
            box = QtCore.QRectF(r).adjusted(28, 28, -28, -28)
            p.setPen(QtGui.QPen(QtGui.QColor("#3A3631"), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(box)
            f = p.font()
            f.setPointSizeF(12.5)
            f.setWeight(QtGui.QFont.Weight.DemiBold)
            p.setFont(f)
            p.setPen(QtGui.QColor("#ECE5D8"))
            p.drawText(box.adjusted(0, -24, 0, -24), Qt.AlignmentFlag.AlignCenter, "Drop a video here")
            f.setPointSizeF(9.5)
            f.setWeight(QtGui.QFont.Weight.Normal)
            p.setFont(f)
            p.setPen(QtGui.QColor("#8C8478"))
            p.drawText(box.adjusted(0, 22, 0, 22), Qt.AlignmentFlag.AlignCenter,
                       "or \"Add video\" on the left (Ctrl+O) · one or two videos of the same scene")
            return
        n, gap = len(self.clips), 6
        aspect = max((c.w / max(c.h, 1) for c in self.clips if c.w and c.h), default=16 / 9)
        W, H = r.width() - gap * (n + 1), r.height() - gap * (n + 1)
        side = min(W / n, (r.height() - 2 * gap) * aspect)                  # frame width if side by side
        stack = min(r.width() - 2 * gap, H / n * aspect)                    # frame width if one under another
        vertical = n > 1 and stack > side
        for k, c in enumerate(self.clips):
            if vertical:
                cell_h = H / n
                cell = QtCore.QRectF(gap, gap + k * (cell_h + gap), r.width() - 2 * gap, cell_h)
            else:
                cell_w = W / n
                cell = QtCore.QRectF(gap + k * (cell_w + gap), gap, cell_w, r.height() - 2 * gap)
            img = c.frame(min(self.index, max(c.n - 1, 0)))
            if img is None:
                p.setPen(QtGui.QColor("#6C7385"))
                p.drawText(cell, Qt.AlignmentFlag.AlignCenter, "frame unreadable")
                continue
            sz = QtCore.QSizeF(img.width(), img.height())
            sz.scale(cell.size(), Qt.AspectRatioMode.KeepAspectRatio)
            tgt = QtCore.QRectF(cell.x() + (cell.width() - sz.width()) / 2,
                                cell.y() + (cell.height() - sz.height()) / 2, sz.width(), sz.height())
            p.drawImage(tgt, img)
            self._label(p, tgt, cam_id(c.path) + (" · main" if n > 1 and k == self.main else ""))
            if c.approx:                                                    # the needed frame is still being read
                QtCore.QTimer.singleShot(40, self.update)
            if c.xy is None or self.index >= len(c.xy):
                continue
            sx, sy = tgt.width() / max(c.w, 1), tgt.height() / max(c.h, 1)
            xy, cf = c.xy[self.index], c.conf[self.index]
            vis = np.isfinite(xy).all(1) & (cf >= self.threshold)
            pt = [QtCore.QPointF(tgt.x() + x * sx, tgt.y() + y * sy) for x, y in np.nan_to_num(xy)]
            rad = max(2.5, min(tgt.width(), tgt.height()) / 160)
            if self.show_bones:
                for a, b in c.bones:
                    if vis[a] and vis[b]:
                        col = QtGui.QColor(COLORS[c.side[a] or c.side[b]])
                        col.setAlpha(210)
                        p.setPen(QtGui.QPen(col, max(1.5, rad * 0.6), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                        p.drawLine(pt[a], pt[b])
            p.setPen(QtGui.QPen(QtGui.QColor(10, 12, 16, 200), 1.0))
            for j in np.nonzero(vis)[0]:
                p.setBrush(COLORS[c.side[j]])
                p.drawEllipse(pt[j], rad, rad)


# ============================================================================
# Window
# ============================================================================
def _icon(name: str) -> QtGui.QIcon:
    """Button icon from assets (HRStracker SVG: plus, play, pause, stop, done)."""
    return QtGui.QIcon(str(APP_DIR / "assets" / name))


def _blank_icon() -> QtGui.QIcon:
    """Empty 16 px icon: a list row without an icon lines up with the others."""
    pm = QtGui.QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    return QtGui.QIcon(pm)


class Section(QtWidgets.QFrame):
    """Sidebar section (0.7): header — step number, title, status on the right; click collapses the body."""

    def __init__(self, title: str, step: int | None = None, expanded: bool = True):
        super().__init__(objectName="section")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.head = QtWidgets.QPushButton(objectName="sectionHead")
        self.head.setCheckable(True)
        self.head.setCursor(Qt.CursorShape.PointingHandCursor)
        self.head.setFixedHeight(44)
        h = QtWidgets.QHBoxLayout(self.head)
        h.setContentsMargins(18, 0, 18, 0)
        h.setSpacing(10)
        self.badge = QtWidgets.QLabel(str(step) if step else "", objectName="stepNum")
        self.badge.setMinimumWidth(10)
        self.badge.setVisible(step is not None)
        self.title = QtWidgets.QLabel(title, objectName="sectionTitle")
        self.status = QtWidgets.QLabel("", objectName="sectionStatus")
        self.chev = QtWidgets.QLabel(objectName="chevron")
        for w in (self.badge, self.title, self.status, self.chev):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            h.addWidget(w)
            if w is self.title:
                h.addStretch(1)
        self.body = QtWidgets.QWidget(objectName="sectionBody")
        self.lay = QtWidgets.QVBoxLayout(self.body)
        self.lay.setContentsMargins(18, 0, 18, 16)
        self.lay.setSpacing(10)
        v.addWidget(self.head)
        v.addWidget(self.body)
        self.head.toggled.connect(self._toggle)
        self.head.setChecked(expanded)
        self._toggle(expanded)

    def _toggle(self, on: bool):
        self.body.setVisible(on)
        self.chev.setVisible(False)

    def set_state(self, text: str, state: str = ""):
        self.status.setText(text)
        for w in (self.status, self.badge):
            w.setProperty("state", state)
            w.style().unpolish(w)
            w.style().polish(w)


def _repolish(w: QtWidgets.QWidget, **props):
    for k, v in props.items():
        w.setProperty(k, v)
    w.style().unpolish(w)
    w.style().polish(w)


class VideoItemDelegate(QtWidgets.QStyledItemDelegate):
    """Video row: checkmark (keypoints computed), "Camera 23604 · main", below it the file name in monospace."""
    TITLE, FILE, DONE = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1, Qt.ItemDataRole.UserRole + 2

    def sizeHint(self, option, index):
        return QtCore.QSize(option.rect.width(), 44)

    def paint(self, p, option, index):
        p.save()
        r = QtCore.QRectF(option.rect)
        if option.state & QtWidgets.QStyle.StateFlag.State_Selected:
            p.fillRect(r, QtGui.QColor("#26231F"))
        elif option.state & QtWidgets.QStyle.StateFlag.State_MouseOver:
            p.fillRect(r, QtGui.QColor("#1F1D1A"))
        if index.data(self.DONE):
            _icon("done.svg").paint(p, QtCore.QRect(int(r.x()) + 8, int(r.y()) + 8, 14, 14))
        title, suffix = (index.data(self.TITLE) or "").partition(" · ")[::2]
        f = QtGui.QFont(option.font)
        f.setWeight(QtGui.QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QtGui.QColor("#ECE5D8"))
        x = r.x() + 32
        p.drawText(QtCore.QPointF(x, r.y() + 19), title)
        if suffix:
            tw = QtGui.QFontMetricsF(f).horizontalAdvance(title + "  ")
            f2 = QtGui.QFont(option.font)
            p.setFont(f2)
            p.setPen(QtGui.QColor("#8C8478"))
            p.drawText(QtCore.QPointF(x + tw, r.y() + 19), "· " + suffix)
        fm = QtGui.QFont("Cascadia Mono")
        fm.setPointSizeF(8)
        p.setFont(fm)
        p.setPen(QtGui.QColor("#8C8478"))
        name = QtGui.QFontMetrics(fm).elidedText(index.data(self.FILE) or "", Qt.TextElideMode.ElideLeft,
                                                 int(r.width() - 40))
        p.drawText(QtCore.QPointF(x, r.y() + 36), name)
        p.restore()


def field_grid() -> QtWidgets.QGridLayout:
    g = QtWidgets.QGridLayout()
    g.setHorizontalSpacing(10)
    g.setVerticalSpacing(8)
    g.setColumnStretch(1, 1)
    return g


class OneLineLabel(QtWidgets.QLabel):
    """Status line: several lines of text — into one, separated by a dot; full text — in the tooltip."""

    def setText(self, text: str):
        super().setText("   ·   ".join(t for t in text.split("\n") if t))
        self.setToolTip(text)


def add_field(g: QtWidgets.QGridLayout, label: str, w: QtWidgets.QWidget, tip: str | None = None):
    r = g.rowCount()
    lbl = QtWidgets.QLabel(label, objectName="fieldLabel")
    if tip:
        lbl.setToolTip(tip)
    g.addWidget(lbl, r, 0)
    g.addWidget(w, r, 1)
    return lbl


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        # window sized to the screen: on a 1366×768 laptop a 1320×860 window went off the bottom of the screen
        scr = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1480, scr.width() - 20), min(920, scr.height() - 40))
        self.setMinimumSize(min(1100, scr.width() - 20), min(640, scr.height() - 40))
        self.setAcceptDrops(True)                                  # a video can be dragged into the window
        self.state = load_state()
        self.clips: list[Clip] = []
        self.proc: QtCore.QProcess | None = None
        self.sproc: QtCore.QProcess | None = None
        self.tproc: QtCore.QProcess | None = None         # frames for labeling / fine-tuning
        self._tbuf = ""
        self._tkind = ""
        self._tresult = ""
        self._tfolder: Path | None = None
        self._buf = ""
        self._sbuf = ""
        self._n_run = 0
        self._skel_target = None
        self._skel_res = None
        self._skel_reproj = None
        self._sres_new = None
        self.log = QtWidgets.QPlainTextEdit(objectName="log")          # in the "Log" panel
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(120)

        root = QtWidgets.QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.side_scroll = QtWidgets.QScrollArea(objectName="sideScroll")   # low screen — the panel scrolls
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.side_scroll.setWidget(self._build_sidebar())
        self.side_scroll.setFixedWidth(356)
        self.side_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body.addWidget(self.side_scroll)
        body.addWidget(self._build_workspace(), 1)
        outer.addLayout(body, 1)
        outer.addWidget(self._build_statusbar())

        # the log is its own panel at the bottom: opened by the "Log" button, can be detached into a window
        self._log_unread = 0
        self.dock_log = QtWidgets.QDockWidget("Log", self)
        self.dock_log.setObjectName("dockLog")
        self.dock_log.setWidget(self.log)
        self.dock_log.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_log)
        self.dock_log.visibilityChanged.connect(self._log_visibility)
        self.log.textChanged.connect(self._log_new_lines)          # one log line — one change
        self.dock_log.setVisible(bool(self.state.get("log_open", False)))
        self.btn_log.setChecked(self.dock_log.isVisible())

        for key, fn in (("I", self._set_in), ("O", self._set_out), ("Space", self.toggle_play),
                        ("Ctrl+O", self.add_videos)):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=fn)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        for v in self.state.get("videos", []):
            if Path(v).exists():
                self._add_clip(Path(v))
        self._thr_changed(self.thr.value())
        self._refresh()

    # ------------------------------------------------------------------ layout
    def _build_topbar(self):
        top = QtWidgets.QWidget(objectName="topbar")
        top.setFixedHeight(48)
        h = QtWidgets.QHBoxLayout(top)
        h.setContentsMargins(18, 0, 14, 0)
        h.setSpacing(10)
        logo = QtWidgets.QLabel()
        logo.setPixmap(QtGui.QIcon(str(APP_DIR / "assets" / "icon_horse_line.svg")).pixmap(22, 22))
        h.addWidget(logo)
        title = QtWidgets.QLabel(APP_NAME, objectName="appTitle")
        title.setToolTip("Markerless horse mocap: keypoints on video, skeleton, Maya scene")
        h.addWidget(title)
        sep = QtWidgets.QFrame(objectName="vline")
        sep.setFixedSize(1, 22)
        h.addSpacing(4)
        h.addWidget(sep)
        h.addSpacing(4)
        # open take: record name and what is in it (shows at once what you are working with)
        self.lbl_take = QtWidgets.QLabel("", objectName="takeName")
        self.lbl_take_meta = QtWidgets.QLabel("", objectName="muted")
        h.addWidget(self.lbl_take)
        h.addSpacing(6)
        h.addWidget(self.lbl_take_meta)
        h.addStretch(1)
        self.lbl_env = QtWidgets.QLabel("", objectName="envPill")
        if HAS_DLC:
            self.lbl_env.setText("<span style='color:#86C98F'>■</span>&nbsp; DeepLabCut network")
            self.lbl_env.setToolTip(f"DeepLabCut environment: {DLC_PY}")
            _repolish(self.lbl_env, state="ok")
        else:
            self.lbl_env.setText("<span style='color:#E2B24C'>■</span>&nbsp; No network · keypoints from PFERD markers")
            self.lbl_env.setToolTip(
                f"DeepLabCut environment not found ({DLC_PY}).\nAvailable: viewer, 2D keypoints from PFERD markers, skeleton "
                f"(solver), Maya scenes, video.\nFor the network on your own video you need the dlc_env folder and models in data\\dlc.")
            _repolish(self.lbl_env, state="warn")
        h.addWidget(self.lbl_env, 0, Qt.AlignmentFlag.AlignVCenter)
        h.addSpacing(6)
        b = QtWidgets.QPushButton("Results folder", objectName="ghost")
        b.setToolTip("Open the folder where keypoints, skeletons, Maya scenes and video are written")
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self._ensure_out()))))
        h.addWidget(b)
        self.btn_log = QtWidgets.QPushButton("Log", objectName="ghost")
        self.btn_log.setCheckable(True)
        self.btn_log.setToolTip("Work log (keypoints, skeleton, labeling, fine-tuning) — a separate panel at the bottom of the window;\n"
                                "it can be detached into its own window or docked to the side. While it is closed, the button\n"
                                "shows how many new lines there are. Opens by itself on an error.")
        self.btn_log.toggled.connect(self._log_toggled)
        h.addWidget(self.btn_log)
        return top

    def _build_statusbar(self):
        bar = QtWidgets.QWidget(objectName="statusbar")
        bar.setFixedHeight(26)
        h = QtWidgets.QHBoxLayout(bar)
        h.setContentsMargins(18, 0, 18, 0)
        self.lbl_info = OneLineLabel("", objectName="statusText")
        self.lbl_info.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        h.addWidget(self.lbl_info, 1)
        ver = QtWidgets.QLabel(f"Space — play · I / O — range · Ctrl+O — video     {APP_VERSION}",
                               objectName="statusText")
        h.addWidget(ver)
        return bar

    def _build_sidebar(self):
        side = QtWidgets.QWidget(objectName="sidebar")
        side.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        v = QtWidgets.QVBoxLayout(side)
        v.setContentsMargins(0, 6, 0, 12)
        v.setSpacing(0)
        opened = self.state.get("sections", {})
        self.sections: dict[str, Section] = {}

        def section(key, title, step, default=True):
            s = Section(title, step, bool(opened.get(key, default)))
            s.head.toggled.connect(lambda on, k=key: self.state.setdefault("sections", {}).__setitem__(k, bool(on)))
            self.sections[key] = s
            v.addWidget(s)
            return s.lay

        # --- 1. video
        lay = section("video", "Video", 1)
        self.list = QtWidgets.QListWidget(objectName="videoList")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setMinimumWidth(0)
        self.list.setItemDelegate(VideoItemDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setMinimumHeight(48)
        self.list.setMaximumHeight(96)
        self.list.currentRowChanged.connect(self._main_changed)
        self.list.setToolTip("One or two videos of the same scene. The selected one is the main one for the skeleton and labeling.\n"
                             "Double-click — rename. A video can be dragged into the window.")
        self.list.itemDoubleClicked.connect(lambda _it: self.rename_video())
        lay.addWidget(self.list)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_add = QtWidgets.QPushButton("Add video", objectName="action")
        self.btn_add.setToolTip("One or two videos of the same scene (Ctrl+O). You can drag files into the window.")
        self.btn_add.clicked.connect(self.add_videos)
        self.btn_rename = QtWidgets.QPushButton("Name", objectName="ghost")
        self.btn_rename.setToolTip("Rename the file of the selected video (or double-click it in the list).\n"
                                   "Keypoints, skeletons, Maya scenes, saved videos and labeling will get the new name.")
        self.btn_rename.clicked.connect(self.rename_video)
        self.btn_remove = QtWidgets.QPushButton("Remove", objectName="ghost")
        self.btn_remove.setToolTip("Remove the selected video from the list (the file and results stay)")
        self.btn_remove.clicked.connect(self.remove_video)
        row.addWidget(self.btn_add, 1)
        row.addWidget(self.btn_rename)
        row.addWidget(self.btn_remove)
        lay.addLayout(row)

        # --- 2. keypoints on video
        lay = section("points", "Keypoints on video", 2)
        g = field_grid()
        self.cmb_pose = QtWidgets.QComboBox()
        for text, key in POSE_MODELS:
            self.cmb_pose.addItem(text, key)
        if not HAS_DLC:                       # without the DeepLabCut environment the network can't be run — only PFERD markers
            for i in range(self.cmb_pose.count()):
                if self.cmb_pose.itemData(i) not in NO_NET_MODELS:
                    self.cmb_pose.setItemText(i, self.cmb_pose.itemText(i) + " — needs DeepLabCut")
        pkeys = [k for _, k in POSE_MODELS]
        want = self.state.get("pose")
        if want not in pkeys:
            want = "ours54v2" if HAS_DLC else "pferd54"
        self.cmb_pose.setCurrentIndex(pkeys.index(want))
        self.cmb_pose.setToolTip("Ours v2 — 54 keypoints, trained on PFERD and Horse-30 street horses; it does not invent hidden\n"
                                 "  far-side keypoints. Takes the best training snapshot at the time of the run.\n"
                                 "Ours v1 — the first training run, PFERD only.\n"
                                 "SuperAnimal — the original model without fine-tuning: 39 generic keypoints, only three per leg.\n"
                                 "PFERD markers — no network: keypoints from the PFERD trial's 3D mocap, projected\n"
                                 "  into the video camera (reference; only for PFERD videos, DeepLabCut not needed).\n"
                                 "Each model's results are stored separately, you can switch even after computing.\n"
                                 "The confidence threshold is remembered separately for each model.")
        self.cmb_pose.currentIndexChanged.connect(self._pose_changed)
        add_field(g, "Keypoint model", self.cmb_pose)
        self.cmb_pose.view().setMinimumWidth(330)
        self.cmb_det = QtWidgets.QComboBox()
        for text, key in DETECTORS:
            self.cmb_det.addItem(text, key)
        keys = [k for _, k in DETECTORS]
        self.cmb_det.setCurrentIndex(keys.index(self.state.get("detector", "superanimal"))
                                     if self.state.get("detector") in keys else 0)
        self.cmb_det.setToolTip("Generic — the original SuperAnimal detector, trained on thousands of different animal photos;\n"
                                "  sometimes also boxes a person next to the horse.\n"
                                "COCO \"horse\" — torchvision detector for the \"horse\" class only, tells people apart.\n"
                                "  Downloads its weights on first run (~170 MB).\n"
                                "Fine-tuned — on 2 PFERD horses in an arena, for the v1 model only; on outdoor video it\n"
                                "  confuses the horse with its shadow.\n"
                                "In all variants the horse box follows the previous one so it doesn't jump around.")
        self._det_lbl = add_field(g, "Horse detection", self.cmb_det)
        self.cmb_det.view().setMinimumWidth(300)
        self.thr = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.thr.setRange(0, 100)
        self.thr.setValue(int(round(100 * self._thr_for(self.cmb_pose.currentData()))))
        self.thr.valueChanged.connect(self._thr_changed)
        self.lbl_thr = QtWidgets.QLabel("", objectName="valueTag")
        self.lbl_thr.setMinimumWidth(38)
        self.lbl_thr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tw = QtWidgets.QWidget()
        th = QtWidgets.QHBoxLayout(tw)
        th.setContentsMargins(0, 0, 0, 0)
        th.addWidget(self.thr, 1)
        th.addWidget(self.lbl_thr)
        add_field(g, "Threshold", tw, "Keypoints with network confidence below the threshold are not shown and barely count toward the skeleton")
        lay.addLayout(g)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_run = QtWidgets.QPushButton("Find keypoints", objectName="action")
        self.btn_run.setToolTip("2D keypoints for all added videos (within the range under the timeline)")
        self.btn_run.clicked.connect(self.start_run)
        self.btn_stop = QtWidgets.QPushButton(objectName="stopButton")
        self.btn_stop.setIcon(_icon("stop.svg"))
        self.btn_stop.setToolTip("Stop")
        self.btn_stop.setFixedWidth(40)
        self.btn_stop.clicked.connect(self.stop_run)
        row.addWidget(self.btn_run, 1)
        row.addWidget(self.btn_stop)
        lay.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        lay.addWidget(self.progress)
        self.lbl_status = WrapLabel("", objectName="statusTitle")
        self.lbl_sub = WrapLabel("", objectName="hint")
        lay.addWidget(self.lbl_status)
        lay.addWidget(self.lbl_sub)
        self.lbl_pts_sum = WrapLabel("", objectName="hint")
        lay.addWidget(self.lbl_pts_sum)

        # --- 3. skeleton
        lay = section("skel", "Skeleton and Maya", 3)
        g = field_grid()
        self.cmb_skel = QtWidgets.QComboBox()
        for text, key in SKEL_MODES:
            self.cmb_skel.addItem(text, key)
        self.cmb_skel.setCurrentIndex(max(self.cmb_skel.findData(self.state.get("skel_mode", "2d")), 0))
        self.cmb_skel.setToolTip("One camera — from the network's 2D keypoints (works on any video).\n"
                                 "Two cameras — two videos of one take: your own cameras (\"Two cameras\" button) or PFERD.\n"
                                 "2D keypoints are computed for both; the main camera is the video selected in the list.\n"
                                 "PFERD 3D mocap — only for PFERD videos: real markers, a reference for comparison.")
        self.cmb_skel.currentIndexChanged.connect(self._skel_mode_changed)
        add_field(g, "Mode", self.cmb_skel)
        for cmb in (self.cmb_pose, self.cmb_det, self.cmb_skel):
            cmb.setMinimumContentsLength(8)
            cmb.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

        def spin(lo, hi, val, suffix, special, tip):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(0)
            w.setSuffix(suffix)
            if special:
                w.setSpecialValueText(special)
            w.setValue(float(val))
            w.setToolTip(tip)
            return w
        self.spin_smooth = spin(0, 20, self.state.get("skel_smooth", 8), " Hz", "off",
                                "Skeleton animation smoothing (zero-phase filter).\n"
                                "Lower — smoother, but fast leg movements get rounded. 6–10 Hz for trot, 0 — off.")
        add_field(g, "Skeleton smoothing", self.spin_smooth, self.spin_smooth.toolTip())
        self.spin_fov = spin(15, 120, self.state.get("fov", 58), "°", "",
                             "Horizontal field of view of the video camera. For a phone usually 60–70°, for\n"
                             "a zoom camera less. For PFERD video the exact camera data is used.")
        self._fov_lbl = add_field(g, "Field of view", self.spin_fov, self.spin_fov.toolTip())
        lay.addLayout(g)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_skel = QtWidgets.QPushButton("Solve skeleton", objectName="action")
        self.btn_skel.setToolTip("Horse skeleton 1 from the keypoints of the selected video (or the first) -> Maya scene .ma")
        self.btn_skel.clicked.connect(self.start_skeleton)
        self.btn_skel_stop = QtWidgets.QPushButton(objectName="stopButton")
        self.btn_skel_stop.setIcon(_icon("stop.svg"))
        self.btn_skel_stop.setToolTip("Stop")
        self.btn_skel_stop.setFixedWidth(40)
        self.btn_skel_stop.clicked.connect(self.stop_skeleton)
        row.addWidget(self.btn_skel, 1)
        row.addWidget(self.btn_skel_stop)
        lay.addLayout(row)
        self.sprogress = QtWidgets.QProgressBar()
        self.sprogress.setRange(0, 1000)
        self.sprogress.setTextVisible(False)
        self.sprogress.setFixedHeight(4)
        lay.addWidget(self.sprogress)
        self.lbl_skel = WrapLabel("", objectName="statusTitle")
        self.lbl_skel_sub = WrapLabel("", objectName="hint")
        self.lbl_skel_sub.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.lbl_skel)
        lay.addWidget(self.lbl_skel_sub)
        # finished Maya scene: file name and where to look
        self.box_ma = QtWidgets.QWidget(objectName="resultBox")
        mg = QtWidgets.QGridLayout(self.box_ma)
        mg.setContentsMargins(0, 10, 0, 0)
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(3)
        mg.addWidget(QtWidgets.QLabel("Maya scene", objectName="fieldLabel"), 0, 0)
        self.btn_skel_folder = QtWidgets.QPushButton("Open folder", objectName="linkButton")
        self.btn_skel_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_skel_folder.setToolTip("Open the folder with .ma scenes")
        self.btn_skel_folder.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(self._ensure_dir(skel_dir())))))
        mg.addWidget(self.btn_skel_folder, 0, 1, Qt.AlignmentFlag.AlignRight)
        self.lbl_ma = QtWidgets.QLabel("", objectName="monoHint")
        self.lbl_ma.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.lbl_ma.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        mg.addWidget(self.lbl_ma, 1, 0, 1, 2)
        lay.addWidget(self.box_ma)
        self._ma_path: Path | None = None
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_two_cam = QtWidgets.QPushButton("Two cameras…", objectName="ghost")
        self.btn_two_cam.setToolTip("Your own two cameras: checkerboard calibration and frame offset from claps.\n"
                                    "Needed for the \"Two cameras\" mode if this is not a PFERD recording.")
        self.btn_two_cam.clicked.connect(self.open_two_cam)
        row.addWidget(self.btn_two_cam)
        row.addStretch(1)
        lay.addLayout(row)
        # advanced solver settings — collapsed
        self.btn_adv = QtWidgets.QPushButton(objectName="disclosure")
        self.btn_adv.setCheckable(True)
        self.btn_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_adv.setFixedHeight(30)
        ah = QtWidgets.QHBoxLayout(self.btn_adv)
        ah.setContentsMargins(0, 0, 0, 0)
        at = QtWidgets.QLabel("Advanced solver settings", objectName="disclosureText")
        self.lbl_adv = QtWidgets.QLabel("", objectName="monoHint")
        for w_ in (at, self.lbl_adv):
            w_.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        ah.addWidget(at)
        ah.addStretch(1)
        ah.addWidget(self.lbl_adv)
        lay.addWidget(self.btn_adv)
        adv = QtWidgets.QWidget(objectName="advBox")
        av = QtWidgets.QVBoxLayout(adv)
        av.setContentsMargins(0, 4, 0, 4)
        av.setSpacing(8)
        self.chk_gait = QtWidgets.QCheckBox("Far legs from near legs")
        self.chk_gait.setChecked(bool(self.state.get("gait", GAIT_DEFAULT)))
        self.chk_gait.setToolTip("The network barely sees the far legs. When checked, the far leg repeats the near leg\n"
                                 "of the same pair shifted by half a stride — this is how a horse walks and trots.\n"
                                 "Where the network does see the far leg, its keypoints take priority. The gait is found automatically; if the horse\n"
                                 "is standing or milling about, the rule does not apply. Gallop/canter: pairs do not move at\n"
                                 "half a stride — turn it off for those.")
        self.chk_lock = QtWidgets.QCheckBox("No hoof sliding")
        self.chk_lock.setChecked(bool(self.state.get("foot_lock", FOOT_LOCK_DEFAULT)))
        self.chk_lock.setToolTip("When a hoof is on the ground (its keypoint barely moves in the video), it\n"
                                 "stays in place — the horse slides on the floor less. One more pass: slower to compute.")
        self.chk_level = QtWidgets.QCheckBox("Hooves on one floor")
        self.chk_level.setChecked(bool(self.state.get("hooves_level", HOOVES_LEVEL_DEFAULT)))
        self.chk_level.setToolTip("Hooves that are on the ground are at the same height, none below the floor; hooves\n"
                                  "in the air are not touched. The floor is found from the stance hooves themselves: slope along the frame\n"
                                  "(the camera looks slightly down, the field slopes) — without it the front hooves hung higher than the\n"
                                  "hind ones. Across the frame (toward the camera) the floor is not tilted: it can't be seen with one camera.\n"
                                  "One more pass: slower to compute.")
        self.chk_straight = QtWidgets.QCheckBox("Straight legs in stance")
        self.chk_straight.setChecked(bool(self.state.get("straight_legs", STRAIGHT_LEGS_DEFAULT)))
        self.chk_straight.setToolTip("A leg that is on the ground is almost straight (not shorter than 98 % of its stance length),\n"
                                     "like a real horse: with one camera the solver otherwise \"squatted\" the horse — legs\n"
                                     "bent, body lower. Bends the leg further only if the keypoints require it.\n"
                                     "One more pass: slower to compute.")
        self.chk_carpus = QtWidgets.QCheckBox("Carpus limit")
        self.chk_carpus.setChecked(bool(self.state.get("carpus_limit", CARPUS_LIMIT_DEFAULT)))
        self.chk_carpus.setToolTip(f"The carpus of the front leg (the horse's \"knee\") does not bend backward by more than "
                                   f"{CARPUS_LIMIT_DEG}°.\nUncheck — the carpus is as the solver finds it, with no limit.")
        self.chk_dist = QtWidgets.QCheckBox("Horse at one distance")
        self.chk_dist.setChecked(bool(self.state.get("fixed_distance", True)))
        self.chk_dist.setToolTip("One camera only: the horse does not walk toward or away from the camera. With one camera the\n"
                                 "solver guesses the distance from the horse's size in the frame, and it wanders (head up — \"moved away\").\n"
                                 "When checked, it takes the horse's own distance (average over the whole clip) and holds the horse at it.\n"
                                 "Horse moves toward / away from the camera (trot in a circle) — uncheck.")
        for w in (self.chk_lock, self.chk_level, self.chk_straight, self.chk_carpus, self.chk_gait, self.chk_dist):
            av.addWidget(w)
        g = field_grid()
        self.spin_psmooth = spin(0, 20, self.state.get("point_smooth", 0), " Hz", "off",
                                 "Smoothing of 2D keypoints before the solver: removes jitter and keypoint flicker near the threshold.\n"
                                 "Skeleton smoothing is usually enough; turn it on if keypoints jitter a lot.")
        add_field(g, "Keypoint smoothing", self.spin_psmooth, self.spin_psmooth.toolTip())
        self.spin_body = spin(0, 100, self.state.get("body_follow", BODY_FOLLOW_DEFAULT), " %", "off",
                              "The body bends sideways following the neck: by this fraction of its bend (with one side camera the\n"
                              "body bend is not visible — this is a rule, not a measurement). Horse turned its head — the back\n"
                              "arcs too. Above 40 % — on a straight stance the body starts bending on its own; 0 — off,\n"
                              "the body is almost straight, the whole turn is in the neck.")
        self.spin_body.setSingleStep(5)
        add_field(g, "Body follows neck", self.spin_body, self.spin_body.toolTip())
        self.spin_stiff = spin(0, 100, self.state.get("stiff", STIFF_DEFAULT), " %", "off",
                               "One camera only: back and legs stiffer. Everything that goes in depth (toward / away from\n"
                               "the camera) is not visible with one camera — without this the shoulders collapse sideways, legs\n"
                               "drift apart and cross in depth. The back barely twists, legs move in their own\n"
                               "plane. Lower — freer (closer to the keypoints, but stranger in depth); 0 — off.")
        self.spin_stiff.setSingleStep(25)
        add_field(g, "Stiffness (1 cam.)", self.spin_stiff, self.spin_stiff.toolTip())
        self.spin_depth = spin(0, 3, self.state.get("depth_smooth", DEPTH_SMOOTH_DEFAULT), " Hz", "off",
                               "One camera only: depth smoothing — how far the horse is from the camera.\n"
                               "With one camera the solver guesses depth from the horse's size in the frame, and it sways\n"
                               "(the pelvis jitters toward and away from the camera). The horse is shifted along the camera ray — in the video it\n"
                               "stays in place. Checked against PFERD 3D mocap: 0.5 Hz — depth error is halved;\n"
                               "below 0.5 — worse again (the horse \"lags\" in turns). 0 — off.")
        self.spin_depth.setDecimals(2)
        self.spin_depth.setSingleStep(0.25)
        self.spin_depth.setValue(float(self.state.get("depth_smooth", DEPTH_SMOOTH_DEFAULT)))
        add_field(g, "Depth (1 cam.)", self.spin_depth, self.spin_depth.toolTip())
        av.addSpacing(4)
        av.addLayout(g)
        lay.addWidget(adv)
        self.btn_adv.toggled.connect(lambda on: (adv.setVisible(on), self.state.__setitem__("adv_open", bool(on))))
        self._adv_defaults = [(self.chk_lock, FOOT_LOCK_DEFAULT), (self.chk_level, HOOVES_LEVEL_DEFAULT),
                              (self.chk_straight, STRAIGHT_LEGS_DEFAULT), (self.chk_carpus, CARPUS_LIMIT_DEFAULT),
                              (self.chk_gait, GAIT_DEFAULT), (self.chk_dist, True), (self.spin_psmooth, 0),
                              (self.spin_body, BODY_FOLLOW_DEFAULT), (self.spin_stiff, STIFF_DEFAULT),
                              (self.spin_depth, DEPTH_SMOOTH_DEFAULT)]
        for w_, _d in self._adv_defaults:
            (w_.toggled if isinstance(w_, QtWidgets.QCheckBox) else w_.valueChanged).connect(self._adv_count)
        self._adv_count()
        self.btn_adv.setChecked(bool(self.state.get("adv_open", False)))
        adv.setVisible(self.btn_adv.isChecked())

        # --- pelvis trajectory
        lay = section("path", "Pelvis trajectory", None, False)
        lay.addWidget(WrapLabel("The yellow line in 3D is the pelvis path over the whole clip. \"Edit\": click — point, drag — "
                                "move, Delete — remove, Ctrl+Z — undo.", objectName="hint"))
        row = QtWidgets.QHBoxLayout()
        self.chk_path = QtWidgets.QCheckBox("Show")
        self.chk_path.setChecked(bool(self.state.get("path_show", True)))
        self.chk_path.setToolTip("The yellow line is the pelvis path over the whole clip, the circle is where the pelvis is in this frame.")
        self.chk_path.toggled.connect(self._path_show_changed)
        self.chk_path_edit = QtWidgets.QCheckBox("Edit")
        self.chk_path_edit.setToolTip(
            "Points on the pelvis path. Click — select a point (the video jumps to its frame), Shift+click — select all\n"
            "points up to it, Ctrl+click — add/remove. Drag with the mouse — move the selected ones along the floor. Delete —\n"
            "remove the selected: the path will pass smoothly through the remaining ones. Ctrl+Z — undo. The whole skeleton moves with the pelvis.")
        self.chk_path_edit.toggled.connect(self._path_edit_changed)
        row.addWidget(self.chk_path)
        row.addWidget(self.chk_path_edit)
        row.addStretch()
        lay.addLayout(row)
        g = field_grid()
        self.spin_tol = QtWidgets.QSpinBox()
        self.spin_tol.setRange(1, 200)
        self.spin_tol.setSuffix(" cm")
        self.spin_tol.setValue(int(self.state.get("path_tol", 3)))
        self.spin_tol.setToolTip("How many points to place: the path through them stays within this distance of the computed one.\n"
                                 "Larger — fewer points and a smoother path. Re-places the points (Ctrl+Z — revert).")
        self.spin_tol.valueChanged.connect(self._path_tol_changed)
        add_field(g, "Tolerance", self.spin_tol, self.spin_tol.toolTip())
        self.spin_path_smooth = QtWidgets.QDoubleSpinBox()
        self.spin_path_smooth.setRange(0.0, 10.0)
        self.spin_path_smooth.setSingleStep(0.25)
        self.spin_path_smooth.setDecimals(2)
        self.spin_path_smooth.setSuffix(" Hz")
        self.spin_path_smooth.setSpecialValueText("off")
        self.spin_path_smooth.setValue(0.0)
        self.spin_path_smooth.setToolTip("Smooth the pelvis path along the floor (height is untouched). Lower Hz — smoother:\n"
                                         "2 Hz removes jitter, 0.5 Hz — almost straight stretches. Ctrl+Z in the 3D window — undo.")
        self.spin_path_smooth.valueChanged.connect(self._path_smooth_changed)
        add_field(g, "Smooth", self.spin_path_smooth, self.spin_path_smooth.toolTip())
        lay.addLayout(g)
        self.lbl_path = WrapLabel("", objectName="hint")
        lay.addWidget(self.lbl_path)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_path_save = QtWidgets.QPushButton("Save", objectName="subtle")
        self.btn_path_save.setToolTip("Overwrite the skeleton (.ma, .json, .npz) with this pelvis path.\n"
                                      "The first time, the original skeleton is copied to *.orig.*")
        self.btn_path_save.clicked.connect(self.save_path)
        self.btn_path_reset = QtWidgets.QPushButton("Restore original", objectName="subtle")
        self.btn_path_reset.setToolTip("The pelvis path as the solver computed it (from the *.orig.* copy); unsaved edits will be lost.")
        self.btn_path_reset.clicked.connect(self.reset_path)
        row.addWidget(self.btn_path_save, 1)
        row.addWidget(self.btn_path_reset, 1)
        lay.addLayout(row)

        # --- fine-tuning
        lay = section("train", "Network fine-tuning", None, False)
        self._build_train_section(lay)
        v.addStretch(1)
        return side

    def _build_train_section(self, lay):
        lay.addWidget(WrapLabel("The network makes mistakes on this video? Label 50–100 frames and fine-tune it.", objectName="hint"))
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_frames = QtWidgets.QPushButton("Frames", objectName="subtle")
        self.btn_frames.setToolTip("Select frames to label from the selected video (or the first): different poses and views\n"
                                   "of the horse, the network immediately puts its hint keypoints on them (the 2D keypoints of the selected\n"
                                   "model are used, so \"Find keypoints\" first). Press again to add more frames.")
        self.btn_frames.clicked.connect(self.pick_frames)
        self.spin_nframes = QtWidgets.QSpinBox()
        self.spin_nframes.setRange(5, 300)
        self.spin_nframes.setValue(int(self.state.get("label_n", LABEL_N_DEFAULT)))
        self.spin_nframes.setToolTip("How many frames to add at a time")
        row.addWidget(self.btn_frames, 1)
        row.addWidget(self.spin_nframes)
        lay.addLayout(row)
        self.btn_label = QtWidgets.QPushButton("Label…", objectName="subtle")
        self.btn_label.setToolTip("Window for labeling frames of the selected video: correct the network's keypoints and mark a frame as checked")
        self.btn_label.clicked.connect(lambda: self.open_labels())
        lay.addWidget(self.btn_label)
        self.lbl_labels = WrapLabel("", objectName="hint")
        lay.addWidget(self.lbl_labels)
        self.btn_train = QtWidgets.QPushButton("Fine-tune shared network", objectName="subtle")
        # v2 training images (memory of the old): the full project or the horse54v2_replay pack (make_replay_pack.py)
        replay = any((data_root() / "dlc" / n / "prep_report.json").exists() for n in ("horse54v2", "horse54v2_replay"))
        old = (" + some of the v2 training images (PFERD, Horse-30) so it doesn't forget the old." if replay else
               ".\nNo v2 training images (PFERD) here — the network learns only from your own frames.")
        self.btn_train.setToolTip(
            "Fine-tune the v2 network on the checked frames of all videos" + old
            + "\nOne network for all videos: labeling accumulates and helps the next ones. Result — \"Fine-tuned (own frames)\".\n"
              "Every 5th checked frame is not trained on — it is used for the before/after measurement. The GPU is busy for the whole training.")
        self.btn_train.clicked.connect(lambda: self.start_train())
        self.btn_train_vid = QtWidgets.QPushButton("For this video", objectName="subtle")
        self.btn_train_vid.setToolTip(
            "Fine-tune the v2 network only on the checked frames of the selected video" + old
            + "\nLike fine-tuning for an actor: best on this horse and this shoot, the video gets its own network — other videos and\n"
              "the shared network are untouched. Result — \"For this video (its frames)\". Needs ≥ 10 checked frames of the video.")
        self.btn_train_vid.clicked.connect(lambda: self.start_train(video=True))
        self.spin_epochs = QtWidgets.QSpinBox()
        self.spin_epochs.setRange(2, 100)
        self.spin_epochs.setSuffix(" ep.")
        self.spin_epochs.setValue(int(self.state.get("train_epochs", TRAIN_EPOCHS_DEFAULT)))
        self.spin_epochs.setToolTip("How many epochs to train (an epoch is one pass over all training images)")
        lay.addWidget(self.btn_train)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_train_stop = QtWidgets.QPushButton(objectName="stopButton")
        self.btn_train_stop.setIcon(_icon("stop.svg"))
        self.btn_train_stop.setToolTip("Stop")
        self.btn_train_stop.setFixedWidth(40)
        self.btn_train_stop.clicked.connect(self.stop_train)
        row.addWidget(self.btn_train_vid, 1)
        row.addWidget(self.spin_epochs)
        row.addWidget(self.btn_train_stop)
        lay.addLayout(row)
        self.tprogress = QtWidgets.QProgressBar()
        self.tprogress.setRange(0, 1000)
        self.tprogress.setTextVisible(False)
        self.tprogress.setFixedHeight(4)
        lay.addWidget(self.tprogress)
        self.lbl_train = WrapLabel("", objectName="hint")
        self.lbl_train.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.lbl_train)
        try:
            rep = json.loads((training_dir() / "finetune_report.json").read_text(encoding="utf-8"))
            self.lbl_train.setText(f"Last fine-tuning {rep.get('time', '')[:16]}: {rep.get('summary', '')}")
        except (OSError, ValueError):
            pass

    @staticmethod
    def _panel_head(title: str):
        head = QtWidgets.QWidget(objectName="panelHead")
        head.setFixedHeight(40)
        h = QtWidgets.QHBoxLayout(head)
        h.setContentsMargins(14, 0, 10, 0)
        h.setSpacing(10)
        h.addWidget(QtWidgets.QLabel(title, objectName="panelTitle"))
        return head, h

    def _build_workspace(self):
        work = QtWidgets.QWidget(objectName="workspace")
        v = QtWidgets.QVBoxLayout(work)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # viewer: video with keypoints | 3D skeleton
        self.view = OverlayView()
        self.view3d = Skeleton3DView()
        self.view3d.show_vcam = bool(self.state.get("show_vcam", True))
        self.view3d.show_hint = False
        self.view3d.setToolTip("Mouse: left button — rotate, right — pan, wheel — closer / farther,\n"
                               "double-click — reset the view.")
        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal, objectName="viewSplit")
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)

        left = QtWidgets.QFrame(objectName="panel")
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        head, h = self._panel_head("Video")
        self.lbl_vid_tag = QtWidgets.QLabel("", objectName="muted")
        h.addWidget(self.lbl_vid_tag)
        h.addSpacing(6)
        self.chk_bones = QtWidgets.QCheckBox("Bones")
        self.chk_bones.setChecked(True)
        self.chk_bones.setToolTip("Skeleton lines between keypoints")
        self.chk_bones.toggled.connect(self._bones_changed)
        h.addWidget(self.chk_bones)
        self.chk_psmooth = QtWidgets.QCheckBox("Smooth keypoints")
        self.chk_psmooth.setChecked(bool(self.state.get("view_smooth", False)))
        self.chk_psmooth.setToolTip("Viewing only: keypoints do not flicker near the threshold, jitter is smoothed (6 Hz).\n"
                                    "Does not affect the skeleton computation — it has its own smoothing controls on the left.")
        self.chk_psmooth.toggled.connect(self._view_smooth_changed)
        h.addWidget(self.chk_psmooth)
        h.addStretch(1)
        self.lbl_legend = QtWidgets.QLabel("<span style='color:#5AA9FF'>●</span> left side &nbsp;&nbsp; "
                                           "<span style='color:#FF6B7A'>●</span> right &nbsp;&nbsp; "
                                           "<span style='color:#43D9C6'>●</span> midline", objectName="legend")
        h.addWidget(self.lbl_legend)
        lv.addWidget(head)
        lv.addWidget(self.view, 1)
        split.addWidget(left)

        right = QtWidgets.QFrame(objectName="panel")
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        head, h = self._panel_head("3D skeleton")
        self.lbl_3d_tag = QtWidgets.QLabel("", objectName="muted")
        h.addWidget(self.lbl_3d_tag)
        h.addStretch(1)
        self.chk_follow = QtWidgets.QCheckBox("Follow")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("The camera moves with the horse. Turn off — the camera stays put and the horse runs past.")
        self.chk_follow.toggled.connect(self._follow_changed)
        h.addWidget(self.chk_follow)
        self.chk_vcam = QtWidgets.QCheckBox("Video camera")
        self.chk_vcam.setChecked(bool(self.state.get("show_vcam", True)))
        self.chk_vcam.setToolTip("Where the camera that shot the video stood: wedge — field of view, dashed line — where it looks.\n"
                                 "Arrow at the pelvis — \"depth\", along the camera ray: in this direction the video shows nothing,\n"
                                 "the solver guesses it. To see the whole camera — zoom out with the wheel or use the \"Top\" view.")
        self.chk_vcam.toggled.connect(self._vcam_changed)
        h.addWidget(self.chk_vcam)
        rv.addWidget(head)
        rv.addWidget(self.view3d, 1)
        foot = QtWidgets.QWidget(objectName="panelFoot")
        fh = QtWidgets.QHBoxLayout(foot)
        fh.setContentsMargins(6, 0, 6, 0)
        fh.setSpacing(0)
        foot.setFixedHeight(34)
        short = {"front34": "¾ front", "back34": "¾ back"}
        self._view_group = QtWidgets.QButtonGroup(self)
        self._view_group.setExclusive(True)
        for i, key in enumerate(VIEW_KEYS):
            b = QtWidgets.QPushButton(short.get(key, VIEWS[key][0]), objectName="viewTab")
            b.setCheckable(True)
            b.setChecked(key == "left")
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Expanding)
            b.setMinimumWidth(30)
            self._view_group.addButton(b)
            b.setToolTip("The view is relative to where the horse faces in this frame. Double-click in 3D — reset the view.")
            b.clicked.connect(lambda _=False, k=key: self.view3d.set_view(k))
            fh.addWidget(b)
        self.cmb_view = QtWidgets.QComboBox()
        for key in VIEW_KEYS:
            self.cmb_view.addItem(VIEWS[key][0], key)
        self.cmb_view.setToolTip("View of the skeleton; relative to where the horse faces in this frame")
        self.cmb_view.activated.connect(lambda i: self.view3d.set_view(self.cmb_view.itemData(i)))
        self.cmb_view.setVisible(False)
        fh.addWidget(self.cmb_view)
        fh.addStretch(1)
        self._view_tabs_w = sum(b.sizeHint().width() for b in self._view_group.buttons()) + 12
        rv.addWidget(foot)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([600, 400])
        split.splitterMoved.connect(lambda *_: self._fit_widths())
        self.view_split = split
        v.addWidget(split, 1)

        # timeline and transport
        tp = QtWidgets.QFrame(objectName="dock")
        tv = QtWidgets.QVBoxLayout(tp)
        tv.setContentsMargins(16, 10, 16, 10)
        tv.setSpacing(6)
        ctl = QtWidgets.QHBoxLayout()
        ctl.setSpacing(8)
        self.btn_play = QtWidgets.QPushButton(objectName="playButton")
        self.btn_play.setIcon(_icon("play.svg"))
        self.btn_play.setIconSize(QtCore.QSize(14, 14))
        self.btn_play.setFixedSize(36, 34)
        self.btn_play.setToolTip("Play the range (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        ctl.addWidget(self.btn_play)
        self.lbl_frame = QtWidgets.QLabel("", objectName="frameLabel")
        self.lbl_frame.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_frame.setMinimumWidth(250)
        ctl.addWidget(self.lbl_frame)
        ctl.addStretch(1)
        ctl.addWidget(QtWidgets.QLabel("Range", objectName="fieldLabel"))
        self.btn_in = QtWidgets.QPushButton("[ I", objectName="ghost")
        self.btn_in.setToolTip("Range start — the current frame (key I)")
        self.btn_in.clicked.connect(self._set_in)
        self.spin_a, self.spin_b = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for sp, tip in ((self.spin_a, "First frame of the range"), (self.spin_b, "Last frame of the range (inclusive)")):
            sp.setRange(0, 0)
            sp.setToolTip(tip)
            sp.setKeyboardTracking(False)
            sp.setMinimumWidth(70)
            sp.valueChanged.connect(lambda _v: self.slider.set_in_out(self.spin_a.value(), self.spin_b.value()))
        self.btn_out = QtWidgets.QPushButton("O ]", objectName="ghost")
        self.btn_out.setToolTip("Range end — the current frame (key O)")
        self.btn_out.clicked.connect(self._set_out)
        self.btn_full = QtWidgets.QPushButton("Whole clip", objectName="ghost")
        self.btn_full.setToolTip("Range — the whole video")
        self.btn_full.clicked.connect(lambda: self.slider.set_in_out(0, self.slider.maximum()))
        dash = QtWidgets.QLabel("–", objectName="fieldLabel")
        for w in (self.spin_a, dash, self.spin_b, self.btn_full):
            ctl.addWidget(w)
        for b in (self.btn_in, self.btn_out):                     # I and O are keys; the buttons are not needed
            b.setVisible(False)
        self.lbl_range = QtWidgets.QLabel("", objectName="hint")
        self.lbl_range.setMinimumWidth(0)
        self.lbl_range.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.lbl_range.setToolTip("\"Find keypoints\", \"Solve skeleton\", \"Frames\" and \"Save video\" work\n"
                                  "only within this range. Keypoints computed earlier outside it are not erased.")
        ctl.addWidget(self.lbl_range, 1)
        self.btn_hooves = QtWidgets.QPushButton("Hoof stance", objectName="ghost")
        self.btn_hooves.setCheckable(True)
        self.btn_hooves.setToolTip("Show / hide the hoof stance tracks under the timeline (where the hoof is on the ground:\n"
                                   "from the solver and manual marks). Hide on a small screen — more room for the viewer.")
        ctl.addWidget(self.btn_hooves)
        self.btn_export = QtWidgets.QPushButton("Save video", objectName="action")
        self.btn_export.setToolTip(
            "Write an mp4 of the range: video with keypoints and bones (as in the window) and the 3D skeleton beside it — every frame, exactly\n"
            "at the video's frame rate (the window while viewing may lag and play slower). Video frame N = Maya frame N+1\n"
            "(scene frame 0 is the rest pose): playblast for comparison — from frame \"start + 1\". Folder: horse_mocap_v2\\video.")
        self.btn_export.clicked.connect(self.export_video)
        ctl.addWidget(self.btn_export)
        tv.addLayout(ctl)
        # timeline (self.slider) + the range everything is computed over: keypoints, skeleton, frames, video
        self.slider = Timeline()
        self.slider.setToolTip(
            "Click / drag — go to a frame. Handles [ ] — range start and end, Shift+drag — select anew.\n"
            "Wheel — frame (Ctrl — 10). In focus: ← → — frame (Shift — 10), Home / End — to range start / end,\n"
            "I / O — range start / end at the current frame. Strips below: where 2D keypoints exist, where the skeleton is computed,\n"
            "where the pose is doubtful (the network is unsure, keypoints jump, the skeleton doesn't fit) — \"Frames\" picks them for labeling first.")
        self.slider.valueChanged.connect(self._seek)
        self.slider.rangeChanged.connect(self._range_changed)
        self.view3d.frameRequested.connect(self.slider.setValue)
        tv.addWidget(self.slider)
        # hoof contacts: where the hoof is in stance per the solver and manual marks (hoof on the floor and in place)
        self.contacts = ContactTrack()
        self.contacts.frameRequested.connect(self.slider.setValue)
        self.contacts.changed.connect(self._contacts_changed)
        tv.addWidget(self.contacts)
        self.lbl_strips = QtWidgets.QLabel("")
        self.lbl_strips.setVisible(False)
        scr_h = QtGui.QGuiApplication.primaryScreen().availableGeometry().height()

        def hooves(on):
            self.contacts.setVisible(on and bool(self.clips))
            self.state["hooves_open"] = bool(on)
        self.btn_hooves.toggled.connect(hooves)
        self.btn_hooves.setChecked(bool(self.state.get("hooves_open", scr_h >= 900)))
        hooves(self.btn_hooves.isChecked())
        v.addWidget(tp)
        self.view3d.set_show_path(self.chk_path.isChecked())
        self.view3d.pathEdited.connect(self._update_path_label)
        return work

    # ------------------------------------------------------------- steps, drag and drop
    def _goto_step(self, key: str):
        sec = {"video": "video", "points": "points", "skel": "skel", "export": None}[key]
        if sec is None:
            self.btn_export.setFocus()
            return
        s = self.sections[sec]
        s.head.setChecked(True)
        QtCore.QTimer.singleShot(0, lambda: self.side_scroll.ensureWidgetVisible(s, 0, 0))

    def _adv_count(self, *_):
        changed = sum((w.isChecked() != d) if isinstance(w, QtWidgets.QCheckBox) else abs(w.value() - d) > 1e-9
                      for w, d in self._adv_defaults)
        n = len(self._adv_defaults)
        self.lbl_adv.setText(f"{n} · default" if not changed else f"changed {changed} of {n}")

    def _main_changed(self, _row: int):
        if not getattr(self, "_in_refresh", False):
            self._update_train_card()
            self._refresh_skel_only()
            self.view.main = max(self.list.currentRow(), 0)
            for k in range(self.list.count()):                    # "· main" moves with the selection
                it = self.list.item(k)
                cid = cam_id(self.clips[k].path)
                it.setData(VideoItemDelegate.TITLE, (f"Camera {cid}" if cid != self.clips[k].path.stem
                                                     else self.clips[k].path.stem)
                           + (" · main" if len(self.clips) > 1 and k == self.list.currentRow() else ""))
            self.view.update()

    def _points_summary(self) -> str:
        if not self.clips:
            return ""
        have = [c for c in self.clips if c.xy is not None]
        if not have:
            return "No keypoints yet. \"Find keypoints\" will compute them for all videos in the range."
        thr = self.view.threshold
        done = [int(c.done.sum()) if c.done is not None else 0 for c in have]
        n = max(c.n for c in self.clips)
        where = " on both cameras" if len(have) == 2 else ""
        good = float(np.mean([(c.conf[c.done] >= thr).mean() if c.done is not None and c.done.any() else 0.0
                              for c in have]))
        head = (f"{min(done)} of {n} frames{where}." if len(have) == len(self.clips)
                else f"Keypoints exist for {len(have)} of {len(self.clips)} videos.")
        hidden = " Far side hidden." if self.cmb_pose.currentData() in OURS else ""
        return f"{head} {100 * good:.0f} % of keypoints above the threshold.{hidden}"

    def _update_steps(self):
        if not hasattr(self, "sections"):
            return
        has_v = bool(self.clips)
        n_pts = sum(c.xy is not None for c in self.clips)
        all_pts = has_v and n_pts == len(self.clips)
        has_s = self.view3d.J0 is not None
        mode = self.cmb_skel.currentData()
        # header: the open take
        if has_v:
            c0 = self.clips[0]
            self.lbl_take.setText(take_name(c0.path))
            self.lbl_take_meta.setText(f"{len(self.clips)} {'cameras' if len(self.clips) > 1 else 'camera'} · "
                                       f"{c0.w}×{c0.h} · {c0.fps:.0f} fps · {max(c.n for c in self.clips)} frames")
            self.setWindowTitle(f"{take_name(c0.path)} — {APP_NAME}")
        else:
            self.lbl_take.setText("")
            self.lbl_take_meta.setText("no video open")
            self.setWindowTitle(APP_NAME)
        # sections: state as text
        self.sections["video"].set_state(("2 cameras" if len(self.clips) == 2 else "1 video") if has_v else "no video",
                                         "done" if has_v else "")
        if self.proc is not None:
            self.sections["points"].set_state("computing…", "run")
        elif has_v:
            self.sections["points"].set_state("done" if all_pts else f"{n_pts} of {len(self.clips)}",
                                              "done" if all_pts else "")
        else:
            self.sections["points"].set_state("", "")
        self.sections["skel"].set_state("computing…" if self.sproc is not None else "done" if has_s else "",
                                        "run" if self.sproc is not None else "done" if has_s else "")
        path = self.view3d.path
        if path is None:
            self.sections["path"].set_state("no skeleton", "")
        elif path.dirty:
            self.sections["path"].set_state("edit not saved", "run")
        else:
            saved = self._skel_res is not None and self._orig_files(self._skel_res)[1][".npz"].exists()
            self.sections["path"].set_state("edit saved" if saved else "not edited", "")
        if not HAS_DLC:
            self.sections["train"].set_state("needs DeepLabCut", "")
        else:
            tc = self._train_counts()
            self.sections["train"].set_state(f"{tc['usable']} frames checked" if tc["usable"] else "", "")
        # button texts and keypoint summary
        self.btn_run.setText("Find keypoints again" if all_pts else "Find keypoints")
        self.btn_skel.setText("Recompute skeleton" if has_s else "Solve skeleton")
        if self.proc is None:
            self.lbl_pts_sum.setText(self._points_summary())
        self.lbl_pts_sum.setVisible(self.proc is None and bool(self.lbl_pts_sum.text()))
        for lbl in (self.lbl_status, self.lbl_sub, self.lbl_skel, self.lbl_skel_sub):
            lbl.setVisible(bool(lbl.text()))
        self.box_ma.setVisible(self._ma_path is not None and self.sproc is None)
        if self._ma_path is not None:
            self.lbl_ma.setText(self._ma_path.name)
            self.lbl_ma.setToolTip(str(self._ma_path))
        clip0 = self._skel_clip()
        other = self._skel_other(clip0) if clip0 is not None else None
        pferd_pair = clip0 is not None and other is not None and pferd_files(clip0.path)[1] is not None \
            and pferd_files(other.path)[1] is not None
        self.btn_two_cam.setVisible(mode == "2cam" and len(self.clips) == 2 and not pferd_pair)  # PFERD has its own
        self.list.setVisible(has_v)
        self.contacts.setVisible(has_v and self.btn_hooves.isChecked())
        self.btn_hooves.setEnabled(has_v)
        self.btn_export.setEnabled(has_v and self.proc is None and self.sproc is None)
        if not has_v:
            self.lbl_range.setText("")
        det_on = self.cmb_pose.currentData() not in NO_NET_MODELS + ("sa39",)
        self.cmb_det.setVisible(det_on)
        self._det_lbl.setVisible(det_on)
        self.progress.setVisible(self.proc is not None)
        self.sprogress.setVisible(self.sproc is not None)
        self.tprogress.setVisible(self.tproc is not None)
        fov_on = self.spin_fov.isEnabled()
        self.spin_fov.setVisible(fov_on)
        self._fov_lbl.setVisible(fov_on)
        # one light button — the next step
        if not has_v:
            nxt = self.btn_add
        elif not all_pts and mode != "3d":
            nxt = self.btn_run
        elif not has_s:
            nxt = self.btn_skel
        else:
            nxt = self.btn_export
        for b_ in (self.btn_add, self.btn_run, self.btn_skel, self.btn_export):
            if (b_.property("kind") == "primary") != (b_ is nxt):
                _repolish(b_, kind="primary" if b_ is nxt else "")
        # video and 3D: labels
        model = self.cmb_pose.currentText().split(" (")[0].split(" — ")[0]
        clip = self._skel_clip()
        self.lbl_vid_tag.setText(("keypoints: " + model) if clip is not None and clip.xy is not None else "")
        self.lbl_3d_tag.setText(SKEL_MODE_TEXT.get(mode, "") if has_s else "")
        self.view.main = max(self.list.currentRow(), 0)

    def _refresh_skel_only(self):
        if hasattr(self, "view3d") and self.sproc is None:
            self._load_skeleton_view()
            self._update_strips()
            self._update_steps()

    def _fit_widths(self):
        """Narrow window: the 3D views become a list, the legend is hidden (clipped text is worse than none)."""
        if not hasattr(self, "_view_group"):
            return
        narrow = self.view3d.width() < self._view_tabs_w
        for b in self._view_group.buttons():
            b.setVisible(not narrow)
        self.cmb_view.setVisible(narrow)
        self.lbl_legend.setVisible(self.view.width() > 720)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QtCore.QTimer.singleShot(0, self._fit_widths)

    def showEvent(self, e):
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, self._fit_widths)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(Path(u.toLocalFile()).suffix.lower() in VIDEO_SUFFIXES
                                          for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if Path(u.toLocalFile()).suffix.lower() in VIDEO_SUFFIXES]
        if files and self.proc is None:
            self._add_files(files)

    # ------------------------------------------------------------------ videos
    @staticmethod
    def _ensure_dir(d: Path) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _ensure_out(self) -> Path:
        d = out_dir()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _add_clip(self, path: Path):
        if any(c.path.resolve() == Path(path).resolve() for c in self.clips):
            return
        c = Clip(path)
        c.smooth_on = bool(self.state.get("view_smooth", False))
        c.smooth_thr = self.view.threshold if hasattr(self, "view") else 0.2
        if hasattr(self, "cmb_pose"):
            c.load_points(self.cmb_pose.currentData())
        if not c.ok:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"The video does not open:\n{path}")
            return
        self.clips.append(c)

    def add_videos(self):
        if self.proc is not None:
            return
        start = self.state.get("last_dir", str(Path.home()))
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Horse video", start, f"Video ({VIDEO_EXT})")
        if not files:
            return
        self._add_files(files)

    def _add_files(self, files):
        self.state["last_dir"] = str(Path(files[0]).parent)
        have = {c.path.resolve() for c in self.clips}
        for f in files:
            if len(self.clips) >= MAX_VIDEOS:
                QtWidgets.QMessageBox.information(self, APP_NAME, f"No more than {MAX_VIDEOS} videos for now.")
                break
            if Path(f).resolve() not in have:
                self._add_clip(Path(f))
        self._refresh()

    def rename_video(self):
        """Rename the video file on disk and move its results to the new name."""
        i = self.list.currentRow()
        if not 0 <= i < len(self.clips) or any(p is not None for p in (self.proc, self.sproc, self.tproc)):
            return
        clip = self.clips[i]
        old = clip.path
        text, ok = QtWidgets.QInputDialog.getText(self, APP_NAME, f"New video name (without {old.suffix}):",
                                                  QtWidgets.QLineEdit.EchoMode.Normal, old.stem)
        name = BAD_NAME.sub("_", text).strip().rstrip(".")
        if not ok or not name or name == old.stem:
            return
        new = old.with_name(name + old.suffix)
        if new.exists():
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"The file already exists:\n{new}")
            return
        if self.timer.isActive():
            self.toggle_play()
        clip.close()                                                           # Windows won't let you rename an open file
        try:
            old.rename(new)
        except OSError as ex:
            self.clips[i] = Clip(old)
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Could not rename (is the video open in another program?):\n{ex}")
            self._refresh()
            return
        try:
            moved = rename_results(old, new)
            err = None
        except OSError as ex:
            moved, err = [], ex
        c = Clip(new)
        c.smooth_on, c.smooth_thr = clip.smooth_on, clip.smooth_thr
        c.load_points(self.cmb_pose.currentData())
        self.clips[i] = c
        rng = self.state.get("ranges", {}).pop(str(old), None)
        if rng:
            self.state["ranges"][str(new)] = rng
        self._skel_target = None
        self.log.appendPlainText(f"Renamed: {old.name} → {new.name}"
                                 + (f"; results moved: {len(moved)}" if moved else ""))
        if err is not None:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"The video was renamed, but some results were not moved:\n"
                                                          f"{err}\nFolder: {out_dir()}")
        self._refresh()
        self.list.setCurrentRow(i)

    def remove_video(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.clips):
            self.clips.pop(i).close()
            self._refresh()

    def _refresh(self):
        self.state["videos"] = [str(c.path) for c in self.clips]
        save_state(self.state)
        self._in_refresh = True
        self.list.clear()
        cur = max(self.list.currentRow(), 0) if self.clips else 0
        for k, c in enumerate(self.clips):
            cid = cam_id(c.path)
            title = (f"Camera {cid}" if cid != c.path.stem else c.path.stem) + \
                (" · main" if len(self.clips) > 1 and k == min(cur, len(self.clips) - 1) else "")
            it = QtWidgets.QListWidgetItem(c.path.name)
            it.setData(VideoItemDelegate.TITLE, title)
            it.setData(VideoItemDelegate.FILE, c.path.name)
            it.setData(VideoItemDelegate.DONE, c.xy is not None)
            it.setToolTip(str(c.path) + ("\n2D keypoints computed" if c.xy is not None else "\nno 2D keypoints yet"))
            self.list.addItem(it)
        if self.clips:
            self.list.setCurrentRow(min(cur, len(self.clips) - 1))
        self._in_refresh = False
        self.view.clips = self.clips
        n = max([c.n for c in self.clips] or [1])
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(n - 1, 0))
        self.slider.setValue(min(self.view.index, max(n - 1, 0)))
        self.slider.set_fps(self.clips[0].fps if self.clips else 30.0)
        rng = self.state.get("ranges", {}).get(str(self.clips[0].path)) if self.clips else None
        self.slider.set_in_out(*(rng if rng else (0, max(n - 1, 0))))
        self.slider.blockSignals(False)
        for sp in (self.spin_a, self.spin_b):
            sp.blockSignals(True)
            sp.setRange(0, max(n - 1, 0))
            sp.blockSignals(False)
        self._range_changed(*self.slider.in_out(), save=False)
        self.lbl_info.setText("\n".join(f"{cam_id(c.path)}: {c.info(self.view.threshold)}" for c in self.clips))
        running = self.proc is not None
        trun = self.tproc is not None
        self.btn_run.setEnabled(bool(self.clips) and not running and not (trun and self._tkind == "train"))
        self.btn_stop.setEnabled(running)
        self.btn_add.setEnabled(not running)
        self.btn_remove.setEnabled(not running)
        self.btn_rename.setEnabled(bool(self.clips) and not running and self.sproc is None and not trun)
        self.cmb_det.setEnabled(not running and self.cmb_pose.currentData() in OURS
                                and self.cmb_pose.currentData() not in NO_NET_MODELS)
        # the PFERD detector was trained together with v1, v2 and the fine-tuned one don't have it — the item is for v1 only
        pferd_ok = self.cmb_pose.currentData() == "ours54"
        self.cmb_det.model().item(self.cmb_det.findData("pferd")).setEnabled(pferd_ok)
        if not pferd_ok and self.cmb_det.currentData() == "pferd":
            self.cmb_det.setCurrentIndex(self.cmb_det.findData("superanimal"))
        self.cmb_pose.setEnabled(not running)
        if hasattr(self, "btn_skel"):
            srun = self.sproc is not None
            self.btn_skel.setEnabled(bool(self.clips) and not srun and not running)
            self.btn_skel_stop.setEnabled(srun)
            for w in (self.cmb_skel, self.spin_smooth, self.spin_psmooth):
                w.setEnabled(not srun)
            self.chk_gait.setEnabled(not srun and self.cmb_skel.currentData() == "2d")   # with two cameras the far legs are visible
            self.chk_lock.setEnabled(not srun and self.cmb_skel.currentData() in ("2d", "2cam"))
            self.chk_level.setEnabled(not srun and self.cmb_skel.currentData() in ("2d", "2cam"))
            self.chk_straight.setEnabled(not srun and self.cmb_skel.currentData() in ("2d", "2cam"))
            self.chk_carpus.setEnabled(not srun and self.cmb_skel.currentData() in ("2d", "2cam"))
            self.spin_body.setEnabled(not srun and self.cmb_skel.currentData() in ("2d", "2cam"))
            self.spin_stiff.setEnabled(not srun and self.cmb_skel.currentData() == "2d")
            self.spin_depth.setEnabled(not srun and self.cmb_skel.currentData() == "2d")
            self.chk_dist.setEnabled(not srun and self.cmb_skel.currentData() == "2d")
            clip = self._skel_clip()
            _, cam = pferd_files(clip.path) if clip else (None, None)
            self.spin_fov.setEnabled(not srun and cam is None and self.cmb_skel.currentData() == "2d")
            if not srun:
                self._load_skeleton_view()
            self._update_path_label()
        self._update_train_card()
        self._update_strips()
        self._update_steps()
        self._seek(self.slider.value())

    # ------------------------------------------------------------ video to file
    def export_video(self):
        """mp4: on the left the video with keypoints (one or two, one under another), on the right the 3D skeleton; every frame, frame rate —
        same as the video. 1920×1080; without a skeleton — video only."""
        import cv2
        if not self.clips or self.proc is not None or self.sproc is not None:
            return
        if self.timer.isActive():
            self.toggle_play()
        clips = list(self.clips)
        fps = clips[0].fps
        a, b = self.slider.in_out()
        n = b - a + 1
        has3d = self.view3d.J is not None
        W, H = 1920, 1080
        LW = 1152 if has3d else W
        cell_h = H // len(clips)
        clip = self._skel_clip()
        tag = self.cmb_skel.currentData() if has3d else "points"
        part = "" if self.slider.is_full() else f"_{a}-{b}"
        out = self._ensure_dir(out_dir() / "video") / f"{clip.path.stem}_{tag}{part}_view.mp4"
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            out = out.with_suffix(".avi")
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
        if not writer.isOpened():
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Could not open the file to write the video:\n{out}")
            return
        ovs = []
        for c in clips:
            ov = OverlayView()
            ov.clips = [c]
            ov.threshold, ov.show_bones = self.view.threshold, self.view.show_bones
            ov.resize(LW, cell_h)
            ovs.append(ov)
        v3 = None
        if has3d:
            src = self.view3d
            v3 = Skeleton3DView()
            v3.resize(W - LW, H)
            v3.set_data(src.J0, src.names, src.parents, src.title, frame0=src.frame0)
            if src.path is not None:
                v3.set_path(src.path)
            v3.show_path, v3.edit_path = src.show_path, False
            v3.az, v3.el, v3.dist, v3.fov = src.az, src.el, src.dist, src.fov
            v3.pan, v3.follow = src.pan.copy(), src.follow
            v3.frozen_heading, v3.fixed_target = src.frozen_heading, src.fixed_target
            v3.show_hint, v3.maya_frames = False, True
        dlg = QtWidgets.QProgressDialog("Saving video…", "Cancel", 0, n, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        img = QtGui.QImage(W, H, QtGui.QImage.Format.Format_RGB888)
        done = 0
        try:
            for i in range(n):
                if dlg.wasCanceled():
                    break
                fi = a + i                                                      # video frame
                img.fill(QtGui.QColor("#0E0D0C"))
                p = QtGui.QPainter(img)
                for k, ov in enumerate(ovs):
                    ov.index = fi
                    ov.render(p, QtCore.QPoint(0, k * cell_h))
                if v3 is not None:
                    v3.set_index(fi)
                    v3.render(p, QtCore.QPoint(LW, 0))
                p.end()
                arr = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes())
                arr = arr.reshape(H, img.bytesPerLine())[:, :W * 3].reshape(H, W, 3)
                writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                done = i + 1
                if i % 5 == 0:
                    dlg.setValue(i)
                    QtWidgets.QApplication.processEvents()
        finally:
            writer.release()
            dlg.close()
            self._seek(self.slider.value())
        if done < n:
            try:
                out.unlink()
            except OSError:
                pass
            self.log.appendPlainText("Video: cancelled")
            return
        self.log.appendPlainText(f"Video saved: {out} ({n} frames, {fps:g} fps, {n / fps:.1f} s). "
                                 f"Video frame N = Maya frame N+1: playblast for comparison — from frame {a + 1}.")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setText(f"Video saved:\n{out}\n\n{n} frames, {fps:g} fps ({n / fps:.1f} s).\n"
                    f"To compare with Maya: playblast from frame {a + 1} to {b + 1}, {fps:g} fps.")
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)   # the path can be selected and copied
        b_open = box.addButton("Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is b_open:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(out.parent)))

    # ---------------------------------------------------------------- playback
    def toggle_play(self):
        """Plays the range: from its start if the current frame is outside the range or at the end."""
        if self.timer.isActive():
            self.timer.stop()
            self.btn_play.setIcon(_icon("play.svg"))
            return
        if not self.clips:
            return
        a, b = self.slider.in_out()
        if not a <= self.slider.value() < b:
            self.slider.setValue(a)
        self.timer.start(int(1000 / self.clips[0].fps))
        self.btn_play.setIcon(_icon("pause.svg"))

    def _tick(self):
        if self.slider.value() >= self.slider.in_out()[1]:
            self.toggle_play()
            return
        self.slider.setValue(self.slider.value() + 1)

    def _seek(self, i: int):
        self.view.index = int(i)
        if hasattr(self, "contacts"):
            self.contacts.set_value(int(i))
        if hasattr(self, "view3d"):
            self.view3d.set_index(int(i))
        fps = self.clips[0].fps if self.clips else 30.0
        t = f"{i / fps:.2f}".replace(".", ",")
        self.lbl_frame.setText(
            f"<span style='font-family:Bahnschrift; font-size:19pt; font-weight:600; color:#ECE5D8'>{i}</span>"
            f"<span style='font-family:Bahnschrift; font-size:12pt; color:#8C8478'>&nbsp;/ {self.slider.maximum()}</span>"
            f"<span style='font-family:Cascadia Mono; font-size:9pt; color:#B3AA9C'>&nbsp;&nbsp;&nbsp;{t} s</span>"
            f"<span style='font-family:Cascadia Mono; font-size:9pt; color:#8C8478'>&nbsp;&nbsp;&nbsp;Maya {i + 1}</span>")
        self.view.update()

    # ---------------------------------------------------------------- range
    def _range_changed(self, a: int, b: int, save: bool = True):
        for sp, v in ((self.spin_a, a), (self.spin_b, b)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        fps = self.clips[0].fps if self.clips else 30.0
        n = b - a + 1
        self.lbl_range.setText(f"{n} frames · {n / fps:.1f} s" + ("" if self.slider.is_full() else " (part of the clip)"))
        if save and self.clips:
            self.state.setdefault("ranges", {})[str(self.clips[0].path)] = [a, b]
        self._update_strips()

    def _set_in(self):
        a, b = self.slider.in_out()
        v = self.slider.value()
        self.slider.set_in_out(v, max(v, b))

    def _set_out(self):
        a, b = self.slider.in_out()
        v = self.slider.value()
        self.slider.set_in_out(min(v, a), v)

    def _range_args(self) -> list[str]:
        """--start / --end for scripts (whole clip — without them)."""
        if self.slider.is_full():
            return []
        a, b = self.slider.in_out()
        return ["--start", str(a), "--end", str(b)]

    def _range_text(self) -> str:
        a, b = self.slider.in_out()
        return "whole clip" if self.slider.is_full() else f"frames {a}–{b}"

    def _update_strips(self):
        """Strips under the timeline: where the selected video has 2D keypoints and where the skeleton is computed."""
        if not hasattr(self, "view3d") or not hasattr(self, "contacts"):
            return
        n = self.slider.maximum() + 1
        strips = []
        clip = self._skel_clip()
        self.contacts.set_length(n)
        cpath = contacts_path(self._skel_paths(clip)[0]) if clip is not None else None
        if cpath != self.contacts.path:
            self.contacts.set_file(cpath)
        if clip is not None and clip.done is not None:
            m = np.zeros(n, bool)
            k = min(n, len(clip.done))
            m[:k] = clip.done[:k]
            strips.append(("points", m, QtGui.QColor("#43D9C6")))
        if self.view3d.J0 is not None:
            m = np.zeros(n, bool)
            f0 = self.view3d.frame0
            m[max(f0, 0):max(min(n, f0 + len(self.view3d.J0)), 0)] = True
            strips.append(("skel.", m, QtGui.QColor("#F59E5B")))
        if clip is not None and clip.raw_xy is not None and clip.box is not None and len(hp.POINTS) == clip.raw_xy.shape[1]:
            rep = self._skel_reproj if self.view3d.J0 is not None else None
            score, _ = fd.doubt(clip.raw_xy, clip.raw_conf, clip.box, self._thr_for(clip.model),
                                rep, self.view3d.frame0)
            m = np.zeros(n, bool)
            k = min(n, len(score))
            m[:k] = fd.doubt_mask(score)[:k]
            strips.append(("doubt", m, QtGui.QColor("#FF5C8A")))
        self.slider.set_strips(strips)

    def _contacts_changed(self, what: str = ""):
        if not what:                                                    # minor mouse edits — no log
            return
        k = int(self.contacts.manual.sum())
        self.log.appendPlainText(f"Hoof contacts: {what}, marked {k} hoof-frames ({self.contacts.path.name}) — "
                                 "will take effect on the next \"Solve skeleton\"")

    def _missing_points(self, clip) -> int:
        """How many frames of the range have no computed 2D keypoints for this video."""
        if clip is None or clip.done is None:
            return 0
        a, b = self.slider.in_out()
        d = np.zeros(b + 1, bool)
        k = min(b + 1, len(clip.done))
        d[:k] = clip.done[:k]
        return int((~d[a:b + 1]).sum())

    def _thr_for(self, pose: str) -> float:
        return float(self.state.get("thresholds", {}).get(pose, DEFAULT_THR.get(pose, 0.5)))

    def _pose_changed(self, _i: int):
        pose = self.cmb_pose.currentData()
        self.state["pose"] = pose
        for c in self.clips:
            c.load_points(pose)
        self.thr.blockSignals(True)
        self.thr.setValue(int(round(100 * self._thr_for(pose))))
        self.thr.blockSignals(False)
        self._thr_changed(self.thr.value())
        self._refresh()

    def _thr_changed(self, v: int):
        self.view.threshold = v / 100
        self.lbl_thr.setText(f"{v / 100:.2f}".replace(".", ","))
        if hasattr(self, "cmb_pose"):
            self.state.setdefault("thresholds", {})[self.cmb_pose.currentData()] = v / 100
        if getattr(self, "chk_psmooth", None) is not None and self.chk_psmooth.isChecked():
            for c in self.clips:
                c.apply_smoothing(True, v / 100)
        if hasattr(self, "lbl_info"):
            self.lbl_info.setText("\n".join(f"{cam_id(c.path)}: {c.info(self.view.threshold)}" for c in self.clips))
        self.view.update()

    def _bones_changed(self, on: bool):
        self.view.show_bones = on
        self.view.update()

    def _view_smooth_changed(self, on: bool):
        self.state["view_smooth"] = bool(on)
        for c in self.clips:
            c.apply_smoothing(on, self.view.threshold)
        self.view.update()

    # ------------------------------------------------------------- trajectory
    def _path_show_changed(self, on: bool):
        self.state["path_show"] = bool(on)
        self.view3d.set_show_path(on)
        if not on and self.chk_path_edit.isChecked():
            self.chk_path_edit.setChecked(False)

    def _path_edit_changed(self, on: bool):
        if on and not self.chk_path.isChecked():
            self.chk_path.setChecked(True)
        self.view3d.set_edit_path(on)
        if on:
            self.view3d.setFocus()

    def _path_tol_changed(self, v: int):
        path = self.view3d.path
        if path is not None and path.edited and QtWidgets.QMessageBox.question(
                self, APP_NAME, "The keypoints will be placed again — unsaved keypoint edits will be lost. Continue?") != \
                QtWidgets.QMessageBox.StandardButton.Yes:
            self.spin_tol.blockSignals(True)
            self.spin_tol.setValue(int(self.state.get("path_tol", 3)))
            self.spin_tol.blockSignals(False)
            return
        self.state["path_tol"] = int(v)
        if path is not None:
            path.refit(float(v))
            self.view3d.set_path(path)
            self._update_path_label()

    def _path_smooth_changed(self, v: float):
        path = self.view3d.path
        if path is not None:
            path.set_smooth(v)
            self.view3d._apply_path()
            self._update_path_label()

    def _update_path_label(self):
        path = self.view3d.path
        has = path is not None
        for w in (self.chk_path_edit, self.spin_tol, self.spin_path_smooth, self.btn_path_save, self.btn_path_reset):
            w.setEnabled(has and self.sproc is None)
        if not has:
            self.lbl_path.setText("")
            return
        if abs(self.spin_path_smooth.value() - path.smooth_hz) > 1e-9:
            self.spin_path_smooth.blockSignals(True)
            self.spin_path_smooth.setValue(path.smooth_hz)
            self.spin_path_smooth.blockSignals(False)
        d = np.linalg.norm(path.delta(), axis=1)
        self.lbl_path.setText(f"{len(path.tk)} points · pelvis shift up to {d.max():.0f} cm"
                              + (" · not saved" if path.dirty else ""))

    def _orig_files(self, res: Path):
        base = str(res.with_suffix(""))
        return ({e: Path(base + e) for e in (".npz", ".json", ".ma")},
                {e: Path(base + ".orig" + e) for e in (".npz", ".json", ".ma")})

    def save_path(self):
        path, res = self.view3d.path, self._skel_res
        if path is None or res is None or not res.exists():
            return
        files, orig = self._orig_files(res)
        try:
            if not orig[".npz"].exists():
                for e, f in files.items():
                    if f.exists():
                        shutil.copy2(f, orig[e])
            delta = path.delta()
            d = dict(np.load(files[".npz"], allow_pickle=False))
            d["joints"] = (d["joints"].astype(float) + delta[:, None, :]).astype(np.float32)
            d["path_frames"] = path.tk.astype(np.int32)
            d["path_keys"] = path.pk.astype(np.float32)
            d["path_smooth"] = np.float32(path.smooth_hz)
            tmp = files[".npz"].with_name(files[".npz"].stem + ".tmp.npz")
            np.savez_compressed(tmp, **d)
            os.replace(tmp, files[".npz"])
            if files[".json"].exists():
                import horse_maya_export as hme
                data = json.loads(files[".json"].read_text(encoding="utf-8"))
                rt = np.asarray(data["root_translation"], float) + delta
                data["root_translation"] = np.round(rt, 4).tolist()
                data.setdefault("info", {})["root_path_edited"] = True
                files[".json"].write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                files[".ma"].write_text(hme.skeleton_to_ma(data, files[".ma"].stem), encoding="utf-8", newline="\n")
        except Exception as ex:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"The trajectory was not saved:\n{ex}")
            return
        self.log.appendPlainText(f"Pelvis trajectory saved: {files['.ma'].name} (original — {orig['.ma'].name})")
        self._skel_target = None
        self._load_skeleton_view()

    def reset_path(self):
        res = self._skel_res
        if res is None or self.view3d.path is None:
            return
        files, orig = self._orig_files(res)
        if not orig[".npz"].exists():                                          # never saved — just discard the edits
            self._skel_target = None
            self._load_skeleton_view()
            return
        if QtWidgets.QMessageBox.question(self, APP_NAME, "Restore the pelvis path as the solver computed it?\n"
                                          "Saved and unsaved trajectory edits will be lost.") != \
                QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            for e, f in orig.items():
                if f.exists():
                    shutil.copy2(f, files[e])
        except OSError as ex:
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Could not restore:\n{ex}")
            return
        self.log.appendPlainText(f"Pelvis trajectory: original restored ({files['.ma'].name})")
        self._skel_target = None
        self._load_skeleton_view()

    # ------------------------------------------------------------- log
    def _log_toggled(self, on: bool):
        self.dock_log.setVisible(on)

    def _log_visibility(self, on: bool):
        self.state["log_open"] = bool(on)
        if on:
            self._log_unread = 0
            self.log.moveCursor(QtGui.QTextCursor.MoveOperation.End)
        self.btn_log.blockSignals(True)
        self.btn_log.setChecked(on)
        self.btn_log.blockSignals(False)
        self._log_button_text()

    def _log_new_lines(self):
        if not self.dock_log.isVisible():
            self._log_unread += 1
            self._log_button_text()

    def _log_button_text(self):
        self.btn_log.setText(f"Log ({self._log_unread})" if self._log_unread else "Log")

    def _show_log(self):
        """An error — the log opens by itself."""
        self.dock_log.setVisible(True)
        self.dock_log.raise_()

    def _follow_changed(self, on: bool):
        self.view3d.set_follow(on)

    def _vcam_changed(self, on: bool):
        self.state["show_vcam"] = bool(on)
        self.view3d.set_show_video_camera(on)

    def _skel_mode_changed(self, _i: int):
        self.state["skel_mode"] = self.cmb_skel.currentData()
        self._refresh()

    # ---------------------------------------------------------------- skeleton
    def _skel_clip(self):
        if not self.clips:
            return None
        i = self.list.currentRow() if hasattr(self, "list") else -1
        return self.clips[i] if 0 <= i < len(self.clips) else self.clips[0]

    def _skel_paths(self, clip):
        pose = self.cmb_pose.currentData()
        pts = clip.result(pose) if pose in OURS else None
        mode = self.cmb_skel.currentData()
        res = skeleton_result(pts, clip.path, mode)
        if mode == "2cam" and pts is not None and not (res and res.exists()):
            # computed with a different main camera — show it
            other = self._skel_other(clip)
            if other is not None:
                alt = skeleton_result(other.result(pose), other.path, mode)
                if alt is not None and alt.exists():
                    res = alt
        return pts, res

    def _skel_other(self, clip):
        """Second video for the "two cameras" mode."""
        return next((c for c in self.clips if c is not clip), None)

    def _two_cam_inputs(self, clip):
        """-> (what is wrong, as text, or None; (keypoints, camera, keypoints 2, camera 2))."""
        other = self._skel_other(clip)
        if other is None:
            return "For two cameras add a second video of the same PFERD trial (there is one now).", None
        pose = self.cmb_pose.currentData()
        if pose not in OURS:
            return "The skeleton is built from the 54 keypoints of our network: choose the model \"Ours v2\", \"Fine-tuned\", \"Ours v1\" or \"PFERD markers\".", None
        setup = find_setup(two_cam_dir(), clip.path, other.path)
        if setup is not None:
            cam, cam2, offset = setup["cam"], setup["cam2"], setup["offset"]
        else:
            _, cam = pferd_files(clip.path)
            _, cam2 = pferd_files(other.path)
            offset = 0
            if cam is None or cam2 is None or clip.path.resolve().parent != other.path.resolve().parent:
                return ("These two videos have no calibration. Press \"Two cameras\": it has checkerboard calibration and "
                        "frame offset from claps."), None
        pts, pts2 = clip.result(pose), other.result(pose)
        miss = [c.path.name for c, p in ((clip, pts), (other, pts2)) if not p.exists()]
        if miss:
            return "First compute the 2D keypoints (\"Find keypoints\" on the left) — missing for: " + ", ".join(miss) + ".", None
        return None, (pts, cam, pts2, cam2, offset)

    def open_two_cam(self):
        if self.proc is not None or self.sproc is not None:
            return
        if len(self.clips) != 2:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Add two videos of one take: one from each camera.")
            return
        d = TwoCamDialog(self, self.clips[0].path, self.clips[1].path, self._ensure_dir(two_cam_dir()), SOLVER_PY,
                         TWO_CAM_SETUP)
        d.exec()
        if d.saved:
            self._load_skeleton_view()

    def _load_skeleton_view(self):
        self._ma_path = None if self.view3d.J is None else self._ma_path
        clip = self._skel_clip()
        if clip is None:
            self.view3d.clear("Add a video on the left")
            return
        mode = self.cmb_skel.currentData()
        pts, res = self._skel_paths(clip)
        if mode == "3d" and res is None:
            self.view3d.clear("This video has no 3D mocap (only PFERD videos have it). "
                              "Choose \"One camera\".")
            return
        if mode in ("2d", "2cam") and pts is None:
            self.view3d.clear("The skeleton is built from 54 keypoints: choose the model \"Ours v2\", \"Fine-tuned\", \"Ours v1\" "
                              "or \"PFERD markers\".")
            return
        if mode == "2cam" and not (res and res.exists()):
            why, _ = self._two_cam_inputs(clip)
            if why:
                self.view3d.clear(why)
                self.lbl_skel.setText("Two cameras: not enough data")
                self.lbl_skel_sub.setText("")
                return
        if res is None or not res.exists():
            self.contacts.set_auto(None)
            self.view3d.clear("There is no skeleton for this video yet: \"Solve skeleton\" on the left.")
            self._ma_path = None
            self.lbl_skel.setText("")
            self.lbl_skel_sub.setText("")
            return
        if self._skel_target == (str(res), res.stat().st_mtime) and self.view3d.J is not None:
            return
        try:
            d = np.load(res, allow_pickle=False)
            names = [str(x) for x in d["names"]]
            f0 = int(d["frame0"]) if "frame0" in d.files else 0
            self.view3d.set_data(d["joints"], names, d["parents"],
                                 f"frames {f0}–{f0 + len(d['joints']) - 1}" if f0 else "", frame0=f0)
            self.view3d.set_index(self.slider.value())
            self.contacts.set_file(contacts_path(pts))                     # stance — to the marks of the same video
            self.contacts.set_auto(d["stance"] if "stance" in d.files else None, f0)
            if all(k in d.files for k in ("cam_R", "cam_t", "K")):              # the video camera (not in the 3D mocap)
                self.view3d.set_video_camera(d["cam_R"], d["cam_t"], d["K"])
            else:
                self.view3d.set_video_camera()
            self._skel_target = (str(res), res.stat().st_mtime)
            self._skel_res = res
            self._skel_reproj = d["reproj_px"] if "reproj_px" in d.files and mode == "2d" else None   # doubtful frames
            tk = d["path_frames"] if "path_frames" in d.files else None
            pk = d["path_keys"] if "path_keys" in d.files else None
            self.view3d.set_path(RootPath(np.asarray(d["joints"], float)[:, 0], tk, pk, float(self.spin_tol.value()),
                                          fps=float(d["fps"]) if "fps" in d.files else 30.0,
                                          smooth_hz=float(d["path_smooth"]) if "path_smooth" in d.files else 0.0))
            self._update_path_label()
            ma = res.with_suffix(".ma")
            self.lbl_skel.setText("" if ma.exists() else "Skeleton exists, no .ma scene")
            self._ma_path = ma if ma.exists() else None
            self._update_strips()
            self.lbl_skel_sub.setText("")
        except Exception as ex:  # noqa: BLE001
            self.view3d.clear(f"Could not open the skeleton file: {ex}")

    def start_skeleton(self):
        if self.sproc is not None or self.proc is not None:
            return
        clip = self._skel_clip()
        if clip is None:
            return
        mode = self.cmb_skel.currentData()
        pts, res = self._skel_paths(clip)
        mocap, cam = pferd_files(clip.path)
        args = [str(SOLVER), "--mode", "2d" if mode == "2cam" else mode, "--out", str(self._ensure_dir(skel_dir())),
                "--smooth", f"{self.spin_smooth.value():g}", *self._range_args()]
        if mode in ("2d", "2cam"):
            miss = self._missing_points(clip) + (self._missing_points(self._skel_other(clip)) if mode == "2cam" else 0)
            if miss and QtWidgets.QMessageBox.question(
                    self, APP_NAME, f"{miss} frames in the range have no 2D keypoints (the \"keypoints\" strip under the timeline "
                                    "is empty). The skeleton will stand still there.\nBetter to \"Find keypoints\" first.\n\n"
                                    "Solve the skeleton anyway?") != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        if mode == "2cam":
            why, inp = self._two_cam_inputs(clip)
            if why:
                QtWidgets.QMessageBox.information(self, APP_NAME, why)
                return
            pts, cam, pts2, cam2, offset2 = inp
            args += ["--points", str(pts), "--camera", str(cam), "--points2", str(pts2), "--camera2", str(cam2),
                     "--offset2", str(offset2),
                     "--point-smooth", f"{self.spin_psmooth.value():g}",
                     "--point-threshold", f"{self.view.threshold:g}", "--gait", "0",
                     "--foot-lock", "1" if self.chk_lock.isChecked() else "0",
                     "--hooves-level", "1" if self.chk_level.isChecked() else "0",
                     "--straight-legs", "1" if self.chk_straight.isChecked() else "0",
                     "--carpus-limit", str(CARPUS_LIMIT_DEG if self.chk_carpus.isChecked() else 0),
                     "--body-follow", f"{self.spin_body.value() / 100:g}"]
        elif mode == "2d":
            if pts is None or not pts.exists():
                QtWidgets.QMessageBox.information(
                    self, APP_NAME, "First compute the 2D keypoints of this video with our model (54 keypoints): \"Find keypoints\" on the left.")
                return
            args += ["--points", str(pts), "--point-smooth", f"{self.spin_psmooth.value():g}",
                     "--point-threshold", f"{self.view.threshold:g}", "--fov", f"{self.spin_fov.value():g}",
                     "--gait", "1" if self.chk_gait.isChecked() else "0",
                     "--foot-lock", "1" if self.chk_lock.isChecked() else "0",
                     "--hooves-level", "1" if self.chk_level.isChecked() else "0",
                     "--straight-legs", "1" if self.chk_straight.isChecked() else "0",
                     "--carpus-limit", str(CARPUS_LIMIT_DEG if self.chk_carpus.isChecked() else 0),
                     "--body-follow", f"{self.spin_body.value() / 100:g}",
                     "--stiff", f"{self.spin_stiff.value() / 100:g}",
                     "--depth-smooth", f"{self.spin_depth.value():g}",
                     "--fixed-distance", "1" if self.chk_dist.isChecked() else "0"]
            if cam is not None:
                args += ["--camera", str(cam)]
        if mode in ("2d", "2cam"):
            cpath = contacts_path(pts)
            if cpath is not None and cpath.exists() and self.contacts.has_marks():
                args += ["--contacts", str(cpath)]
        else:
            if mocap is None:
                QtWidgets.QMessageBox.information(self, APP_NAME, "3D mocap exists only for PFERD videos.")
                return
            args += ["--mocap", str(mocap)]
        self.state.update({"skel_smooth": self.spin_smooth.value(), "point_smooth": self.spin_psmooth.value(),
                           "fov": self.spin_fov.value(), "skel_mode": mode, "gait": self.chk_gait.isChecked(),
                           "foot_lock": self.chk_lock.isChecked(), "carpus_limit": self.chk_carpus.isChecked(),
                           "hooves_level": self.chk_level.isChecked(), "straight_legs": self.chk_straight.isChecked(),
                           "body_follow": self.spin_body.value(), "stiff": self.spin_stiff.value(),
                           "depth_smooth": self.spin_depth.value(),
                           "fixed_distance": self.chk_dist.isChecked()})
        env = QtCore.QProcessEnvironment.systemEnvironment()
        # the solver computes small matrices: BLAS threads only get in the way (check: 1 thread 0.076 s/frame, 2 — 0.115)
        for k, val in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1"),
                       ("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
            env.insert(k, val)
        self.sproc = QtCore.QProcess(self)
        self.sproc.setProcessEnvironment(env)
        self.sproc.setWorkingDirectory(str(HORSE_DIR))
        self.sproc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.sproc.readyReadStandardOutput.connect(self._read_sproc)
        self.sproc.finished.connect(self._sproc_finished)
        self.sprogress.setValue(0)
        self.lbl_skel.setText("Solving skeleton…")
        self.lbl_skel_sub.setText(f"{clip.path.name}: {SKEL_MODE_TEXT.get(mode, mode)}")
        self.log.appendPlainText(f"— Skeleton: {clip.path.name} ({mode}, {self._range_text()})")
        self._sbuf = ""
        self._sres_new = skeleton_result(pts, clip.path, mode) if mode != "2cam" else \
            skeleton_result(clip.result(self.cmb_pose.currentData()), clip.path, mode)
        self.sproc.start(str(SOLVER_PY), args)
        self._refresh()

    def stop_skeleton(self):
        if self.sproc is not None:
            self.sproc.kill()

    def _read_sproc(self):
        self._sbuf += bytes(self.sproc.readAllStandardOutput()).decode("utf-8", errors="replace")
        parts = re.split(r"[\r\n]", self._sbuf)
        self._sbuf = parts.pop()
        for line in parts:
            if not line.strip() or NOISE.search(line):
                continue
            if line.startswith("@@progress"):
                _, _k, i, n = line.split()
                self.sprogress.setValue(int(1000 * int(i) / max(int(n), 1)))
                self.lbl_skel_sub.setText(f"frame {i} of {n}")
            elif line.startswith("@@done"):
                pass
            else:
                self.log.appendPlainText(line)

    def _sproc_finished(self, code, _status):
        if self._sbuf:
            self.log.appendPlainText(self._sbuf)
            self._sbuf = ""
        self.sproc = None
        if code == 0:
            self.sprogress.setValue(1000)
            self._skel_target = None
            if self._sres_new is not None:                                     # a new skeleton — old copies are not needed
                for f in self._orig_files(self._sres_new)[1].values():
                    f.unlink(missing_ok=True)
        else:
            self.lbl_skel.setText("Skeleton: stopped or error")
            self.lbl_skel_sub.setText("Details are in the log (\"Log\" button at the top)")
            self._show_log()
        self._refresh()

    # --------------------------------------------------------------------- run
    def start_run(self):
        if self.proc is not None or not self.clips:
            return
        det, pose = self.cmb_det.currentData(), self.cmb_pose.currentData()
        if pose in NO_NET_MODELS:
            not_pferd = [c.path.name for c in self.clips if pferd_files(c.path)[0] is None]
            if not_pferd:
                QtWidgets.QMessageBox.information(
                    self, APP_NAME, "\"PFERD markers\" exist only for videos from a PFERD trial (the KP2D_DATA folder next to it). "
                                    "Missing for: " + ", ".join(not_pferd) + ".\nYour own video needs the network.")
                return
        elif not HAS_DLC:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, f"The DeepLabCut environment is not installed:\n{DLC_PY}\n\nThe network cannot be run now. "
                                "For a PFERD video choose the model \"PFERD markers (no network)\" — the keypoints are taken from "
                                "the trial's 3D mocap, then the skeleton and Maya scene are computed as usual.")
            return
        if pose == "ours54ft" and not ft_model_exists():
            QtWidgets.QMessageBox.information(self, APP_NAME, "There is no fine-tuned network yet: on the left \"Frames\" -> "
                                                              "\"Label…\" -> \"Fine-tune shared network\".")
            return
        if pose == "ours54vid" and not any(ft_model_exists(ol.video_project(c.path)) for c in self.clips):
            QtWidgets.QMessageBox.information(self, APP_NAME, "There is no network for this video yet: on the left \"Frames\" -> "
                                                              "\"Label…\" -> \"For this video\".")
            return
        if self.tproc is not None and self._tkind == "train":
            return
        self.log.clear()
        self.progress.setValue(0)
        self._n_run = len(self.clips)
        self.state["detector"] = det
        if pose in NO_NET_MODELS:
            args = [str(SCRIPTS / "pferd_points.py"), "--out", str(self._ensure_out()), *self._range_args(),
                    *[str(c.path) for c in self.clips]]
        else:
            args = [str(SCRIPTS / "video_2d.py"), "--out", str(self._ensure_out()), "--pose", pose, "--detector", det,
                    *self._range_args(), *[str(c.path) for c in self.clips]]
        self.log.appendPlainText(f"— 2D keypoints ({self.cmb_pose.currentText()}): {self._range_text()}")
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for k, val in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1"),
                       ("HF_HOME", str(ROOT_DIR / "dlc_env" / "hf"))):
            env.insert(k, val)
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(HORSE_DIR))
        self.proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read_proc)
        self.proc.finished.connect(self._proc_finished)
        self.lbl_status.setText("Taking PFERD markers…" if pose in NO_NET_MODELS else "Loading the network…")
        self.lbl_sub.setText("")
        self._buf = ""
        self.proc.start(str(SOLVER_PY if pose in NO_NET_MODELS else DLC_PY), args)
        self._refresh()

    def stop_run(self):
        if self.proc is not None:
            self.proc.kill()

    def _read_proc(self):
        self._buf += bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        parts = re.split(r"[\r\n]", self._buf)
        self._buf = parts.pop()
        for line in parts:
            self._handle_line(line)

    def _handle_line(self, line: str):
        if not line.strip() or NOISE.search(line):
            return
        if line.startswith("@@progress"):
            _, k, i, n = line.split()
            k, i, n = int(k), int(i), max(int(n), 1)
            self.progress.setValue(int(1000 * (k + min(i / n, 1.0)) / max(self._n_run, 1)))
            name = self.clips[k].path.name if k < len(self.clips) else ""
            self.lbl_status.setText(f"Video {k + 1} of {self._n_run}: {name}")
            self.lbl_sub.setText(f"{i} of {n} frames")
            return
        if line.startswith("@@done"):
            k = int(line.split()[1])
            if k < len(self.clips):
                self.clips[k].load_points(self.cmb_pose.currentData())
                self._refresh()
            return
        self.log.appendPlainText(line)

    def _proc_finished(self, code, _status):
        if self._buf:
            self._handle_line(self._buf)
            self._buf = ""
        self.proc = None
        if code == 0:
            self.progress.setValue(1000)
            self.lbl_status.setText("")
            self.lbl_sub.setText("")
        else:
            self.lbl_status.setText("Stopped or error")
            self.lbl_sub.setText("Details are in the log (\"Log\" button) and in horse\\logs\\horse_app_2d.log")
            self._show_log()
        for c in self.clips:
            c.load_points(self.cmb_pose.currentData())
        self._refresh()

    # -------------------------------------------------------------- fine-tuning
    @staticmethod
    def _train_counts() -> dict:
        """Checked frames of all videos — the same way finetune.py takes them (ol.trainable)."""
        r = {"usable": 0, "videos": 0, "empty": 0, "has_val": False}
        for f in ol.all_folders(training_dir()):
            data = ol.load(f)
            n = len(ol.trainable(data))
            r["usable"] += n
            r["videos"] += n > 0
            r["empty"] += ol.counts(data)[0] - n
            r["has_val"] |= n >= ol.VAL_EVERY
        return r

    @staticmethod
    def _train_missing(tc: dict) -> str:
        """What is missing for fine-tuning (empty — nothing is missing)."""
        if tc["usable"] < MIN_TRAIN_FRAMES:
            return f"at least {MIN_TRAIN_FRAMES} are needed for training"
        if not tc["has_val"]:
            return f"need a video with ≥ {ol.VAL_EVERY} checked frames: the before/after measurement uses them"
        return ""

    def _update_train_card(self):
        if not hasattr(self, "btn_train"):
            return
        trun = self.tproc is not None
        clip = self._skel_clip()
        d = ol.load(ol.folder_for(training_dir(), clip.path)) if clip else None
        tc = self._train_counts()
        missing = self._train_missing(tc)
        self.btn_frames.setEnabled(clip is not None and not trun)
        self.btn_label.setEnabled(d is not None and not trun)
        self.btn_train.setEnabled(not trun and self.proc is None and not missing)
        vd = len(ol.trainable(d)) if d else 0
        self.btn_train_vid.setEnabled(not trun and self.proc is None and vd >= MIN_TRAIN_FRAMES and vd >= ol.VAL_EVERY)
        self.btn_train_stop.setEnabled(trun)
        self.spin_nframes.setEnabled(not trun)
        self.spin_epochs.setEnabled(not trun)
        lines = []
        if clip is not None:
            dn, n = ol.counts(d)
            lines.append(f"{clip.path.name}: " + (f"checked {dn} of {n} frames" if n else "no frames to label"))
        lines.append(f"Total checked: {tc['usable']} frames" + (f" on {tc['videos']} videos" if tc["videos"] else "")
                     + (f" ({missing})" if missing else ""))
        if tc["empty"]:
            lines.append(f"Another {tc['empty']} checked without a single visible keypoint — not used in training")
        self.lbl_labels.setText("\n".join(lines))

    def _start_tproc(self, kind: str, args: list[str]):
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for k, val in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1"),
                       ("HF_HOME", str(ROOT_DIR / "dlc_env" / "hf"))):
            env.insert(k, val)
        self.tproc = QtCore.QProcess(self)
        self.tproc.setProcessEnvironment(env)
        self.tproc.setWorkingDirectory(str(HORSE_DIR))
        self.tproc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.tproc.readyReadStandardOutput.connect(self._read_tproc)
        self.tproc.finished.connect(self._tproc_finished)
        self._tkind, self._tbuf, self._tresult, self._tfolder = kind, "", "", None
        self.tprogress.setValue(0)
        self.tproc.start(str(DLC_PY if kind == "train" else SOLVER_PY), args)
        self._refresh()

    def pick_frames(self):
        clip = self._skel_clip()
        if clip is None or self.tproc is not None:
            return
        pose = self.cmb_pose.currentData()
        pts = clip.result(pose) if pose in OURS else None
        if pts is None or not pts.exists():
            alt = clip.result("ours54v2")
            pts = alt if alt.exists() else None
        if pts is None and QtWidgets.QMessageBox.question(
                self, APP_NAME, f"Video {clip.path.name} has no 2D keypoints from our network yet: frames will be chosen by appearance only,\n"
                                "without hints — all keypoints must be placed by hand. Better to \"Find keypoints\" first.\n\n"
                                "Select frames without hints?") != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        used = pose if pts is not None and pts == clip.result(pose) else "ours54v2"
        thr = self._thr_for(used)
        self.state["label_n"] = self.spin_nframes.value()
        args = [str(SCRIPTS / "label_frames.py"), "--video", str(clip.path), "--training", str(training_dir()),
                "--n", str(self.spin_nframes.value()), "--thr", f"{thr:g}", "--model", used if pts else "",
                *self._range_args()]
        if pts is not None:
            args += ["--points", str(pts)]
            sk = skeleton_result(pts, clip.path, "2d")             # where the skeleton doesn't fit — doubtful frames
            if sk is not None and sk.exists():
                args += ["--skeleton", str(sk)]
        self.lbl_train.setText(f"Selecting frames: {clip.path.name}…")
        self.log.appendPlainText(f"— Frames to label: {clip.path.name} ({self._range_text()})")
        self._start_tproc("frames", args)

    def open_labels(self, folder: Path | None = None):
        clip = self._skel_clip()
        if folder is None:
            if clip is None:
                return
            folder = ol.folder_for(training_dir(), clip.path)
        if ol.load(folder) is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "There are no frames for this video yet: \"Frames\" first.")
            return
        if self.timer.isActive():
            self.toggle_play()
        from label_tool import LabelDialog
        dlg = LabelDialog(folder, training_dir(), self)
        getattr(dlg, "exec", None)()
        self._update_train_card()

    def start_train(self, video: bool = False):
        if self.tproc is not None or self.proc is not None:
            return
        if not HAS_DLC:
            QtWidgets.QMessageBox.information(self, APP_NAME, f"Fine-tuning needs the DeepLabCut environment and a GPU:\n"
                                                              f"{DLC_PY}\nIt is not available now.")
            return
        extra = []
        if video:
            clip = self._skel_clip()
            if clip is None:
                return
            n = len(ol.trainable(ol.load(ol.folder_for(training_dir(), clip.path))))
            if n < max(MIN_TRAIN_FRAMES, ol.VAL_EVERY):
                QtWidgets.QMessageBox.information(self, APP_NAME, f"{clip.path.name} has {n} checked frames with visible "
                                                                  f"keypoints: need ≥ {MIN_TRAIN_FRAMES} (better 30–50).")
                return
            what = f"the per-video network for {clip.path.name} on its {n} checked frames"
            extra = ["--video", str(clip.path)]
        else:
            tc = self._train_counts()
            done_all, videos = tc["usable"], tc["videos"]
            missing = self._train_missing(tc)
            if missing:
                QtWidgets.QMessageBox.information(self, APP_NAME, f"{done_all} checked frames with visible keypoints: "
                                                                  f"{missing} (better 50–100 per video).")
                return
            what = f"the shared network on {done_all} checked frames ({videos} videos)"
        self._train_video = video
        if QtWidgets.QMessageBox.question(
                self, APP_NAME, f"Fine-tune {what}, {self.spin_epochs.value()} epochs?\n\nThe GPU will be busy for the whole "
                                "training; the remaining time shows after the first epoch. The previous fine-tuning is not deleted.") != \
                QtWidgets.QMessageBox.StandardButton.Yes:
            return
        if self.timer.isActive():
            self.toggle_play()
        self.state["train_epochs"] = self.spin_epochs.value()
        save_state(self.state)
        self.log.clear()
        self.log.appendPlainText("— Fine-tuning")
        self.lbl_train.setText("Starting fine-tuning…")
        self._start_tproc("train", [str(SCRIPTS / "finetune.py"), "--epochs", str(self.spin_epochs.value()), *extra])

    def stop_train(self):
        if self.tproc is not None:
            self.tproc.kill()

    def _read_tproc(self):
        self._tbuf += bytes(self.tproc.readAllStandardOutput()).decode("utf-8", errors="replace")
        parts = re.split(r"[\r\n]", self._tbuf)
        self._tbuf = parts.pop()
        for line in parts:
            self._handle_tline(line)

    def _handle_tline(self, line: str):
        if not line.strip() or NOISE.search(line):
            return
        if line.startswith("@@progress"):
            p = line.split()
            try:
                if self._tkind == "frames":                  # two passes over the video
                    frac = (int(p[1]) - 1 + int(p[2]) / max(int(p[3]), 1)) / 2
                else:
                    frac = int(p[1]) / max(int(p[2]), 1)
                self.tprogress.setValue(int(1000 * min(max(frac, 0.0), 1.0)))
            except (IndexError, ValueError):
                pass
            return
        if line.startswith("@@stage "):
            self.lbl_train.setText(line[8:])
            return
        if line.startswith("@@result "):
            self._tresult = line[9:]
            return
        if line.startswith("@@done "):
            self._tfolder = Path(line[7:].strip())
            return
        self.log.appendPlainText(line)

    def _tproc_finished(self, code, _status):
        if self._tbuf:
            self._handle_tline(self._tbuf)
            self._tbuf = ""
        kind, self.tproc = self._tkind, None
        if code == 0:
            self.tprogress.setValue(1000)
            if kind == "frames":
                self.lbl_train.setText("Frames are ready — opening the labeling window")
                self._refresh()
                if self._tfolder is not None:
                    self.open_labels(self._tfolder)
                return
            self.lbl_train.setText("Done: " + (self._tresult or "network fine-tuned"))
            vid = getattr(self, "_train_video", False)
            i = self.cmb_pose.findData("ours54vid" if vid else "ours54ft")
            if i >= 0:
                self.cmb_pose.setCurrentIndex(i)
            self.lbl_status.setText("The network for this video is ready" if vid else "The fine-tuned network is ready")
            self.lbl_sub.setText("Press \"Find keypoints\" — keypoints from the fine-tuned network")
        else:
            self.lbl_train.setText("Stopped or error — details in the log (\"Log\" button) and in horse_v2\\logs")
            self._show_log()
        self._refresh()

    def closeEvent(self, e):
        if self.tproc is not None:
            if QtWidgets.QMessageBox.question(self, APP_NAME, "Fine-tuning (or frame selection) is running. Stop and close?") != \
                    QtWidgets.QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.tproc.kill()
            self.tproc.waitForFinished(5000)
        if self.sproc is not None:
            self.sproc.kill()
            self.sproc.waitForFinished(3000)
        if self.proc is not None:
            if QtWidgets.QMessageBox.question(self, APP_NAME, "A computation is running. Stop and close?") != \
                    QtWidgets.QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.proc.kill()
            self.proc.waitForFinished(3000)
        save_state(self.state)
        for c in self.clips:
            c.close()
        super().closeEvent(e)


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HRStracker.App")
        except Exception:  # noqa: BLE001
            pass
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_AUTHOR)
    icon = APP_DIR / "assets" / "icon_horse.svg"       # HRStracker icon: horse
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))
    qss = APP_DIR / "style.qss"                        # HRStracker style (its own since 12.11.2026, not from the MoCap Studio folder)
    if qss.exists():
        app.setStyleSheet(qss.read_text(encoding="utf-8").replace("%ASSETS%", (APP_DIR / "assets").as_posix()))
    w = MainWindow()
    scr = QtGui.QGuiApplication.primaryScreen().availableGeometry()
    if scr.width() < 1500 or scr.height() < 900:          # small screen — straight to fullscreen
        w.showMaximized()
    else:
        w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
