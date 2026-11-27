"""Own frame labels for network fine-tuning (HRStracker): location, file format, keypoint names.

Label folder of one video: <data_root>\\horse_mocap_v2\\training\\frames\\<video name>_<path tag>\\
  imgNNNNN.jpg - frames (NNNNN is the video frame number from 0, as in the 2D keypoints file);
  labels.json  - labels:
    video, size [width, height], fps, points (54 names), model and snapshot (which network placed the hints),
    frames: [{frame, file, status, state, xy, pred, conf}], where
      status - todo (not checked), done (checked, used for training), skip (skipped: not trained on);
      state  - a string of 54 letters: v - keypoint is visible and placed correctly, h - hidden by the body
               (the network learns "not visible"), u - unknown (the keypoint is not trained on at all);
      xy     - where the keypoint is placed ([x, y] or null), pred / conf - the network's hint and its confidence.
Written by: label_frames.py (frames and hints), the labeling window (app\\label_tool.py). Read by: finetune.py.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import horse_points as hp

FRAMES_DIR = "frames"
STATUS = ("todo", "done", "skip")
VAL_EVERY = 5          # for videos with >= this many checked frames, every VAL_EVERY-th one is held out for evaluation (finetune.py)

_CENTER_NAMES = {
    "C_Poll_1": "Poll", "C_Forehead_2": "Forehead",
    "C_Back_1_10": "Back 1 (nearer the neck)", "C_Back_2_11": "Back 2", "C_Back_3_12": "Back 3",
    "C_Back_4_13": "Back 4", "C_Back_5_14": "Back 5", "C_Back_6_15": "Back 6 (nearer the tail)",
    "C_Tail_1_16": "Tail 1 (tail base)", "C_Tail_2_17": "Tail 2", "C_Tail_3_18": "Tail 3",
    "C_Chestpoint_19": "Chest point",
}
_SIDED_NAMES = {
    "Temple_3": "temple", "Cheek_4": "cheek", "Jaw_5": "jaw", "Chin_6": "chin",
    "Neck_1_7": "neck 1 (near the head)", "Neck_2_8": "neck 2", "Neck_3_9": "neck 3 (near the shoulder)",
    "ShoulderBlade_20": "shoulder blade", "ShoulderJoint_21": "shoulder joint", "ElbowJoint_22": "elbow",
    "CarpalJoint_23": "carpus (front \"knee\")", "FetlockJoint_24": "front fetlock",
    "Hoof_Back_72": "front heel (back of the hoof)",
    "Pelvis_1_25": "pelvis 1", "Pelvis_2_26": "pelvis 2", "HipJoint_27": "hip joint",
    "StifleJoint_28": "stifle (hind leg)", "PointOfHock_29": "point of hock",
    "HockJoint_30": "hock", "FetlockJoint_31": "hind fetlock",
    "Hoof_Back_75": "hind heel (back of the hoof)",
}


def display_name(point: str) -> str:
    if point in _CENTER_NAMES:
        return _CENTER_NAMES[point]
    for base, text in _SIDED_NAMES.items():
        if point.endswith(base):
            return ("L " if hp.SIDE[point] == "L" else "R ") + text
    return point


def video_tag(video: Path) -> str:
    """Same path tag as the 2D keypoints file (video_2d.result_path)."""
    return hashlib.md5(str(Path(video).resolve()).lower().encode("utf-8")).hexdigest()[:6]


def video_project(video: Path) -> str:
    """DeepLabCut project of the "for this video" network (finetune.py --video): built from the video path tag, ASCII and short."""
    return f"horse54vid_{video_tag(video)}"


def folder_for(training_dir: Path, video: Path) -> Path:
    return Path(training_dir) / FRAMES_DIR / f"{Path(video).stem}_{video_tag(video)}"


def load(folder: Path) -> dict | None:
    try:
        return json.loads((Path(folder) / "labels.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save(folder: Path, data: dict) -> None:
    """Write via a temporary file: if the window closes mid-write, the old labels stay intact."""
    folder = Path(folder)
    tmp = folder / "labels.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / "labels.json")


def counts(data: dict | None) -> tuple[int, int]:
    """(checked, total frames) - skipped frames are not counted in the total."""
    if not data:
        return 0, 0
    fr = [f for f in data.get("frames", []) if f.get("status") != "skip"]
    return sum(f.get("status") == "done" for f in fr), len(fr)


def trainable(data: dict | None) -> list[dict]:
    """Frames used for fine-tuning: checked and with at least one "visible" keypoint (a frame of only
    "hidden" / "unknown" keypoints has nothing to learn from). The window counts with the same rule as finetune.py."""
    if not data:
        return []
    return [f for f in data.get("frames", []) if f.get("status") == "done" and "v" in f.get("state", "")]


def all_folders(training_dir: Path) -> list[Path]:
    root = Path(training_dir) / FRAMES_DIR
    return sorted(p for p in root.glob("*") if (p / "labels.json").exists()) if root.is_dir() else []
