"""v2 training (decisions of 14.10). Hooked in from train_dlc.py --v2. DeepLabCut files are not modified:
the substitution is done only inside the running process, as in dlc_speed.py.

What changes compared to the first training:
1. Points hidden by the body (far side of the torso) are learned as "not visible": the network learns to give them
   low confidence. In the first training such points were empty, DeepLabCut skipped them,
   and the network placed, e.g., the far knee of the front legs with confidence 0.9.
   How it works: in the labels a hidden point has its real coordinates, and the list of hidden
   points of each image is in hidden_points.json. When the labels are loaded they get
   visibility 0 and the "background" weight (background_weight) = 1 — an empty heatmap is learned for them.
2. Points without data (no marker, not labeled in Horse-30) get visibility -1 — they are not learned
   at all, neither as "present" nor as "absent".
3. Light and color distortions (brightness, contrast, hue, gamma, sometimes grayscale). Mirroring with left/right
   swap and random shift/scale of the box are set by the usual DeepLabCut settings
   (train_dlc.py --v2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DONE = {}


def _key(path: str) -> str:
    """'…\\labeled-data\\<folder>\\img00010.jpg' -> 'labeled-data/<folder>/img00010.jpg'."""
    parts = Path(str(path).replace("\\", "/")).parts
    if "labeled-data" in parts:
        parts = parts[parts.index("labeled-data"):]
    return "/".join(parts[-3:])


def apply_visibility(hidden_json: Path) -> int:
    """Hidden points -> visibility 0, points without data -> -1. Returns the number of images with hidden points."""
    from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader

    table = {_key(k): set(v) for k, v in json.loads(Path(hidden_json).read_text(encoding="utf-8")).items()}
    if "remove_nans" in _DONE:
        _DONE["table"].clear()
        _DONE["table"].update(table)
        return len(table)
    _DONE["table"] = table

    def _remove_nans(coco_dict: dict) -> dict:
        names = {im.get("id"): _key(im.get("file_name", "")) for im in coco_dict.get("images", [])}
        for ann in coco_dict.get("annotations", []):
            kps = ann.get("keypoints")
            if kps is None:
                continue
            hidden = _DONE["table"].get(names.get(ann.get("image_id")), ())
            for j, kp in enumerate(kps):
                if any(isinstance(v, float) and np.isnan(v) for v in kp[:2]):
                    kp[0], kp[1], kp[2] = 0.0, 0.0, -1.0       # no data — do not learn
                elif j in hidden:
                    kp[2] = 0.0                                 # hidden by the body — learn "not visible"
        return coco_dict

    _DONE["remove_nans"] = DLCLoader._remove_nans
    DLCLoader._remove_nans = staticmethod(_remove_nans)
    return len(table)


def color_transforms():
    import albumentations as A
    return [
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=30, val_shift_limit=20, p=0.4),
        A.RandomGamma(gamma_limit=(70, 140), p=0.3),
        A.ToGray(p=0.1),
    ]


def apply_color_aug() -> None:
    """Adds light and color distortions to the training transforms (before normalization)."""
    if "build_transforms" in _DONE:
        return
    import albumentations as A
    from deeplabcut.pose_estimation_pytorch.apis import training as dlc_training

    orig = dlc_training.build_transforms
    _DONE["build_transforms"] = orig

    def build_transforms(aug: dict):
        tr = orig(aug)
        if not aug or aug.get("affine") is None:           # validation and inference — without distortions
            return tr
        ts = list(tr.transforms)
        at = next((i for i, t in enumerate(ts) if isinstance(t, A.Normalize)), len(ts))
        return A.Compose(ts[:at] + color_transforms() + ts[at:],
                         keypoint_params=A.KeypointParams("xy", remove_invisible=False, label_fields=["class_labels"]),
                         bbox_params=A.BboxParams(format="coco", label_fields=["bbox_labels"]))

    dlc_training.build_transforms = build_transforms


def config_updates(points: list[str], pairs: list[tuple[str, str]]) -> dict:
    """DeepLabCut settings for v2 (dotted keys, as in pytorch_cfg_updates)."""
    sym = [[points.index(a), points.index(b)] for a, b in pairs]
    return {
        "model.heads.bodypart.target_generator.background_weight": 1.0,
        "data.train.hflip": {"p": 0.5, "symmetries": sym},
        "data.train.random_bbox_transform": {"shift_factor": 0.1, "shift_prob": 0.5,
                                             "scale_factor": [0.8, 1.3], "scale_prob": 0.7, "p": 1.0},
    }
