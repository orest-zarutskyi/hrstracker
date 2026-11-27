"""HRStracker / fine-tuning, step 2: fine-tune the keypoint network on your own labels and measure before/after.

    python finetune.py [--epochs 12] [--batch 16] [--workers 8] [--replay 3000] [--lr 5e-5] [--eval-only]
    python finetune.py --video <video> ...   — for one video: its own model horse54vid_<video label>

Two modes. Shared network (horse54ft, "Fine-tuned") — trained on the checked frames of all videos, accumulates and helps later
videos. For this video (horse54vid_<label>, "For this video") — only on the frames of this video (like fine-tuning for an actor in
human mocap): best for this horse and this shot, leaves other videos and the shared network alone. Both start from the v2 weights.

1. Own frames — checked in the labeling window (training\\frames\\*\\labels.json, status "checked").
   From each video with >= 5 checked frames, every 5th frame (by time) is held out for measurement
   and is not used for training. The rest are repeated so that own images make up ~30 % of training (up to 20 times).
   "visible" -> the point is learned, "hidden" -> learned as "not visible", "unknown" -> not learned.
2. So that the network does not forget the old data: --replay random v2 training images (PFERD + Horse-30) and 200 v2
   validation images. Images are not copied — hard links (no disk space used). Taken from the full v2
   project, or, if it is absent (portable folder), from the horse54v2_replay pack (make_replay_pack.py, 3200 images, ~1 GB).
3. DeepLabCut project <data_root>\\dlc\\horse54ft. The previous training is not deleted — it is moved to
   horse54ft\\_old_<date_time> (the folder can be deleted manually if not needed).
4. Start — v2 network weights (best snapshot of horse54v2, weights only: epoch count and learning rate start from scratch).
   Learning rate --lr, 1e-5 after 70 % of epochs, 1e-6 after 90 %. Same tricks as in v2 (dlc_v2.py): hidden
   points "not visible", light and color, mirroring with left/right swap, bounding-box shift and scale. The detector is not trained.
   Validation every 2 epochs on held-out own frames; the window takes the best snapshot by it (the "Fine-tuned" model).
5. Measurement: the v2 network and the new one on held-out own frames and on 200 v2 validation images.
   Error — median distance to the labeled point, px (over visible points);
   hit — share of visible points found (confidence >= 0.2) closer than 5 % of the horse size;
   hidden — share of "hidden" points where the network confidence is below 0.2 (i.e. correctly "does not see").
   Own frames are labeled from v2 network hints: an accepted hint is v2's own answer, with an error of ~2 px there
   "for free" (02.11, 239034: 88 % of points accepted, v2 1.9 px, fine-tuned 6.7 px — the difference is less than a heatmap
   cell, ~20 px on 4K). So what matters is the corrected points (moved from the hint further than FIXED_PX): they show
   whether the network learned (there: v2 30 px, fine-tuned 20 px).
   The horse box is found by the SuperAnimal detector; of its boxes, the one containing more labeled points is taken.

Writes: <data_root>\\dlc\\horse54ft\\ (project, init_weights.pt, training), training\\finetune_report.json.
Lines for the window: "@@stage <text>", "@@progress <step> <total>", "@@result <text>".
Log: horse_v2\\logs\\horse_app_train.log, detailed DeepLabCut log — train.txt in the training folder.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
import own_labels as ol  # noqa: E402
from common import data_root, start_log  # noqa: E402

PROJECT = "horse54ft"
BASE_PROJECT = "horse54v2"
REPLAY_PACK = "horse54v2_replay"
# 02.11: frames 239034 are 4K: decoding the images took 2/3 of a step (0.5–2 s wait at 0.25 s per step). The network
# takes the horse at 256×256 anyway, so own frames are downscaled once before training to OWN_MAX_SIDE on the long side
# (points in the same scale; measurement in pixels of the original frame).
OWN_MAX_SIDE = 1920
# 02.11: every retraining moved the whole previous network to _old_<date> (~340 MB: 3 snapshots), plus the starting
# weights — over a morning the shared network grew to 2.8 GB. After training what remains: the best snapshot (the window uses it) and
# KEEP_OLD previous trainings, also with only the best snapshot (rollback). Training frames (labeled-data) stay — own
# downscaled frames weigh little, v2 images there are hard links to the pack.
KEEP_OLD = 1
SCORER = "pferd"
OUT_NAME = "horse_mocap_v2"
VAL_EVERY = ol.VAL_EVERY
OWN_SHARE = 0.3
MAX_REPEAT = 20
REPLAY_VAL = 200
THR = 0.2
PCK = 0.05
FIXED_PX = 3.0               # point moved from the network hint further than this — corrected by a human
# 02.11: without v2 images (no prep_report.json) own 41 frames gave 3 steps per epoch — 36 steps for the whole training,
# and on its own training frames the corrected points went 33 -> 18 px (undertrained). Own frames are repeated so that steps
# are at least MIN_STEPS. The best snapshot used to be chosen by mAP (always 100 on own frames) — epoch 2 was taken; now
# by validation rmse.
MIN_STEPS = 300
# 02.11: the far side of head, neck and body in the 239034 labels stayed "unknown" almost everywhere (L_Pelvis_1: hidden 9,
# unknown 41 of 51 frames) — "unknown" is not learned, and the fine-tuned network started to "see" the far temple and pelvis (hidden:
# "does not see" 100 % -> 81 %). The labeling rule is the same as for the button "Other '?' -> hidden": if one side is visible
# (FAR_NEAR_V of its points "visible"), and the other barely (no more than FAR_FAR_V), "unknown" on the head, neck and body
# of the far side is learned as "hidden". Training only — labels.json is not changed.
UPPER = ("head", "neck", "body")
FAR_NEAR_V = 0.7
FAR_FAR_V = 0.3


def training_dir() -> Path:
    return data_root() / OUT_NAME / "training"


def stage(text: str) -> None:
    print(f"@@stage {text}", flush=True)
    print(text, flush=True)


# ------------------------------------------------------------ own frames ---

def far_side_hidden(state: str) -> str:
    """"unknown" on the far side (head, neck, body) -> "hidden" if the near side is clear (see FAR_NEAR_V)."""
    up = {side: [j for j, n in enumerate(hp.POINTS) if hp.SIDE[n] == side and hp.REGION[n] in UPPER]
          for side in ("L", "R")}
    share = {side: sum(state[j] == "v" for j in js) / len(js) for side, js in up.items()}
    near = max(share, key=share.get)
    far = "L" if near == "R" else "R"
    if share[near] < FAR_NEAR_V or share[far] > FAR_FAR_V:
        return state
    st = list(state)
    for j in up[far]:
        if st[j] == "u":
            st[j] = "h"
    return "".join(st)


def frame_labels(f: dict) -> tuple[np.ndarray, list[int]]:
    """Labeling frame -> xy (54, 2) (NaN — "unknown"), indices of hidden points.
    A hidden point needs a coordinate (otherwise DeepLabCut would drop it): where the human saw it, but not beyond
    the box of visible points, or the middle of the visible points."""
    st, src = far_side_hidden(f["state"]), f.get("xy") or [None] * len(hp.POINTS)
    xy = np.full((len(hp.POINTS), 2), np.nan)
    vis = [j for j, s in enumerate(st) if s == "v" and src[j] is not None]
    for j in vis:
        xy[j] = src[j]
    hidden = []
    if vis:
        V = xy[vis]
        lo, hi, c = V.min(0), V.max(0), V.mean(0)
        for j, s in enumerate(st):
            if s == "h":
                xy[j] = np.clip(src[j], lo, hi) if src[j] is not None else c
                hidden.append(j)
    return xy, hidden


def collect_own(only: Path | None = None) -> list[dict]:
    """only — folder of the frames of one video ("for this video" mode)."""
    vids = []
    for folder in ol.all_folders(training_dir()):
        if only is not None and folder.resolve() != Path(only).resolve():
            continue
        d = ol.load(folder)
        if not d:
            continue
        done = sorted(ol.trainable(d), key=lambda f: f["frame"])
        if not done:
            continue
        val = [f for i, f in enumerate(done) if len(done) >= VAL_EVERY and i % VAL_EVERY == VAL_EVERY // 2]
        vids.append({"folder": folder, "data": d, "train": [f for f in done if f not in val], "val": val})
    return vids


def safe_stem(folder: Path) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", folder.name).strip("_")
    return s[-40:] or "video"


def link_or_copy(src: Path, dst: Path) -> None:
    from prep_v2 import link_or_copy as _l
    _l(src, dst)


def write_small(src: Path, dst: Path, k: float) -> None:
    """Frame into the project: k < 1 — downscaled copy, otherwise a hard link."""
    import cv2
    from label_frames import imread
    if k >= 1.0:
        link_or_copy(src, dst)
        return
    img = imread(src)
    img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    dst.unlink(missing_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))


def write_own(proj: Path, vids: list[dict], repeat: int) -> tuple[list[dict], dict]:
    from prep_v2 import write_collected
    items, hidden = [], {}
    for v in vids:
        base = safe_stem(v["folder"])
        w, h = v["data"].get("size", [0, 0])
        for split, frames, rep in (("train", v["train"], repeat), ("val", v["val"], 1)):
            if not frames:
                continue
            stem = f"own_{base}" if split == "train" else f"ownval_{base}"
            dst = proj / "labeled-data" / stem
            dst.mkdir(parents=True, exist_ok=True)
            names, xys = [], []
            k = min(1.0, OWN_MAX_SIDE / max(w, h, 1))
            for f in frames:
                xy, hid = frame_labels(f)
                xy = xy * k
                first = None
                for r in range(rep):
                    n = f"img{int(f['frame']):05d}" + (f"_r{r}" if r else "") + ".jpg"
                    if first is None:
                        write_small(v["folder"] / f["file"], dst / n, k)
                        first = dst / n
                    else:
                        link_or_copy(first, dst / n)
                    names.append(n)
                    xys.append(xy)
                    if hid:
                        hidden[f"labeled-data/{stem}/{n}"] = hid
            write_collected(dst, stem, names, np.stack(xys))
            # DeepLabCut finds the frames folder by the "video" name from config.yaml — hence the conditional path
            items.append({"subject": "own", "trial": v["folder"].name, "cam": "", "video": str(proj / "videos" / f"{stem}.mp4"),
                          "source_video": v["data"].get("video", ""),
                          "stem": stem, "split": split, "width": round(w * k), "height": round(h * k), "n": len(names),
                          "source": "own", "frames": len(frames), "repeat": rep, "scale": k})
    return items, hidden


# ----------------------------------------------------- memory of the old ---

def write_replay(proj: Path, n_train: int, n_val: int, rng) -> tuple[list[dict], dict]:
    """Random v2 training and validation images (PFERD + Horse-30) -> project labeled-data (links)."""
    import pandas as pd
    from prep_v2 import write_collected
    base = data_root() / "dlc" / BASE_PROJECT
    if not (base / "prep_report.json").exists():
        base = data_root() / "dlc" / REPLAY_PACK
    rep_path = base / "prep_report.json"
    if not rep_path.exists():
        print(f"WARNING: no v2 images ({BASE_PROJECT} or {REPLAY_PACK}: prep_report.json) — training on own "
              "frames only, the network may forget the old data", flush=True)
        return [], {}
    print(f"Memory of the old: v2 images from {base.name}", flush=True)
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    hid_all = json.loads((base / "hidden_points.json").read_text(encoding="utf-8"))
    items, hidden = [], {}
    for split, want in (("train", n_train), ("val", n_val)):
        its = [it for it in rep["items"] if it["split"] == split and it.get("n")]
        sizes = np.array([it["n"] for it in its], int)
        total = int(sizes.sum())
        if total == 0 or want <= 0:
            continue
        pick = np.sort(rng.choice(total, size=min(want, total), replace=False))
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        for k, it in enumerate(its):
            rows = pick[(pick >= starts[k]) & (pick < starts[k] + sizes[k])] - starts[k]
            if len(rows) == 0:
                continue
            src = base / "labeled-data" / it["stem"]
            df = pd.read_hdf(src / f"CollectedData_{SCORER}.h5")
            sub = df.iloc[rows]
            names = [ix[2] for ix in sub.index]
            dst = proj / "labeled-data" / it["stem"]
            dst.mkdir(parents=True, exist_ok=True)
            for n in names:
                link_or_copy(src / n, dst / n)
                key = f"labeled-data/{it['stem']}/{n}"
                if key in hid_all:
                    hidden[key] = hid_all[key]
            write_collected(dst, it["stem"], names, sub.to_numpy(float).reshape(len(names), len(hp.POINTS), 2))
            items.append({**{k: it[k] for k in ("subject", "trial", "cam", "video", "stem", "split", "width", "height")},
                          "n": len(names), "source": it.get("source", "pferd")})
    return items, hidden


def build_project(items: list[dict], proj: Path) -> Path:
    from deeplabcut.core.config.project_config import ProjectConfig
    from deeplabcut.utils import auxiliaryfunctions as af
    video_sets = {it["video"]: {"crop": f"0, {it['width']}, 0, {it['height']}"} for it in items}
    cfg = ProjectConfig(
        Task=PROJECT, scorer=SCORER, date=time.strftime("%b%d"), multianimalproject=False,
        project_path=proj, engine="pytorch", video_sets=video_sets, bodyparts=hp.POINTS,
        skeleton=hp.SKELETON, TrainingFraction=[0.95], iteration=0,
        default_net_type="top_down_hrnet_w32", snapshotindex=-1, batch_size=8,
    )
    path = proj / "config.yaml"
    af.write_config(path, cfg)
    return path


# ------------------------------------------------------------- training ---

class Progress(logging.Handler):
    """DeepLabCut lines -> short lines and "@@progress" for the window (full log — train.txt)."""
    RE_IT = re.compile(r"Number of iterations: (\d+)")
    RE_EP = re.compile(r"Epoch (\d+)/(\d+) \(lr=([^)]+)\), train loss ([\d.eE+-]+)(?:, valid loss ([\d.eE+-]+))?")
    RE_MET = re.compile(r"^\s+metrics/test\.(\w+):\s*([\d.eE+-]+|nan)")

    def __init__(self, ipe: int, epochs: int):
        super().__init__(logging.INFO)
        self.ipe, self.epochs = max(ipe, 1), epochs
        self.e, self.t0, self.metrics = 0, time.time(), {}

    def _prog(self, done: int):
        total = self.ipe * self.epochs
        print(f"@@progress {min(done, total)} {total}", flush=True)

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        m = self.RE_IT.search(msg)
        if m:
            self._prog(self.e * self.ipe + int(m.group(1)))
            return
        m = self.RE_EP.search(msg)
        if m:
            self.e = int(m.group(1))
            dt = time.time() - self.t0
            left = dt / self.e * (self.epochs - self.e)
            print(f"Epoch {self.e}/{self.epochs}: train error {float(m.group(4)):.5f}"
                  + (f", validation {float(m.group(5)):.5f}" if m.group(5) else "")
                  + f"; elapsed {dt / 60:.0f} min" + (f", ~{left / 60:.0f} min left" if self.e < self.epochs else ""),
                  flush=True)
            print(f"@@stage Training: epoch {self.e} of {self.epochs}"
                  + (f", ~{left / 60:.0f} min left" if self.e < self.epochs else ""), flush=True)
            self._prog(self.e * self.ipe)
            return
        m = self.RE_MET.search(msg)
        if m:
            self.metrics[m.group(1)] = m.group(2)
            if m.group(1) == "mAP":
                print("  validation on own frames: " + ", ".join(
                    f"{k} {float(v):.3g}" for k, v in self.metrics.items() if k in ("rmse", "mAP")), flush=True)
                self.metrics = {}


def tidy(proj: Path) -> int:
    """Extra snapshots, old training copies and starting weights — delete (see KEEP_OLD). -> bytes freed."""
    freed = 0

    def drop(path: Path):
        nonlocal freed
        if path.is_dir():
            freed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            freed += path.stat().st_size
            path.unlink()

    def keep_best(root: Path):
        for train in root.glob("dlc-models-pytorch/iteration-*/*shuffle1/train"):
            pose = [f for f in train.glob("snapshot-*.pt") if not f.name.startswith("snapshot-detector")]
            best = [f for f in pose if "-best-" in f.name]
            if not best and pose:
                best = [max(pose, key=lambda f: int(re.search(r"(\d+)\.pt$", f.name).group(1)))]
            for f in pose:
                if f not in best:
                    drop(f)

    keep_best(proj)
    olds = sorted(proj.glob("_old_*"))
    for o in olds[:-KEEP_OLD] if KEEP_OLD else olds:
        drop(o)
    for o in olds[-KEEP_OLD:] if KEEP_OLD else []:
        keep_best(o)
    drop(proj / "init_weights.pt")
    return freed


def make_init_snapshot(proj: Path) -> Path:
    """Only the weights of the best v2 network: without the epoch number, optimizer state and learning-rate schedule —
    otherwise DeepLabCut would continue v2 training from its 18th epoch."""
    import torch
    from predict_2d import model_paths
    _cfg, snap, _det = model_paths(BASE_PROJECT)
    try:
        sd = torch.load(snap, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001
        sd = torch.load(snap, map_location="cpu", weights_only=False)        # our own file, can be trusted
    out = proj / "init_weights.pt"
    torch.save({"model": sd["model"]}, out)
    print(f"Start: weights {BASE_PROJECT} {snap.name}", flush=True)
    return out


def train(config_path: Path, init: Path, n_train: int, args) -> Path:
    import torch
    import deeplabcut
    import dlc_speed
    import dlc_v2
    from deeplabcut.pose_estimation_pytorch.apis import training as dlc_training

    print("Speed-up: " + ", ".join(dlc_speed.apply(worker_limits=True)), flush=True)
    n_hidden = dlc_v2.apply_visibility(config_path.parent / "hidden_points.json")
    dlc_v2.apply_color_aug()
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("WARNING: no GPU found, training on the CPU will be very slow", flush=True)
    ipe = int(np.ceil(n_train / args.batch))
    prog = Progress(ipe, args.epochs)
    orig_setup = dlc_training.setup_file_logging

    def setup(filepath):                       # DeepLabCut console — warnings only, the rest goes to train.txt
        orig_setup(filepath)
        root = logging.getLogger()
        for h in root.handlers:
            if type(h) is logging.StreamHandler:
                h.setLevel(logging.WARNING)
        root.addHandler(prog)
    dlc_training.setup_file_logging = setup

    e = args.epochs
    updates = {
        "runner.optimizer.params.lr": args.lr,
        "runner.scheduler.params.milestones": [max(1, int(e * 0.7)), max(2, int(e * 0.9))],
        "runner.scheduler.params.lr_list": [[1e-5], [1e-6]],
        "runner.eval_interval": args.eval_every,
        "runner.key_metric": "test.rmse",                      # mAP on own frames is always 100 — it does not discriminate
        "runner.key_metric_asc": False,
        "train_settings.dataloader_workers": args.workers,
        "train_settings.dataloader_pin_memory": True,
    }
    updates.update(dlc_v2.config_updates(hp.POINTS, hp.PAIRS))
    stage(f"Training: {e} epochs of {ipe} steps ({n_train} images, {n_hidden} with hidden points)")
    deeplabcut.train_network(
        str(config_path), shuffle=1, epochs=e, save_epochs=args.eval_every, batch_size=args.batch,
        detector_epochs=0, display_iters=max(1, ipe // 10), max_snapshots_to_keep=2,
        snapshot_path=str(init), pytorch_cfg_updates=updates,          # the network head also comes from the snapshot (default)
    )
    return train_folder(config_path)


def train_folder(config_path: Path) -> Path:
    folders = sorted((config_path.parent / "dlc-models-pytorch").glob("iteration-*/*shuffle1/train"))
    if not folders:
        raise RuntimeError("no DeepLabCut training folder")
    return folders[-1]


# ---------------------------------------------------------------- measurement ---

def choose_box(d: dict, gt: np.ndarray) -> dict:
    """Of the detector boxes — the one with more labeled points inside (on a tie — the more confident)."""
    b = np.asarray(d.get("bboxes", np.zeros((0, 4))), np.float32).reshape(-1, 4)
    s = np.asarray(d.get("bbox_scores", np.zeros(0)), np.float32).reshape(-1)
    nd = dict(d)
    pts = gt[np.isfinite(gt).all(1)]
    if len(b) == 0 or len(pts) == 0:
        nd["bboxes"], nd["bbox_scores"] = b[:0], s[:0]
        return nd
    inside = [((pts[:, 0] >= x) & (pts[:, 0] <= x + w) & (pts[:, 1] >= y) & (pts[:, 1] <= y + h)).mean()
              for x, y, w, h in b]
    k = int(np.argmax(np.array(inside) + 0.01 * s))
    nd["bboxes"], nd["bbox_scores"] = b[k:k + 1], s[k:k + 1]
    return nd


def predict(project: str, images: list[Path], gts: np.ndarray, device: str):
    from label_frames import imread
    from predict_2d import build_runners, model_paths
    from video_2d import superanimal_path
    cfg, snap, _det = model_paths(project)
    det = superanimal_path("fasterrcnn_resnet50_fpn_v2")
    pose, detector = build_runners(cfg, snap, det, device, 8, det_max=5)
    xy = np.full((len(images), len(hp.POINTS), 2), np.nan)
    conf = np.zeros((len(images), len(hp.POINTS)))
    for s in range(0, len(images), 8):
        frames = [np.ascontiguousarray(imread(p)[..., ::-1]) for p in images[s:s + 8]]
        dets = detector.inference(images=frames)
        dets = [choose_box(d, g) for d, g in zip(dets, gts[s:s + 8])]
        preds = pose.inference(list(zip(frames, dets)))
        for i, p in enumerate(preds):
            bp = p.get("bodyparts")
            if bp is None or len(bp) == 0:
                continue
            v = np.asarray(bp[0], np.float64)
            ok = np.isfinite(v).all(1)
            xy[s + i, ok] = v[ok, :2]
            conf[s + i, ok] = v[ok, 2]
    del pose, detector
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return xy, conf, snap.name


def score(gt: np.ndarray, hidden: np.ndarray, xy: np.ndarray, conf: np.ndarray, hint: np.ndarray | None = None) -> dict:
    """hint — network hints used for labeling (NaN — none): error separately on corrected and accepted points."""
    vis = np.isfinite(gt).all(-1) & ~hidden
    size = np.array([np.ptp(g[np.isfinite(g).all(1)], 0).max() if np.isfinite(g).all(1).sum() > 1 else np.nan
                     for g in gt])
    err = np.linalg.norm(np.nan_to_num(xy, nan=1e9) - np.nan_to_num(gt), axis=-1)
    e = err[vis]
    found = (conf >= THR)[vis]
    hit = found & (e < PCK * np.repeat(size[:, None], gt.shape[1], 1)[vis])
    hid = hidden & np.isfinite(gt).all(-1)
    out = {}
    if hint is not None:
        moved = np.linalg.norm(gt - hint, axis=-1)
        for key, m in (("fixed", vis & ~(moved <= FIXED_PX)), ("kept", vis & (moved <= FIXED_PX))):
            out[f"{key}_points"] = int(m.sum())
            out[f"{key}_px"] = float(np.median(err[m])) if m.any() else None
    return {"images": int(len(gt)), "visible_points": int(vis.sum()), "hidden_points": int(hid.sum()), **out,
            "median_px": float(np.median(e)) if len(e) else None,
            "hit": float(hit.mean()) if len(e) else None,
            "found": float(found.mean()) if len(e) else None,
            "hidden_ok": float((conf[hid] < THR).mean()) if hid.any() else None}


def own_hints(rep: dict) -> dict:
    """(frames folder in the project, frame) -> network hints (54, 2) from labels.json that were used for labeling."""
    out = {}
    for v in rep.get("own_videos", []):
        d = ol.load(Path(v["folder"]))
        for f in (d or {}).get("frames", []):
            if f.get("pred"):
                out[(safe_stem(Path(v["folder"])), int(f["frame"]))] = np.array(
                    [q if q is not None else [np.nan, np.nan] for q in f["pred"]], float)
    return out


def eval_set(proj: Path, items: list[dict], hidden_tab: dict, kinds: tuple[str, ...], hints: dict | None = None):
    import pandas as pd
    images, gts, hids, hnts, scales = [], [], [], [], []
    for it in items:
        if it["split"] != "val" or it["source"] not in kinds:
            continue
        folder = proj / "labeled-data" / it["stem"]
        df = pd.read_hdf(folder / f"CollectedData_{SCORER}.h5")
        xy = df.to_numpy(float).reshape(len(df), len(hp.POINTS), 2)
        for r, ix in enumerate(df.index):
            h = np.zeros(len(hp.POINTS), bool)
            h[hidden_tab.get(f"labeled-data/{it['stem']}/{ix[2]}", [])] = True
            images.append(folder / ix[2])
            gts.append(xy[r])
            hids.append(h)
            key = (it["stem"].split("_", 1)[1], int(Path(ix[2]).stem[3:8])) if it["source"] == "own" else None
            hnts.append((hints or {}).get(key, np.full((len(hp.POINTS), 2), np.nan)))
            scales.append(float(it.get("scale", 1.0)))
    if not images:
        return None
    return images, np.stack(gts), np.stack(hids), np.stack(hnts), np.array(scales)


def evaluate(proj: Path) -> dict:
    import torch
    rep = json.loads((proj / "prep_report.json").read_text(encoding="utf-8"))
    hidden_tab = json.loads((proj / "hidden_points.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    hints = own_hints(rep)
    for name, kinds in (("own", ("own",)), ("v2", ("pferd", "horse30"))):
        s = eval_set(proj, rep["items"], hidden_tab, kinds, hints)
        if s is None:
            continue
        images, gt, hid, hnt, k = s
        res = {}
        for label, project in (("before", BASE_PROJECT), ("after", PROJECT)):
            xy, conf, snap = predict(project, images, gt, device)
            # error in pixels of the original frame (own frames are downscaled in the project)
            res[label] = {**score(gt / k[:, None, None], hid, xy / k[:, None, None], conf,
                                  hnt if name == "own" else None), "snapshot": snap}
        out[name] = res
    return out


def fmt_pct(v):
    return "—" if v is None else f"{100 * v:.0f} %"


def fmt_px(v):
    return "—" if v is None else f"{v:.1f}"


def print_report(rep: dict) -> str:
    titles = {"own": "own held-out frames", "v2": "v2 validation (PFERD + Horse-30) — did it forget the old data"}
    short = []
    for key in ("own", "v2"):
        if key not in rep:
            continue
        b, a = rep[key]["before"], rep[key]["after"]
        print(f"\nMeasurement — {titles[key]}: {a['images']} images, {a['visible_points']} visible points, "
              f"{a['hidden_points']} hidden", flush=True)
        print(f"  {'':34}{'v2 network':>10}{'new':>10}", flush=True)
        rows = [("error, median px", "median_px", fmt_px)]
        if a.get("fixed_points") is not None:
            rows = [(f"corrected by you ({a['fixed_points']}), px", "fixed_px", fmt_px),
                    (f"accepted v2 hints ({a['kept_points']}), px", "kept_px", fmt_px)]
        for label, k, f in (*rows, ("hit (< 5 % of horse)", "hit", fmt_pct),
                            ("found (confidence >= 0.2)", "found", fmt_pct),
                            ("hidden: \"does not see\"", "hidden_ok", fmt_pct)):
            print(f"  {label:34}{f(b[k]):>10}{f(a[k]):>10}", flush=True)
        if key == "own" and a.get("fixed_px") is not None:
            print("  (accepted hints are v2's own answer, its error there is almost 0; look at the corrected ones)", flush=True)
            short.append(f"own frames: corrected points {fmt_px(b['fixed_px'])} → {fmt_px(a['fixed_px'])} px, "
                         f"hit {fmt_pct(b['hit'])} → {fmt_pct(a['hit'])}")
            continue
        name = "own frames" if key == "own" else "PFERD"
        short.append(f"{name}: hit {fmt_pct(b['hit'])} → {fmt_pct(a['hit'])}, "
                     f"error {fmt_px(b['median_px'])} → {fmt_px(a['median_px'])} px")
    return "; ".join(short)


# ----------------------------------------------------------------- main ---

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2, help="validate and snapshot every N epochs")
    ap.add_argument("--replay", type=int, default=None,
                    help="how many v2 training images to add (memory of the old); default 3000, for a video — 1000")
    ap.add_argument("--lr", type=float, default=5e-5, help="learning rate at the start")
    ap.add_argument("--eval-only", action="store_true", help="only measure the finished network")
    ap.add_argument("--video", help="for one video: only its frames, own model horse54vid_<label>")
    args = ap.parse_args()
    global PROJECT
    if args.replay is None:                                 # for a video other horses are not needed — fewer, faster
        args.replay = 1000 if args.video else 3000
    only = None
    if args.video:
        PROJECT = ol.video_project(Path(args.video))
        only = ol.folder_for(training_dir(), Path(args.video))
    log = start_log("horse_app_train.log")
    t0 = time.time()
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  fine-tuning on own frames"
          + (f" — for video {Path(args.video).name} ({PROJECT})" if args.video else " — shared network") + " =====",
          flush=True)
    proj = data_root() / "dlc" / PROJECT

    if not args.eval_only:
        vids = collect_own(only)
        n_tr = sum(len(v["train"]) for v in vids)
        n_va = sum(len(v["val"]) for v in vids)
        if n_tr + n_va < 10:
            raise RuntimeError(f"too few checked frames: {n_tr + n_va}. Need at least 10 (better 50–100 per video): "
                               "\"Frames to label\" -> \"Label\", in the labeling window press Enter — frame checked")
        if n_va == 0:
            raise RuntimeError("no frames for measurement: need a video with at least 5 checked frames")
        for v in vids:
            print(f"  {v['folder'].name}: {len(v['train'])} frames for training, {len(v['val'])} for measurement", flush=True)
        stage("Preparing the DeepLabCut project…")
        from prep_dlc import backup_old_models, make_training_dataset
        prev = backup_old_models(proj) if proj.exists() else None
        if prev:
            print(f"Previous fine-tuning saved to {prev}", flush=True)
        shutil.rmtree(proj / "labeled-data", ignore_errors=True)
        proj.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        r_items, r_hidden = write_replay(proj, args.replay, REPLAY_VAL, rng)
        n_rep = sum(it["n"] for it in r_items if it["split"] == "train")
        repeat = int(np.clip(round(OWN_SHARE * n_rep / ((1 - OWN_SHARE) * max(n_tr, 1))), 1, MAX_REPEAT)) if n_rep else 1
        need = np.ceil((MIN_STEPS * args.batch / args.epochs - n_rep) / max(n_tr, 1))   # own repeats up to MIN_STEPS
        repeat = int(np.clip(max(repeat, need), 1, MAX_REPEAT))
        o_items, o_hidden = write_own(proj, vids, repeat)
        items = o_items + r_items
        hidden = {**r_hidden, **o_hidden}
        (proj / "hidden_points.json").write_text(json.dumps(hidden), encoding="utf-8")
        n_own = sum(it["n"] for it in o_items if it["split"] == "train")
        print(f"Training: own {n_tr} frames x{repeat} = {n_own} images + v2 {n_rep}; "
              f"validation: own {n_va} + v2 {sum(it['n'] for it in r_items if it['split'] == 'val')}", flush=True)
        report = {"points": hp.POINTS, "args": vars(args), "items": items, "repeat": repeat,
                  "own_videos": [{"folder": str(v["folder"]), "train": [f["frame"] for f in v["train"]],
                                  "val": [f["frame"] for f in v["val"]]} for v in vids]}
        # validation during training (the best snapshot is chosen by it) — only own held-out frames;
        # v2 validation images are not part of the DeepLabCut project, they are only for measurement
        ds_items = [it for it in items if it["source"] == "own" or it["split"] == "train"]
        config_path = build_project(ds_items, proj)
        stage("Creating the DeepLabCut training set…")
        report["dataset"] = make_training_dataset(config_path, ds_items)
        (proj / "prep_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")
        init = make_init_snapshot(proj)
        folder = train(config_path, init, report["dataset"]["train_images"], args)
        snaps = sorted(p.name for p in folder.glob("snapshot-*.pt"))
        print("Snapshots: " + ", ".join(snaps), flush=True)

    if not (proj / "prep_report.json").exists():
        raise RuntimeError(f"no {proj}: fine-tune first")
    stage("Measurement: v2 network and the new one on held-out frames…")
    rep = evaluate(proj)
    summary = print_report(rep)
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "project": str(proj), "result": rep, "summary": summary}
    training_dir().mkdir(parents=True, exist_ok=True)
    report_path = (only / "finetune_report.json") if only is not None else (training_dir() / "finetune_report.json")
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"@@result {summary}", flush=True)
    if not args.eval_only:
        freed = tidy(proj)
        print(f"Space: kept the best snapshot and {KEEP_OLD} previous training — freed {freed / 2 ** 20:.0f} MB",
              flush=True)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Model \"{'For this video' if only is not None else 'Fine-tuned'}\": {proj}. Log: {log}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.", flush=True)
        sys.exit(1)
