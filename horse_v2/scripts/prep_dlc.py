"""Horse / step 5: PFERD frames and 54 keypoints -> DeepLabCut project for fine-tuning SuperAnimal.

    python prep_dlc.py [--train ID_1,ID_2,ID_3,ID_4] [--val-from ID_1,ID_2,ID_3,ID_4] [--test ID_5] [--max-per-trial 150]

Split by horses:
- training: horses 1, 2, 3, 4, except the last trial of each (decision 14.10: train on all);
- validation during training (DeepLabCut picks the best epoch by it): the last trial of each of them;
- horse 5 is not in the project. Its frames are stored separately for an honest measurement at step 7.

Frames: in each trial a frame is taken if the horse has moved on average more than 5 cm
since the last taken one (by 3D markers), but not more often than --min-gap seconds and not more than --max-per-trial
frames per trial. Each taken frame is saved from all cameras.

Hidden points: a point on the side far from the camera (head, neck, body, upper legs) is not labeled.
Lower parts of the legs (carpus/hock and below) are labeled on both sides: under the belly the far
legs are usually visible. --hide-lower-legs — hide them too. Points outside the frame are not labeled.

Result: <data_root>\\dlc\\horse54\\ (config.yaml, labeled-data\\, training-datasets\\, dlc-models-pytorch\\),
<data_root>\\eval\\ID_5\\ (frames + answers), <data_root>\\dlc\\horse54\\checks\\ (control images).
If the horse for measurement is still downloading, step 5 prepares only training, and step 7 prepares its frames.
The previous training is not deleted: it moves to <project>\\_old_<date_time>, and its detector
is copied into the new training (--new-detector — train the detector anew).
Log: horse\\logs\\5_prep.log
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
from common import data_root, load_camera, load_kp2d, start_log, trial_cameras, trials  # noqa: E402

SCORER = "pferd"
PROJECT = "horse54"
MOVE_THR_M = 0.05
JPEG_QUALITY = 92


# --------------------------------------------------------------- frame selection ---

def select_frames(mocap3d: np.ndarray, fps: float, min_gap_s: float, max_n: int) -> list[int]:
    min_gap = max(1, int(round(min_gap_s * fps)))
    keep, last = [], None
    for f in range(len(mocap3d)):
        X = mocap3d[f]
        ok = np.isfinite(X).all(-1)
        if ok.sum() < 20:
            continue
        if last is None:
            keep.append(f)
            last = f
            continue
        if f - last < min_gap:
            continue
        both = ok & np.isfinite(mocap3d[last]).all(-1)
        if both.sum() < 20:
            continue
        move = np.linalg.norm(X[both] - mocap3d[last][both], axis=-1).mean()
        if move > MOVE_THR_M:
            keep.append(f)
            last = f
    if len(keep) > max_n:                      # thin out evenly
        idx = np.linspace(0, len(keep) - 1, max_n).round().astype(int)
        keep = [keep[i] for i in idx]
    return keep


# ------------------------------------------------------------------- labeling ---

def label_frames(kp: dict, cam: dict, frames: list[int], width: int, height: int, hide_lower_legs: bool):
    """(len(frames), 54, 2) coordinates; NaN = not labeled. And counters of why it is hidden."""
    labels = kp["labels"]
    idx = [labels.index(p) if p in labels else None for p in hp.POINTS]
    C = -cam["R"].T @ cam["T"]
    out = np.full((len(frames), len(hp.POINTS), 2), np.nan)
    stats = {"total": 0, "missing": 0, "outside": 0, "far_side": 0, "labeled": 0}
    for i, f in enumerate(frames):
        axes = hp.lateral_axes(kp["mocap3d"][f], labels)
        for j, (name, k) in enumerate(zip(hp.POINTS, idx)):
            stats["total"] += 1
            if k is None or not np.isfinite(kp["kp2d"][f, k]).all():
                stats["missing"] += 1
                continue
            x, y = kp["kp2d"][f, k]
            if not (0 <= x < width and 0 <= y < height):
                stats["outside"] += 1
                continue
            if hp.far_side_hidden(axes, C, hp.REGION[name], hp.SIDE[name], keep_lower_legs=not hide_lower_legs):
                stats["far_side"] += 1
                continue
            out[i, j] = (x, y)
            stats["labeled"] += 1
    return out, stats


def extract_images(video: Path, frames: list[int], folder: Path) -> tuple[int, int, list[str], set[int]]:
    """Saves video frames as imgNNNNN.jpg. A frame is taken by its number from the AVI index (pferd_video),
    not by sequential reading. -> (width, height, names, numbers of frames that could not be read)."""
    import cv2
    from pferd_video import AviFrames

    folder.mkdir(parents=True, exist_ok=True)
    names = [f"img{f:05d}.jpg" for f in frames]
    avi = AviFrames(video)
    bad, w, h = set(), None, None
    with open(video, "rb") as fh:
        for f, n in zip(frames, names):
            img = avi.read(f, fh)
            if img is None:
                bad.add(f)
                (folder / n).unlink(missing_ok=True)
                continue
            h, w = img.shape[:2]
            cv2.imwrite(str(folder / n), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if w is None:
        w, h = avi.width, avi.height
    return w, h, names, bad


def write_collected(folder: Path, stem: str, names: list[str], xy: np.ndarray) -> None:
    import pandas as pd

    cols = pd.MultiIndex.from_product([[SCORER], hp.POINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    idx = pd.MultiIndex.from_tuples([("labeled-data", stem, n) for n in names])
    df = pd.DataFrame(xy.reshape(len(names), -1), index=idx, columns=cols)
    df.to_hdf(folder / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    df.to_csv(folder / f"CollectedData_{SCORER}.csv")


def draw_check(img_path: Path, xy: np.ndarray, all_xy: np.ndarray, out: Path, title: str) -> None:
    import cv2

    img = cv2.imread(str(img_path))
    for a, b in hp.SKELETON:
        i, j = hp.POINTS.index(a), hp.POINTS.index(b)
        if np.isfinite(xy[i]).all() and np.isfinite(xy[j]).all():
            cv2.line(img, tuple(int(v) for v in xy[i]), tuple(int(v) for v in xy[j]), (0, 200, 255), 1, cv2.LINE_AA)
    for j, name in enumerate(hp.POINTS):
        if np.isfinite(xy[j]).all():
            color = (255, 120, 0) if hp.SIDE[name] == "L" else (0, 0, 255) if hp.SIDE[name] == "R" else (0, 200, 0)
            cv2.circle(img, tuple(int(v) for v in xy[j]), 4, color, -1, cv2.LINE_AA)
        elif np.isfinite(all_xy[j]).all():      # hidden point: gray cross
            p = tuple(int(v) for v in all_xy[j])
            cv2.drawMarker(img, p, (150, 150, 150), cv2.MARKER_TILTED_CROSS, 8, 1, cv2.LINE_AA)
    cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "blue: left  red: right  green: center  gray x: hidden (far side)", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ----------------------------------------------------------------- per horse ---

def subject_ready(subject: str) -> bool:
    """The horse is downloaded and fully unpacked (step 4 set the mark or there were no archive parts)."""
    sub = data_root() / "PFERD" / Path(subject)
    vdir = sub / "VIDEO_DATA"
    if (vdir / ".extracted_ok").exists():
        return True
    if not vdir.is_dir():
        return False
    busy = any(vdir.glob("VIDEO_DATA.tar.gz.part-*")) or (vdir / "_tmp_extract").exists()
    return not busy and bool(trials(sub))


def prepare_test(subject: str, args, checks: Path, rng) -> list[dict]:
    """Frames and answers of the horse for measurement (step 7). The .ready mark — preparation finished."""
    import shutil
    folder = data_root() / "eval" / subject.replace("/", "_")
    shutil.rmtree(folder, ignore_errors=True)
    items = process_subject(subject, folder, "test", args, checks, rng)
    (folder / ".ready").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    return items


def process_subject(subject: str, out_root: Path, role: str, args, checks: Path, rng) -> list[dict]:
    """role: 'train' | 'test'. For train the last trial of horse 3 goes to validation (val)."""
    sub = data_root() / "PFERD" / Path(subject)
    trs = trials(sub)
    if not trs:
        raise RuntimeError(f"no trials with video and 2D keypoints in {sub}. Did step 4 (download) finish?")
    val_trial = trs[-1] if (role == "train" and subject in args.val_from.split(",")) else None
    print(f"\n{subject}: trials {len(trs)}" + (f", for validation: {val_trial}" if val_trial else ""))
    items = []
    for trial in trs:
        cams = trial_cameras(sub, trial)
        kp0 = load_kp2d(cams[0][2])
        frames = select_frames(kp0["mocap3d"], kp0["fps"], args.min_gap, args.max_per_trial)
        split = "val" if trial == val_trial else role
        print(f"  {trial}: {kp0['fps']} fps, {len(kp0['kp2d'])} frames -> taken {len(frames)} x {len(cams)} cameras [{split}]")
        for cid, video, kpf in cams:
            kp = kp0 if kpf == cams[0][2] else load_kp2d(kpf)
            cam = load_camera(sub, cid)
            stem = video.stem
            folder = out_root / stem
            w, h, names, bad = extract_images(video, frames, folder)
            xy, st = label_frames(kp, cam, frames, w, h, args.hide_lower_legs)
            # frames with fewer than 10 labeled points (the horse is almost out of the frame) are not taken
            readable = np.array([f not in bad for f in frames])
            good = (np.isfinite(xy).all(-1).sum(1) >= 10) & readable
            if bad:
                print(f"    camera {cid}: {len(bad)} of {len(frames)} frames could not be read "
                      f"(first {min(bad)}) — the video is damaged, these frames are not taken")
            if not good.any():
                print(f"    camera {cid}: the horse is almost out of the frame, skipping")
                import shutil
                shutil.rmtree(folder, ignore_errors=True)
                continue
            if role == "train":
                write_collected(folder, stem, [n for n, g in zip(names, good) if g], xy[good])
            else:
                labels = kp["labels"]
                all132 = kp["kp2d"][frames]
                np.savez_compressed(folder / "labels.npz", frames=np.array(frames), names=np.array(names),
                                    points=np.array(hp.POINTS), xy=xy, good=good,
                                    kp2d_all=all132, labels_all=np.array(labels))
            for n, g in zip(names, good):          # do not keep extra frames
                if not g:
                    (folder / n).unlink(missing_ok=True)
            items.append({"subject": subject, "trial": trial, "cam": cid, "video": str(video), "stem": stem,
                          "split": split, "n": int(good.sum()), "width": w, "height": h,
                          "unreadable": len(bad), **st})
            # control image: 1 random frame per (trial, camera) for the first 3 cameras
            # (for a damaged video — the first intact frame after the damage: to check the frames did not shift)
            after = np.flatnonzero(good & (np.array(frames) > min(bad))) if bad else []
            if (cams.index((cid, video, kpf)) < 3 or len(after)) and good.any():
                k = int(after[0]) if len(after) else int(rng.choice(np.flatnonzero(good)))
                all_xy = np.array([kp["kp2d"][frames[k], kp["labels"].index(p)] if p in kp["labels"] else (np.nan, np.nan)
                                   for p in hp.POINTS])
                draw_check(folder / names[k], xy[k], all_xy, checks / f"{subject.replace('/', '_')}_{stem}_{names[k]}",
                           f"{subject} {trial} cam {cid} frame {frames[k]} [{split}]")
    return items


def backup_old_models(proj: Path) -> Path | None:
    """The previous training is not deleted: dlc-models-pytorch and training-datasets move to _old_<date_time>."""
    import shutil
    olds = [p for p in (proj / "dlc-models-pytorch", proj / "training-datasets") if p.exists()]
    if not olds:
        return None
    dst = proj / f"_old_{time.strftime('%Y%m%d_%H%M%S')}"
    dst.mkdir(parents=True)
    for p in olds:
        shutil.move(str(p), str(dst / p.name))
    return dst


def reuse_detector(proj: Path) -> list[str]:
    """Detector snapshots from the last previous training -> into the new training folder.
    The detector looks for the whole horse and hardly depends on the set of points; step 6 then does not train it."""
    import shutil
    for old in sorted(proj.glob("_old_*"), reverse=True):
        src = sorted(old.glob("dlc-models-pytorch/iteration-*/*shuffle1/train/snapshot-detector*.pt"))
        if src:
            dst = sorted(proj.glob("dlc-models-pytorch/iteration-*/*shuffle1/train"))[-1]
            for f in src:
                shutil.copy2(f, dst / f.name)
            return [f"{old.name}: {f.name}" for f in src]
    return []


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


def make_training_dataset(config_path: Path, items: list[dict]) -> dict:
    import deeplabcut
    from deeplabcut.modelzoo import build_weight_init

    # row order as in DeepLabCut after merging: sorted by (folder, frame)
    import pandas as pd

    rows = []
    for it in items:
        folder = config_path.parent / "labeled-data" / it["stem"]
        df = pd.read_hdf(folder / f"CollectedData_{SCORER}.h5")
        rows += [(it["stem"], idx[2], it["split"]) for idx in df.index]
    rows.sort(key=lambda r: (r[0], r[1]))
    train = [i for i, r in enumerate(rows) if r[2] == "train"]
    val = [i for i, r in enumerate(rows) if r[2] == "val"]
    if not val:
        raise RuntimeError("no frames for validation (val)")
    # DeepLabCut looks up the split by the share of training frames from config.yaml — write the actual one
    from deeplabcut.utils import auxiliaryfunctions as af
    frac = round(len(train) / (len(train) + len(val)), 2)
    cfg = af.read_config(str(config_path))
    cfg["TrainingFraction"] = [frac]
    af.write_config(str(config_path), cfg)
    w = build_weight_init(cfg=str(config_path), super_animal="superanimal_quadruped", model_name="hrnet_w32",
                          detector_name="fasterrcnn_resnet50_fpn_v2", with_decoder=False)
    deeplabcut.create_training_dataset(
        str(config_path), Shuffles=[1], trainIndices=[train], testIndices=[val],
        net_type="top_down_hrnet_w32", detector_type="fasterrcnn_resnet50_fpn_v2",
        weight_init=w, userfeedback=False,
    )
    return {"train_images": len(train), "val_images": len(val), "train_fraction": frac}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="ID_1,ID_2,ID_3,ID_4")
    ap.add_argument("--val-from", default="ID_1,ID_2,ID_3,ID_4", help="which horses have their last trial go to validation")
    ap.add_argument("--test", default="ID_5")
    ap.add_argument("--min-gap", type=float, default=0.33, help="seconds between frames, at least")
    ap.add_argument("--max-per-trial", type=int, default=150)
    ap.add_argument("--hide-lower-legs", action="store_true")
    ap.add_argument("--skip-dataset", action="store_true", help="do not call create_training_dataset")
    ap.add_argument("--new-detector", action="store_true", help="do not take the detector from the previous training")
    args = ap.parse_args()

    log = start_log("5_prep.log")
    t0 = time.time()
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  preparing {PROJECT} =====")
    print(f"Points: {len(hp.POINTS)}. Training: {args.train}; validation: last trial of {args.val_from}; "
          f"measurement: {args.test}")
    root = data_root()
    proj = root / "dlc" / PROJECT
    checks = proj / "checks"
    rng = np.random.default_rng(0)
    import shutil
    for d in (proj / "labeled-data", checks):     # everything is prepared anew, no leftovers from previous runs
        shutil.rmtree(d, ignore_errors=True)

    not_ready = [s for s in args.train.split(",") if not subject_ready(s)]
    if not_ready:
        raise RuntimeError(f"not downloaded or not fully unpacked: {', '.join(not_ready)}. Wait for step 4.")
    items = []
    for s in args.train.split(","):
        items += process_subject(s, proj / "labeled-data", "train", args, checks, rng)
    test_items = []
    for s in [x for x in args.test.split(",") if x]:
        if not subject_ready(s):
            print(f"\n{s} is still downloading or unpacking — step 7 will prepare its frames for measurement itself.")
            continue
        test_items += prepare_test(s, args, checks, rng)

    def summary(its, title):
        tot = {k: sum(it[k] for it in its) for k in ("total", "missing", "outside", "far_side", "labeled", "n")}
        pct = lambda k: 100 * tot[k] / max(tot["total"], 1)  # noqa: E731
        print(f"\n{title}: images {tot['n']}; points labeled {pct('labeled'):.0f}%, "
              f"hidden far side {pct('far_side'):.0f}%, outside the frame {pct('outside'):.0f}%, no marker {pct('missing'):.0f}%")
        return tot

    by_split = {sp: [it for it in items if it["split"] == sp] for sp in ("train", "val")}
    report = {"points": hp.POINTS, "args": vars(args), "items": items + test_items,
              "train": summary(by_split["train"], "Training"), "val": summary(by_split["val"], "Validation"),
              "test": summary(test_items, "Measurement (not in the project)") if test_items else None}

    config_path = build_project(items, proj)
    print(f"\nProject: {config_path}")
    if not args.skip_dataset:
        old = backup_old_models(proj)
        if old:
            print(f"Previous training saved to {old}")
        print("Creating the DeepLabCut training set (with SuperAnimal weights)...")
        report["dataset"] = make_training_dataset(config_path, items)
        print(f"  training: {report['dataset']['train_images']} images, validation: {report['dataset']['val_images']}")
        if not args.new_detector:
            reused = reuse_detector(proj)
            report["dataset"]["detector_reused"] = reused
            if reused:
                print("Taking the detector from the previous training (step 6 does not train it): " + ", ".join(reused))
    (proj / "prep_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nControl images: {checks}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Log: {log}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.")
        sys.exit(1)
