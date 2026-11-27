"""Horse / step 5 v2: DeepLabCut project horse54v2 — PFERD + Horse-30, hidden points are learned as "not visible".

    python prep_v2.py [--h30-points A|B] [--h30-repeat 3]

How it differs from the first project (horse54):
1. PFERD — the same frames as in horse54 (images are not extracted again but linked with hard
   links: no disk space used). Far-side points (head, neck, body, upper legs)
   are now labeled with their real coordinates and written to hidden_points.json —
   during training they are learned as "not visible" (dlc_v2.py). Before, they were empty and not learned at all.
2. Horse-30 (30 horses outdoors, all facing right — the right side is visible).
   The images in the archive are downscaled to 288x162, here they are scaled back up to the size they were
   labeled at (960x540, one video 1920x1080), so that the horse box is like on PFERD.
   Horse-30 points -> ours (checked 14.10 with our network on 7579 frames, horse30_predict.py):
     Near = left leg, Off = right (checked by the hoof height in the frame in each of the 30 videos);
     knee -> CarpalJoint_23, hock -> HockJoint_30, fetlock -> FetlockJoint_24/31 (their point is ~4 %
     of the horse height below ours), Hip -> R_Pelvis_1_25, Ischium -> R_HipJoint_27, Shoulder -> R_ShoulderJoint_21.
     Not taken (another place on the body or we have none): foot (toe, ours is the heel of the hoof), Stifle (9 %
     ahead of ours), Elbow, Wither, Midshoulder, Nose, Eye, Girth.
   --h30-points B — without fetlock joints.
   Left points of the head, neck, body and upper legs (far side) are "not visible" on all Horse-30 frames
   (the frames are profile: body length / height 0.82–1.03 in 90 % of frames). Our other points are "no data".
   Split by horses: training 18 videos, validation during training 2, measurement 10 (not in the project,
   for the "before/after" measurement — horse30_predict.py). Videos that by name may be the same horse
   (Brown*, Chestnut*, Grey*, Two*) are kept together. Horse-30 training frames are repeated --h30-repeat times
   (PFERD ~44 thousand images against ~5 thousand for Horse-30).
3. The detector is not trained (decision 14.10): the SuperAnimal or COCO detector is used to find the horse.

Reads: <data_root>\\dlc\\horse54\\ (prep_report.json, labeled-data\\), PFERD (2D keypoints, cameras), Horse30\\horse10\\.
Writes:  <data_root>\\dlc\\horse54v2\\ (config.yaml, labeled-data\\, hidden_points.json, horse30_split.json,
        training-datasets\\, dlc-models-pytorch\\, checks\\, prep_report.json).
Log: horse\\logs\\5b_prep_v2.log
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
from common import data_root, load_camera, load_kp2d, start_log  # noqa: E402

SCORER = "pferd"
PROJECT = "horse54v2"
JPEG_QUALITY = 92
H30_SCALE = 0.3                 # Horse-30 images = original frame x 0.3 (checked on all 8114 frames)
H30_MIN_POINTS = 5              # a Horse-30 frame is taken if at least this many of our points are labeled

H30_MAP = {
    "Nearknee": "L_CarpalJoint_23", "Offknee": "R_CarpalJoint_23",
    "Nearhindhock": "L_HockJoint_30", "Offhindhock": "R_HockJoint_30",
    "Hip": "R_Pelvis_1_25", "Ischium": "R_HipJoint_27", "Shoulder": "R_ShoulderJoint_21",
    "Nearfrontfetlock": "LF_FetlockJoint_24", "Offfrontfetlock": "RF_FetlockJoint_24",
    "Nearhindfetlock": "LH_FetlockJoint_31", "Offhindfetlock": "RH_FetlockJoint_31",
}
H30_FETLOCKS = ("Nearfrontfetlock", "Offfrontfetlock", "Nearhindfetlock", "Offhindfetlock")
# left (far) side of a horse facing right: head, neck, body and upper legs
H30_HIDDEN = [p for p in hp.POINTS if hp.SIDE[p] == "L" and hp.REGION[p] in ("head", "neck", "body")]

H30_TEST = ["Sample2", "Sample5", "Sample8", "Sample11", "Sample13", "Sample16", "Sample18", "Sample20",
            "GreyHorseLightandShadow", "GreyHorseNoShadowBadLight"]
H30_VAL = ["Sample4", "Sample15"]


# ------------------------------------------------------------------ common ---

def link_or_copy(src: Path, dst: Path) -> str:
    """Hard link (same file, no disk space used); if impossible — a copy."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_collected(folder: Path, stem: str, names: list[str], xy: np.ndarray) -> None:
    import pandas as pd
    cols = pd.MultiIndex.from_product([[SCORER], hp.POINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    idx = pd.MultiIndex.from_tuples([("labeled-data", stem, n) for n in names])
    df = pd.DataFrame(xy.reshape(len(names), -1), index=idx, columns=cols)
    df.to_hdf(folder / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    df.to_csv(folder / f"CollectedData_{SCORER}.csv")


def draw_check(img_path: Path, xy: np.ndarray, hidden: np.ndarray, out: Path, title: str) -> None:
    import cv2
    img = cv2.imread(str(img_path))
    for a, b in hp.SKELETON:
        i, j = hp.POINTS.index(a), hp.POINTS.index(b)
        if np.isfinite(xy[[i, j]]).all() and not hidden[i] and not hidden[j]:
            cv2.line(img, tuple(int(v) for v in xy[i]), tuple(int(v) for v in xy[j]), (0, 200, 255), 1, cv2.LINE_AA)
    for j, name in enumerate(hp.POINTS):
        if not np.isfinite(xy[j]).all():
            continue
        p = tuple(int(v) for v in xy[j])
        if hidden[j]:
            cv2.drawMarker(img, p, (150, 150, 150), cv2.MARKER_TILTED_CROSS, 8, 1, cv2.LINE_AA)
        else:
            color = (255, 120, 0) if hp.SIDE[name] == "L" else (0, 0, 255) if hp.SIDE[name] == "R" else (0, 200, 0)
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
    cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "blue: left  red: right  green: center  gray x: hidden (learn 'not visible')", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------ PFERD ---

def label_frames_v2(kp: dict, cam: dict, frames: list[int], width: int, height: int):
    """Like prep_dlc.label_frames, but hidden far-side points keep their coordinates.
    -> xy (n, 54, 2) (NaN — no marker or outside the frame), hidden (n, 54) bool."""
    labels = kp["labels"]
    idx = [labels.index(p) if p in labels else None for p in hp.POINTS]
    C = -cam["R"].T @ cam["T"]
    xy = np.full((len(frames), len(hp.POINTS), 2), np.nan)
    hidden = np.zeros((len(frames), len(hp.POINTS)), bool)
    for i, f in enumerate(frames):
        axes = hp.lateral_axes(kp["mocap3d"][f], labels)
        for j, (name, k) in enumerate(zip(hp.POINTS, idx)):
            if k is None or not np.isfinite(kp["kp2d"][f, k]).all():
                continue
            x, y = kp["kp2d"][f, k]
            if not (0 <= x < width and 0 <= y < height):
                continue
            xy[i, j] = (x, y)
            hidden[i, j] = hp.far_side_hidden(axes, C, hp.REGION[name], hp.SIDE[name], keep_lower_legs=True)
    return xy, hidden


def prepare_pferd(old: Path, proj: Path, checks: Path, rng) -> tuple[list[dict], dict]:
    """horse54 frames -> horse54v2 (links) with the new labels. -> (items, {image: hidden points})."""
    import pandas as pd
    rep = json.loads((old / "prep_report.json").read_text(encoding="utf-8"))
    items_old = [it for it in rep["items"] if it["split"] in ("train", "val")]
    print(f"\nPFERD: taking {len(items_old)} videos from {old} (same frames as in the first training)", flush=True)
    items, hidden_tab = [], {}
    n_link = n_copy = mism = 0
    by_trial: dict[tuple, list] = {}
    for it in items_old:
        by_trial.setdefault((it["subject"], it["trial"]), []).append(it)
    for (subject, trial), its in by_trial.items():
        sub = data_root() / "PFERD" / Path(subject)
        st = {"total": 0, "hidden": 0, "labeled": 0}
        for it in its:
            src = old / "labeled-data" / it["stem"]
            df_old = pd.read_hdf(src / f"CollectedData_{SCORER}.h5")
            names = [ix[2] for ix in df_old.index]
            frames = [int(n[3:8]) for n in names]                          # imgNNNNN.jpg
            kpf = sub / "KP2D_DATA" / trial / f"{it['stem']}_2Dkp.npz"
            kp = load_kp2d(kpf)
            cam = load_camera(sub, str(it["cam"]))
            xy, hid = label_frames_v2(kp, cam, frames, it["width"], it["height"])
            # check: visible points match the labels of the first project
            old_xy = df_old.to_numpy(float).reshape(len(names), len(hp.POINTS), 2)
            vis = np.isfinite(old_xy).all(-1)
            if not np.array_equal(vis, np.isfinite(xy).all(-1) & ~hid) or \
                    not np.allclose(old_xy[vis], xy[vis], atol=1e-3):
                mism += 1
            dst = proj / "labeled-data" / it["stem"]
            dst.mkdir(parents=True, exist_ok=True)
            for n in names:
                if link_or_copy(src / n, dst / n) == "link":
                    n_link += 1
                else:
                    n_copy += 1
            write_collected(dst, it["stem"], names, xy)
            for n, h in zip(names, hid):
                if h.any():
                    hidden_tab[f"labeled-data/{it['stem']}/{n}"] = [int(j) for j in np.flatnonzero(h)]
            st["total"] += hid.size
            st["hidden"] += int(hid.sum())
            st["labeled"] += int((np.isfinite(xy).all(-1) & ~hid).sum())
            items.append({**{k: it[k] for k in ("subject", "trial", "cam", "video", "stem", "split", "width", "height")},
                          "n": len(names), "source": "pferd", "hidden": int(hid.sum())})
            if it is its[0] and len(names):
                k = int(rng.integers(len(names)))
                draw_check(dst / names[k], xy[k], hid[k], checks / f"{subject}_{it['stem']}_{names[k]}",
                           f"{subject} {trial} cam {it['cam']} [{it['split']}] PFERD")
        print(f"  {subject} {trial}: videos {len(its)}, points visible {100 * st['labeled'] / max(st['total'], 1):.0f} %, "
              f"\"not visible\" {100 * st['hidden'] / max(st['total'], 1):.0f} % [{its[0]['split']}]", flush=True)
    print(f"  images: links {n_link}, copies {n_copy}" + (f"; WARNING: labels did not match horse54 in {mism} videos"
                                                        if mism else "; visible points match horse54"), flush=True)
    if mism:
        raise RuntimeError("PFERD visible points do not match the first project — tell me, I will look into it")
    return items, hidden_tab


# --------------------------------------------------------------- Horse-30 ---

def h30_group(video: str) -> str:
    for g in ("Brown", "Chestnut", "Grey", "Two"):
        if video.lower().startswith(g.lower()):
            return g
    return video


def h30_split(video: str) -> str:
    if video in H30_TEST:
        return "test"
    if video in H30_VAL:
        return "val"
    return "train"


def prepare_h30(proj: Path, checks: Path, rng, points: str, repeat: int) -> tuple[list[dict], dict, dict]:
    """Horse-30 -> labeled-data\\h30_<video>. -> (items, hidden points, split)."""
    import cv2
    from horse30_predict import read_labels
    h30 = data_root() / "Horse30" / "horse10"
    # coordinates of the original frame (images are scaled back up to it)
    paths, names, lab = read_labels(h30 / "labeled-data" / "CollectedData_Byron.csv")
    mapping = {k: v for k, v in H30_MAP.items() if points == "A" or k not in H30_FETLOCKS}
    src_idx = [names.index(k) for k in mapping]
    dst_idx = [hp.POINTS.index(v) for v in mapping.values()]
    hid_idx = [hp.POINTS.index(p) for p in H30_HIDDEN]
    videos = sorted({p.split("/")[0] for p in paths})
    split = {v: h30_split(v) for v in videos}
    groups: dict[str, set] = {}
    for v in videos:
        groups.setdefault(h30_group(v), set()).add(split[v])
    mixed = [g for g, s in groups.items() if len(s) > 1]
    if mixed:
        raise RuntimeError(f"Horse-30: videos of one group ended up in different parts of the split: {mixed}")
    print(f"\nHorse-30: {len(paths)} frames, {len(videos)} videos; our points from their labels: {len(mapping)} "
          f"(variant {points}), \"not visible\" on each frame: {len(hid_idx)}", flush=True)
    print("  training: " + ", ".join(v for v in videos if split[v] == "train"), flush=True)
    print("  validation: " + ", ".join(v for v in videos if split[v] == "val"), flush=True)
    print("  measurement (not in the project): " + ", ".join(v for v in videos if split[v] == "test"), flush=True)

    items, hidden_tab = [], {}
    for v in videos:
        if split[v] == "test":
            continue
        rows = [i for i, p in enumerate(paths) if p.split("/")[0] == v]
        stem = f"h30_{v}"
        dst = proj / "labeled-data" / stem
        dst.mkdir(parents=True, exist_ok=True)
        rep = repeat if split[v] == "train" else 1
        out_names, out_xy, w, h, skipped = [], [], 0, 0, 0
        for i in rows:
            xy = np.full((len(hp.POINTS), 2), np.nan)
            xy[dst_idx] = lab[i, src_idx]
            if np.isfinite(xy).all(1).sum() < H30_MIN_POINTS:
                skipped += 1
                continue
            f = h30 / "labeled-data" / paths[i]
            img = cv2.imread(str(f), cv2.IMREAD_COLOR) if f.exists() else None
            if img is None:
                skipped += 1
                continue
            ih, iw = img.shape[:2]
            w, h = int(round(iw / H30_SCALE)), int(round(ih / H30_SCALE))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
            visible = lab[i][np.isfinite(lab[i]).all(1)]
            center = visible.mean(0)                    # "not visible": the coordinate does not matter, as long as it is inside the horse
            xy[hid_idx] = center
            base = Path(paths[i]).stem
            first = dst / f"{base}.jpg"
            cv2.imwrite(str(first), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            for r in range(rep):
                n = f"{base}.jpg" if r == 0 else f"{base}_r{r}.jpg"
                if r:
                    link_or_copy(first, dst / n)
                out_names.append(n)
                out_xy.append(xy)
                hidden_tab[f"labeled-data/{stem}/{n}"] = hid_idx
        if not out_names:
            shutil.rmtree(dst, ignore_errors=True)
            continue
        out_xy = np.stack(out_xy)
        write_collected(dst, stem, out_names, out_xy)
        items.append({"subject": "Horse30", "trial": v, "cam": "", "video": str(h30 / "videos" / f"{stem}.mp4"),
                      "stem": stem, "split": split[v], "width": w, "height": h, "n": len(out_names),
                      "source": "horse30", "skipped": skipped, "repeat": rep})
        k = int(rng.integers(len(out_names) // rep)) * rep
        hm = np.zeros(len(hp.POINTS), bool)
        hm[hid_idx] = True
        draw_check(dst / out_names[k], out_xy[k], hm, checks / f"h30_{v}_{out_names[k]}", f"Horse-30 {v} [{split[v]}]")
        print(f"  {v}: frames {len(out_names) // rep}" + (f" x{rep}" if rep > 1 else "")
              + (f", skipped {skipped} (too few points)" if skipped else "") + f" [{split[v]}]", flush=True)
    return items, hidden_tab, split


# ----------------------------------------------------------------- project ---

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h30-points", choices=("A", "B"), default="A", help="A — with fetlock joints, B — without")
    ap.add_argument("--h30-repeat", type=int, default=3, help="how many times to repeat Horse-30 training frames")
    ap.add_argument("--no-h30", action="store_true", help="without Horse-30 (PFERD only, with hidden points)")
    ap.add_argument("--skip-dataset", action="store_true", help="do not call create_training_dataset")
    args = ap.parse_args()

    log = start_log("5b_prep_v2.log")
    t0 = time.time()
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  preparing {PROJECT} =====", flush=True)
    from prep_dlc import backup_old_models, make_training_dataset
    root = data_root()
    old = root / "dlc" / "horse54"
    proj = root / "dlc" / PROJECT
    if not (old / "prep_report.json").exists():
        raise RuntimeError(f"no {old / 'prep_report.json'}: the first project (step 5) is not ready")
    checks = proj / "checks"
    for d in (proj / "labeled-data", checks):
        shutil.rmtree(d, ignore_errors=True)
    rng = np.random.default_rng(0)

    items, hidden = prepare_pferd(old, proj, checks, rng)
    split = {}
    if not args.no_h30:
        h_items, h_hidden, split = prepare_h30(proj, checks, rng, args.h30_points, args.h30_repeat)
        items += h_items
        hidden.update(h_hidden)
    (proj / "hidden_points.json").write_text(json.dumps(hidden), encoding="utf-8")
    (proj / "horse30_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")

    def count(src, sp):
        return sum(it["n"] for it in items if it["source"] == src and it["split"] == sp)
    print(f"\nTotal images: training PFERD {count('pferd', 'train')} + Horse-30 {count('horse30', 'train')}, "
          f"validation PFERD {count('pferd', 'val')} + Horse-30 {count('horse30', 'val')}; "
          f"images with hidden points: {len(hidden)}", flush=True)
    report = {"points": hp.POINTS, "args": vars(args), "items": items, "h30_map": H30_MAP, "h30_hidden": H30_HIDDEN,
              "h30_split": split}
    config_path = build_project(items, proj)
    print(f"\nProject: {config_path}", flush=True)
    if not args.skip_dataset:
        prev = backup_old_models(proj)
        if prev:
            print(f"Previous v2 training saved to {prev}", flush=True)
        print("Creating the DeepLabCut training set (with SuperAnimal weights)...", flush=True)
        report["dataset"] = make_training_dataset(config_path, items)
        print(f"  training: {report['dataset']['train_images']} images, validation: {report['dataset']['val_images']}",
              flush=True)
    (proj / "prep_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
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
