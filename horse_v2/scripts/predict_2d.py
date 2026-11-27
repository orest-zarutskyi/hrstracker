"""Horse / step 8: 2D keypoints of the fine-tuned network on every frame of PFERD videos, from all cameras of a trial.

    python predict_2d.py [--subject ID_5] [--trials 0003,0004,0009] [--pose-batch 16]

Frames are taken straight from the AVI (pferd_video.py), images are not written to disk.
Trials of horse 5 by default (by mocap): 0003 — walk and trot, 0004 — jump, 0009 — the fastest.
Result: <data_root>\\results\\2d_<horse>\\<trial>\\<video>.npz
  xy (frames, 54, 2) px, conf (frames, 54) network confidence, box (frames, 5) horse box + its confidence,
  bad (frames) — the frame could not be read.
Finished cameras are skipped on rerun: you can interrupt and start again.
Log: horse\\logs\\8_predict_2d.log
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
from common import data_root, start_log, trial_cameras, trials  # noqa: E402
from pferd_video import AviFrames  # noqa: E402

CHUNK = 200          # frames in memory at once (~1.3 GB at 1920x1088)


def pick_trials(sub: Path, wanted: str) -> list[str]:
    all_t = trials(sub)
    if not wanted:
        return all_t
    out = []
    for w in wanted.split(","):
        w = w.strip()
        hit = [t for t in all_t if t == w or t.endswith("_" + w)]
        if not hit:
            raise RuntimeError(f"no trial '{w}' in {sub} (available: {', '.join(all_t)})")
        out += hit
    return out


def model_paths(project: str = "horse54"):
    """Training folder, config, best snapshot of the keypoint network and detector.
    project: horse54 — first training, horse54v2 — second (the detector was not trained in it,
    the original SuperAnimal detector is used instead)."""
    import yaml
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.task import Task
    from eval_dlc import best_or_last

    proj = data_root() / "dlc" / project
    folders = sorted((proj / "dlc-models-pytorch").glob("iteration-*/*shuffle1/train"))
    if not folders:
        raise RuntimeError(f"no trained network in {proj}")
    folder = folders[-1]
    cfg = folder / "pytorch_config.yaml"
    points = yaml.safe_load(open(cfg, encoding="utf-8"))["metadata"]["bodyparts"]
    if list(points) != hp.POINTS:
        raise RuntimeError("the keypoint set of the trained network does not match horse_points.py")
    snap = best_or_last(get_model_snapshots, folder, Task.TOP_DOWN)
    if any(folder.glob("snapshot-detector*.pt")):
        det = Path(best_or_last(get_model_snapshots, folder, Task.DETECT))
    else:
        from video_2d import superanimal_path
        det = superanimal_path("fasterrcnn_resnet50_fpn_v2")
    return cfg, Path(snap), det


def build_runners(cfg, snap, det, device, pose_batch, det_max: int = 1):
    """det_max — how many boxes the detector keeps (more than one — to choose the horse box, box_track.py)."""
    from deeplabcut.pose_estimation_pytorch.apis.utils import (get_detector_inference_runner,
                                                               get_pose_inference_runner)
    pose = get_pose_inference_runner(model_config=str(cfg), snapshot_path=snap, batch_size=pose_batch,
                                     device=device, max_individuals=1)
    detector = get_detector_inference_runner(model_config=str(cfg), snapshot_path=det, batch_size=1,
                                             device=device, max_individuals=det_max)
    return pose, detector


def infer_frames(frames: list, pose, detector, n_points: int | None = None, tracker=None):
    """RGB frames (uint8) -> xy (n, K, 2), conf (n, K), box (n, 5). No horse or point — NaN / 0.
    K — number of network keypoints (54 for ours, 39 for SuperAnimal). tracker (box_track.BoxTracker) — picks
    one horse box out of several, otherwise the first (most confident) is taken."""
    n, K = len(frames), n_points or len(hp.POINTS)
    xy = np.full((n, K, 2), np.nan, np.float32)
    conf = np.zeros((n, K), np.float32)
    box = np.full((n, 5), np.nan, np.float32)
    dets = detector.inference(images=frames)
    if tracker is not None:
        from box_track import select
        dets = select(dets, tracker)
    preds = pose.inference(list(zip(frames, dets)))
    for i, (d, p) in enumerate(zip(dets, preds)):
        b, sc = d.get("bboxes"), d.get("bbox_scores")
        if b is not None and len(b):
            box[i, :4], box[i, 4] = b[0], sc[0]
        bp = p.get("bodyparts")
        if bp is None or len(bp) == 0:
            continue
        v = np.asarray(bp[0], np.float64)
        ok = np.isfinite(v).all(1) & (v[:, 2] > 0)
        xy[i, ok] = v[ok, :2]
        conf[i, ok] = v[ok, 2]
    return xy, conf, box


def run_video(video: Path, pose, detector, chunk: int = CHUNK, progress: str = "") -> dict:
    a = AviFrames(video)
    F, K = len(a), len(hp.POINTS)
    xy = np.full((F, K, 2), np.nan, np.float32)
    conf = np.zeros((F, K), np.float32)
    box = np.full((F, 5), np.nan, np.float32)
    bad = np.zeros(F, bool)
    with open(video, "rb") as fh:
        for s in range(0, F, chunk):
            frames = []
            for i in range(s, min(F, s + chunk)):
                img = a.read(i, fh)
                if img is None:
                    bad[i] = True
                    img = np.zeros((a.height or 1088, a.width or 1920, 3), np.uint8)
                frames.append(np.ascontiguousarray(img[..., ::-1]))        # BGR -> RGB, as in DeepLabCut
            e = s + len(frames)
            xy[s:e], conf[s:e], box[s:e] = infer_frames(frames, pose, detector)
            print(f"\r{progress}{e}/{F} frames", end="", flush=True)
    xy[bad] = np.nan
    conf[bad] = 0
    return {"xy": xy, "conf": conf, "box": box, "bad": bad, "fps": a.fps or 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="ID_5")
    ap.add_argument("--trials", default="0003,0004,0009", help="trial numbers, comma-separated; empty — all")
    ap.add_argument("--pose-batch", type=int, default=16)
    args = ap.parse_args()
    log = start_log("8_predict_2d.log")
    t0 = time.time()
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  2D keypoints from the videos of {args.subject} =====")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sub = data_root() / "PFERD" / args.subject
    todo = pick_trials(sub, args.trials)
    cfg, snap, det = model_paths()
    print(f"Network: {snap.name}, detector: {det.name}, device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    out_root = data_root() / "results" / f"2d_{args.subject}"
    jobs = [(tr, cid, v) for tr in todo for cid, v, _ in trial_cameras(sub, tr)]
    left = [(tr, cid, v) for tr, cid, v in jobs if not (out_root / tr / f"{v.stem}.npz").exists()]
    print(f"Trials: {', '.join(todo)}; videos {len(jobs)}, already done {len(jobs) - len(left)}, to compute {len(left)}")
    if not left:
        print("Everything is already computed.")
        return 0
    pose, detector = build_runners(cfg, snap, det, device, args.pose_batch)

    done_frames, t_run = 0, time.time()
    for n, (tr, cid, video) in enumerate(left, 1):
        t1 = time.time()
        res = run_video(video, pose, detector, progress=f"  [{n}/{len(left)}] {tr} camera {cid}: ")
        dt = time.time() - t1
        F = len(res["bad"])
        found = float((res["conf"] >= 0.5).mean())
        horse = float(np.isfinite(res["box"][:, 4]).mean())
        out = out_root / tr / f"{video.stem}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, xy=res["xy"], conf=res["conf"], box=res["box"], bad=res["bad"], fps=res["fps"],
                 points=np.array(hp.POINTS), camera=cid, snapshot=snap.name, detector=det.name)
        tmp.replace(out)
        done_frames += F
        rate = done_frames / (time.time() - t_run)
        rest = (len(left) - n) * (done_frames / n) / max(rate, 1e-6)
        print(f"\r  [{n}/{len(left)}] {tr} camera {cid}: {F} frames in {dt / 60:.1f} min ({F / dt:.1f} fps); "
              f"horse found in {100 * horse:.0f} % of frames, keypoints with confidence >= 0.5: {100 * found:.0f} %"
              + (f"; unread {int(res['bad'].sum())}" if res["bad"].any() else "")
              + (f". ~{rest / 60:.0f} min left" if n < len(left) else ""), flush=True)

    print(f"\nResult: {out_root}\nDone in {(time.time() - t0) / 60:.1f} min. Log: {log}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.")
        sys.exit(1)
