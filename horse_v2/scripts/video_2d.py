"""HRStracker: 2D keypoints on an ordinary video (mp4, mov, avi, mkv…), no calibration.

    python video_2d.py --out <folder> <video> [<video> ...] [--pose ours54vid|ours54ft|ours54v2|ours54|sa39]
                       [--detector superanimal|coco_horse|pferd] [--pose-batch 16] [--start N] [--end M]

--start / --end — compute only frames N..M (inclusive); the file keeps all frames of the video, results computed
earlier outside the range are not erased, done (frames) — where keypoints exist.

Keypoint model (--pose):
- ours54vid — fine-tuned for this video (finetune.py --video, project horse54vid_<video label>): each video
  has its own; a video without such a network is skipped;
- ours54ft — fine-tuned on own frames (labeling window + finetune.py, project horse54ft): starts from v2, 54 keypoints.
  The best snapshot by own held-out frames is taken;
- ours54v2 — second training (PFERD + Horse-30, hidden points learned as "not visible"), 54 keypoints.
  The best snapshot from the horse54v2 training folder at launch time is taken — including while training is still running.
  Its confidence is lower than the first one's: the default threshold in the window is 0.2 (measured 14.10 on a trial);
- ours54 — first training (PFERD only), 54 horse skeleton keypoints;
- sa39 — original SuperAnimal-Quadruped without fine-tuning, 39 common quadruped keypoints
  (per leg only "hip", "knee", "paw"). For comparison; it always uses its own detector.
Detector (--detector, finds the horse in the frame, keypoints are placed inside its box):
- superanimal — original SuperAnimal-Quadruped detector, trained on thousands of different animal photos.
  Also boxes a person next to the horse (on PFERD sometimes with confidence 1.00);
- coco_horse — torchvision detector trained on COCO, only the class "horse": it assigns people
  to its "person" class. On first launch torchvision downloads its weights (~170 MB);
- pferd — fine-tuned on PFERD (3 epochs on horse 1 and the pony). On internet videos on 14.10 it boxed a shadow
  or part of the legs instead of the horse in half of the frames. ours54v2 has no detector of its own — superanimal is used.
The detector returns up to 5 boxes, and box_track.py picks the one horse box per frame (it sticks to the previous one).

For each video: <folder>\\<video name>_<path label>[.sa39].points2d.npz
  xy (frames, K, 2) px, conf (frames, K) network confidence, box (frames, 5) horse box + its confidence,
  fps, size (width, height), points (names of K keypoints), model, video, snapshot, detector.
Lines for the HRStracker window: "@@progress <video index> <frame> <frames>", "@@done <video index> <file>".
Launched by the HRStracker window (horse\\app\\horse_app.py); can also be run by hand. Log: horse\\logs\\horse_app_2d.log
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402

FRAME_BYTES_IN_MEMORY = 1.2e9        # how many frames to hold in memory at once (~200 frames of 1920x1080)
POSE_MODELS = ("ours54vid", "ours54ft", "ours54v2", "ours54", "sa39")
PROJECTS = {"ours54": "horse54", "ours54v2": "horse54v2", "ours54ft": "horse54ft"}   # ours54vid — per video
MODEL_TEXT = {"ours54": "first", "ours54v2": "second (v2)", "ours54ft": "fine-tuned on own frames",
              "ours54vid": "fine-tuned for this video"}


def result_path(out_dir: Path, video: Path, pose: str = "ours54") -> Path:
    """Keypoint file for a video and model. The path label keeps equal names from different folders from overwriting each other."""
    tag = hashlib.md5(str(Path(video).resolve()).lower().encode("utf-8")).hexdigest()[:6]
    suffix = "" if pose == "ours54" else f".{pose}"
    return Path(out_dir) / f"{Path(video).stem}_{tag}{suffix}.points2d.npz"


def superanimal_path(name: str) -> Path:
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path
    p = Path(get_super_animal_snapshot_path("superanimal_quadruped", name, download=False))
    if not p.exists():
        raise RuntimeError(f"SuperAnimal weights not found: {p} (they ship inside dlc_env)")
    return p


DET_MAX = 5


def coco_horse_detector(device: str, cfg):
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_filtered_coco_detector_inference_runner
    return get_filtered_coco_detector_inference_runner(
        model_name="fasterrcnn_resnet50_fpn_v2", category_id=19, batch_size=1, device=device,   # 19 = horse in COCO
        box_score_thresh=0.3, max_individuals=DET_MAX, color_mode="RGB", model_config=cfg)


def build_superanimal(device: str, pose_batch: int):
    """Original SuperAnimal-Quadruped with its detector — same as "before" in step 7 (eval_dlc.py)."""
    from deeplabcut.pose_estimation_pytorch.apis.utils import (get_detector_inference_runner,
                                                               get_pose_inference_runner)
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import load_super_animal_config
    cfg = load_super_animal_config("superanimal_quadruped", "hrnet_w32", "fasterrcnn_resnet50_fpn_v2",
                                   max_individuals=1, device=device)
    cfg["metadata"]["individuals"] = ["animal0"]
    cfg["detector"]["model"]["box_score_thresh"] = 0.6
    snap, det = superanimal_path("hrnet_w32"), superanimal_path("fasterrcnn_resnet50_fpn_v2")
    pose = get_pose_inference_runner(model_config=cfg, snapshot_path=snap, batch_size=pose_batch,
                                     device=device, max_individuals=1)
    detector = get_detector_inference_runner(model_config=cfg, snapshot_path=det, batch_size=1,
                                             device=device, max_individuals=DET_MAX)
    return pose, detector, list(cfg["metadata"]["bodyparts"]), snap, det


# The detector errs in two ways, and then the keypoint network does not see the horse at all. Measured 02.11, PFERD ID_5 0003 (black
# horse, 150 px): SuperAnimal did not find it in 52 % of frames on one camera, and on some others gave a full-frame box
# (1640×845) with confidence 1.0; COCO "horse" misses 1 %, does not box people. On such frames the depth from two
# cameras broke down (pelvis +36–42 cm per frame). So after the main pass, on any video and without settings:
# (1) COCO checks every frame: boxes agree (REFILL_SAME_IOU) — the frame is unchanged; the main one found nothing or the boxes
# differ — the COCO box is taken and its keypoints computed; (2) frames still without a box or with weak keypoints
# (fewer than REFILL_WEAK confident), up to REFILL_GAP in a row, — a box from neighboring frames with confident keypoints; the result
# is kept only if there are more confident keypoints. No COCO weights and no internet — only (2).
REFILL_GAP = 30
REFILL_SAME_IOU = 0.3
REFILL_WEAK = 0.3          # share of keypoints with confidence >= REFILL_CONF
REFILL_CONF = 0.2
REFILL_SCORE = 0.3         # this "box confidence" is given to a box from neighboring frames


def _interp_boxes(box: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Box (n, 4) from neighboring good frames in a gap of up to REFILL_GAP frames; otherwise NaN."""
    out = np.full((len(box), 4), np.nan)
    have = np.flatnonzero(good)
    for a, b in zip(have, have[1:]):
        if 1 < b - a <= REFILL_GAP + 1:
            k = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            out[a + 1:b] = box[a, :4] * (1 - k) + box[b, :4] * k
    return out


def _frames_at(video: Path, first: int, wanted: np.ndarray, chunk: int):
    """RGB frames numbered first + wanted (ascending), in batches: read sequentially, as in the main pass."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    i, idx, frames = 0, [], []
    try:
        for w in wanted:
            while i < first + w:
                if not cap.grab():
                    return
                i += 1
            ok, img = cap.read()
            if not ok:
                return
            i += 1
            idx.append(int(w))
            frames.append(np.ascontiguousarray(img[..., ::-1]))
            if len(frames) >= chunk:
                yield idx, frames
                idx, frames = [], []
        if frames:
            yield idx, frames
    finally:
        cap.release()


def _pose_on(frames: list, idx: list, boxes: np.ndarray, scores: np.ndarray, pose, xy, conf, box,
             only_better: bool = False) -> int:
    """Network keypoints for the given boxes -> into xy, conf, box on frames idx. only_better — only if there are more
    confident keypoints than before. -> how many frames were replaced."""
    dets = [{"bboxes": boxes[k:k + 1].astype(np.float32), "bbox_scores": scores[k:k + 1].astype(np.float32)}
            for k in range(len(frames))]
    done = 0
    for k, p in enumerate(pose.inference(list(zip(frames, dets)))):
        i = idx[k]
        bp = p.get("bodyparts")
        if bp is None or len(bp) == 0:
            continue
        v = np.asarray(bp[0], np.float64)
        ok = np.isfinite(v).all(1) & (v[:, 2] > 0)
        c = np.zeros(xy.shape[1], conf.dtype)
        c[ok] = v[ok, 2]
        if only_better and (c >= REFILL_CONF).sum() <= (conf[i] >= REFILL_CONF).sum():
            continue
        xy[i] = np.nan
        xy[i, ok] = v[ok, :2]
        conf[i] = c
        box[i, :4], box[i, 4] = boxes[k], scores[k]
        done += 1
    return done


def refill_missing(video: Path, first: int, xy, conf, box, pose, fallback, chunk: int) -> tuple[int, int]:
    """Check boxes and return keypoints on bad frames (see REFILL_GAP). fallback — () -> COCO detector or None.
    -> (frames by COCO box, frames by box from neighbors)."""
    from box_track import BoxTracker, iou_xywh
    n_det = n_int = 0
    det = None
    if fallback is not None:
        try:
            det = fallback()
        except Exception as e:  # noqa: BLE001 — no weights and no internet: make do with boxes from neighbors
            print(f"  COCO detector unavailable: {e}", flush=True)
    if det is not None:
        tracker = BoxTracker()
        for idx, frames in _frames_at(video, first, np.arange(len(box)), chunk):
            take_f, take_i, take_b, take_s = [], [], [], []
            for k, d in enumerate(det.inference(images=frames)):
                b = np.asarray(d.get("bboxes", np.zeros((0, 4))), np.float64).reshape(-1, 4)
                sc = np.asarray(d.get("bbox_scores", np.zeros(0)), np.float64).reshape(-1)
                j = tracker.pick(b, sc)
                if j is None:
                    continue
                cur = box[idx[k]]
                if np.isfinite(cur[4]) and iou_xywh(b[j:j + 1], cur[:4])[0] >= REFILL_SAME_IOU:
                    continue
                take_f.append(frames[k])
                take_i.append(idx[k])
                take_b.append(b[j])
                take_s.append(sc[j])
            if take_f:
                n_det += _pose_on(take_f, take_i, np.array(take_b), np.array(take_s), pose, xy, conf, box)
    good = np.isfinite(box[:, 4]) & ((conf >= REFILL_CONF).mean(1) >= REFILL_WEAK)
    ref = _interp_boxes(box, good)
    rest = np.flatnonzero(~good & np.isfinite(ref).all(1))
    for idx, frames in _frames_at(video, first, rest, chunk):
        n_int += _pose_on(frames, idx, ref[idx], np.full(len(idx), REFILL_SCORE), pose, xy, conf, box, only_better=True)
    return n_det, n_int


def _previous(out: Path, points: list[str]) -> dict | None:
    """Already computed keypoints of this video by this model — so that computing a range does not erase the rest."""
    try:
        d = np.load(out, allow_pickle=False)
        if [str(x) for x in d["points"]] != list(points):
            return None
        xy, conf, box = d["xy"], d["conf"], d["box"]
        done = d["done"] if "done" in d.files else np.ones(len(xy), bool)       # old files — the whole clip
        return {"xy": xy, "conf": conf, "box": box, "done": done.astype(bool)}
    except (OSError, ValueError, KeyError):
        return None


def run(video: Path, out: Path, k: int, pose, detector, points: list[str], names: tuple[str, str],
        model: str, start: int = 0, end: int | None = None, fallback=None) -> None:
    """start / end — frame range (end inclusive; None — to the end). Frames are read sequentially from the start
    (before the range — without decoding), so the numbers match the other scripts. The file holds all frames of the
    video: outside the range what was computed earlier stays (or empty); done (frames) — where keypoints are computed."""
    import cv2
    from box_track import BoxTracker
    from predict_2d import infer_frames

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"video cannot be opened: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    chunk = max(16, int(FRAME_BYTES_IN_MEMORY / max(w * h * 3, 1)))
    start = max(0, int(start))
    stop = None if end is None else int(end) + 1
    want = (stop if stop is not None else max(total, start + 1)) - start
    part = start > 0 or (stop is not None and stop < total)
    print(f"Video {k + 1}: {video.name} — {w}x{h}, {fps:.2f} fps, ~{total} frames"
          + (f"; range {start}–{(stop or total) - 1}" if part else ""), flush=True)
    i = 0
    while i < start and cap.grab():
        i += 1
    if i < start:
        raise RuntimeError(f"video has fewer than {start} frames: {video}")
    xs, cs, bs = [], [], []
    t0, n = time.time(), 0
    tracker = BoxTracker()
    while True:
        frames = []
        while len(frames) < chunk and (stop is None or i < stop):
            ok, img = cap.read()
            if not ok:
                break
            frames.append(np.ascontiguousarray(img[..., ::-1]))             # BGR -> RGB, as in DeepLabCut
            i += 1
        if not frames:
            break
        h, w = frames[0].shape[:2]
        x, c, b = infer_frames(frames, pose, detector, n_points=len(points), tracker=tracker)
        xs.append(x)
        cs.append(c)
        bs.append(b)
        n += len(frames)
        print(f"@@progress {k} {n} {max(want, n)}", flush=True)
    cap.release()
    if n == 0:
        raise RuntimeError(f"no frame of the video could be read: {video}")
    xy, conf, box = np.concatenate(xs), np.concatenate(cs), np.concatenate(bs)
    found = float(np.isfinite(box[:, 4]).mean())
    n_det, n_int = refill_missing(video, start, xy, conf, box, pose, fallback, chunk)
    old = _previous(out, points) if part else None
    L = max(total, start + n, len(old["xy"]) if old else 0)
    full_xy = np.full((L, len(points), 2), np.nan, np.float32)
    full_conf = np.zeros((L, len(points)), np.float32)
    full_box = np.full((L, 5), np.nan, np.float32)
    done = np.zeros(L, bool)
    if old:
        m = len(old["xy"])
        full_xy[:m], full_conf[:m], full_box[:m], done[:m] = old["xy"], old["conf"], old["box"], old["done"]
    full_xy[start:start + n], full_conf[start:start + n], full_box[start:start + n] = xy, conf, box
    done[start:start + n] = True
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name.replace(".points2d.npz", ".tmp.npz"))
    np.savez(tmp, xy=full_xy, conf=full_conf, box=full_box, done=done, fps=fps, size=np.array([w, h]),
             points=np.array(points), model=model, video=str(video), snapshot=names[0], detector=names[1])
    tmp.replace(out)
    dt = time.time() - t0
    horse = float(np.isfinite(box[:, 4]).mean())
    if n_det or n_int:
        print(f"  main detector found the horse in {100 * found:.0f} % of frames; replaced: by COCO box {n_det}, "
              f"by box from neighboring frames {n_int}", flush=True)
    print(f"  {n} frames in {dt / 60:.1f} min ({n / dt:.1f} fps); horse found in {100 * horse:.0f} % of frames, "
          f"keypoints with confidence >= 0.5: {100 * float((conf >= 0.5).mean()):.0f} %"
          + (f"; frames computed in total {int(done.sum())} of {L}" if part else ""), flush=True)
    print(f"@@done {k} {out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pose", choices=POSE_MODELS, default="ours54")
    ap.add_argument("--pose-batch", type=int, default=16)
    ap.add_argument("--detector", choices=("superanimal", "coco_horse", "pferd"), default="superanimal")
    ap.add_argument("--start", type=int, default=0, help="first frame of the range")
    ap.add_argument("--end", type=int, default=None, help="last frame of the range (inclusive); none — to the end")
    args = ap.parse_args()
    from common import start_log
    log = start_log("horse_app_2d.log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  HRStracker: 2D keypoints ({args.pose}) =====", flush=True)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.pose == "ours54vid":                                        # each video has its own network
        import own_labels as ol
        for k, v in enumerate(args.videos):
            v = Path(v)
            try:
                pose, detector, points, snap, det, what = build_ours(args, device, ol.video_project(v))
            except RuntimeError as e:
                print(f"{v.name}: no network for this video ({e}) — skipping", flush=True)
                continue
            print(f"{v.name}: network {snap.name} ({what}), detector {det.name}", flush=True)
            run(v, result_path(Path(args.out), v, args.pose), k, pose, detector, points, (snap.name, det.name),
                args.pose, args.start, args.end, make_fallback(args, device, ol.video_project(v)))
            del pose, detector
            if device == "cuda":
                torch.cuda.empty_cache()
        print(f"Done. Log: {log}", flush=True)
        return 0
    if args.pose == "sa39":
        pose, detector, points, snap, det = build_superanimal(device, args.pose_batch)
        what = "SuperAnimal without fine-tuning"
    else:
        pose, detector, points, snap, det, what = build_ours(args, device, PROJECTS[args.pose])
    print(f"Network: {snap.name}, detector: {det.name} ({what}), keypoints {len(points)}, device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " — very slow without a GPU"),
          flush=True)
    fallback = make_fallback(args, device, PROJECTS[args.pose]) if args.pose != "sa39" else None
    for k, v in enumerate(args.videos):
        v = Path(v)
        run(v, result_path(Path(args.out), v, args.pose), k, pose, detector, points, (snap.name, det.name),
            args.pose, args.start, args.end, fallback)
    print(f"Done. Log: {log}", flush=True)
    return 0


def make_fallback(args, device: str, project: str):
    """COCO detector for refill_missing: () -> detector (created once). None — the main one is COCO already."""
    if args.detector == "coco_horse":
        return None
    made = []

    def get():
        if not made:
            from predict_2d import model_paths
            made.append(coco_horse_detector(device, str(model_paths(project)[0])))
        return made[0]
    return get


def build_ours(args, device: str, project: str):
    """Our project keypoint network + detector -> (pose, detector, points, snap, det, label)."""
    from predict_2d import build_runners, model_paths
    cfg, snap, det = model_paths(project)
    if args.pose != "ours54" and args.detector == "pferd":            # v2 and the fine-tuned one have no detector of their own
        print("The PFERD detector exists only for the v1 model — using the generic one (SuperAnimal)", flush=True)
        args.detector = "superanimal"
    if args.detector == "superanimal":
        det = superanimal_path("fasterrcnn_resnet50_fpn_v2")
    pose, detector = build_runners(cfg, snap, det, device, args.pose_batch, det_max=DET_MAX)
    if args.detector == "coco_horse":
        print("COCO \"horse\" detector: torchvision will download the weights on first launch (~170 MB)...", flush=True)
        detector = coco_horse_detector(device, str(cfg))
        det = Path("torchvision_fasterrcnn_resnet50_fpn_v2_coco_horse")
    points = list(hp.POINTS)
    what = f"{MODEL_TEXT[args.pose]}, ours, detector {args.detector}"
    return pose, detector, points, snap, det, what


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.", flush=True)
        sys.exit(1)
