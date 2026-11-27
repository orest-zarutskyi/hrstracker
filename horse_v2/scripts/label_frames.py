"""HRStracker / fine-tuning, step 1: frames to label from one video and the network hints on them.

    python label_frames.py --video <video> --training <training folder> [--points <.points2d.npz file>]
                           [--n 50] [--thr 0.2] [--model ours54v2]

Which frames: varied in horse pose and appearance. The whole video is read; for each frame (at most ~3000 -
then every second or third) a downscaled image of the horse box (16x16, grayscale) and the pose from the network's
2D keypoints are taken, the frames are split into --n groups of similar ones (k-means), and the most typical frame of each group is picked.
Doubtful frames (frame_doubt.py: network unsure, keypoints jump, skeleton does not fit - by --skeleton) go
first: a share --doubt of them is taken (half by default, also varied in pose), and the reason ("doubt") is
written into the frame's label. The rest is as above, over the whole video.
Neighbouring picked frames are no closer than ~0.2 s. If labels for this video already exist, new frames are added
to them (checked ones are left alone), no closer than 0.2 s to the ones already taken.
--start / --end - take frames only from this range (frame numbers as in the video).
Hints: network keypoints with confidence >= --thr are set as "visible" (they need to be checked and corrected),
the others as "unknown" (the frame shows where the network placed them).
Frames are read sequentially, as in video_2d.py, so the frame number matches the number in the keypoints file.

Also (once): labeling examples - from the PFERD frame where the left and right sides are best visible
(training\\reference_L.jpg, reference_R.jpg + .json), so the labeling window shows where each keypoint is.

Writes: training\\frames\\<video name>_<tag>\\imgNNNNN.jpg + labels.json (format: own_labels.py).
Lines for the window: "@@progress <step> <done> <total>", "@@done <folder>".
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
import frame_doubt as fd  # noqa: E402
import horse_points as hp  # noqa: E402
import own_labels as ol  # noqa: E402

MAX_CANDIDATES = 3000
DOUBT_SHARE = 0.5
THUMB = 16
MIN_GAP_S = 0.2
JPEG_QUALITY = 95


def imwrite(path: Path, img: np.ndarray, quality: int = JPEG_QUALITY) -> None:
    """cv2.imwrite on Windows does not write to paths with non-ASCII letters - encode and write through Python ourselves."""
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not compress the frame to JPEG: {path}")
    Path(path).write_bytes(buf.tobytes())


def imread(path: Path):
    import cv2
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared distances between the rows of A (n, d) and B (m, d) -> (n, m), without an n x m x d array."""
    return np.maximum((A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None], 0)


def kmeans(X: np.ndarray, k: int, iters: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k-means with k-means++ initial centers. -> (group index of each row, centers)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    C = [X[rng.integers(n)]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
        C.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    lab = np.zeros(n, int)
    for _ in range(iters):
        new = sqdist(X, C).argmin(1)
        if np.array_equal(new, lab) and _:
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return lab, C


def pose_features(xy: np.ndarray, conf: np.ndarray, box: np.ndarray, thr: float) -> np.ndarray:
    """Pose in horse-box coordinates: (x - center) / size; invisible keypoints get 0 and a "missing" flag."""
    F = len(xy)
    out = np.zeros((F, len(hp.POINTS) * 3), np.float32)
    ok_box = np.isfinite(box[:, :4]).all(1) & (box[:, 2] > 1) & (box[:, 3] > 1)
    for i in np.flatnonzero(ok_box):
        x, y, w, h = box[i, :4]
        s = max(w, h)
        c = np.array([x + w / 2, y + h / 2])
        v = np.isfinite(xy[i]).all(1) & (conf[i] >= thr)
        p = np.zeros((len(hp.POINTS), 2), np.float32)
        p[v] = (xy[i][v] - c) / s
        out[i] = np.concatenate([p.ravel(), v.astype(np.float32)])
    return out


def thumb(img: np.ndarray, box) -> np.ndarray:
    import cv2
    H, W = img.shape[:2]
    if box is not None and np.isfinite(box[:4]).all() and box[2] > 4 and box[3] > 4:
        x, y, w, h = box[:4]
        x0, y0 = int(max(0, x)), int(max(0, y))
        x1, y1 = int(min(W, x + w)), int(min(H, y + h))
        if x1 - x0 > 4 and y1 - y0 > 4:
            img = img[y0:y1, x0:x1]
    g = cv2.cvtColor(cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32).ravel()
    return (g - g.mean()) / (g.std() + 1e-6)


def pick(feats: np.ndarray, cand: np.ndarray, n: int, taken: list[int], gap: int) -> list[int]:
    """n frames from the candidates cand (frame numbers), no closer than gap to taken and to each other."""
    if len(cand) == 0 or n <= 0:
        return []
    k = min(n, len(cand))
    lab, C = kmeans(feats, k)
    chosen: list[int] = []
    used = list(taken)

    def free(f):
        return all(abs(f - u) >= gap for u in used)
    order = np.argsort([-(lab == j).sum() for j in range(k)])            # big groups first
    for j in order:
        m = np.flatnonzero(lab == j)
        if len(m) == 0:
            continue
        d = ((feats[m] - C[j]) ** 2).sum(1)
        for t in m[np.argsort(d)]:
            if free(int(cand[t])):
                chosen.append(int(cand[t]))
                used.append(int(cand[t]))
                break
    if len(chosen) < k:                                                  # top-up: the frames least similar to the ones taken
        rest = [t for t in range(len(cand)) if free(int(cand[t]))]
        sel = [list(cand).index(c) for c in chosen] or [0]
        dmin = sqdist(feats[rest], feats[sel]).min(1) if rest else np.zeros(0)
        for t in np.array(rest)[np.argsort(-dmin)] if rest else []:
            if len(chosen) >= k:
                break
            if free(int(cand[t])):
                chosen.append(int(cand[t]))
                used.append(int(cand[t]))
    return sorted(chosen)


def ensure_reference(training: Path) -> None:
    """Labeling examples from PFERD (project horse54v2): the frame with the best visible left and right side."""
    if (training / "reference_L.json").exists() and (training / "reference_R.json").exists():
        return
    try:
        import cv2
        import pandas as pd
        from common import data_root
        proj = data_root() / "dlc" / "horse54v2"
        rep = json.loads((proj / "prep_report.json").read_text(encoding="utf-8"))
        hidden = {k: set(v) for k, v in json.loads((proj / "hidden_points.json").read_text(encoding="utf-8")).items()}
    except Exception as e:  # noqa: BLE001
        print(f"Labeling examples not made (no horse54v2 project?): {e}", flush=True)
        return
    items = [it for it in rep.get("items", []) if it.get("source") == "pferd"][:40]
    best = {"L": (-1, None), "R": (-1, None)}
    for it in items:
        try:
            df = pd.read_hdf(proj / "labeled-data" / it["stem"] / "CollectedData_pferd.h5")
        except Exception:  # noqa: BLE001
            continue
        xy = df.to_numpy(float).reshape(len(df), len(hp.POINTS), 2)
        for r, idx in enumerate(df.index):
            key = f"labeled-data/{it['stem']}/{idx[2]}"
            hid = hidden.get(key, set())
            fin = np.isfinite(xy[r]).all(1)
            for side in ("L", "R"):
                score = sum(1 for j, p in enumerate(hp.POINTS) if fin[j] and j not in hid and hp.SIDE[p] in (side, None))
                if score > best[side][0]:
                    best[side] = (score, (proj / "labeled-data" / it["stem"] / idx[2], xy[r].copy(), hid,
                                          f"PFERD {it['subject']} {it['trial']} camera {it['cam']}"))
    training.mkdir(parents=True, exist_ok=True)
    for side, (score, rec) in best.items():
        if rec is None:
            continue
        img_path, xy, hid, src = rec
        img = imread(img_path)
        if img is None:
            continue
        fin = np.isfinite(xy).all(1)
        lo, hi = np.nanmin(xy[fin], 0), np.nanmax(xy[fin], 0)
        pad = 0.12 * (hi - lo).max()
        x0, y0 = [int(max(0, v)) for v in lo - pad]
        x1, y1 = int(min(img.shape[1], hi[0] + pad)), int(min(img.shape[0], hi[1] + pad))
        crop = img[y0:y1, x0:x1]
        s = min(1.0, 900 / max(crop.shape[:2]))
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
        pts = [[float((x - x0) * s), float((y - y0) * s)] if f else None for (x, y), f in zip(xy, fin)]
        imwrite(training / f"reference_{side}.jpg", crop, 90)
        (training / f"reference_{side}.json").write_text(json.dumps(
            {"points": pts, "hidden": [j in hid for j in range(len(hp.POINTS))], "source": src},
            ensure_ascii=False), encoding="utf-8")
    print("Labeling examples: " + ", ".join(f"{s} - {best[s][1][3]}" for s in best if best[s][1]), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--training", required=True, help="training folder (frames\\<video> inside it)")
    ap.add_argument("--points", default="", help="2D keypoints file of this video (hints and pose for frame selection)")
    ap.add_argument("--n", type=int, default=50, help="how many frames to add")
    ap.add_argument("--thr", type=float, default=0.2, help="confidence threshold: above it the hint is \"visible\"")
    ap.add_argument("--model", default="", help="which network placed the keypoints (recorded in the labels)")
    ap.add_argument("--start", type=int, default=0, help="take frames no earlier than this")
    ap.add_argument("--end", type=int, default=None, help="and no later than this (inclusive)")
    ap.add_argument("--skeleton", default="", help="skeleton of this video (*_horse_2d.npz): where it does not fit is doubtful")
    ap.add_argument("--doubt", type=float, default=DOUBT_SHARE, help="share of doubtful frames among the new ones (0 - off)")
    args = ap.parse_args()
    from common import start_log
    log = start_log("horse_app_label.log")
    import cv2

    t0 = time.time()
    video, training = Path(args.video), Path(args.training)
    folder = ol.folder_for(training, video)
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  frames to label: {video.name} =====", flush=True)
    xy = conf = box = None
    snapshot = ""
    if args.points and Path(args.points).exists():
        d = np.load(args.points, allow_pickle=False)
        if [str(x) for x in d["points"]] == hp.POINTS:
            xy, conf, box = d["xy"].astype(np.float64), d["conf"].astype(np.float64), d["box"].astype(np.float64)
            snapshot = str(d["snapshot"]) if "snapshot" in d.files else ""
        else:
            print("Keypoints are not 54-point (SuperAnimal?) - no hints", flush=True)
    else:
        print("This video has no 2D keypoints - no hints, frames chosen by appearance only", flush=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if xy is not None:
        total = max(total, len(xy))
    lo = max(0, args.start)                                    # frame range lo..hi (inclusive)
    hi = args.end if args.end is not None else (total - 1 if total else 10 ** 9)
    span = max(1, (min(hi, total - 1) if total else hi) - lo + 1)
    step = max(1, int(np.ceil(span / MAX_CANDIDATES)))
    data = ol.load(folder) or {}
    old = data.get("frames", [])
    taken = [int(f["frame"]) for f in old]
    gap = max(1, int(round(MIN_GAP_S * fps)))
    if args.n * gap * 1.5 > span:                              # short video (range): frames closer together
        gap = max(1, int(span / (1.5 * args.n)))

    # pass 1: candidate features
    cand, th = [], []
    i, W, H = 0, 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        if i > hi:
            break
        if i >= lo and (i - lo) % step == 0:
            has_box = box is not None and i < len(box) and np.isfinite(box[i, :4]).all()
            if box is None or has_box:
                cand.append(i)
                th.append(thumb(img, box[i] if has_box else None))
        i += 1
        if i % 100 == 0:
            print(f"@@progress 1 {i} {max(total, i)}", flush=True)
    cap.release()
    n_read = i
    if n_read == 0:
        raise RuntimeError(f"no frame of the video could be read: {video}")
    cand = np.array(cand, int)
    if len(cand) == 0:
        raise RuntimeError("no frames with a detected horse in the selected range - first compute 2D keypoints there "
                           "(\"Run\") or choose another range")
    feats = np.array(th, np.float32)
    feats /= np.sqrt((feats.var(0).sum()) + 1e-9)
    if xy is not None:
        pf = pose_features(xy[cand], conf[cand], box[cand], args.thr)
        pf /= np.sqrt(pf.var(0).sum() + 1e-9)
        feats = np.concatenate([feats, pf], 1)
    # time is a weak feature, so that frames spread over the clip
    feats = np.concatenate([feats, 0.5 * (cand / max(n_read, 1))[:, None].astype(np.float32)], 1)
    free = np.array([all(abs(c - t) >= gap for t in taken) for c in cand], bool)
    why = {}                                                   # doubtful: frame -> reason
    if xy is not None and args.doubt > 0:
        rep, f0 = None, 0
        if args.skeleton and Path(args.skeleton).exists():
            s = np.load(args.skeleton, allow_pickle=False)
            if "reproj_px" in s.files:
                rep, f0 = s["reproj_px"], int(s["frame0"]) if "frame0" in s.files else 0
        score, reason = fd.doubt(xy, conf, box, args.thr, rep, f0)
        sus = free & (score[np.minimum(cand, len(score) - 1)] >= fd.DOUBT_Z) & (cand < len(score))
        nd = min(int(round(args.n * args.doubt)), int(sus.sum()))
        for f in pick(feats[sus], cand[sus], nd, taken, gap):
            why[f] = fd.REASONS[int(reason[f])]
        print(f"Doubtful frames in the range: {int(sus.sum())} of {len(cand)} candidates; taken {len(why)}"
              + (" (skeleton included)" if rep is not None else " (no skeleton - keypoints only)"), flush=True)
    new = sorted(set(why) | set(pick(feats[free], cand[free], args.n - len(why), taken + list(why), gap)))
    print(f"Video: {W}x{H}, {fps:.2f} fps, {n_read} frames; candidates {len(cand)} (every {step}th"
          + (", horse only" if box is not None else "") + f"); chosen {len(new)}, no closer than {gap} frames "
          f"to each other" + (f"; already had {len(old)}" if old else ""), flush=True)

    # pass 2: write the frames (sequentially - numbers match the keypoints file)
    folder.mkdir(parents=True, exist_ok=True)
    want_set = set(new)
    cap = cv2.VideoCapture(str(video))
    i = done = 0
    while want_set:
        ok, img = cap.read()
        if not ok:
            break
        if i in want_set:
            imwrite(folder / f"img{i:05d}.jpg", img)
            want_set.discard(i)
            done += 1
            print(f"@@progress 2 {done} {len(new)}", flush=True)
        i += 1
    cap.release()
    if want_set:
        print(f"WARNING: frames not read: {sorted(want_set)}", flush=True)
        new = [f for f in new if f not in want_set]

    frames = list(old)
    for f in new:
        pred = [None] * len(hp.POINTS)
        cf = [0.0] * len(hp.POINTS)
        state = ["u"] * len(hp.POINTS)
        if xy is not None and f < len(xy):
            for j in range(len(hp.POINTS)):
                if np.isfinite(xy[f, j]).all() and conf[f, j] > 0:
                    pred[j] = [round(float(xy[f, j, 0]), 2), round(float(xy[f, j, 1]), 2)]
                    cf[j] = round(float(conf[f, j]), 3)
                    if conf[f, j] >= args.thr:
                        state[j] = "v"
        frames.append({"frame": int(f), "file": f"img{f:05d}.jpg", "status": "todo", "state": "".join(state),
                       "xy": [list(p) if p else None for p in pred], "pred": pred, "conf": cf,
                       **({"doubt": why[f]} if f in why else {})})
    frames.sort(key=lambda r: r["frame"])
    data.update({"version": 1, "video": str(video), "size": [W, H], "fps": float(fps), "points": hp.POINTS,
                 "frames": frames})
    data.setdefault("model", args.model)
    data.setdefault("snapshot", snapshot)
    data["thr"] = args.thr
    ol.save(folder, data)
    ensure_reference(training)
    d, n = ol.counts(data)
    print(f"Labels: {folder} - {n} frames, {d} checked. Done in {time.time() - t0:.0f} s. Log: {log}", flush=True)
    print(f"@@done {folder}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed; I will read the log myself.", flush=True)
        sys.exit(1)
