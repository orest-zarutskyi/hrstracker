"""Horse / step 7: "before/after" measurement on horse 5, which the network has not seen.

    python eval_dlc.py [--subject ID_5] [--max-images 6000]

On the same frames of horse 5 (prepared by step 5, or, if it was still downloading then, by this step):
- "before": the ready-made SuperAnimal-Quadruped, its points mapped to PFERD markers the way
  step 3 determined on DEMO (the mapping is not fitted on horse 5);
- "after": our fine-tuned network, 54 keypoints, the best snapshot by validation.
The answers are the PFERD 2D keypoints; hidden far-side points are not counted (as in training).

Metrics per point:
- hit: share of points found by the network (confidence >= 0.5) and closer than 1/4 of the radius bone;
- error, cm and px: median over found points;
- found: share of frames where the network placed the point at all;
- mixes left/right: share of found points that are closer to the mirrored marker.
Result: <data_root>\\results\\eval_ID_5_hoof<hoof marker number>\\ (report.csv, regions.csv, compare_before_after.csv, overlays\\)
Log: horse\\logs\\7_eval.log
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
from common import data_root, load_kp2d, start_log, strip_subject, trial_cameras, trials  # noqa: E402

MIN_LIK = 0.5
HIT = "hit (< 1/4 bone, counting not found)"
# markers of one hoof: a SuperAnimal point on the hoof is compared with the hoof point that exists in the set
HOOF_FRONT = ("Hoof_Front_71", "Hoof_Back_72", "Hoof_Side_73")
HOOF_HIND = ("Hoof_Front_74", "Hoof_Back_75", "Hoof_Side_76")
MIN_FOUND, RELIABLE_MAX = 0.1, 1.0   # the same "reliable match" rule as in step 3
REGIONS = {
    "legs": lambda n: hp.REGION[n] == "lower_leg" or any(s in n for s in (
        "Shoulder", "Elbow", "Hip", "Stifle")),
    "head": lambda n: hp.REGION[n] == "head" or n in ("C_Poll_1", "C_Forehead_2"),
    "neck": lambda n: hp.REGION[n] == "neck",
    "back and tail": lambda n: n.startswith(("C_Back", "C_Tail", "C_Chest")),
    "pelvis": lambda n: "Pelvis" in n,
}


def mirror(name: str) -> str | None:
    """Marker from the other side: L_ <-> R_, LF_ <-> RF_, LH_ <-> RH_."""
    for a, b in (("LF_", "RF_"), ("LH_", "RH_"), ("L_", "R_")):
        if name.startswith(a):
            return b + name[len(a):]
        if name.startswith(b):
            return a + name[len(b):]
    return None


def ensure_eval_set(subject: str) -> None:
    """If step 5 did not prepare the horse's frames for measurement (it was still downloading), prepare them here
    with the same settings as step 5 had."""
    folder = data_root() / "eval" / subject.replace("/", "_")
    if (folder / ".ready").exists():
        return
    import argparse as _ap
    import prep_dlc
    if not prep_dlc.subject_ready(subject):
        raise RuntimeError(f"{subject} is not downloaded or unpacked yet: wait for step 4 to finish")
    proj = data_root() / "dlc" / "horse54"
    rep = json.loads((proj / "prep_report.json").read_text(encoding="utf-8"))
    a = rep["args"]
    ns = _ap.Namespace(min_gap=a["min_gap"], max_per_trial=a["max_per_trial"],
                       hide_lower_legs=a["hide_lower_legs"], val_from="")
    print(f"Preparing {subject} frames for measurement (step 5 settings: {a['min_gap']} s, up to {a['max_per_trial']} frames per trial)...")
    prep_dlc.prepare_test(subject, ns, proj / "checks", np.random.default_rng(0))


def load_eval_set(subject: str, max_images: int, rng) -> list[dict]:
    ensure_eval_set(subject)
    folder = data_root() / "eval" / subject.replace("/", "_")
    items = []
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        lab = np.load(d / "labels.npz", allow_pickle=False)
        if list(lab["points"]) != hp.POINTS:
            raise RuntimeError(f"measurement frames in {folder} were prepared for a different set of points: run step 5")
        for i, (name, good) in enumerate(zip(lab["names"], lab["good"])):
            if good and (d / str(name)).exists():
                items.append({"stem": d.name, "image": str(d / str(name)), "i": i,
                              "xy": lab["xy"][i], "all": lab["kp2d_all"][i],
                              "labels_all": [strip_subject(x) for x in lab["labels_all"]]})
    if len(items) > max_images:
        sel = np.sort(rng.choice(len(items), max_images, replace=False))
        items = [items[i] for i in sel]
    return items


def radius_cm(subject: str) -> float:
    sub = data_root() / "PFERD" / subject
    vals = []
    for tr in trials(sub):
        kp = load_kp2d(trial_cameras(sub, tr)[0][2])
        lab = kp["labels"]
        for s in ("L", "R"):
            if f"{s}_ElbowJoint_22" in lab and f"{s}_CarpalJoint_23" in lab:
                a, b = lab.index(f"{s}_ElbowJoint_22"), lab.index(f"{s}_CarpalJoint_23")
                vals.append(np.nanmedian(np.linalg.norm(kp["mocap3d"][:, a] - kp["mocap3d"][:, b], axis=-1)))
    return float(np.nanmedian(vals) * 100)


def radius_px(item) -> float:
    lab = item["labels_all"]
    v = []
    for s in ("L", "R"):
        if f"{s}_ElbowJoint_22" in lab and f"{s}_CarpalJoint_23" in lab:
            v.append(np.linalg.norm(item["all"][lab.index(f"{s}_ElbowJoint_22")] - item["all"][lab.index(f"{s}_CarpalJoint_23")]))
    return float(np.nanmean(v)) if v else np.nan


def predict(images: list[str], which: str) -> np.ndarray:
    """(N, K, 3): x, y, confidence. which: 'superanimal' | 'finetuned'."""
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_image_folder

    if which == "superanimal":
        from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
            get_super_animal_snapshot_path, load_super_animal_config)
        cfg = load_super_animal_config("superanimal_quadruped", "hrnet_w32", "fasterrcnn_resnet50_fpn_v2",
                                       max_individuals=1, device="auto")
        cfg["metadata"]["individuals"] = ["animal0"]
        cfg["detector"]["model"]["box_score_thresh"] = 0.6
        snap = get_super_animal_snapshot_path("superanimal_quadruped", "hrnet_w32")
        det = get_super_animal_snapshot_path("superanimal_quadruped", "fasterrcnn_resnet50_fpn_v2")
        names = list(cfg["metadata"]["bodyparts"])
    else:
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
        from deeplabcut.pose_estimation_pytorch.task import Task
        proj = data_root() / "dlc" / "horse54"
        folder = sorted((proj / "dlc-models-pytorch").glob("iteration-*/*shuffle1/train"))[-1]
        cfg = str(folder / "pytorch_config.yaml")
        import yaml
        model_points = yaml.safe_load(open(cfg, encoding="utf-8"))["metadata"]["bodyparts"]
        if list(model_points) != hp.POINTS:
            raise RuntimeError("the keypoint set of the trained network does not match horse_points.py — "
                               "the network was trained on a different set (e.g. different hoof points)")
        snap = best_or_last(get_model_snapshots, folder, Task.TOP_DOWN)
        det = best_or_last(get_model_snapshots, folder, Task.DETECT)
        print(f"  snapshots: {snap.name}, {det.name}")
        names = hp.POINTS
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preds = analyze_image_folder(model_cfg=cfg, images=images, snapshot_path=snap, detector_path=det,
                                 max_individuals=1, device=device, progress_bar=True)
    out = np.full((len(images), len(names), 3), np.nan)
    by_name = {str(Path(k)): v for k, v in preds.items()}
    for i, im in enumerate(images):
        p = by_name.get(str(Path(im)))
        if p is None or len(p["bodyparts"]) == 0:
            continue
        out[i] = p["bodyparts"][0][:, :3]
    return out, names


def best_or_last(get_model_snapshots, folder, task):
    try:
        return get_model_snapshots("best", folder, task)[0].path
    except ValueError:
        return get_model_snapshots(-1, folder, task)[0].path


def score(items, pred, pairs, cm_per_radius):
    """Metrics for pairs (index of the point in the prediction, network point name, point of the 54, answer marker).
    Which frames to count (is the point visible) is decided by the point of the 54; the distance is measured to the answer marker
    (for SuperAnimal hooves this is the rear hoof marker it is closest to, not the lateral one)."""
    rows = []
    for k, pn, gn, tn in pairs:
        j = hp.POINTS.index(gn)
        mir = mirror(tn)
        n_gt = found = hit = swaps = swap_n = 0
        errs_px, errs_r = [], []
        for t, it in enumerate(items):
            if not np.isfinite(it["xy"][j]).all():
                continue
            if tn == gn:
                gt = it["xy"][j]
            else:
                lab = it["labels_all"]
                if tn not in lab or not np.isfinite(it["all"][lab.index(tn)]).all():
                    continue
                gt = it["all"][lab.index(tn)]
            n_gt += 1
            p = pred[t, k]
            if not (np.isfinite(p[:2]).all() and p[2] >= MIN_LIK):
                continue
            found += 1
            r = radius_px(it)
            d = float(np.linalg.norm(p[:2] - gt))
            errs_px.append(d)
            errs_r.append(d / r if r > 0 else np.nan)
            if r > 0 and d / r < 0.25:
                hit += 1
            if mir is not None:
                lab = it["labels_all"]
                if mir in lab and np.isfinite(it["all"][lab.index(mir)]).all():
                    swap_n += 1
                    if np.linalg.norm(p[:2] - it["all"][lab.index(mir)]) < d:
                        swaps += 1
        med_r = float(np.nanmedian(errs_r)) if errs_r else np.nan
        rows.append({
            "point": gn, "prediction": pn, "answer marker": tn, "frames with answer": n_gt,
            HIT: round(hit / max(n_gt, 1), 3),
            "error, cm": round(med_r * cm_per_radius, 1) if errs_r else None,
            "error, px": round(float(np.nanmedian(errs_px)), 1) if errs_px else None,
            "found": round(found / max(n_gt, 1), 3),
            "mixes left/right": round(swaps / swap_n, 3) if swap_n else None,
        })
    return rows


def draw_overlays(items, sa, sa_idx, ft, folder: Path, n=12, rng=None):
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    pick = rng.choice(len(items), min(n, len(items)), replace=False)
    for t in pick:
        it = items[t]
        img = cv2.imread(it["image"])
        for j in range(len(hp.POINTS)):
            g = it["xy"][j]
            if np.isfinite(g).all():
                cv2.circle(img, (int(g[0]), int(g[1])), 6, (0, 200, 0), 2, cv2.LINE_AA)
            p = ft[t, j]
            if np.isfinite(p[:2]).all() and p[2] >= MIN_LIK:
                cv2.circle(img, (int(p[0]), int(p[1])), 4, (255, 0, 255), -1, cv2.LINE_AA)
        for k in sa_idx:
            p = sa[t, k]
            if np.isfinite(p[:2]).all() and p[2] >= MIN_LIK:
                cv2.drawMarker(img, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        cv2.putText(img, f"{it['stem']}  green: PFERD   magenta: after   red x: before (SuperAnimal)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(folder / f"{it['stem']}_{Path(it['image']).stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="ID_5")
    ap.add_argument("--max-images", type=int, default=6000)
    args = ap.parse_args()
    log = start_log("7_eval.log")
    t0 = time.time()
    rng = np.random.default_rng(0)
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  measurement on {args.subject} =====")
    # a separate folder for each hoof variant so that measurements do not overwrite each other
    hoof = next(p.rsplit("_", 1)[1] for p in hp.POINTS if p.startswith("LF_Hoof"))
    out = data_root() / "results" / f"eval_{args.subject.replace('/', '_')}_hoof{hoof}"
    out.mkdir(parents=True, exist_ok=True)

    items = load_eval_set(args.subject, args.max_images, rng)
    if not items:
        raise RuntimeError("no frames for measurement")
    cmr = radius_cm(args.subject)
    print(f"Frames: {len(items)}. Radius bone of horse {args.subject}: {cmr:.1f} cm")
    images = [it["image"] for it in items]

    # mapping of SuperAnimal points from step 3 (DEMO)
    demo = json.loads((data_root() / "results" / "superanimal_demo" / "report.json").read_text(encoding="utf-8"))
    # for one point of the 54 take one SuperAnimal point — the one with the smaller error on DEMO
    best = {}
    for row in demo["keypoints"]:
        if not row.get("marker") or row.get("median_radius") is None:
            continue
        if row["found_frac"] < MIN_FOUND or row["median_radius"] >= RELIABLE_MAX:
            continue
        target = row["marker"]
        m = target
        for group in (HOOF_FRONT, HOOF_HIND):
            for a in group:
                if m.endswith(a):
                    side = m[: -len(a)]
                    m = next((side + b for b in group if side + b in hp.POINTS), m)
                    break
        if m in hp.POINTS and (m not in best or row["median_radius"] < best[m][2]):
            best[m] = (row["superanimal"], target, row["median_radius"])
    sa_pairs = [(sa, m, target) for m, (sa, target, _) in sorted(best.items(), key=lambda x: hp.POINTS.index(x[0]))]
    print(f"Points for the \"before/after\" comparison: {len(sa_pairs)}")
    for sa, m, target in sa_pairs:
        print(f"  {m:18s} <- SuperAnimal {sa}" + (f" (answer for \"before\": {target})" if target != m else ""))

    print("\n\"Before\": SuperAnimal without fine-tuning...")
    sa, sa_names = predict(images, "superanimal")
    print("\n\"After\": fine-tuned network...")
    ft, ft_names = predict(images, "finetuned")

    sa_idx = [sa_names.index(p) for p, _, _ in sa_pairs]
    before = score(items, sa, [(sa_names.index(p), p, m, t) for p, m, t in sa_pairs], cmr)
    after_same = score(items, ft, [(hp.POINTS.index(m), m, m, m) for _, m, _ in sa_pairs], cmr)
    after_all = score(items, ft, [(j, n, n, n) for j, n in enumerate(hp.POINTS)], cmr)

    import pandas as pd

    cmp_rows = []
    for b, a in zip(before, after_same):
        cmp_rows.append({"point": b["point"], "SuperAnimal": b["prediction"], "frames": b["frames with answer"],
                         "hit before": b[HIT], "hit after": a[HIT],
                         "error before, cm": b["error, cm"], "error after, cm": a["error, cm"],
                         "found before": b["found"], "found after": a["found"],
                         "mixes l/r before": b["mixes left/right"], "mixes l/r after": a["mixes left/right"]})
    cmp = pd.DataFrame(cmp_rows)
    rep = pd.DataFrame(after_all)
    reg_rows = []
    for reg, fn in REGIONS.items():
        sel = rep[[fn(n) for n in rep["point"]]]
        reg_rows.append({"region": reg, "points": len(sel),
                         "hit": round(float(sel[HIT].mean()), 3),
                         "error, cm (median over points)": round(float(sel["error, cm"].median()), 1),
                         "found": round(float(sel["found"].mean()), 3)})
    reg = pd.DataFrame(reg_rows)
    kw = dict(index=False, sep=";", decimal=",", encoding="utf-8-sig")
    cmp.to_csv(out / "compare_before_after.csv", **kw)
    rep.to_csv(out / "report.csv", **kw)
    reg.to_csv(out / "regions.csv", **kw)
    (out / "report.json").write_text(json.dumps({"subject": args.subject, "images": len(items), "radius_cm": cmr,
                                                 "before": before, "after_same_points": after_same,
                                                 "after_all": after_all}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    draw_overlays(items, sa, sa_idx, ft, out / "overlays", rng=rng)

    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        print("\nBEFORE / AFTER on the same points and frames:")
        print(cmp.to_string(index=False))
        print("\nAFTER, by body region (all 54 points):")
        print(reg.to_string(index=False))
    print(f"\nResults: {out}\nDone in {(time.time() - t0) / 60:.1f} min. Log: {log}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.")
        sys.exit(1)
