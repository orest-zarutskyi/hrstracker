"""Reproducible benchmark of the 2D -> 3D skeleton solver on the bundled PFERD clip.

Runs without DeepLabCut or a GPU (only the light .venv). Ground truth is the PFERD marker mocap solved with
`horse_solver.py --mode 3d`. Inputs are the PFERD markers projected into each camera (`pferd_points.py`),
so the clean numbers measure the lifting stage alone; the noise sweep perturbs those 2D points to
approximate keypoint-network error.

    .venv\\Scripts\\python.exe tools\\benchmark_solver.py [--clip test_data\\PFERD_demo] [--out reports\\solver_benchmark]
                                                     [--quick] [--resume]

Metrics (per run, 240 frames, 16 leg joints):
  angle_err_deg  median |interior angle(run) - interior angle(mocap)| at shoulder, elbow, carpus, front fetlock,
                 hip, stifle, hock, hind fetlock (both sides) -- independent of global position and heading;
  pa_mpjpe_cm    mean per-joint position error after a per-frame rigid (Kabsch) alignment to the mocap skeleton;
  reproj_px      median reprojection error of the solved skeleton (reported by the solver);
  sec_per_frame  solver time per frame (one process).

Writes <out>/results.json and <out>/results.md.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "horse_v2" / "scripts"))
import horse_solver as hsol  # noqa: E402
import pferd_points  # noqa: E402

TRIAL = "20201128_ID_1_0007"
CAMS = {"23604": "Miqus_58_23604", "21386": "Miqus_63_21386"}
LEG_JOINTS = [f"{s}_{j}" for s in ("l", "r") for j in (
    "shoulder", "elbow", "carpus", "fetlock_front", "hip", "stifle", "hock", "fetlock_back")]
# defaults of the HRStracker window (horse_app.py)
APP_DEFAULTS = dict(cutoff=8.0, foot_lock=True, carpus_limit=5.0, straight_legs=True)


def interior_angles(J: np.ndarray, names: list[str], parents: np.ndarray) -> np.ndarray:
    """J (F, N, 3) -> (F, len(LEG_JOINTS)) interior angle at each leg joint, degrees."""
    child = {}
    for i, p in enumerate(parents):
        if p >= 0:
            child.setdefault(int(p), i)
    out = []
    for n in LEG_JOINTS:
        j = names.index(n)
        a = J[:, parents[j]] - J[:, j]
        b = J[:, child[j]] - J[:, j]
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, 1)


def pa_mpjpe(J: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Per-frame rigid alignment of J onto G (no scaling: bone lengths are shared) -> mean error per frame."""
    errs = []
    for a, b in zip(J, G):
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b = a[ok], b[ok]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        d = np.sign(np.linalg.det(U @ Vt))
        R = U @ np.diag([1, 1, d]) @ Vt
        errs.append(np.linalg.norm((a - ca) @ R - (b - cb), axis=1).mean())
    return np.array(errs)


def load_joints(npz: Path):
    d = np.load(npz, allow_pickle=False)
    return d["joints"].astype(float), [str(n) for n in d["names"]], d["parents"].astype(int)


def perturb(src: Path, dst: Path, sigma_frac: float, dropout: float, seed: int) -> Path:
    """Copy a points file with Gaussian noise (sigma = fraction of horse box height) and random dropout."""
    d = dict(np.load(src, allow_pickle=False))
    rng = np.random.default_rng(seed)
    xy, conf = d["xy"].astype(np.float32).copy(), d["conf"].astype(np.float32).copy()
    h = d["box"][:, 3][:, None, None]
    xy += rng.normal(0, 1, xy.shape).astype(np.float32) * sigma_frac * h
    if dropout:
        drop = (rng.random(conf.shape) < dropout) & (conf > 0.5)
        conf[drop] = 0.02
    d["xy"], d["conf"] = xy, conf
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **d)
    return dst


@contextlib.contextmanager
def ablation(name: str):
    """Switch the solver's pose priors off for an ablation run (module-level loaders are patched)."""
    keep = hsol.load_prior, hsol.load_full_prior
    if name in ("no_full_prior", "no_priors"):
        hsol.load_full_prior = lambda: None
    if name == "no_priors":
        hsol.load_prior = lambda: None
    try:
        yield
    finally:
        hsol.load_prior, hsol.load_full_prior = keep


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=str(ROOT / "test_data" / "PFERD_demo"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "solver_benchmark"))
    ap.add_argument("--quick", action="store_true", help="only the clean single-camera and two-camera runs")
    ap.add_argument("--resume", action="store_true", help="keep runs already in <out>/results.json, run the rest")
    args = ap.parse_args()

    pferd = Path(args.clip) / "PFERD" / "ID_1"
    out = Path(args.out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    videos = {c: pferd / "VIDEO_DATA" / TRIAL / f"{TRIAL}_{v}.avi" for c, v in CAMS.items()}
    camfile = {c: pferd / "CAM_DATA" / f"Camera_Miqus_Video_{c}.npz" for c in CAMS}
    mocap = pferd / "KP2D_DATA" / TRIAL / f"{TRIAL}_{CAMS['23604']}_2Dkp.npz"

    print("PFERD markers -> 2D points per camera", flush=True)
    pts = {c: quiet(pferd_points.convert, k, videos[c], work / "points", 0, None) for k, c in enumerate(CAMS)}
    print("Reference: marker mocap solve (mode 3d)", flush=True)
    ref = quiet(hsol.run_3d, mocap, work / "ref", 8.0)
    G, names, parents = load_joints(Path(ref["npz"]))
    G_ang = interior_angles(G, names, parents)

    runs = []

    def save():
        res = {"clip": f"PFERD {TRIAL}, frames 60-299 (240 frames, 30 fps)",
               "reference": "PFERD marker mocap (mode 3d)", "solver_settings": APP_DEFAULTS, "runs": runs}
        (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        lines = ["| Run | Mode | Camera | Prior | Leg angle error, median (p90) | PA-MPJPE | Reprojection | Time |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in runs:
            lines.append(f"| {r['label']} | {r['mode']} | {r['camera']} | {r['ablation']} | {r['angle_err_deg']}° "
                         f"({r['angle_err_p90_deg']}°) | {r['pa_mpjpe_cm']} cm | {r['reproj_px']} px | "
                         f"{r['sec_per_frame']} s/frame |")
        (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(label: str, group: str, points: Path, cam: str, points2: Path | None = None, abl: str = "full"):
        old = sorted((work / label).glob("*_horse_*.json")) if args.resume else []
        if old and old[0].with_suffix(".npz").exists():
            # --resume: score the skeleton this run already solved
            r = {**json.loads(old[0].read_text(encoding="utf-8"))["info"], "npz": str(old[0].with_suffix(".npz"))}
            kept = " (kept)"
        else:
            with ablation(abl):
                r = quiet(hsol.run_2d, points, work / label, camfile[cam], points2=points2,
                          camera2=camfile["21386"] if points2 else None, **APP_DEFAULTS)
            kept = ""
        J, _, _ = load_joints(Path(r["npz"]))
        n = min(len(J), len(G))
        ang = np.abs(interior_angles(J[:n], names, parents) - G_ang[:n])
        row = {"label": label, "group": group, "mode": r["mode"], "camera": cam if not points2 else "23604+21386",
               "ablation": abl, "angle_err_deg": round(float(np.nanmedian(ang)), 2),
               "angle_err_p90_deg": round(float(np.nanpercentile(ang, 90)), 2),
               "pa_mpjpe_cm": round(float(np.nanmean(pa_mpjpe(J[:n], G[:n]))), 2),
               "reproj_px": round(float(r["median_reproj_px"]), 2),
               "sec_per_frame": round(float(r["seconds"]) / n, 3), "frames": n}
        runs.append(row)
        save()
        print(f"  {label:28s} angle {row['angle_err_deg']:5.2f} deg   PA-MPJPE {row['pa_mpjpe_cm']:5.2f} cm   "
              f"{row['sec_per_frame']:.3f} s/frame{kept}", flush=True)

    print("Modes (clean marker 2D)", flush=True)
    run("single_23604", "mode", pts["23604"], "23604")
    run("single_21386", "mode", pts["21386"], "21386")
    run("two_cam", "mode", pts["23604"], "23604", points2=pts["21386"])
    if not args.quick:
        print("Ablation: pose priors (single camera 23604)", flush=True)
        run("no_full_prior", "ablation", pts["23604"], "23604", abl="no_full_prior")
        run("no_priors", "ablation", pts["23604"], "23604", abl="no_priors")
        print("Robustness: 2D noise and dropout (single camera 23604)", flush=True)
        for s in (0.01, 0.02, 0.03):
            run(f"noise_{int(s * 100)}pct", "noise", perturb(pts["23604"], work / f"n{s}.points2d.npz", s, 0.0, 7),
                "23604")
        run("noise_2pct_drop15", "noise", perturb(pts["23604"], work / "d.points2d.npz", 0.02, 0.15, 7), "23604")

    save()
    print(f"Wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
