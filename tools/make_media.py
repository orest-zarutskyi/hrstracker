"""README media: animated demos, the 54-keypoint figure and metric charts.

    .venv\\Scripts\\python.exe tools\\make_media.py [--bench reports\\solver_benchmark] [--out docs\\media]

Needs the light .venv plus matplotlib and Pillow (requirements-dev.txt), ffmpeg on PATH for the GIFs, the bundled
PFERD clip in test_data\\PFERD_demo and a finished `tools\\benchmark_solver.py` run (its solved skeletons in
<bench>\\_work are reused).

Writes to --out:
  hero.gif / hero.mp4             camera view with the 54 keypoints + orbiting 3D skeleton (two-camera solve)
  single_vs_mocap.gif             single-camera and two-camera solves over the marker mocap (grey)
  keypoints_54.png                the 54 keypoints by body region on one frame
  solver_benchmark.png            reproducible solver numbers (modes, priors ablation, 2D noise)
  dev_results.png                 measurements recorded during development (training and solver changes)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "horse_v2" / "scripts"))
import horse_points as hp  # noqa: E402

TRIAL = "20201128_ID_1_0007"
CLIP = ROOT / "test_data" / "PFERD_demo" / "PFERD" / "ID_1"
VIDEO = CLIP / "VIDEO_DATA" / TRIAL / f"{TRIAL}_Miqus_58_23604.avi"

# colours of the HRStracker window (RGB): left side, right side, midline; drawn on dark video and dark 3D panels
SIDE_RGB = {"L": (77, 163, 255), "R": (255, 92, 108), None: (61, 214, 196)}
BG = (20, 19, 17)
GRID = (52, 50, 46)
TEXT = (232, 230, 224)
MUTED = (150, 146, 138)
TRAIL = (214, 170, 80)
GHOST = (120, 118, 112)
# chart palette (light surface), validated reference categorical slots 1-3
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"


def bgr(c):
    return (c[2], c[1], c[0])


def side_of_joint(n: str):
    return "L" if n.startswith("l_") else "R" if n.startswith("r_") else None


# ------------------------------------------------------------------ data ---

def load_points(path: Path):
    d = np.load(path, allow_pickle=False)
    return d["xy"].astype(float), d["conf"].astype(float)


def load_skel(npz: Path):
    d = np.load(npz, allow_pickle=False)
    return d["joints"].astype(float), [str(n) for n in d["names"]], d["parents"].astype(int)


def read_frames(video: Path, n: int):
    cap = cv2.VideoCapture(str(video))
    out = []
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def smooth1d(v: np.ndarray, k: int = 15) -> np.ndarray:
    pad = np.pad(v, ((k, k),) + ((0, 0),) * (v.ndim - 1), mode="edge")
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(v.shape[1])], 1) if v.ndim == 2 else \
        np.convolve(pad, ker, "valid")


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rigidly align a (N, 3) onto b (N, 3)."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(U @ Vt))
    return (a - ca) @ (U @ np.diag([1, 1, d]) @ Vt) + cb


# --------------------------------------------------------------- drawing ---

def text(img, s, org, scale=0.55, col=TEXT, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, bgr(col), thick, cv2.LINE_AA)


def draw_keypoints(img, xy, conf, thr=0.5, r=4, lw=2):
    idx = {n: i for i, n in enumerate(hp.POINTS)}
    for a, b in hp.SKELETON:
        i, j = idx[a], idx[b]
        if conf[i] >= thr and conf[j] >= thr:
            col = SIDE_RGB[hp.SIDE[a]] if hp.SIDE[a] == hp.SIDE[b] else SIDE_RGB[None]
            cv2.line(img, tuple(np.int32(xy[i] * 16)), tuple(np.int32(xy[j] * 16)), bgr(col), lw, cv2.LINE_AA, 4)
    for i, n in enumerate(hp.POINTS):
        if conf[i] >= thr and np.isfinite(xy[i]).all():
            c = tuple(np.int32(xy[i] * 16))
            cv2.circle(img, c, r * 16, (20, 20, 20), -1, cv2.LINE_AA, 4)
            cv2.circle(img, c, (r - 1) * 16, bgr(SIDE_RGB[hp.SIDE[n]]), -1, cv2.LINE_AA, 4)


class Orbit:
    """Perspective camera orbiting a target; Y up, cm."""

    def __init__(self, w, h, dist=520.0, elev=14.0, f=1.25):
        self.w, self.h, self.dist, self.elev, self.f = w, h, dist, np.radians(elev), f * w

    def set(self, target, azim_deg):
        a = np.radians(azim_deg)
        e = self.elev
        eye = target + self.dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.R = np.stack([right, up, fwd])
        self.eye = eye

    def project(self, P):
        c = (np.asarray(P) - self.eye) @ self.R.T
        z = np.maximum(c[..., 2], 1.0)
        return np.stack([self.w / 2 + self.f * c[..., 0] / z, self.h * 0.56 - self.f * c[..., 1] / z], -1), z


def draw_grid(img, cam: Orbit, target, step=50, half=600):
    x0 = np.floor((target[0] - half) / step) * step
    z0 = np.floor((target[2] - half) / step) * step
    n = int(2 * half / step) + 1
    for k in range(n):
        for line in (np.array([[x0 + k * step, 0, z0], [x0 + k * step, 0, z0 + 2 * half]]),
                     np.array([[x0, 0, z0 + k * step], [x0 + 2 * half, 0, z0 + k * step]])):
            pts = np.linspace(line[0], line[1], 24)
            uv, z = cam.project(pts)
            for (p, q), dz in zip(zip(uv[:-1], uv[1:]), z[:-1]):
                fade = float(np.clip(1.4 - dz / (cam.dist * 1.6), 0.15, 1.0))
                col = tuple(int(BG[i] + (GRID[i] - BG[i]) * fade) for i in range(3))
                cv2.line(img, tuple(np.int32(p * 16)), tuple(np.int32(q * 16)), bgr(col), 1, cv2.LINE_AA, 4)


def draw_skeleton(img, cam: Orbit, J, names, parents, ghost=False, lw=3):
    uv, z = cam.project(J)
    order = np.argsort(-np.array([z[i] for i in range(len(names))]))
    for i in order:
        p = parents[i]
        if p < 0:
            continue
        col = GHOST if ghost else SIDE_RGB[side_of_joint(names[i])]
        cv2.line(img, tuple(np.int32(uv[p] * 16)), tuple(np.int32(uv[i] * 16)), bgr(col),
                 lw if not ghost else lw + 3, cv2.LINE_AA, 4)
    if not ghost:
        for i in order:
            cv2.circle(img, tuple(np.int32(uv[i] * 16)), 3 * 16, bgr(SIDE_RGB[side_of_joint(names[i])]), -1,
                       cv2.LINE_AA, 4)


def draw_shadow(img, cam: Orbit, J, parents):
    S = J.copy()
    S[:, 1] = 0.0
    uv, _ = cam.project(S)
    over = img.copy()
    for i, p in enumerate(parents):
        if p >= 0:
            cv2.line(over, tuple(np.int32(uv[p] * 16)), tuple(np.int32(uv[i] * 16)), (8, 8, 8), 7, cv2.LINE_AA, 4)
    cv2.addWeighted(over, 0.55, img, 0.45, 0, img)


def write_gif(frames: list[np.ndarray], out: Path, fps: int, mp4: Path | None = None, colors: int = 128,
              gif: bool = True):
    tmp = Path(tempfile.mkdtemp())
    try:
        for k, f in enumerate(frames):
            cv2.imwrite(str(tmp / f"f{k:04d}.png"), f)
        pat = str(tmp / "f%04d.png")
        if gif:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", pat, "-vf",
                            f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
                            "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0",
                            str(out)], check=True)
        if mp4:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", pat, "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(mp4)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    done = out if gif else mp4
    print(done, f"{done.stat().st_size / 1e6:.1f} MB")


# ------------------------------------------------------------ the media ---

def hero(bench: Path, out: Path, step: int = 2):
    xy, conf = load_points(next((bench / "_work" / "points").glob("*23604*.points2d.npz")))
    J, names, parents = load_skel(next((bench / "_work" / "two_cam").glob("*_horse_2cam.npz")))
    frames = read_frames(VIDEO, len(J))
    F = min(len(frames), len(J))
    vis = conf >= 0.5
    cx = np.array([np.nanmean(np.where(vis[f], xy[f, :, 0], np.nan)) for f in range(F)])
    cy = np.array([np.nanmean(np.where(vis[f], xy[f, :, 1], np.nan)) for f in range(F)])
    cx, cy = smooth1d(cx, 10), smooth1d(cy, 10)
    CW, CH = 600, 450                        # crop in source pixels -> shown at 1:1
    PW, PH = 600, 450
    target = smooth1d(0.5 * (J[:, 0] + J[:, names.index("neck_1")]), 12)
    target[:, 1] = 95.0
    cam = Orbit(PW, PH, dist=640)
    fwd = smooth1d(J[:, names.index("spine_3")] - J[:, 0], 12)
    heading = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
    heading = np.degrees(heading)
    out_frames = []
    trail_idx = [names.index(n) for n in ("l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back")]
    for f in range(0, F, step):
        fr = frames[f].copy()
        draw_keypoints(fr, xy[f], conf[f], r=5, lw=2)
        x0 = int(np.clip(cx[f] - CW / 2, 0, fr.shape[1] - CW))
        y0 = int(np.clip(cy[f] - CH * 0.52, 0, fr.shape[0] - CH))
        left = fr[y0:y0 + CH, x0:x0 + CW].copy()
        cv2.rectangle(left, (0, 0), (CW, 30), (17, 19, 20), -1)
        text(left, "Camera 23604  |  54 keypoints", (12, 21), 0.55)
        right = np.full((PH, PW, 3), bgr(BG), np.uint8)
        cam.set(target[f], heading[f] + 90 + 35 * np.sin(2 * np.pi * f / F))
        draw_grid(right, cam, target[f])
        for t in trail_idx:
            seg = J[max(0, f - 24):f + 1, t].copy()
            seg[:, 1] = 0.5
            uv, _ = cam.project(seg)
            if len(uv) > 1:
                cv2.polylines(right, [np.int32(uv * 16)], False, bgr(TRAIL), 1, cv2.LINE_AA, 4)
        draw_shadow(right, cam, J[f], parents)
        draw_skeleton(right, cam, J[f], names, parents)
        text(right, "3D skeleton  |  two-camera solve", (12, 21), 0.55)
        text(right, f"frame {f:3d}", (PW - 100, PH - 14), 0.45, MUTED)
        out_frames.append(np.hstack([left, np.full((PH, 4, 3), 10, np.uint8), right]))
    small = [cv2.resize(x, (x.shape[1] * 64 // 100 // 2 * 2, x.shape[0] * 64 // 100 // 2 * 2),
                        interpolation=cv2.INTER_AREA) for x in out_frames]
    write_gif(small, out / "hero.gif", 30 // step, colors=96)
    write_gif(out_frames, out / "_hero_full.gif", 30 // step, mp4=out / "hero.mp4", gif=False)


def single_vs_mocap(bench: Path, out: Path, step: int = 2):
    G, names, parents = load_skel(next((bench / "_work" / "ref").glob("*_horse_3d.npz")))
    runs = [("Single camera (23604)", next((bench / "_work" / "single_23604").glob("*_horse_2d.npz"))),
            ("Two cameras", next((bench / "_work" / "two_cam").glob("*_horse_2cam.npz")))]
    res = json.loads((bench / "results.json").read_text(encoding="utf-8"))
    by = {r["label"]: r for r in res["runs"]}
    keys = ["single_23604", "two_cam"]
    Js = [load_skel(p)[0] for _, p in runs]
    F = min(len(G), *(len(j) for j in Js))
    PW, PH = 480, 380
    cam = Orbit(PW, PH, dist=600, elev=10)
    target_all = smooth1d(0.5 * (G[:, 0] + G[:, names.index("neck_1")]), 12)
    target_all[:, 1] = 95.0
    frames = []
    for f in range(0, F, step):
        panels = []
        for (title, _), J, k in zip(runs, Js, keys):
            img = np.full((PH, PW, 3), bgr(BG), np.uint8)
            # side view that follows the horse's heading in the mocap
            fwd = G[f, names.index("spine_3")] - G[f, 0]
            az = np.degrees(np.arctan2(fwd[0], fwd[2])) + 90
            cam.set(target_all[f], az)
            draw_grid(img, cam, target_all[f])
            A = kabsch(J[f], G[f])
            draw_skeleton(img, cam, G[f], names, parents, ghost=True)
            draw_skeleton(img, cam, A, names, parents, lw=2)
            text(img, title, (12, 22), 0.55)
            text(img, f"leg angle error {by[k]['angle_err_deg']:.1f} deg  |  PA-MPJPE {by[k]['pa_mpjpe_cm']:.1f} cm",
                 (12, 44), 0.42, MUTED)
            panels.append(img)
        row = np.hstack([panels[0], np.full((PH, 4, 3), 10, np.uint8), panels[1]])
        foot = np.full((28, row.shape[1], 3), bgr(BG), np.uint8)
        cv2.line(foot, (14, 14), (40, 14), bgr(GHOST), 6, cv2.LINE_AA)
        text(foot, "PFERD marker mocap (ground truth)", (48, 19), 0.45, MUTED)
        cv2.line(foot, (330, 14), (356, 14), bgr(SIDE_RGB["L"]), 2, cv2.LINE_AA)
        text(foot, "solved from 2D keypoints, rigidly aligned per frame", (364, 19), 0.45, MUTED)
        frames.append(np.vstack([row, foot]))
    write_gif(frames, out / "single_vs_mocap.gif", 30 // step)


def keypoints_figure(bench: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xy, conf = load_points(next((bench / "_work" / "points").glob("*23604*.points2d.npz")))
    frames = read_frames(VIDEO, len(xy))
    vis = conf >= 0.5
    width = [np.nanmax(np.where(vis[f], xy[f, :, 0], np.nan)) - np.nanmin(np.where(vis[f], xy[f, :, 0], np.nan))
             for f in range(len(frames))]
    f = int(np.nanargmax(width))
    fr = cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB)
    p = xy[f]
    x0, x1 = np.nanmin(p[:, 0]) - 60, np.nanmax(p[:, 0]) + 60
    y0, y1 = np.nanmin(p[:, 1]) - 50, np.nanmax(p[:, 1]) + 40
    crop = fr[int(y0):int(y1), int(x0):int(x1)]
    region_col = {"center": C3, "head": C1, "neck": "#6250d6", "body": C2, "lower_leg": "#eda100"}
    region_name = {"center": "midline: poll, back, tail, chest", "head": "head", "neck": "neck",
                   "body": "shoulder, elbow, pelvis, hip, stifle", "lower_leg": "lower legs and hooves"}
    fig, ax = plt.subplots(figsize=(9, 9 * crop.shape[0] / crop.shape[1] + 0.9), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.imshow(crop, extent=(x0, x1, y1, y0))
    idx = {n: i for i, n in enumerate(hp.POINTS)}
    for a, b in hp.SKELETON:
        i, j = idx[a], idx[b]
        if vis[f, i] and vis[f, j]:
            ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color="white", lw=1.2, alpha=0.7, zorder=2)
    for i, n in enumerate(hp.POINTS):
        reg = hp.REGION[n]
        c = region_col.get(reg, INK2)
        hidden = not vis[f, i]
        ax.scatter(p[i, 0], p[i, 1], s=34, zorder=3, facecolors="none" if hidden else c,
                   edgecolors=c if hidden else "white", linewidths=1.4 if hidden else 0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=region_col[k], mec="white", label=region_name[k])
               for k in region_col]
    handles.append(Line2D([], [], ls="none", marker="o", ms=6.5, mfc="none", mec=INK2, mew=1.4,
                          label="far side: trained as 'not visible'"))
    ax.set_axis_off()
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=INK2)
    ax.set_title(f"54 keypoints: PFERD markers 1-31 per side + rear hoof markers (frame {f}, camera 23604)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "keypoints_54.png", facecolor=SURF)
    plt.close(fig)
    print(out / "keypoints_54.png")


def _bars(ax, labels, vals, colors, unit, title, fmt="{:.1f}"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor=SURF, linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.02, yi, fmt.format(v) + unit, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels, fontsize=8.5, color=INK2)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    _clean(ax)


def _clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c7c0")
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_facecolor(SURF)


def benchmark_chart(bench: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads((bench / "results.json").read_text(encoding="utf-8"))
    by = {r["label"]: r for r in res["runs"]}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), dpi=150, gridspec_kw={"width_ratios": [1, 1, 1.1]})
    fig.patch.set_facecolor(SURF)
    m = [("Single camera 23604", "single_23604"), ("Single camera 21386", "single_21386"), ("Two cameras", "two_cam")]
    _bars(axs[0], [a for a, _ in m], [by[k]["angle_err_deg"] for _, k in m], [C1, C1, C3], "°",
          "Leg joint-angle error by mode (median)")
    a = [("Full model (default)", "single_23604"), ("No whole-pose prior", "no_full_prior"),
         ("No pose priors", "no_priors")]
    a = [x for x in a if x[1] in by]
    _bars(axs[1], [x for x, _ in a], [by[k]["angle_err_deg"] for _, k in a], [C1] + [C2] * (len(a) - 1), "°",
          "Ablation: learned pose priors (single camera)")
    ns = [("clean", "single_23604", 0), ("1 %", "noise_1pct", 1), ("2 %", "noise_2pct", 2), ("3 %", "noise_3pct", 3)]
    ns = [x for x in ns if x[1] in by]
    ax = axs[2]
    xs = [x[2] for x in ns]
    ax.plot(xs, [by[k]["angle_err_deg"] for _, k, _ in ns], color=C1, lw=2, marker="o", ms=6,
            markeredgecolor=SURF, markeredgewidth=2)
    for _, k, xv in ns:
        ax.annotate(f"{by[k]['angle_err_deg']:.1f}°", (xv, by[k]["angle_err_deg"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5, color=INK)
    if "noise_2pct_drop15" in by:
        v = by["noise_2pct_drop15"]["angle_err_deg"]
        ax.plot([2], [v], marker="s", ms=7, color=C2, markeredgecolor=SURF, markeredgewidth=2, ls="none")
        ax.annotate(f"+15 % dropped: {v:.1f}°", (2, v), textcoords="offset points", xytext=(10, -16), fontsize=8.5,
                    color=INK)
    ax.set_xticks(xs, [x[0] for x in ns])
    ax.set_xlabel("Gaussian noise on 2D keypoints, % of horse height", fontsize=8.5, color=INK2)
    ax.set_ylim(0, max(by[k]["angle_err_deg"] for _, k, _ in ns) * 1.35)
    ax.set_title("Robustness to keypoint noise (single camera, °)", fontsize=9.5, color=INK, loc="left")
    ax.grid(axis="y", color="#e6e4de", lw=0.8)
    ax.spines["left"].set_visible(False)
    _clean(ax)
    fig.suptitle("Solver benchmark - PFERD horse 1, trial 0007, 240 frames, ground truth = marker mocap "
                 "(tools/benchmark_solver.py)", fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "solver_benchmark.png", facecolor=SURF)
    plt.close(fig)
    print(out / "solver_benchmark.png")


def dev_results_chart(out: Path):
    """Numbers recorded in the development notes (README, code docstrings); the raw runs are not in the repo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), dpi=150, gridspec_kw={"width_ratios": [1, 1.15, 1]})
    fig.patch.set_facecolor(SURF)

    def pair(ax, groups, before, after, unit, title, lb="before", la="after"):
        y = np.arange(len(groups))[::-1]
        h = 0.36
        ax.barh(y + h / 2, before, h, color="#b8b6ae", edgecolor=SURF, linewidth=2, label=lb)
        ax.barh(y - h / 2, after, h, color=C1, edgecolor=SURF, linewidth=2, label=la)
        top = max(max(before), max(after))
        for yi, b, a in zip(y, before, after):
            ax.text(b + top * 0.02, yi + h / 2, f"{b:g}{unit}", va="center", fontsize=8.5, color=INK2)
            ax.text(a + top * 0.02, yi - h / 2, f"{a:g}{unit}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y, groups, fontsize=8.5, color=INK2)
        ax.set_xlim(0, top * 1.3)
        ax.set_ylim(-0.9, len(groups) - 0.1)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  labelcolor=INK2)
        _clean(ax)

    pair(axs[0], ["Corrected\npoints"], [30], [20], " px",
         "Fine-tuning: median error, held-out frames", "base v2", "fine-tuned")
    pair(axs[1], ["Walk / standing", "Trot"], [9.1, 16.4], [6.8, 8.6], "°",
         "Whole-pose prior: leg-angle error", "per-joint prior", "whole-pose prior")
    pair(axs[2], ["Frames with\ncarpus bent\nback > 7°"], [21], [2.1], " %",
         "Carpal hyperextension limit", "no limit", "limit 5°")
    fig.suptitle("Recorded during development (see docs/ml.md for setups and caveats)", fontsize=9, color=INK2,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "dev_results.png", facecolor=SURF)
    plt.close(fig)
    print(out / "dev_results.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "reports" / "solver_benchmark"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "media"))
    ap.add_argument("--only", default="", help="comma list: hero,compare,keypoints,bench,dev")
    args = ap.parse_args()
    bench, out = Path(args.bench), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, args.only.split(",")))
    jobs = {"hero": lambda: hero(bench, out), "compare": lambda: single_vs_mocap(bench, out),
            "keypoints": lambda: keypoints_figure(bench, out), "bench": lambda: benchmark_chart(bench, out),
            "dev": lambda: dev_results_chart(out)}
    for k, fn in jobs.items():
        if not only or k in only:
            fn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
