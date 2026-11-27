"""HRStracker: "doubtful" frames - where the horse pose in the video is in question (label these first).

Three per-frame features, each is how much worse the frame is than usual for this video (robust: (v − median) / MAD):
  hesitation - share of keypoints with confidence near the threshold (thr − 0.1 ... thr + 0.2): the network wavers;
  jump       - keypoints jitter against neighbouring frames (p90 over keypoints, as a share of box height); this is also how
               swapped left / right legs look;
  skeleton   - the skeleton fits the keypoints badly (solver residual / box height), if a skeleton is computed.
The frame score is the largest of the three; doubtful means score >= DOUBT_Z. Measured on 01.11 on a grazing horse (808 frames):
8 % doubtful (66 frames: 22 - network unsure, 44 - keypoints jump; the skeleton residual is flat there and does not
stand out by itself), including a head turn (frames 118-128).
"""
from __future__ import annotations

import numpy as np

DOUBT_Z = 3.0                 # doubtful frame: a feature this many robust sigmas worse than usual
HESITANT_BAND = (-0.1, 0.2)   # "near the threshold": thr + this
SPREAD = 2                    # the mark spreads by ± this many frames (visible on the timeline, not a single dot)
REASONS = ("network unsure", "keypoints jump", "skeleton does not fit")


def _robust_z(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 10:
        return np.zeros_like(v)
    med = float(np.median(v[ok]))
    mad = float(np.median(np.abs(v[ok] - med))) * 1.4826
    return np.nan_to_num((v - med) / max(mad, 1e-6), nan=0.0)


def doubt(xy: np.ndarray, conf: np.ndarray, box: np.ndarray, thr: float, reproj: np.ndarray | None = None,
          frame0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """xy (F, P, 2), conf (F, P), box (F, >=4: x, y, w, h), reproj - skeleton residual, px (frames from frame0).
    -> (score (F,) in robust sigmas, reason (F,) - index into REASONS)."""
    F = len(xy)
    conf = np.nan_to_num(conf)
    bh = box[:, 3] if box is not None and box.shape[1] >= 4 else np.full(F, np.nan)
    bh = np.where(np.isfinite(bh) & (bh > 10), bh, np.nan)
    lo, hi = thr + HESITANT_BAND[0], thr + HESITANT_BAND[1]
    hes = ((conf >= lo) & (conf < hi)).mean(1)
    jit = np.full(F, np.nan)
    if F >= 3:
        vis = conf >= thr
        ok = vis[1:-1] & vis[:-2] & vis[2:]
        d = np.linalg.norm(xy[1:-1] - 0.5 * (xy[:-2] + xy[2:]), axis=-1) / bh[1:-1, None]
        d = np.where(ok, d, np.nan)
        has = ok.sum(1) >= 3
        jit[1:-1][has] = np.nanpercentile(d[has], 90, axis=1)
    rep = np.full(F, np.nan)
    if reproj is not None:
        n = max(0, min(len(reproj), F - frame0))
        rep[frame0:frame0 + n] = np.asarray(reproj[:n], float) / bh[frame0:frame0 + n]
    Z = np.stack([_robust_z(hes), _robust_z(jit), _robust_z(rep)], 1)
    return Z.max(1), Z.argmax(1)


def doubt_mask(score: np.ndarray, spread: int = SPREAD) -> np.ndarray:
    """Doubtful frames (bool); the mark spreads by ± spread frames."""
    m = score >= DOUBT_Z
    if spread > 0 and m.any():
        m = np.convolve(m.astype(float), np.ones(2 * spread + 1), "same") > 0
    return m
