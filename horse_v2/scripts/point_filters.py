"""Temporal smoothing of 2D points taking the network confidence into account (for the solver and for viewing).

smooth_points(xy, conf, fps, cutoff_hz):
  - a point is visible when confidence >= CONF_ON (appears) and until it drops below CONF_OFF
    (disappears): the sticky threshold (hysteresis) removes flicker near the threshold;
  - short visibility gaps (up to MAX_GAP_S seconds) are filled from neighbouring frames (linearly);
    confidence there is the smaller of the two neighbours times 0.5 (the solver trusts them less);
  - each continuous visible segment is smoothed with a 2nd-order zero-phase Butterworth filter
    (filtfilt) at cutoff frequency cutoff_hz; segments shorter than 12 frames are left alone;
  - outside visibility the coordinates are unchanged and confidence stays as it was.
visibility(conf, on, off): the same hysteresis on its own (for the window).
"""
from __future__ import annotations

import numpy as np

CONF_ON = 0.25
CONF_OFF = 0.15
MAX_GAP_S = 0.25
MIN_SEG = 12


def visibility(conf: np.ndarray, on: float = CONF_ON, off: float = CONF_OFF) -> np.ndarray:
    """conf (F, K) -> visibility (F, K) bool with hysteresis."""
    F = conf.shape[0]
    vis = np.zeros(conf.shape, bool)
    state = conf[0] >= on
    vis[0] = state
    for t in range(1, F):
        state = np.where(state, conf[t] >= off, conf[t] >= on)
        vis[t] = state
    return vis


def _segments(mask: np.ndarray):
    """Continuous runs of True: [(start, end_exclusive), ...]."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def smooth_points(xy: np.ndarray, conf: np.ndarray, fps: float, cutoff_hz: float,
                  on: float = CONF_ON, off: float = CONF_OFF):
    """xy (F, K, 2), conf (F, K) -> smoothed (xy, conf) (copies)."""
    from scipy.signal import butter, filtfilt
    xy = np.array(xy, float, copy=True)
    conf = np.array(conf, float, copy=True)
    F, K = conf.shape
    vis = visibility(conf, on, off) & np.isfinite(xy).all(-1)
    max_gap = max(1, int(round(MAX_GAP_S * fps)))
    for k in range(K):
        v = vis[:, k]
        # fill short gaps
        segs = _segments(v)
        for (a0, a1), (b0, b1) in zip(segs[:-1], segs[1:]):
            gap = b0 - a1
            if 0 < gap <= max_gap:
                t = np.arange(1, gap + 1) / (gap + 1)
                xy[a1:b0, k] = xy[a1 - 1, k] * (1 - t[:, None]) + xy[b0, k] * t[:, None]
                conf[a1:b0, k] = 0.5 * min(conf[a1 - 1, k], conf[b0, k])
                v[a1:b0] = True
        vis[:, k] = v
    if cutoff_hz and 0 < cutoff_hz < fps / 2:
        b, a = butter(2, cutoff_hz / (fps / 2))
        pad = 3 * max(len(a), len(b))
        for k in range(K):
            for s0, s1 in _segments(vis[:, k]):
                if s1 - s0 >= max(MIN_SEG, pad + 1):
                    xy[s0:s1, k] = filtfilt(b, a, xy[s0:s1, k], axis=0)
    # outside visibility confidence is lowered (the solver almost ignores such points)
    conf = np.where(vis, conf, np.minimum(conf, 0.05))
    return xy, conf
