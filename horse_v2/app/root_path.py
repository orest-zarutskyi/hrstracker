"""Pelvis (root) trajectory of the skeleton on the floor: keypoints and a smooth curve through them, for editing in the 3D window.

User decision (15.10): only the path on the floor (X, Z) is edited; pelvis height and its bobbing during the
stride are left alone. The curve is cubic (Hermite) over frames, with Catmull-Rom slopes (from neighbouring
keys); before the first and after the last key the pelvis stays at the key. Keys are first placed "as many as
needed": added where the curve (on the floor) is farthest from the original pelvis, until it is within the
tolerance (cm) everywhere. Deleting a key makes the curve pass smoothly through the remaining ones; moving
one pulls the curve along. On top of that the curve can be smoothed (zero-phase Butterworth, Hz).
Without edits the skeleton is as in the file; with edits the pelvis follows the curve: the offset (curve minus original pelvis, X and Z only) is added to the whole skeleton.
"""
from __future__ import annotations

import numpy as np

MIN_GAP = 1            # keys are no closer than this many frames
MAX_KEYS = 3000


def curve(tk: np.ndarray, pk: np.ndarray, n: int) -> np.ndarray:
    """Keys (frames tk ascending, points pk (K, 3)) -> curve (n, 3)."""
    tk = np.asarray(tk, float)
    pk = np.asarray(pk, float)
    K = len(tk)
    t = np.arange(n, dtype=float)
    if K == 0:
        return np.zeros((n, 3))
    if K == 1:
        return np.repeat(pk[:1], n, axis=0)
    m = np.empty_like(pk)
    m[1:-1] = (pk[2:] - pk[:-2]) / (tk[2:] - tk[:-2])[:, None]
    m[0] = (pk[1] - pk[0]) / (tk[1] - tk[0])
    m[-1] = (pk[-1] - pk[-2]) / (tk[-1] - tk[-2])
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, K - 2)
    h = tk[i + 1] - tk[i]
    s = np.clip((t - tk[i]) / h, 0.0, 1.0)[:, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    out = h00 * pk[i] + h10 * h[:, None] * m[i] + h01 * pk[i + 1] + h11 * h[:, None] * m[i + 1]
    out[t < tk[0]] = pk[0]
    out[t > tk[-1]] = pk[-1]
    return out


def lowpass(x: np.ndarray, fps: float, hz: float) -> np.ndarray:
    """Second-order zero-phase Butterworth; hz <= 0 or a short clip - unchanged."""
    if not hz or hz <= 0 or len(x) < 16 or hz >= fps / 2:
        return x
    from scipy.signal import butter, filtfilt
    b, a = butter(2, hz / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def fit_keys(root: np.ndarray, tol_cm: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Original pelvis (n, 3) -> "as many as needed" keys: the curve through them is within tol_cm everywhere (on the floor)."""
    root = np.asarray(root, float)
    n = len(root)
    good = np.isfinite(root).all(1)
    if not good.any():
        return np.zeros(0, int), np.zeros((0, 3))
    idx = np.flatnonzero(good)
    keys = sorted({int(idx[0]), int(idx[-1])})
    ref = root.copy()
    if not good.all():                                              # holes are filled from neighbours so there is something to compare with
        for k in range(3):
            ref[:, k] = np.interp(np.arange(n), idx, root[idx, k])
    while len(keys) < MAX_KEYS:
        tk = np.array(keys)
        c = curve(tk, ref[tk], n)
        err = np.linalg.norm((c - ref)[:, [0, 2]], axis=1)                    # floor only
        err[~good] = 0.0
        # do not place next to existing keys
        near = np.zeros(n, bool)
        for d in range(-MIN_GAP + 1, MIN_GAP):
            near[np.clip(tk + d, 0, n - 1)] = True
        err[near] = 0.0
        if err.max() <= tol_cm:
            break
        # several at once: the farthest spots in different gaps between keys
        seg = np.searchsorted(tk, np.arange(n), side="right")
        add = []
        for sg in np.unique(seg[err > tol_cm]):
            sel = np.flatnonzero((seg == sg) & (err > tol_cm))
            add.append(int(sel[np.argmax(err[sel])]))
        keys = sorted(set(keys) | set(add))
    tk = np.array(keys[:MAX_KEYS])
    return tk, ref[tk].copy()


class RootPath:
    """Trajectory edit: keys, smoothing, selection, undo. root - the original pelvis of the file (n, 3).
    smooth0 - the smoothing the file was already saved with (then "no edits" = smooth_hz == smooth0)."""

    def __init__(self, root: np.ndarray, tk=None, pk=None, tol_cm: float = 3.0, fps: float = 30.0,
                 smooth_hz: float = 0.0):
        self.root = np.asarray(root, float)
        self.n = len(self.root)
        self.fps = float(fps) or 30.0
        if tk is None or pk is None or not len(tk):
            tk, pk = fit_keys(self.root, tol_cm)
        self.tk = np.asarray(tk, int)
        self.pk = np.asarray(pk, float)
        self.smooth0 = self.smooth_hz = float(smooth_hz or 0.0)
        self.edited = False
        self.undo: list[tuple] = []
        self._c = None

    @property
    def dirty(self) -> bool:
        return self.edited or self.smooth_hz != self.smooth0

    def refit(self, tol_cm: float):
        """Points rebuilt from the original pelvis (point edits and undo are lost; smoothing stays)."""
        self.tk, self.pk = fit_keys(self.root, tol_cm)
        self.undo = []
        self.edited = False
        self._c = None

    def curve(self) -> np.ndarray:
        if self._c is None:
            c = curve(self.tk, self.pk, self.n)
            c[:, [0, 2]] = lowpass(c[:, [0, 2]], self.fps, self.smooth_hz)
            y = self.root[:, 1]
            c[:, 1] = np.where(np.isfinite(y), y, c[:, 1])                     # pelvis height stays as it was
            self._c = c
        return self._c

    def delta(self) -> np.ndarray:
        """Pelvis offset per frame (n, 3): curve minus original pelvis, X and Z only; without edits - 0."""
        d = np.zeros((self.n, 3))
        if not self.dirty:
            return d
        d = self.curve() - self.root
        d[:, 1] = 0.0
        d[~np.isfinite(d).all(1)] = 0.0
        return d

    def _push(self):
        self.undo.append((self.tk.copy(), self.pk.copy(), self.smooth_hz, self.edited))
        del self.undo[:-300]

    def _changed(self):
        self._c = None

    def set_smooth(self, hz: float):
        hz = float(hz or 0.0)
        if hz == self.smooth_hz:
            return
        self._push()
        self.smooth_hz = hz
        self._changed()

    def delete(self, idx) -> int:
        """Delete keys (indices); two keys always remain. -> how many were deleted."""
        idx = sorted({int(i) for i in idx if 0 <= int(i) < len(self.tk)})
        idx = idx[:max(0, len(self.tk) - 2)]
        if not idx:
            return 0
        self._push()
        self.tk = np.delete(self.tk, idx)
        self.pk = np.delete(self.pk, idx, axis=0)
        self.edited = True
        self._changed()
        return len(idx)

    def begin_move(self):
        self._push()
        self.edited = True

    def move(self, idx, start_pk: np.ndarray, dxz):
        """Move keys idx on the floor by dxz (cm) from their positions start_pk (at the start of the drag)."""
        for i in idx:
            self.pk[i, 0] = start_pk[i, 0] + float(dxz[0])
            self.pk[i, 2] = start_pk[i, 2] + float(dxz[1])
        self._changed()

    def undo_last(self) -> bool:
        if not self.undo:
            return False
        self.tk, self.pk, self.smooth_hz, self.edited = self.undo.pop()
        self._changed()
        return True
