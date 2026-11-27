"""Unit tests for the parts of HRStracker that run without DeepLabCut, a GPU or the PFERD data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "horse_v2" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

import frame_doubt as fd  # noqa: E402
import horse_points as hp  # noqa: E402
import point_filters as pf  # noqa: E402


# ------------------------------------------------------------ keypoint set ---

def test_54_unique_points():
    assert len(hp.POINTS) == 54
    assert len(set(hp.POINTS)) == 54


def test_sides_are_mirrored():
    left = sorted(n.split("_", 1)[1] for n in hp.POINTS if hp.SIDE[n] == "L")
    right = sorted(n.split("_", 1)[1] for n in hp.POINTS if hp.SIDE[n] == "R")
    assert left == right and len(left) == 21


def test_skeleton_edges_reference_known_points():
    for a, b in hp.SKELETON:
        assert a in hp.POINTS and b in hp.POINTS


# --------------------------------------------------------- point filtering ---

def test_visibility_hysteresis():
    conf = np.array([0.3, 0.2, 0.1, 0.2, 0.3])[:, None]
    vis = pf.visibility(conf, on=0.25, off=0.15)[:, 0]
    # stays on above `off`, turns off below it, needs `on` to come back
    assert vis.tolist() == [True, True, False, False, True]


def test_short_gaps_are_filled_linearly():
    F, fps = 60, 30.0
    xy = np.stack([np.linspace(0, 59, F), np.zeros(F)], -1)[:, None, :]
    conf = np.full((F, 1), 0.9)
    conf[30:33] = 0.0                       # 0.1 s gap < MAX_GAP_S
    out_xy, out_conf = pf.smooth_points(xy, conf, fps, cutoff_hz=0)
    assert np.allclose(out_xy[30:33, 0, 0], [30, 31, 32])
    assert (out_conf[30:33, 0] > 0).all() and (out_conf[30:33, 0] < 0.9).all()


def test_lowpass_reduces_jitter():
    F, fps = 120, 30.0
    rng = np.random.default_rng(0)
    clean = np.stack([np.linspace(0, 100, F), 50 + 10 * np.sin(np.linspace(0, 4, F))], -1)
    xy = (clean + rng.normal(0, 2, clean.shape))[:, None, :]
    out, _ = pf.smooth_points(xy, np.full((F, 1), 0.9), fps, cutoff_hz=4)
    assert np.abs(out[:, 0] - clean).mean() < np.abs(xy[:, 0] - clean).mean()


# ------------------------------------------------- "doubtful" frame ranking ---

def test_doubt_flags_a_jump():
    F, P = 200, 54
    rng = np.random.default_rng(1)
    xy = rng.normal(0, 0.5, (F, P, 2)) + 500
    conf = np.full((F, P), 0.9)
    box = np.tile([0, 0, 400, 300, 1.0], (F, 1))
    xy[120] += 40                                    # keypoints jump on one frame
    score, why = fd.doubt(xy, conf, box, thr=0.2)
    assert int(np.argmax(score)) == 120
    assert score[120] >= fd.DOUBT_Z
    assert fd.REASONS[why[120]] == fd.REASONS[1]     # "keypoints jump"


def test_doubt_mask_spreads():
    score = np.zeros(20)
    score[10] = fd.DOUBT_Z + 1
    m = fd.doubt_mask(score, spread=2)
    assert m.sum() == 5 and m[8:13].all()


# ------------------------------------------------------------- solver math ---

def test_rodrigues_matches_scipy():
    import horse_solver as hs
    rv = np.random.default_rng(2).normal(0, 1, (16, 3))
    assert np.allclose(hs._rodrigues(rv), Rotation.from_rotvec(rv).as_matrix(), atol=1e-9)
    assert np.allclose(hs._rodrigues(np.zeros((1, 3))), np.eye(3))


def test_guess_K_principal_point_and_fov():
    import horse_solver as hs
    K = hs.guess_K(1920, 1080, 90.0)
    assert K[0, 2] == 960 and K[1, 2] == 540
    assert K[0, 0] == pytest.approx(960.0)


# ------------------------------------------------------- benchmark metrics ---

def test_benchmark_metrics_are_rigid_invariant():
    import benchmark_solver as bs
    rng = np.random.default_rng(3)
    names = ["root", *bs.LEG_JOINTS, "end"]
    # a chain: root -> each leg joint in order -> end, so every leg joint has a parent and a child
    parents = np.arange(-1, len(names) - 1)
    G = rng.normal(0, 50, (5, len(names), 3))
    R = Rotation.from_euler("xyz", [20, 70, -30], degrees=True).as_matrix()
    J = G @ R.T + np.array([100.0, 0, -40])
    assert np.allclose(bs.interior_angles(J, names, parents), bs.interior_angles(G, names, parents))
    assert bs.pa_mpjpe(J, G).max() < 1e-6
