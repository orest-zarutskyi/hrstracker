"""Speed-up of DeepLabCut 3.0.2 training. Hooked in from train_dlc.py (to disable: train_dlc.py --old).

DeepLabCut files are not modified: the substitution is done only inside the running process.

1. DeepLabCut computes the target heatmaps (HeatmapGaussianGenerator) in the main process
   with a numpy loop over images and points: 16 x 54 = 864 computations per step. Here the same thing
   is computed at once on the GPU. The formulas are the same, down to the order of operations and float64
   (agreement with the original is checked, see check_fast_targets).
2. DeepLabCut enables the "reproducible" cuDNN mode (deterministic=True, benchmark=False).
   Here it is switched off: training results do not change in substance, they just stop
   matching bit for bit between runs; convolutions may run faster.
3. The image preparation workers are not restarted every epoch (persistent_workers).
4. The log records where the step time goes: waiting for images, the step itself, computing the targets.
5. (14.10, v2) Each image preparation process runs in one thread (OpenCV and torch) and with a lowered
   Windows priority. Why: in the v2 trial the CPU was 98 % loaded, the GPU 11 %, the step itself
   307 ms — the main process that feeds the GPU could not get CPU time. It does not affect the training
   result. To disable: train_dlc.py --no-worker-limits.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

_ORIG = {}
_T = {"on": False, "n": 0, "wait": 0.0, "step": 0.0, "target": 0.0, "last_exit": None}
MEASURE_FROM, MEASURE_N = 20, 100          # steps 20..119 of the first epoch


def fast_forward(self, stride, outputs, labels):
    """Same as HeatmapGenerator.forward + HeatmapGaussianGenerator.update, but all at once on the network output device."""
    from deeplabcut.pose_estimation_pytorch.models.target_generators.heatmap_targets import HeatmapGenerator

    if self.heatmap_mode != HeatmapGenerator.Mode.KEYPOINT:
        return _ORIG["forward"](self, stride, outputs, labels)
    timing = _T["on"]
    if timing:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()

    hm = outputs["heatmap"]
    dev = hm.device
    b, _, h, w = hm.shape
    k = self.num_heatmaps
    coords = labels[self.label_keypoint_key]
    if coords.dim() == 3:                                   # one animal: (b, k, 3) -> (b, 1, k, 3)
        coords = coords.reshape(b, 1, *coords.shape[1:])
    coords = coords.transpose(1, 2).to(dev)                 # (b, k, individuals, 3)
    xy = coords[..., :2].to(torch.float64)                  # numpy: int64 grid minus float -> float64
    vis = coords[..., 2]

    # grid as in the original: an integer array into which i*stride + stride/2 was written
    gy = torch.trunc(torch.arange(h, device=dev, dtype=torch.float64) * float(stride) + float(stride) / 2)
    gx = torch.trunc(torch.arange(w, device=dev, dtype=torch.float64) * float(stride) + float(stride) / 2)
    gy, gx = gy.view(1, 1, h, 1), gx.view(1, 1, 1, w)

    heat = torch.zeros(b, k, h, w, dtype=torch.float32, device=dev)
    weights = torch.ones(b, k, h, w, dtype=torch.float32, device=dev)
    if self.generate_locref:
        loc = torch.zeros(b, 2 * k, h, w, dtype=torch.float32, device=dev)
        loc_mask = torch.zeros(b, 2 * k, h, w, dtype=torch.int64, device=dev)
    for n in range(coords.shape[2]):                        # individuals one by one, as in the original loop
        v = vis[:, :, n]
        if self.gradient_masking:
            weights[v == 0] = self.background_weight
        weights[(v == -1) & ~((v == 0) & self.gradient_masking)] = 0.0
        on = v > 0
        if not on.any():
            continue
        x = xy[:, :, n, 0].view(b, k, 1, 1)
        y = xy[:, :, n, 1].view(b, k, 1, 1)
        d0, d1 = gy - y, gx - x
        s = torch.sqrt(d0 * d0 + d1 * d1)                   # np.linalg.norm(...) ** 2
        dist = s * s
        hj = torch.exp(-dist / (2 * self.std ** 2)).to(torch.float32)
        m = on.view(b, k, 1, 1)
        heat = torch.where(m, torch.maximum(heat, hj), heat)
        if self.generate_locref:
            dx = ((x - gx) * self.locref_scale).to(torch.float32).expand(b, k, h, w)
            dy = ((y - gy) * self.locref_scale).to(torch.float32).expand(b, k, h, w)
            mm = m.expand(b, k, h, w)
            loc[:, 0::2] = torch.where(mm, dx, loc[:, 0::2])
            loc[:, 1::2] = torch.where(mm, dy, loc[:, 1::2])
            near = (dist <= self.dist_thresh_sq) & m
            loc_mask[:, 0::2] = torch.where(near, 1, loc_mask[:, 0::2])
            loc_mask[:, 1::2] = torch.where(near, 1, loc_mask[:, 1::2])

    target = {"heatmap": {"target": heat, "weights": weights}}
    if self.generate_locref:
        ldev = outputs["locref"].device
        target["locref"] = {"target": loc.to(ldev), "weights": loc_mask.to(ldev)}
    if timing:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        _T["target"] += time.perf_counter() - t0
    return target


def _timed_step(self, batch, mode="train"):
    if mode != "train":
        return _ORIG["step"](self, batch, mode)
    t_in = time.perf_counter()
    last = _T["last_exit"]
    i = _T["n"]
    _T["on"] = MEASURE_FROM <= i < MEASURE_FROM + MEASURE_N
    if _T["on"] and last is not None:
        _T["wait"] += t_in - last
    out = _ORIG["step"](self, batch, mode)                  # ends with .cpu() on the losses — that is the synchronization
    t_out = time.perf_counter()
    if _T["on"]:
        _T["step"] += t_out - t_in
    _T["n"] = i + 1
    _T["last_exit"] = t_out
    if _T["n"] == MEASURE_FROM + MEASURE_N:
        _T["on"] = False
        n = MEASURE_N
        wait, step, tgt = 1000 * _T["wait"] / n, 1000 * _T["step"] / n, 1000 * _T["target"] / n
        print(f"\n[speed] average step over {n} steps: waiting for images {wait:.0f} ms, "
              f"step itself {step:.0f} ms (of which targets {tgt:.0f} ms) -> {1000 / (wait + step):.2f} steps/s\n", flush=True)
    return out


def _fix_seeds_fast(seed):
    _ORIG["fix_seeds"](seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _worker_init(worker_id: int) -> None:
    """Image preparation process: one OpenCV/torch thread, below-normal priority (Windows)."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass
    torch.set_num_threads(1)
    if sys.platform == "win32":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)     # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:  # noqa: BLE001
            pass


def apply(fast_targets=True, cudnn_fast=True, persistent=True, worker_limits=True) -> list[str]:
    """Enables the speed-ups. Returns the list of what is enabled (for the log)."""
    from deeplabcut.pose_estimation_pytorch import utils as dlc_utils
    from deeplabcut.pose_estimation_pytorch.apis import training as dlc_training
    from deeplabcut.pose_estimation_pytorch.models.target_generators import heatmap_targets as ht
    from deeplabcut.pose_estimation_pytorch.runners import train as dlc_train

    done = []
    if fast_targets and "forward" not in _ORIG:
        _ORIG["forward"] = ht.HeatmapGaussianGenerator.forward
        ht.HeatmapGaussianGenerator.forward = fast_forward
        done.append("targets on the GPU")
    if cudnn_fast and "fix_seeds" not in _ORIG:
        _ORIG["fix_seeds"] = dlc_utils.fix_seeds
        dlc_utils.fix_seeds = _fix_seeds_fast
        done.append("cuDNN benchmark")
    if persistent and "DataLoader" not in _ORIG:
        _ORIG["DataLoader"] = dlc_training.DataLoader

        def DataLoader(*a, **kw):                           # noqa: N802
            if kw.get("num_workers", 0) > 0:
                kw.setdefault("persistent_workers", True)
                if worker_limits and kw.get("worker_init_fn") is None:
                    kw["worker_init_fn"] = _worker_init
            return _ORIG["DataLoader"](*a, **kw)

        dlc_training.DataLoader = DataLoader
        done.append("workers are not restarted")
        if worker_limits:
            done.append("image preparation: 1 thread per process, lower priority than the main one")
    if "step" not in _ORIG:
        _ORIG["step"] = dlc_train.PoseTrainingRunner.step
        dlc_train.PoseTrainingRunner.step = _timed_step
    return done


def _timed_orig_forward(self, stride, outputs, labels):
    if _T["on"]:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
    out = _ORIG["forward"](self, stride, outputs, labels)
    if _T["on"]:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        _T["target"] += time.perf_counter() - t0
    return out


def apply_timing_only():
    """Only the step time measurement, without speed-ups (for train_dlc.py --old)."""
    from deeplabcut.pose_estimation_pytorch.models.target_generators import heatmap_targets as ht
    from deeplabcut.pose_estimation_pytorch.runners import train as dlc_train
    if "forward" not in _ORIG:
        _ORIG["forward"] = ht.HeatmapGaussianGenerator.forward
        ht.HeatmapGaussianGenerator.forward = _timed_orig_forward
    if "step" not in _ORIG:
        _ORIG["step"] = dlc_train.PoseTrainingRunner.step
        dlc_train.PoseTrainingRunner.step = _timed_step


def check_fast_targets(device="cpu", trials=30, seed=0) -> float:
    """Compares the fast targets with the original DeepLabCut on random points. -> max. discrepancy."""
    from deeplabcut.pose_estimation_pytorch.models.target_generators.heatmap_targets import HeatmapGaussianGenerator

    orig = _ORIG.get("forward", HeatmapGaussianGenerator.forward)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for t in range(trials):
        b, k, h, w = int(rng.integers(1, 5)), int(rng.integers(1, 60)), int(rng.integers(8, 70)), int(rng.integers(8, 70))
        stride = float(rng.choice([4, 8, 2, 4.0, 3.5]))
        g = HeatmapGaussianGenerator(num_heatmaps=k, pos_dist_thresh=float(rng.choice([17, 5, 12.5])),
                                     heatmap_mode="KEYPOINT", gradient_masking=bool(rng.integers(0, 2)),
                                     background_weight=float(rng.choice([0.0, 0.3])),
                                     generate_locref=bool(rng.integers(0, 2)) or t % 3 == 0,
                                     locref_std=float(rng.choice([7.2801, 3.0])))
        n_ind = int(rng.choice([1, 1, 2, 3]))
        xy = rng.uniform(-20, max(h, w) * stride + 20, (b, n_ind, k, 2))
        vis = rng.choice([-1, 0, 1, 2], (b, n_ind, k, 1), p=[0.15, 0.25, 0.1, 0.5])
        kp = np.concatenate([xy, vis], -1).astype(np.float32)
        lab = torch.tensor(kp[:, 0] if n_ind == 1 and t % 2 == 0 else kp)
        outs = {"heatmap": torch.zeros(b, k, h, w, device=device)}
        if g.generate_locref:
            outs["locref"] = torch.zeros(b, 2 * k, h, w, device=device)
        a = orig(g, stride, outs, {"keypoints": lab})
        c = fast_forward(g, stride, outs, {"keypoints": lab.to(device)})
        for head in a:
            for key in ("target", "weights"):
                x, y = a[head][key].cpu(), c[head][key].cpu()
                assert x.shape == y.shape, (head, key, x.shape, y.shape)
                assert x.dtype == y.dtype, (head, key, x.dtype, y.dtype)
                worst = max(worst, float((x.double() - y.double()).abs().max()))
    return worst
