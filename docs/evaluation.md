# Evaluation

The numbers here are produced by [`tools/benchmark_solver.py`](../tools/benchmark_solver.py) and are
stored in [`reports/solver_benchmark/results.json`](../reports/solver_benchmark/results.json). For the
network metrics and the fine-tuning before/after report, see [ml.md](ml.md#6-evaluation).

## Setup

| | |
|---|---|
| Clip | PFERD horse 1, trial `20201128_ID_1_0007`, frames 60–299 (240 frames, 30 fps), walk and trot on a lunge circle |
| Cameras | Miqus 23604 and 21386, PFERD calibration |
| Ground truth | PFERD marker mocap solved with the same 34-joint skeleton (`horse_solver.py --mode 3d`) |
| Input | PFERD markers projected into each camera and converted to the 54 keypoints (`pferd_points.py`). Far-side points get low confidence, like the network's output |
| Solver settings | the app defaults: 8 Hz smoothing, foot lock on, carpus limit 5°, straight stance legs |
| Hardware | CPU only, one process |

**What this measures.** The inputs are clean projected markers, so the benchmark isolates the **2D → 3D lifting
stage**: the solver, its priors and its constraints. Network error is approximated by the noise sweep. The real
network's errors are not Gaussian: they are biased near occlusions and sometimes swap left and right.

## Metrics

- **Leg-angle error.** The median absolute difference of the interior angle at 16 leg joints: shoulder, elbow,
  carpus and front fetlock, hip, stifle, hock and hind fetlock, on both sides. It is independent of global
  position and heading, which a single camera cannot recover exactly. p90 is reported too.
- **PA-MPJPE.** The mean per-joint position error after a per-frame rigid (Kabsch) alignment. There is no
  scaling, because both skeletons share the bone lengths.
- **Reprojection.** The median 2D residual of the solved skeleton, in pixels.

## Results

| Run | Input | Leg-angle error, median (p90) | PA-MPJPE | Reprojection | Time |
|---|---|---|---|---|---|
| Single camera 23604 | clean | **4.67°** (18.2°) | 6.03 cm | 1.72 px | 0.24 s/frame |
| Single camera 21386 | clean | **4.51°** (16.5°) | 5.06 cm | 1.62 px | 0.25 s/frame |
| Two cameras | clean | **2.35°** (8.3°) | **1.31 cm** | 1.30 px | 0.28 s/frame |
| Single camera, no whole-pose prior | clean | 7.20° (33.3°) | 13.00 cm | 1.59 px | 0.51 s/frame |
| Single camera, no pose priors | clean | 13.57° (42.2°) | 27.31 cm | **1.13 px** | 0.55 s/frame |
| Single camera | noise σ = 1 % of horse height | 5.19° (19.9°) | 6.89 cm | 3.17 px | 0.24 s/frame |
| Single camera | noise σ = 2 % | 5.88° (21.5°) | 7.67 cm | 5.29 px | 0.42 s/frame |
| Single camera | noise σ = 3 % | 6.56° (22.8°) | 8.33 cm | 7.49 px | 1.52 s/frame |
| Single camera | noise σ = 2 % + 15 % of visible points dropped | 5.90° (22.3°) | 7.67 cm | 5.05 px | 0.37 s/frame |

![Solver benchmark](media/solver_benchmark.png)

## Findings

1. **A second camera halves the angle error and cuts PA-MPJPE by a factor of 4.6.** From one view, the
   remaining error sits in the joints that move along the camera ray, and the p90 of 16–18° shows them.
2. **The learned priors are what make a single camera usable.** Without any prior, the solver fits the 2D points
   *better* (1.13 px against 1.72 px) while the 3D pose is three times *worse*. This is the classic
   monocular depth ambiguity: many 3D poses explain the same image, and the priors learned from mocap pick a
   plausible one. The whole-pose prior alone accounts for 2.5° of median error and halves the p90.
3. **Degradation is gradual.** At σ = 3 % of horse height the median error rises by 1.9° over clean input.
   Dropping 15 % of the visible points on top of σ = 2 % noise changes almost nothing (5.88° → 5.90°),
   because the skeleton and the priors fill the gaps.
4. **Cost.** The priors also speed the solver up (0.24 against 0.55 s/frame), since the optimisation
   converges faster. Heavy noise slows it down: σ = 3 % takes 1.5 s/frame because more frames fall back to
   a multi-start initialisation. A σ = 4 % run was stopped after 20 minutes and is not reported.

## Caveats

- One clip, one horse, 240 frames. The ground truth comes from the same skeleton model, so errors in the
  skeleton definition itself are not counted.
- The priors were learned from *other* trials of the same horse. On another horse, both the bone lengths and
  the priors transfer imperfectly. That is not measured here.
- The full-pipeline numbers with the trained network (10.2° from one camera, 6.2° from two) are in
  [ml.md](ml.md#6-evaluation). They were measured on 2,400 frames with v2 predictions.

## Reproduce

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe tools\benchmark_solver.py            # about 45 min on CPU; --quick for the 3 modes
.venv\Scripts\python.exe tools\benchmark_solver.py --resume   # continue an interrupted run
.venv\Scripts\python.exe tools\make_media.py --only bench,compare
```

The clip has to be in `test_data\PFERD_demo` with the PFERD folder layout (`ID_1\VIDEO_DATA`, `KP2D_DATA`,
`CAM_DATA`). It is not distributed with the repository.
