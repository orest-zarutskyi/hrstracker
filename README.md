# HRStracker

[![Checks](https://github.com/orest-zarutskyi/hrstracker/actions/workflows/checks.yml/badge.svg)](https://github.com/orest-zarutskyi/hrstracker/actions/workflows/checks.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![PyTorch · DeepLabCut 3](https://img.shields.io/badge/PyTorch-DeepLabCut%203.0-ee4c2c)
![Qt · PySide6](https://img.shields.io/badge/UI-PySide6-41cd52)
![Maya](https://img.shields.io/badge/export-Autodesk%20Maya-37a5cc)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**HRStracker is markerless motion capture for horses that works from ordinary video.** A fine-tuned pose
network finds 54 anatomical keypoints in every frame. A model-based solver with learned pose priors lifts
them to a 3D skeleton, and the animation is exported as a Maya scene and retargeted onto a production rig.
The desktop app also includes a human-in-the-loop labelling and fine-tuning loop, so an animator can adapt
the network to a new horse, arena or camera without writing code.

![Demo: 54 keypoints on video and the solved 3D skeleton](docs/media/hero.gif)

<sub>PFERD horse 1, trial 0007, two cameras. Left: keypoints on camera 23604. Right: the 3D skeleton solved from both
views, with hoof trails. [MP4 version](docs/media/hero.mp4).</sub>

## ML and engineering highlights

- **Fine-tuned a foundation pose model for a new skeleton.** SuperAnimal-Quadruped (HRNet-w32, DeepLabCut 3,
  PyTorch) was re-trained from 39 generic quadruped points to 54 horse-specific markers on two domains:
  PFERD (studio mocap, about 44k images) and Horse-30 (outdoor, about 5k images, mapped label set). Data is
  split by **horse**, not by frame.
- **Visibility-aware training.** Occluded far-side points are trained as an *empty heatmap* ("not visible")
  and points with no data are ignored, implemented by patching DeepLabCut's data loader in process. v1 had
  put the hidden far knee at 0.9 confidence; v2 learns to stay silent there.
- **Active learning in the product.** The app picks frames to label by uncertainty: robust z-scores of
  confidence hesitation, keypoint jitter and solver residual. It then clusters candidates with k-means over
  pose and appearance for diversity, prefills network hints, and fine-tunes with **replay** of the original
  training data against catastrophic forgetting. The before/after report is computed on held-out frames.
- **Learned priors make monocular 3D work.** Per-joint and whole-pose Mahalanobis priors were learned from
  marker mocap. On the reproducible benchmark, removing them raises the leg-angle error from 4.7° to 13.6°.
- **Training throughput.** Gaussian heatmap targets were moved from a NumPy loop (864 evaluations per step)
  to one batched GPU op, numerically identical to the original. A CPU-starved data pipeline was found and
  fixed: the GPU had been at 11 % utilisation.
- **Honest evaluation.** A reproducible benchmark runs on the CPU in the light environment, with no network
  weights needed. Development measurements are labelled as such, best-case conditions are named, and the
  known failure modes are listed below.

The full write-up of the models, data, training changes and evaluation is [docs/ml.md](docs/ml.md). A one-page
project story, including what did not work, is [docs/case-study.md](docs/case-study.md).

## Results

### Reproducible: solver benchmark (no GPU needed)

`tools/benchmark_solver.py` runs on the 240-frame PFERD clip. The ground truth is the marker mocap solved by
the same skeleton model. The inputs are the PFERD markers projected into each camera, so this measures the
**2D → 3D lifting stage**. A noise sweep stands in for network error.

![Solver benchmark: modes, ablation, robustness](docs/media/solver_benchmark.png)

| Run (240 frames) | Leg-angle error, median | PA-MPJPE | Reprojection |
|---|---|---|---|
| One camera (23604 / 21386) | 4.7° / 4.5° | 6.0 / 5.1 cm | 1.7 / 1.6 px |
| **Two cameras** | **2.4°** | **1.3 cm** | 1.3 px |
| One camera, no whole-pose prior | 7.2° | 13.0 cm | 1.6 px |
| One camera, no pose priors | 13.6° | 27.3 cm | **1.1 px** |
| One camera, keypoint noise σ = 2 % of horse height | 5.9° | 7.7 cm | 5.3 px |
| … + 15 % of visible keypoints dropped | 5.9° | 7.7 cm | 5.1 px |

**Without the priors, the solver fits the image better while the 3D pose gets three times worse.** That is the
monocular depth ambiguity, and the mocap-learned priors resolve it. Noise and missing points degrade the result
gradually instead of breaking it.

Leg-angle error is the median absolute difference of the interior angle at 16 leg joints. PA-MPJPE is the mean
joint error after a per-frame rigid alignment. Details and the full table are in
[docs/evaluation.md](docs/evaluation.md).

![Single camera vs two cameras over the marker mocap](docs/media/single_vs_mocap.gif)

### Recorded during development

These are full-pipeline numbers with the trained network. The weights and raw runs are not in the repo; the
setups are described in [docs/ml.md](docs/ml.md).

| Measurement | Result |
|---|---|
| 2D keypoints, PFERD horse 5 (never seen in training) | **91 %** within ¼ radius-bone length |
| 2D keypoints, 10 held-out Horse-30 horses | **97 %** within 5 % of horse height |
| Fine-tuning on own frames: points the annotator corrected | 30 px → **20 px** median error |
| Whole-pose prior: leg angle error at trot | 16.4° → **8.6°** |
| Carpal hyperextension limit: frames with carpus bent back > 7° | 21 % → **2.1 %** |
| Full pipeline vs mocap, one camera / two cameras: leg angles | 10.2° / **6.2°** |
| Full pipeline vs mocap, one camera / two cameras: hoof sliding | 8.9 cm / **2.2 cm** |

![Recorded development results](docs/media/dev_results.png)

## How it works

```mermaid
flowchart LR
    V["Video<br/>(phone, any camera)"] --> D["Horse detector<br/>Faster R-CNN + box tracking"]
    D --> K["54-keypoint network<br/>HRNet-w32, fine-tuned"]
    K --> S["3D solver<br/>robust least squares<br/>+ learned pose priors"]
    S --> M["Maya .ma<br/>skeleton + hoof tracks"]
    M --> R["Retarget onto rig<br/>keys at gait phases"]
    K -.->|doubtful frames| L["Labelling window"]
    L -.->|fine-tune + replay| K
```

| Stage | What it does | Code |
|---|---|---|
| Detection | Finds the horse, keeps the same box through the clip, and ignores the handler | [`video_2d.py`](horse_v2/scripts/video_2d.py), [`box_track.py`](horse_v2/scripts/box_track.py) |
| Keypoints | 54 points with confidence; hidden points score low by design | [`dlc_v2.py`](horse_v2/scripts/dlc_v2.py), [`prep_v2.py`](horse_v2/scripts/prep_v2.py) |
| Active labelling | Ranks doubtful frames, picks diverse frames, labels with hints | [`frame_doubt.py`](horse_v2/scripts/frame_doubt.py), [`label_frames.py`](horse_v2/scripts/label_frames.py), [`label_tool.py`](horse_v2/app/label_tool.py) |
| Fine-tuning | Trains from v2 weights with replay, picks the snapshot by RMSE, reports before/after | [`finetune.py`](horse_v2/scripts/finetune.py) |
| 3D solve | One camera, two calibrated cameras, or marker mocap; foot lock, joint limits, ground plane | [`horse_solver.py`](horse_v2/scripts/horse_solver.py) |
| Export | Maya ASCII scene, with frame 0 as the rest pose and hoof contact tracks | [`horse_maya_export.py`](horse_v2/scripts/horse_maya_export.py) |
| Retarget | Rig check, key reduction at hoof strike, stance end and swing apex, per-bone report | [`horse_retarget_v2.py`](horse_v2/maya/horse_retarget_v2.py) |

## The app

![HRStracker 0.8: two cameras with keypoints, 3D skeleton, timeline with hoof contacts](docs/screenshots/v0.8_loaded.png)

A PySide6 desktop app walks through the steps Video → Keypoints → Skeleton →
Export:

- a 3D view with orbit and follow modes;
- a timeline with hoof-contact tracks coloured by side and the gait read from the contacts;
- editing of the pelvis trajectory;
- export of an mp4 with the keypoints and the 3D skeleton side by side.

The neural network runs in a separate DeepLabCut process. The window and the solver run on a light Python
environment.

![Labelling window: network hints, visible/hidden/unknown states, a 3D reference horse](docs/media/label_tool.png)

The labelling window shows a frame that the active-learning step flagged as doubtful ("keypoints jump"). The
network's hints are prefilled, and the 3D reference model shows where the selected point should be.

## Quick start

Requirements: Windows 10/11 and Python 3.12. An NVIDIA GPU is needed only for the network and for
fine-tuning.

```powershell
setup.bat          # creates .venv with PySide6, numpy, scipy, OpenCV
HRStracker.bat     # starts the app; "HRStracker (debug console).bat" shows errors
```

**Demo without the network.** Put the PFERD clip in `test_data\PFERD_demo`, add both `.avi` files and choose
the model "PFERD markers (no network)". Then run the two-camera skeleton. The steps are in
[docs/USER_GUIDE.md](docs/USER_GUIDE.md).

**Benchmark and README media:**

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe tools\benchmark_solver.py --quick   # 3 modes, about 4 min on CPU
.venv\Scripts\python.exe tools\benchmark_solver.py           # + ablation and noise sweep, about 45 min
.venv\Scripts\python.exe tools\make_media.py           # GIFs and charts in docs\media
.venv\Scripts\python.exe -m pytest
```

**With the network.** Place a `dlc_env` folder next to the app (Python 3.12, CUDA torch, DeepLabCut 3.0.2, the
SuperAnimal weights) and the models in `data\dlc\`. The header of the window shows which environment is in
use.

## Repository layout

```
horse_v2/app/        PySide6 app: main window, labelling tool, 3D view, timeline, hoof contacts
horse_v2/scripts/    data prep, training patches, fine-tuning, inference, evaluation, solver, Maya export
horse_v2/maya/       retargeting tool that runs inside Maya
tools/               solver benchmark, README media, headless screenshots
tests/               unit tests (no GPU, no data)
docs/                ML write-up, evaluation, case study, user guide (RU), design mock-up, media
```

Not in git: `.venv`, `dlc_env`, `data/` (keypoints, skeletons, scenes, models), `test_data/` (the PFERD clip)
and `_archive/`.

## Limitations

- **One body shape.** The bone lengths come from PFERD horse 1, so every horse is solved with its
  proportions.
- **Depth from one camera.** A single camera holds depth poorly. The hooves float above or sink below the floor
  by about 12 cm, and the horse drifts toward and away from the camera. Two cameras fix most of this.
- **Shooting conditions.** The best case is a side view from a tripod, without zoom or panning, at walk or trot
  across the frame. Gallop, tight turns and a rider are untested or worse.
- **Optimistic numbers.** The recorded full-pipeline numbers are a best case: the trial was in the network's
  training data and the cameras are calibrated. The reproducible benchmark measures lifting from clean
  keypoints plus synthetic noise, not network error on new footage.
- **Fine-tuning report.** The before/after report uses frames of the same video, so it overestimates
  quality on new footage.
- **Weights not public.** The model weights and the DeepLabCut environment are not published.

## Data, credits and licences

The code is under the [MIT License](LICENSE). The MIT licence does not cover the third-party data or anything
derived from it. That includes the PFERD-based skeleton and pose priors (`horse_v2/scripts/horse1_*.json`,
`horse1_pose_full.npz`, `horse_model.npz`) and the screenshots and animations that show PFERD footage. These
keep the terms of their sources, listed below.

- **PFERD**: Li et al., 2024, a multi-camera marker mocap dataset of horses. The author has permission from
  the PFERD authors to publish project materials that use PFERD, including the screenshots and animations
  here. This permission does not re-license the dataset.
- **SuperAnimal-Quadruped** (Ye et al., 2024, DeepLabCut): the weights are under an academic non-commercial
  licence.
- **Horse-30** (Mathis et al., 2021): CC BY-NC-SA 4.0.
- **Treadmill test videos** (Gmel et al., Mendeley Data): CC BY 4.0. Other test videos were shot by the
  author or found in open sources, and are not redistributed.

Author: **Orest Zarutskyi**. Version history: [CHANGELOG.md](CHANGELOG.md).
