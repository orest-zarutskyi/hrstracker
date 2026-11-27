# Machine learning in HRStracker

This page covers the models, the data, the training changes and the evaluation behind HRStracker. Each
section links to the script that implements it. The scripts' docstrings record the
measurements and the reasons for each change. Numbers marked *recorded* come from those development
runs. The raw training runs and model weights are not in the repository (see
[Reproducibility](#reproducibility)). Numbers marked *reproducible* come from
[`tools/benchmark_solver.py`](../tools/benchmark_solver.py), which anyone can run on the bundled clip.

- [1. Keypoint network](#1-keypoint-network)
- [2. Training v2: teaching the network to say "not visible"](#2-training-v2-teaching-the-network-to-say-not-visible)
- [3. Human-in-the-loop fine-tuning](#3-human-in-the-loop-fine-tuning)
- [4. Making DeepLabCut training faster](#4-making-deeplabcut-training-faster)
- [5. From 2D keypoints to a 3D skeleton](#5-from-2d-keypoints-to-a-3d-skeleton)
- [6. Evaluation](#6-evaluation)
- [Reproducibility](#reproducibility)

## 1. Keypoint network

| | |
|---|---|
| Framework | DeepLabCut 3.0.2, PyTorch engine |
| Starting weights | SuperAnimal-Quadruped, HRNet-w32 pose model (top-down) |
| Output | 54 horse keypoints (heatmaps + confidence), instead of SuperAnimal's 39 generic quadruped points with three per leg |
| Horse detector | SuperAnimal Faster R-CNN ResNet50-FPN v2 (frozen), or torchvision COCO "horse" class when people stand next to the horse |
| Box selection | [`box_track.py`](../horse_v2/scripts/box_track.py): up to 5 boxes per frame; keeps the box that continues the previous one, so the keypoints do not jump to the handler |
| Inference | [`video_2d.py`](../horse_v2/scripts/video_2d.py): any mp4/mov/avi/mkv, frames streamed from the video, no calibration |

The 54 keypoints are the skeletal markers 1–31 of the PFERD marker set on both sides of the horse, plus the rear
hoof markers 72 and 75 ([`horse_points.py`](../horse_v2/scripts/horse_points.py)). The rear hoof markers were
chosen over the side ones because every PFERD horse has them, including the pony.

![54 keypoints](media/keypoints_54.png)

**Why a horse-specific model.** SuperAnimal places three points per leg ("thigh", "knee", "paw"). A rig needs
the carpus, fetlock, hock and hoof as separate joints. The project therefore fine-tunes the SuperAnimal backbone
on a horse marker set and keeps SuperAnimal in the app only as a baseline.

**v1, PFERD only** ([`prep_dlc.py`](../horse_v2/scripts/prep_dlc.py)):

- Data is split by horse. Horses 1–4 are used for training, and the last trial of each goes to validation.
  Horse 5 is never in the project and is kept for the final test ([`eval_dlc.py`](../horse_v2/scripts/eval_dlc.py)).
- A frame is sampled when the 3D markers have moved by more than 5 cm on average since the last sampled
  frame. Each sampled frame is taken from every camera.
- Labels are the PFERD 3D markers projected into each camera. Points on the far side of the body are left
  unlabelled.

**What went wrong with v1.** DeepLabCut skips unlabelled points, so the network never saw an example of
"this point is hidden". On side views it placed the far-side knee with 0.9 confidence. The solver then trusted
that point.

## 2. Training v2: teaching the network to say "not visible"

[`prep_v2.py`](../horse_v2/scripts/prep_v2.py) and [`dlc_v2.py`](../horse_v2/scripts/dlc_v2.py)

1. **Visibility-aware targets.** An occluded far-side point (head, neck, body and upper legs on the far side)
   keeps its true coordinates. It also gets `visibility = 0` and `background_weight = 1`, so the network learns an
   *empty* heatmap for it. A point with no data (no marker, or not labelled in Horse-30) gets
   `visibility = −1` and contributes no loss. DeepLabCut's loader is patched inside the training process,
   and no DeepLabCut files are modified.
2. **A second domain: Horse-30.** These are thirty horses filmed outdoors, which the PFERD studio images do
   not cover.
   - Horse-30 keypoints were mapped to the 54-point set. The mapping was checked against v1 predictions on
     7,579 frames: Near/Off legs, knee → carpus, hock → hock, fetlock offset ≈ 4 % of horse height.
     Points that sit elsewhere on the body (toe, stifle, elbow, withers) are not mapped.
   - The Horse-30 images were stored at 288×162. They are upscaled back to the labelling resolution, so
     the horse box has the same scale as in PFERD.
   - Data is split by horse: 18 videos for training, 2 for validation and 10 for test. Videos that may
     show the same horse are kept in the same split.
   - The far-side points are marked hidden on every Horse-30 frame. The frames are profile views, with
     body length / height between 0.82 and 1.03 in 90 % of them.
   - Horse-30 training frames are repeated 3× to balance about 44k PFERD images against about 5k Horse-30
     images.
3. **Augmentation.** Brightness, contrast, hue, gamma and occasional greyscale. Horizontal mirroring
   **with the left and right keypoints swapped**. Random shift and scale of the horse box.
4. **The detector is not trained.** A detector fine-tuned on PFERD (3 epochs, horse 1 and the pony) drew
   boxes around the shadow or part of the legs in half the frames of internet videos. The frozen
   SuperAnimal or COCO detector generalises better.

*Recorded* results for v2 on horses it never saw:

| Test set | Metric | v2 |
|---|---|---|
| PFERD horse 5 (held out by horse) | keypoints within ¼ of the radius bone length | **91 %** |
| Horse-30, 10 held-out horses | keypoints within 5 % of horse height | **97 %** |

[`eval_dlc.py`](../horse_v2/scripts/eval_dlc.py) also reports, for each keypoint and body region, the
detection rate, the median error in px and cm, and the **left/right swap rate**: the share of detections
that lie closer to the mirrored marker.

## 3. Human-in-the-loop fine-tuning

The general model is never perfect on a new horse, coat colour, arena or camera. The app therefore includes a
complete active-labelling loop that a user can run without writing code.

```mermaid
flowchart LR
    A["Run v2 on the video"] --> B["Score every frame:<br/>confidence near threshold,<br/>keypoint jitter,<br/>solver residual"]
    B --> C["Pick N frames:<br/>half 'doubtful',<br/>k-means over pose + appearance"]
    C --> D["Labelling window:<br/>network hints prefilled,<br/>visible / hidden / unknown"]
    D --> E["Fine-tune from v2 weights<br/>+ replay of PFERD/Horse-30"]
    E --> F["Before/after on held-out<br/>own frames"]
    F -->|"switch model,<br/>re-run"| A
```

**Frame selection** ([`label_frames.py`](../horse_v2/scripts/label_frames.py),
[`frame_doubt.py`](../horse_v2/scripts/frame_doubt.py)):

- **Doubt score.** Each frame gets three robust z-scores, `(v − median) / (1.4826·MAD)`, computed against
  the rest of the video:
  - hesitation: the share of keypoints whose confidence lies in the band thr − 0.1 … thr + 0.2;
  - jitter: the p90 of each keypoint's second difference, normalised by box height. This also catches
    left/right leg swaps;
  - solver residual.

  A frame is "doubtful" when its maximum score is ≥ 3σ. On a grazing-horse video of 808 frames, 8 % of
  frames were flagged, including a head turn.
- **Diversity.** Each candidate is described by a 16×16 greyscale thumbnail of the horse box plus its 2D pose.
  The candidates are clustered with k-means into N groups, and the medoid of each group is taken. Half of
  the budget goes to doubtful frames. Picked frames are at least 0.2 s apart. New frames are appended to an
  existing labelling session.

**Labelling window** ([`label_tool.py`](../horse_v2/app/label_tool.py)). The network's points are prefilled:
confident ones as *visible* and the rest as *unknown*. A 3D horse model shows where each point should be. That
model is built from the production rig by [`build_horse_model.py`](../horse_v2/scripts/build_horse_model.py).
Three states map to three losses:

| State | Loss |
|---|---|
| visible | normal heatmap target |
| hidden | empty heatmap ("not visible") |
| unknown | ignored |

![Labelling window](media/label_tool.png)

**Training** ([`finetune.py`](../horse_v2/scripts/finetune.py)):

- **Start point.** Training starts from the v2 weights only. The epoch counter, optimiser state and LR schedule
  are reset, so DeepLabCut does not "resume" v2 at epoch 18.
- **Validation split.** Every 5th verified frame of each video, in time order, is held out for validation.
- **Batch mix.** Own frames are repeated until they make up about 30 % of the training images, at most 20×.
  At least 300 optimiser steps are enforced: 41 frames once gave 36 steps in total, and the corrected points
  only improved from 33 to 18 px on the training frames themselves.
- **Replay against catastrophic forgetting.** 3,000 random v2 training images (PFERD + Horse-30) and 200 v2
  validation images are added to the run. They are hard links, so no disk space is used. A 3,200-image replay
  pack (`make_replay_pack.py`) covers the portable build, which has no full v2 project.
- **Schedule.** LR 5e-5, then 1e-5 after 70 % of the epochs and 1e-6 after 90 %. The v2 augmentations stay
  on. The detector is not trained.
- **Model selection.** The best snapshot is chosen by validation **RMSE, not mAP**. mAP on one's own frames
  saturates at 100, which made selection pick epoch 2.
- **Far-side rule.** When one side of the head, neck and body is clearly labelled (≥ 70 % visible) and the
  other side is almost unlabelled (≤ 30 %), the "unknown" points on the far side are trained as hidden.
  Without it, the hidden-point specificity dropped from 100 % to 81 %: the network started "seeing" the far
  temple and pelvis.
- **4K input.** 4K frames are downscaled once to 1,920 px on the long side. JPEG decoding had taken two thirds
  of every training step.
- **Two modes.** A **shared** model accumulates labels from all videos. A **per-video** model is trained on
  one video only, comparable to actor-specific calibration in human mocap.

**Before/after report.** The report is written to `finetune_report.json` and shown in the app. It contains
three metrics, each computed for v2 and the fine-tuned model:

- median px error on visible points;
- PCK: visible points found (conf ≥ 0.2) within 5 % of horse size;
- hidden-point specificity: the share of hidden points that the network scores below 0.2.

Most hints are accepted as they are, and an accepted hint *is* v2's own answer. The report therefore lists the
**corrected points** separately: these are the points the annotator moved by more than 3 px. *Recorded* on a 4K
video, with 88 % of hints accepted and a heatmap cell of about 20 px:

| Held-out frames of the same video | v2 | fine-tuned |
|---|---|---|
| All visible points, median error | 1.9 px | 6.7 px |
| Points the annotator corrected, median error | 30 px | **20 px** |

The first row is the artefact described above: accepted hints are free for v2. The second row is the one
that measures learning. Both rows use frames of the same video, so they overestimate quality on a new
video. The app says so next to the number.

## 4. Making DeepLabCut training faster

[`dlc_speed.py`](../horse_v2/scripts/dlc_speed.py). The changes are applied by patching inside the training
process, so DeepLabCut stays unmodified:

- **Heatmap targets on the GPU.** DeepLabCut builds Gaussian targets in a NumPy loop: 16 images × 54 points =
  864 evaluations per step on the main process. They are now computed in one batched tensor op with the same
  formula, operation order and float64. A check (`check_fast_targets`) confirms that the result matches the
  original.
- **cuDNN.** `deterministic = False` and `benchmark = True`.
- **Data loading.** Persistent data-loader workers.
- **Worker priority.** Each worker runs single-threaded (OpenCV and torch) at lower OS priority. In the v2
  trial the CPU was at 98 % and the GPU at 11 %, with a 307 ms step: the process feeding the GPU was starved.
- **Timing.** A step-time breakdown (waiting for data / step / target generation) is logged for steps
  20–119 of the first epoch, so a bottleneck is visible at once.

## 5. From 2D keypoints to a 3D skeleton

[`horse_solver.py`](../horse_v2/scripts/horse_solver.py) fits a 34-joint skeleton to the keypoints. The
skeleton has the bone lengths of PFERD horse 1. The solver runs from one uncalibrated camera, from two
calibrated cameras, or from PFERD marker mocap; the mocap mode is the reference.

```mermaid
flowchart LR
    P["54 keypoints<br/>+ confidence"] --> W["Confidence → weight<br/>(ramp around threshold)"]
    W --> S["Per-frame robust least squares<br/>joint rotations + root pose"]
    PR["Pose priors learned from<br/>horse-1 mocap"] --> S
    S --> FL["Stance detection →<br/>foot-lock pass"]
    FL --> SM["Butterworth on quaternions<br/>+ root position"]
    SM --> G["Ground plane from hooves<br/>or calibration"]
    G --> O[".json skeleton · Maya .ma · hoof tracks"]
```

- **Objective.** The solver uses `scipy.optimize.least_squares` with a soft-L1 loss (scale 2σ) over joint
  rotations and the root pose. The residuals are in units of σ:
  - 2D reprojection, with σ = 0.8 % of horse height in the image and each point weighted by its confidence;
  - temporal smoothness against the previous frame;
  - a per-joint Mahalanobis **pose prior** learned from horse 1's 3D mocap (`horse1_pose_prior.json`);
  - a **whole-pose prior**: mean and inverse covariance of all joint angles together
    (`horse1_pose_full.npz`), learned from *other* trials of horse 1. At trot the elbow, carpus and fetlock
    flex together. With only per-joint priors the legs "folded" and the horse looked lame.
- **Initialisation.** The first frame starts from 8 headings relative to the camera, and the solver keeps the
  best one. A later frame restarts the same way when the warm start from the previous frame does not fit.
  A leg whose confident points lie far from the skeleton is re-initialised on its own.
- **Physical constraints.**
  - Hoof lock in stance: a stance detector runs, then a second pass pins the hooves. This costs about 1.8×
    the time.
  - A carpal hyperextension limit of 5°.
  - Optional straight stance legs.
  - Optional "far legs follow near legs with a half-cycle lag". The gait period comes from Pearson
    autocorrelation; this is for walk and trot only.
- **Two cameras.** The relative pose comes from calibration, and the scale from the two views. Jump frames
  are dropped. A chessboard-and-clap calibration tool (`two_cam_setup.py`) covers your own cameras.
- **Recorded** effect of the whole-pose prior (PFERD trial 0007, camera 21386, 2,400 frames, v2 network):

  | Gait | Leg angle error, before | After |
  |---|---|---|
  | Walk / standing | 9.1° | 6.8° |
  | Trot | 16.4° | 8.6° |

  The solver runs at 0.08 s per frame on 2 cores.

## 6. Evaluation

Two kinds of numbers are kept apart throughout the project:

| | What it measures | Where |
|---|---|---|
| **Reproducible** | Solver accuracy from keypoints, against PFERD marker mocap; ablation of priors; robustness to keypoint noise | [`tools/benchmark_solver.py`](../tools/benchmark_solver.py) → [evaluation.md](evaluation.md) |
| **Recorded** | Network accuracy on held-out horses, fine-tuning before/after, solver changes on full trials with v2 predictions | script docstrings, this page |

The most honest end-to-end figure is the *recorded* full-pipeline measurement on PFERD (network + solver
against mocap):

| | Leg angle error | Hooves above/below floor | Depth | Hoof sliding |
|---|---|---|---|---|
| One camera | 10.2° | 12.0 cm | 11.7 cm | 8.9 cm |
| Two cameras | 6.2–6.4° | 1.7 cm | 1.0 cm | 2.2–2.3 cm |

This is a best case, for three reasons. Frames of trial 0007 were in the network's training set, the bone
lengths come from the same horse, and the cameras are calibrated. Accuracy on a new horse filmed with a phone
has not been measured.

## Reproducibility

| Artefact | In the repo |
|---|---|
| Training data preparation, training patches, fine-tuning, evaluation scripts | yes |
| Pose priors learned from PFERD horse 1 (`horse1_*`) | yes |
| 240-frame PFERD clip for the demo and benchmark | no (`test_data/`, PFERD terms) |
| Model weights (v1, v2, fine-tuned), DeepLabCut environment | no (`data/dlc`, `dlc_env`) |
| Raw training logs | no |

The solver, the benchmark, the app (in PFERD-markers mode) and the README media all run on the light `.venv`,
without DeepLabCut or a GPU.
