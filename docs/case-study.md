# Case study: horse motion capture from a phone video

**Problem.** Animating a horse by hand is slow, and marker mocap for horses needs a studio, markers glued to the
animal and a calibrated multi-camera rig. I wanted an animator to film a horse with a phone and get a Maya
animation on the studio's horse rig.

**Constraints.** The tool had to fit an animator, not an ML engineer:

- one consumer GPU;
- Windows;
- no calibration for the basic case;
- a desktop app instead of notebooks;
- a way to fix the model on a new horse without touching code.

## What I built

1. **A 54-keypoint horse model.** I fine-tuned SuperAnimal-Quadruped (HRNet-w32) in DeepLabCut 3 on PFERD
   marker data and on Horse-30. Data was split by horse, and one PFERD horse was held out entirely for
   testing.
2. **A 3D solver.** It fits a 34-joint skeleton to the keypoints with robust least squares. Pose priors
   learned from horse mocap hold the joints that one camera cannot see.
3. **A Maya pipeline.** It writes a `.ma` scene with hoof-contact tracks. A retargeting tool inside Maya keys
   the rig at gait phases and reports the deviation for each bone.
4. **An active-learning loop in the app.** The app picks doubtful and diverse frames and prefills hints in a
   labelling window. It then fine-tunes with replay and reports before and after.

## Decisions that mattered

| Decision | Why | Evidence |
|---|---|---|
| Train hidden points as "not visible" instead of leaving them unlabelled | v1 placed occluded points with 0.9 confidence, and the solver trusted them | v2 hidden points score low; the solver weights points by confidence |
| Add Horse-30 and split by horse | PFERD is one studio and five horses; the target is outdoor phone footage | 97 % PCK on 10 held-out Horse-30 horses, 91 % on the held-out PFERD horse |
| Keep the detector frozen | A PFERD-trained detector boxed the shadow in half of internet frames | Recorded on test videos, 14.10 |
| Whole-pose prior instead of per-joint priors only | At trot, independent joint priors let the legs fold | Trot leg error 16.4° → 8.6° (recorded); ablation 4.7° → 7.2° without it (reproducible) |
| Choose the fine-tuning snapshot by RMSE | mAP on one's own frames saturates at 100 and picked epoch 2 | Corrected points 30 → 20 px |
| Replay 3,000 original images during fine-tuning | Fine-tuning on 20–50 frames of one horse should not erase the general model | v2 validation images are scored in every before/after report |
| Report "corrected points" separately | 88 % of hints are accepted as they are, and an accepted hint is v2's own answer | All points: v2 1.9 px vs 6.7 px; corrected: 30 vs 20 px |

## What did not work, and what I changed

- **The ground-contact pass in the solver.** Adding the floor as a term during solving straightened the legs.
  It is now used only to place the scene, and foot lock is a separate stance-aware pass.
- **Too few optimiser steps.** 41 labelled frames without the replay data gave 36 steps in total, and the
  network did not learn. Own frames are now repeated, with a floor of 300 steps.
- **"Unknown" on the far side.** Annotators left far-side points as "unknown", which carries no loss. The
  network started detecting the far temple and pelvis, and hidden-point specificity fell from 100 % to 81 %.
  A labelling rule now trains them as hidden when the near side is clear.
- **4K footage starved the GPU.** JPEG decoding took two thirds of each step. Frames are now downscaled once,
  because the network crops the horse to 256×256 anyway.
- **The CPU-bound DeepLabCut loop.** The GPU was at 11 % utilisation. I moved the heatmap target generation to
  the GPU, numerically identical to the original, and limited the worker threads.
- **Disk growth.** Every retrain archived the whole previous model, and the shared model reached 2.8 GB in a
  morning. Only the best snapshot and one rollback are kept now.

## Results and honesty

- **Reproducible.** On the bundled PFERD clip, the solver reaches 4.5–4.7° median leg-angle error from one
  camera and 2.4° from two, with clean keypoints. Removing the learned priors raises the error to 13.6°. The
  script is `tools/benchmark_solver.py`.
- **Recorded.** Full pipeline, one camera: 10.2° leg-angle error and 8.9 cm of hoof sliding. With two cameras:
  6.2° and 2.2 cm. This is a best case: the trial was in the training data and the cameras are calibrated.
- **Not measured yet.** Accuracy on a new horse filmed with a phone. That is the next evaluation to build: a
  small labelled set of the author's own footage, scored by horse.

## Next steps

- A held-out benchmark of the author's own footage, scored by horse, for the network and the full pipeline.
- Bone-length estimation for each horse instead of horse-1 proportions.
- A temporal model, a lifting network trained on mocap, to replace the per-frame optimisation for one camera.
