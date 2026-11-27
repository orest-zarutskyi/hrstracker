# HRStracker user guide

Project overview: [README.md](../README.md).

Markerless horse motion capture from ordinary video: the network places 54 keypoints on every frame, the solver
builds a 3D skeleton from them, the skeleton is saved as a Maya scene (`.ma`), and a Maya script retargets the
animation onto a rig.

Author: Orest Zarutskyi. App version 0.8 (2026-11-26); history in [CHANGELOG.md](../CHANGELOG.md).

![HRStracker 0.8: two videos with keypoints, the 3D skeleton, the timeline and hoof contacts](screenshots/v0.8_loaded.png)

## Installation

You need Windows 10 or 11 and Python 3.12.

1. `setup.bat` creates `.venv` and installs `requirements.txt` (PySide6, numpy, scipy, OpenCV).
2. `HRStracker.bat` starts the app. If the window does not open, `HRStracker (debug console).bat` shows the error.

The light `.venv` environment runs everything except the network: viewing, keypoints from the PFERD markers, the
skeleton in all modes, Maya scenes, video export and trajectory editing. The network and fine-tuning also need a
`dlc_env` folder next to the app (Python 3.12, CUDA torch, DeepLabCut 3.0.2, SuperAnimal weights) and the models
in `data\dlc\`. Neither is in the repository. The window header shows which environment was picked up.

## Repository layout

```
HRStracker.bat, HRStracker (debug console).bat   launchers
setup.bat, requirements.txt                        light .venv environment
horse_v2\app\                                       the window (PySide6)
horse_v2\scripts\                                   network, solver, Maya export
horse_v2\maya\horse_retarget_v2.py                  retargeting onto a rig in Maya
docs\screenshots\                                   screenshots of version 0.8
docs\design\                                        the 0.8 design mock-up (artboards and frames)
tools\screenshots.py, tools\compare.py              headless screenshots, comparison sheets
```

Not in git (see `.gitignore`): `.venv`, `dlc_env`, `data` (keypoints, skeletons, scenes, models), `test_data`
(the PFERD recording), `horse_v2\logs`, `_archive`.

### Demo on the PFERD test recording (no network)

1. Put the PFERD recording into `test_data\` (PFERD folder layout: `ID_1\VIDEO_DATA`, `KP2D_DATA`, `CAM_DATA`).
2. Run `HRStracker.bat`, press **Add video** and pick both `.avi` files from
   `PFERD\ID_1\VIDEO_DATA\20201128_ID_1_0007` (or drag them into the window).
3. Model: **PFERD markers (no network)**, then **Find keypoints**.
4. Skeleton mode: **Two cameras**, then **Solve skeleton**. For comparison try **One camera** and
   **PFERD 3D mocap**.
5. **Save video** writes an mp4 with keypoints and the 3D skeleton; **Open folder** next to the Maya scene opens
   the folder with the `.ma` scene.

---

## Quick start

1. Run `HRStracker.bat`. If the window does not open, run `HRStracker (debug console).bat` to see the error.
2. **Add video**: one video of a horse, or two videos of the same take.
3. Model: **Ours v2**, horse detection: **Generic (SuperAnimal)**. Press **Find keypoints**.
4. Check the keypoints on the video. If they sit badly, see *Fine-tuning on your own video* below.
5. **Solve skeleton** in **One camera** mode. The skeleton appears in the 3D view on the right.
6. **Maya scenes** opens the folder with the `.ma` scene. Open it in Maya as is, or retarget it onto a rig
   (see *Maya*).

## Requirements

- Windows 10 or 11.
- An NVIDIA GPU. Without one the network is very slow and fine-tuning is practically impossible.
- Maya 2024.2 or newer, only for retargeting. The `.ma` scene opens without any script.
- No internet connection, except for the COCO "horse" detector, which downloads its weights (~170 MB) the first
  time it is selected.

## The window

**Left panel**
- **Video**: up to two videos of the same take. Solving from two of your own cameras needs a calibration
  (below).
- **Fine-tuning**: frames to label, the labelling window and fine-tuning (section below).
- **Results folder**: where keypoints, skeletons, scenes and videos are written.

**Keypoints on video**
- **Keypoint model**: which network to run (see *Keypoint models*). Results of different models are stored
  separately, so you can switch after the run.
- **Horse detection**, the horse bounding-box detector:
  - Generic (SuperAnimal), the default;
  - COCO "horse", which does not confuse the horse with people;
  - Fine-tuned on PFERD, for model v1 only.

  The box is tracked from the previous frame so that it does not jump to a person.
- **Run**: 2D keypoints for all added videos.
- **Confidence threshold**: keypoints below it are hidden and barely contribute to the skeleton. Default 0.2 for
  v2 and the fine-tuned model, 0.5 for v1 and SuperAnimal.

**Skeleton**
- **Mode**:
  - One camera, for any video;
  - Two cameras: two videos of one take, either your own cameras (**Two cameras** button: chessboard calibration
    and frame offset from claps) or a PFERD recording;
  - PFERD 3D mocap: the reference, for PFERD videos only.
- **Skeleton smoothing**: animation filter in Hz. Default 8; lower is smoother but rounds off fast motion.
- **Keypoint smoothing**: smoothing of 2D keypoints before the solver. Off by default.
- **Field of view**: the horizontal angle of the video camera. Phones are usually 60–70°, default 58°. PFERD
  videos use the exact camera data.
- **Far legs from near legs**: the far leg repeats the near leg shifted by half a stride. Walk and trot only;
  turn it off for gallop. Off by default.
- **No hoof sliding**: a hoof in stance stays in place. One more pass, about 1.8× slower. On by default.
- **Carpus limit**: the front-leg carpus cannot bend backwards by more than 5°. On by default.

**3D view**
- Mouse: left button rotates, right button pans, wheel zooms, double-click resets the view.
- View buttons: front, back, left, right, 3/4, top.
- **Follow the horse**: the camera moves with the horse.
- **Pelvis trajectory → Edit**: edit the pelvis path on the ground. Click selects a point, drag moves it, Delete
  removes it, Ctrl+Z undoes. **Smooth** smooths the path.
- **Save trajectory** overwrites the skeleton; the original is kept next to it as `*.orig.*`.

**Save video** writes a 1920×1080 mp4: the video with keypoints next to the 3D skeleton, every frame. Video frame
N is Maya frame N+1, because frame 0 of the scene is the rest pose.

## Keypoint models

| Model | What it is | Threshold |
|---|---|---|
| Ours v2 | The main model. Trained on PFERD (horses 1–4, 10 cameras) and Horse-30 (outdoor horses). Does not invent keypoints hidden by the body | 0.2 |
| Fine-tuned (own frames) | v2 fine-tuned on your labels. Appears after **Fine-tune** | 0.2 |
| Ours v1 | The first training run, PFERD only | 0.5 |
| SuperAnimal (39) | The original DeepLabCut model without fine-tuning: 39 generic points, only three per leg. For comparison; no skeleton is built from it | 0.5 |

The 54 keypoints are PFERD markers 1–31 (head, neck, back, tail, legs) and the rear hoof markers 72 and 75. The
skeleton is built only from our models.

## Fine-tuning on your own video

1. Run the 2D keypoints on the video with model v2; they become hints.
2. **Frames** (default 50). The app picks varied poses and views and opens the labelling window. For 3–4 second
   clips use 10–15 frames.
3. **Labelling window.** The network has already placed hints: confident points are *visible*, the rest are
   *unknown*. On the right is an example of where that point is on a PFERD horse.
   - Drag a point: *visible*.
   - Click on an empty spot to place the selected point; the next *unknown* point is then selected.
   - **H**: hidden by the body (the network learns to say "not visible").
   - **Del**: unknown (not trained on).
   - **Shift+H**: all *unknown* points of the head, neck and trunk become hidden.
   - Arrow keys move by 1 px, with Shift by 5 px.
   - **Enter**: frame checked, go to the next one.
   - **S**: skip the frame.
   - **Ctrl+Z**: undo.
   - **Clear frame**: if the network was wrong almost everywhere, place the points by clicking in list order.

   Labelling rule: the far side of the head, neck and trunk and the upper far legs are *hidden*. Place the lower
   far legs (carpus, hock and below) if they are even roughly visible; if not visible at all, mark them *unknown*.
4. **Shared network** or **For this video** (default 12 epochs). The remaining time shows after the first epoch.
   - Every 5th checked frame is held out for the before/after measurement.
   - Each run starts from v2 and uses all checked frames of all videos.
5. At the end the model switches to **Fine-tuned**. Press **Run** to recompute the keypoints with the new network.

The before/after measurement uses frames of the same video, so it overestimates quality. For an honest check use
a video you did not label.

## Maya: retargeting onto a rig

In the Script Editor (Python):

```python
import sys
sys.path.append(r"<horse_v2 folder>\maya")
import horse_retarget_v2
horse_retarget_v2.show()
```

1. **Load mocap**: the `*_horse_2d.ma` scene (or `_2cam`, `_3d`) is referenced into the rig scene under the
   `hmc:` namespace.
2. **Check rig**: which controls drive their bones.
3. **Transfer animation**. Keys:
   - connections only: live connections, no keys;
   - every frame;
   - by stride phase (default): keys at hoof strike, the last stance frame and the top of the swing, plus wherever
     the curve deviates from the mocap by more than the tolerance (°/cm).
4. A report with the deviation of every bone appears in the window and in `<scene>_retarget_report.txt`.

The bone-to-control preset is made for the rig `horsemen_base_rig_v014.mb`. Another rig needs its own table.

## Where results are saved

The data folder is set in `horse_v2\paths.json` (`data_root`). In the portable build it is `data` next to the app.
A relative path is resolved from `horse_v2`.

```
data\
  dlc\horse54v2\        model v2 (best snapshot and pytorch_config.yaml)
  dlc\horse54ft\        fine-tuned model (appears after Fine-tune)
  dlc\horse54\          model v1
  horse_mocap_v2\
    <video>_<tag>.<model>.points2d.npz   2D keypoints
    skeleton\<…>_horse_<2d|2cam|3d>.json / .ma / .npz   skeleton, Maya scene, 3D view data
    video\<video>_<tag>_view.mp4          Save video
    training\frames\<video>_<tag>\        own labels: frames imgNNNNN.jpg and labels.json
    training\finetune_report.json         measurement of the last fine-tuning
  horse_mocap\          keypoints computed with v1 (read if there are no newer ones)
  test_videos\          test videos (downloaded by a batch file)
```

`<tag>` is 6 characters derived from the full video path, so identical names from different folders do not
overwrite each other.

## Application files

```
HRStracker.bat, HRStracker (debug console).bat   launchers
dlc_env\                Python 3.12: torch (CUDA), DeepLabCut 3.0.2, PySide6, SuperAnimal weights
horse_v2\
  paths.json            where the data folder is
  app\
    style.qss, assets\  window style and icons
    horse_app.py        the window
    label_tool.py       frame labelling window
    skeleton_view.py    3D skeleton view
    root_path.py        pelvis trajectory and its editing
  scripts\
    video_2d.py         2D keypoints from video (started by Run)
    predict_2d.py       builds the network and detector, picks the best model snapshot
    box_track.py        picks the horse box among several (the horse, not a person)
    horse_points.py     the 54 keypoints, sides, the far-side rule
    horse_skeleton.py   horse skeleton: joints, hierarchy, which keypoint sits on which bone
    horse1_skeleton.json, horse1_pose_prior.json, horse1_pose_full.npz
                        proportions and pose priors (PFERD horse 1) for the solver
    horse_solver.py     solver: keypoints -> skeleton (one camera, two cameras, 3D mocap)
    horse_maya_export.py  skeleton -> Maya .ma scene (+ hoof tracks for retargeting)
    point_filters.py    confidence-aware temporal smoothing of keypoints
    pferd_video.py      reads PFERD video frames by index
    common.py           paths (paths.json), logs, reading PFERD data
    eval_dlc.py         best snapshot selection; network evaluation on PFERD horse 5
    own_labels.py       own label format (labels.json) and keypoint display names
    label_frames.py     frame selection for labelling and network hints
    finetune.py         fine-tuning and the before/after measurement
    prep_dlc.py, prep_v2.py, dlc_v2.py, dlc_speed.py
                        DeepLabCut project preparation and the v2 training changes (used by fine-tuning)
    download_test_videos.py  test video download
    make_portable.py    builds the portable folder
  maya\horse_retarget_v2.py   retargeting onto a rig in Maya
  download_test_videos.bat       DLC_Horse (169 clips) + 3 treadmill horses, ~1.6 GB
  download_test_videos_all.bat   the same + all 24 treadmill horses, ~7.6 GB
  logs\                 logs and window state
data\                   models and results (above)
```

## Formats

- **`*.points2d.npz`**:
  - `xy` (frames, K, 2): keypoints in pixels;
  - `conf` (frames, K): network confidence;
  - `box` (frames, 5): horse box x, y, w, h and its confidence;
  - `fps`, `size` (width, height), `points` (names of the K keypoints), `model`, `snapshot`, `detector`, `video`.
- **`*_horse_<mode>.json`**: skeleton in MoCap Studio format: centimetres, Y up, the horse faces +Z, rotation
  order xyz. Contains joints (`name`, `parent`, `offset`), per-frame `root_translation`, `rotations` (Euler angles
  per joint) and `info` (the settings used).
- **`*_horse_<mode>.ma`**: Maya ASCII, opens without scripts.
  - Frame 0 is the rest pose; the animation starts at frame 1.
  - Hidden group `hoof_tracks`: a locator per hoof with heading (`rotateY`), stance flag (`contact`) and height
    (`hoofHeight`, cm).
- **`*_horse_<mode>.npz`**: per-frame joint positions (`joints`, cm) for the 3D view.
- **`labels.json`**: own labels: per-frame status (todo, done, skip), the state of each of the 54 keypoints
  (v visible, h hidden, u unknown), coordinates and network hints.

## Accuracy (measurements)

Measured on PFERD horse 1, trial 0007. Camera 23604 for one camera, the camera pair for two. Compared with the 3D
mocap.

| | Leg-angle error | Hooves above/below the floor | Depth | Hoof sliding |
|---|---|---|---|---|
| One camera | 10.2° | 12.0 cm | 11.7 cm | 8.9 cm |
| Two cameras | 6.2–6.4° | 1.7 cm | 1.0 cm | 2.2–2.3 cm |

- **By view angle** (leg error):

  | View | One camera | Two cameras |
  |---|---|---|
  | Side | 8.3° | 6.6° |
  | Oblique | 9.5° | 6.1° |
  | Front or back | 12.0° | 6.4° |

- **Carpus limit:** carpus bent backwards by more than 7° went from 21% of frames to 2.1%.
- **v2 2D keypoints on horses the network has not seen:**
  - PFERD horse 5: 91% of keypoints closer than ¼ of the radius length;
  - 10 Horse-30 test horses: 97% closer than 5% of the horse's height.

This is the best case: frames of trial 0007 were in the training set, the bone lengths come from the same horse
and the camera is calibrated. On your own video it will be worse; by how much is not measured.

## Limitations

- Skeleton proportions are those of PFERD horse 1. Another horse gets its bone lengths.
- One camera holds depth poorly: hooves float above the floor and the horse drifts towards and away from the
  camera. This is cleaned up in Maya.
- Works best with side-on footage from a tripod, no zoom or pan, walk or trot across the frame. Gallop, turns and
  ridden horses are untested or worse.
- The horse's shadow and people nearby can confuse the network; fine-tuning helps.
- Two-camera mode works only with the PFERD calibration. There is no calibration for your own footage yet.
- Fine-tuning in the portable build runs without the PFERD replay images that keep the network from forgetting.
  This does not hurt on your own video, but PFERD results may get worse.

## Licences and data

- **PFERD** (Li et al., 2024). The author has permission from the PFERD authors to publish HRStracker materials
  that use PFERD. Models v1, v2 and the fine-tuned model are trained on PFERD. The permission covers this project;
  the terms for redistributing the dataset and the models are separate.
- **SuperAnimal-Quadruped** (DeepLabCut, weights inside `dlc_env`): academic non-commercial licence.
- **Horse-30**: CC BY-NC-SA 4.0.
- **Test videos**: some were shot by the author, some come from open sources; PFERD recordings are used as well.
  Third-party videos keep their source attribution and terms:
  - DLC_Horse: no licence stated; for local tests only, not redistributed;
  - treadmill recordings (Gmel et al., Mendeley Data): CC BY 4.0.

## Troubleshooting

- **Logs** are in `horse_v2\logs\`:
  - `horse_app_2d.log`: 2D keypoints;
  - `horse_app_label.log`: frames for labelling;
  - `horse_app_train.log`: fine-tuning;
  - `download_test_videos.log`: downloads.

  The detailed DeepLabCut training log is `train.txt` in the model folder.
- **The window does not open**: run `HRStracker (debug console).bat` and read the error.
- **A video does not open**: re-encode it to H.264 (mp4). iPhone HEVC is untested.
- **No GPU**: the log says that it will be very slow without a GPU.
- **Keypoints land on a person**: choose the COCO "horse" detector.
- **Keypoints land on the shadow**, or **Fine-tuned is missing from the list**: fine-tune the network on this
  video; **Fine-tuned** appears only after **Fine-tune**.
