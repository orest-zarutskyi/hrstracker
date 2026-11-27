# Changelog

## GitHub release: 2026-11-27

- English README: the ML side of the project, metrics, demo animations, pipeline diagram. User guide in
  [docs/USER_GUIDE.md](docs/USER_GUIDE.md).
- `docs/ml.md` (network, v2 training, fine-tuning, training speed-ups, solver, measurements), `docs/evaluation.md`,
  `docs/case-study.md`.
- `tools/benchmark_solver.py`: a reproducible solver benchmark on a PFERD recording without the network or a GPU:
  modes, the pose-prior ablation, 2D keypoint noise.
- `tools/make_media.py`: GIFs and charts for the README; `tools/screenshot_label_tool.py`: a screenshot of the
  labelling window.
- Tests (`tests/`), `ruff`, GitHub Actions checks; `requirements-dev.txt`, `pyproject.toml`.
- MIT licence for the code (`LICENSE`); PFERD data and materials derived from it are not covered.
- Default branch `main`; GitHub Actions moved to `actions/checkout@v7` and `actions/setup-python@v7` (Node 24).
- Launchers, mock-ups and the Maya export are named HRStracker.
- Data sources and permissions are listed in the README (PFERD permission, origin of the test videos).

## 0.8: 2026-11-26

New visual design ("HRStracker 0.8" mock-up):

- Warm graphite, panels separated by 1 px lines, no cards or badges. Colour is used only for data: body sides,
  the skeleton, timeline bars.
- One highlighted button: the next step (Add video → Find keypoints → Solve skeleton → Save video).
- The header shows the open take: recording name, cameras, frame size, frame rate, frame count.
- Videos in the list and on frames are labelled with their camera number ("Camera 23604 · main").
- Large frame number, with the time and the Maya frame (N + 1) next to it.
- Each section shows a one-line summary: frames with keypoints and the share above the threshold, the Maya scene
  name, how many solver settings were changed.
- Hoof contact tracks are coloured by side, like the keypoints; above them, the gait from the contacts (trot,
  pace, walk).
- Fields that currently have no effect are hidden: horse detection without the network, field of view for PFERD,
  two-camera calibration for a PFERD recording. In a narrow window the 3D views collapse into a list.

## 0.7: 2026-11-26

- **New interface.** Workflow steps across the top, "1 Video → 2 Keypoints → 3 Skeleton → 4 Export" (click to open
  a section, colour shows what is done). Collapsible sections on the left: Video, Keypoints on video, Skeleton and
  Maya, Pelvis trajectory, Fine-tuning; rare solver settings moved under "Advanced solver settings". Video and the 3D
  skeleton fill the window, the timeline with hoof contacts is a separate bottom panel, Save video sits next to it.
- Two videos of one take are placed side by side or stacked, whichever is larger.
- Videos can be **dragged into the window**; Ctrl+O adds a video.
- **No network needed.** Model "PFERD markers (no network)": for PFERD videos the keypoints come from the
  recording's 3D mocap projected into the camera (`scripts\pferd_points.py`). No DeepLabCut or GPU needed.
- **Without `dlc_env`** the window runs on the light `.venv` environment (PySide6, numpy, scipy, OpenCV): viewing,
  PFERD markers, the skeleton in all three modes, Maya scenes, video export and the pelvis trajectory work. The
  network and fine-tuning still need `dlc_env` and the models in `data\dlc`. The header shows which environment
  was picked up.

### Demo on the PFERD test recording

1. `HRStracker.bat`.
2. Add video: both `.avi` files from `PFERD\ID_1\VIDEO_DATA\20201128_ID_1_0007` (or drag them into the window).
3. Model: PFERD markers (no network), then Find keypoints.
4. Skeleton mode: Two cameras, then Solve skeleton. For comparison: One camera and PFERD 3D mocap.
5. Save video writes an mp4 with keypoints and the 3D skeleton; Maya scenes opens the folder with the `.ma` scene.

## 0.6: 2026-10-31

First version: fine-tuning on your own video (labelling window, Fine-tune), the Fine-tuned model.
Details at the top of `horse_v2/app/horse_app.py`.
