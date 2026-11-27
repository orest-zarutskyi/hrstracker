"""Headless screenshots of the HRStracker window (for the README and version comparisons).

Captures the window in three states: empty (1600×980), with videos, keypoints and the two-camera skeleton at frame 120
(1600×980), and a small screen (1280×760). Keypoints and the skeleton must already be computed for these videos.

    set QT_QPA_PLATFORM=offscreen
    set QT_QPA_FONTDIR=C:/Windows/Fonts
    .venv\\Scripts\\python.exe tools\\screenshots.py horse_v2\\app docs\\screenshots v0.8 pferd54 <video 1> [<video 2>]

The window state (horse_v2\\logs\\horse_app_state.json) is swapped for the capture and restored afterwards.
"""
import json
import sys
import time
from pathlib import Path

if len(sys.argv) < 5:
    sys.exit(__doc__)
APP, OUT, PREFIX, POSE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
VIDEOS = [str(Path(v).resolve()) for v in sys.argv[5:]]
OUT.mkdir(parents=True, exist_ok=True)
state_file = APP.parent / "logs" / "horse_app_state.json"
state_file.parent.mkdir(parents=True, exist_ok=True)
backup = state_file.read_text(encoding="utf-8") if state_file.exists() else None

sys.path.insert(0, str(APP))
import horse_app as ha  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

app = QtWidgets.QApplication(sys.argv)
app.setStyleSheet((ha.APP_DIR / "style.qss").read_text(encoding="utf-8")
                  .replace("%ASSETS%", (ha.APP_DIR / "assets").as_posix()))


def pump(sec):
    t = time.time() + sec
    while time.time() < t:
        app.processEvents()
        time.sleep(0.01)


def make(videos, size):
    st = {"videos": videos, "pose": POSE, "skel_mode": "2cam", "log_open": False,
          "sections": {"video": True, "points": True, "skel": True}, "hooves_open": size[1] >= 900}
    state_file.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    w = ha.MainWindow()
    w.resize(*size)
    w.show()
    pump(1.5)
    if videos:
        w.slider.setValue(min(120, w.slider.maximum()))
    pump(1.5)
    return w


try:
    for name, videos, size in (("empty", [], (1600, 980)), ("loaded", VIDEOS, (1600, 980)),
                               ("small", VIDEOS, (1280, 760))):
        w = make(videos, size)
        w.grab().save(str(OUT / f"{PREFIX}_{name}.png"))
        print(OUT / f"{PREFIX}_{name}.png", flush=True)
        w.close()
        pump(0.3)
finally:
    if backup is not None:
        state_file.write_text(backup, encoding="utf-8")
    else:
        state_file.unlink(missing_ok=True)
