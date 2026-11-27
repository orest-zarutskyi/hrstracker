"""Screenshot of the HRStracker labelling window without a screen (for the README).

    set QT_QPA_PLATFORM=offscreen
    .venv\\Scripts\\python.exe tools\\screenshot_label_tool.py <frames folder with labels.json> <training folder> <out.png> [frame index]

The frames folder comes from horse_v2\\scripts\\label_frames.py.
"""
import sys
import time
from pathlib import Path

if len(sys.argv) < 4:
    sys.exit(__doc__)
FOLDER, TRAINING, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
K = int(sys.argv[4]) if len(sys.argv) > 4 else 0
APP = Path(__file__).resolve().parents[1] / "horse_v2" / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent / "scripts"))
from PySide6 import QtWidgets  # noqa: E402

app = QtWidgets.QApplication(sys.argv)
app.setStyleSheet((APP / "style.qss").read_text(encoding="utf-8").replace("%ASSETS%", (APP / "assets").as_posix()))
import label_tool  # noqa: E402


def pump(sec):
    t = time.time() + sec
    while time.time() < t:
        app.processEvents()
        time.sleep(0.01)


w = label_tool.LabelDialog(FOLDER, TRAINING)
w.resize(1600, 940)
w.show()
pump(1.0)
w.go(K)
pump(1.0)
OUT.parent.mkdir(parents=True, exist_ok=True)
w.grab().save(str(OUT))
print(OUT)
