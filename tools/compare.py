"""Side-by-side version comparison from tools\\screenshots.py screenshots.

    .venv\\Scripts\\python.exe tools\\compare.py docs\\screenshots loaded out.png "Title" v0.7 v0.8

Takes <folder>\\<version>_<state>.png for each version and places them in a row with captions.
"""
import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

if len(sys.argv) < 6:
    sys.exit(__doc__)
SRC, STATE, OUT, TITLE, VERSIONS = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
app = QtWidgets.QApplication(sys.argv)
ims = [QtGui.QImage(str(SRC / f"{v}_{STATE}.png")) for v in VERSIONS]
w, h = ims[0].width(), ims[0].height()
gap, head, top = 24, 56, 70
img = QtGui.QImage(len(ims) * w + (len(ims) + 1) * gap, h + head + top + gap, QtGui.QImage.Format.Format_RGB32)
img.fill(QtGui.QColor("#0E0D0C"))
p = QtGui.QPainter(img)
p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
p.setFont(QtGui.QFont("Bahnschrift", 22, QtGui.QFont.Weight.DemiBold))
p.setPen(QtGui.QColor("#ECE5D8"))
p.drawText(QtCore.QRect(gap, 0, img.width() - 2 * gap, top), QtCore.Qt.AlignmentFlag.AlignVCenter, TITLE)
for i, (im, v) in enumerate(zip(ims, VERSIONS)):
    x = gap + i * (w + gap)
    last = i == len(ims) - 1
    p.setFont(QtGui.QFont("Segoe UI", 16, QtGui.QFont.Weight.DemiBold if last else QtGui.QFont.Weight.Normal))
    p.setPen(QtGui.QColor("#ECE5D8" if last else "#8C8478"))
    p.drawText(QtCore.QRect(x, top, w, head - 14), QtCore.Qt.AlignmentFlag.AlignVCenter, v)
    p.drawImage(QtCore.QPoint(x, top + head), im)
    p.setPen(QtGui.QPen(QtGui.QColor("#3A3631"), 2))
    p.drawRect(QtCore.QRect(x, top + head, w, h))
p.end()
img.scaledToWidth(min(img.width(), 2600 if len(ims) == 2 else 3000),
                  QtCore.Qt.TransformationMode.SmoothTransformation).save(str(OUT))
print(OUT)
