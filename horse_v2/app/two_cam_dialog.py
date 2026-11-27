"""Window "Two cameras": own calibration from a chessboard and frame offset from claps for a pair of videos.

The pair setup is stored in <results>\\two_cam\\pairs.json, calibrations in <results>\\two_cam\\<name>\\ (cam1.npz, cam2.npz,
calibration.json; computed by scripts\\two_cam_setup.py). One calibration is good for all takes as long as the cameras were not moved and the settings
not changed: the frame offset is separate for each take.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

BOARD_DEFAULT = "9x6"
CELL_DEFAULT_MM = 100
OFFSET_MAX = 100000
VIDEO_FILTER = "Video (*.mp4 *.mov *.mkv *.avi);;All files (*.*)"


def _pairs_file(root: Path) -> Path:
    return Path(root) / "pairs.json"


def _key(a: Path, b: Path) -> str:
    return "|".join(sorted(str(Path(x).resolve()).lower() for x in (a, b)))


def find_setup(root: Path, video: Path, other: Path) -> dict | None:
    """Pair setup for video as the main camera: {cam, cam2, offset, calibration}: frame f of video video was shot together with frame
    f + offset of video other. No setup or no calibration files -> None."""
    try:
        d = json.loads(_pairs_file(root).read_text(encoding="utf-8"))[_key(video, other)]
    except (OSError, ValueError, KeyError):
        return None
    folder = Path(root) / d["calibration"]
    first = str(Path(video).resolve()).lower() == str(Path(d["video1"]).resolve()).lower()
    cam1, cam2 = folder / "cam1.npz", folder / "cam2.npz"
    if not (cam1.exists() and cam2.exists()):
        return None
    return {"cam": cam1 if first else cam2, "cam2": cam2 if first else cam1,
            "offset": int(d["offset"]) if first else -int(d["offset"]), "calibration": d["calibration"]}


def _save_setup(root: Path, video1: Path, video2: Path, calibration: str, offset: int) -> None:
    f = _pairs_file(root)
    try:
        all_ = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        all_ = {}
    all_[_key(video1, video2)] = {"video1": str(Path(video1).resolve()), "video2": str(Path(video2).resolve()),
                                  "calibration": calibration, "offset": int(offset)}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(all_, ensure_ascii=False, indent=1), encoding="utf-8")


def _calibrations(root: Path) -> list:
    """Saved calibrations, newest first: [(name, summary)]."""
    out = []
    for j in Path(root).glob("*/calibration.json"):
        try:
            out.append((j.stat().st_mtime, j.parent.name, json.loads(j.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            pass
    return [(n, s) for _, n, s in sorted(out, key=lambda x: -x[0])]


class TwoCamDialog(QtWidgets.QDialog):
    def __init__(self, parent, video1: Path, video2: Path, root: Path, python: Path, script: Path):
        super().__init__(parent)
        self.setWindowTitle("Two cameras: calibration and synchronization")
        self.setMinimumWidth(640)
        self.v1, self.v2 = Path(video1), Path(video2)
        self.root, self.python, self.script = Path(root), Path(python), Path(script)
        self.proc = None
        self.saved = False
        lay = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.lbl_cams = QtWidgets.QLabel("")
        self.lbl_cams.setWordWrap(True)
        b = QtWidgets.QPushButton("Swap")
        b.setToolTip("Which video counts as which camera: must match the board videos below")
        b.clicked.connect(self._swap)
        row.addWidget(self.lbl_cams, 1)
        row.addWidget(b)
        lay.addLayout(row)

        lay.addWidget(self._title("1. Calibration"))
        self.cmb_cal = QtWidgets.QComboBox()
        self.cmb_cal.currentIndexChanged.connect(self._update)
        lay.addWidget(self.cmb_cal)
        self.lbl_cal = QtWidgets.QLabel("")
        self.lbl_cal.setWordWrap(True)
        self.lbl_cal.setObjectName("muted")
        lay.addWidget(self.lbl_cal)
        self.box_new = QtWidgets.QGroupBox("New calibration")
        g = QtWidgets.QGridLayout(self.box_new)
        self.edit_board = QtWidgets.QLineEdit(BOARD_DEFAULT)
        self.edit_board.setToolTip("Number of inner corners of the board: corners where 4 squares meet. One even, the other odd.")
        self.spin_cell = QtWidgets.QSpinBox()
        self.spin_cell.setRange(5, 1000)
        self.spin_cell.setValue(CELL_DEFAULT_MM)
        self.spin_cell.setSuffix(" mm")
        self.spin_cell.setToolTip("Side of a square, measured with a ruler")
        g.addWidget(QtWidgets.QLabel("Board, inner corners"), 0, 0)
        g.addWidget(self.edit_board, 0, 1)
        g.addWidget(QtWidgets.QLabel("Square"), 0, 2)
        g.addWidget(self.spin_cell, 0, 3)
        self.paths = {}
        rows = (("lens1", "Camera 1: board moved in front of the lens"), ("lens2", "Camera 2: board moved in front of the lens"),
                ("place1", "Camera 1: board standing in place"), ("place2", "Camera 2: the same board in the same place"))
        for i, (k, text) in enumerate(rows, 1):
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText("video…")
            e.textChanged.connect(self._update)
            pick = QtWidgets.QPushButton("Choose…")
            pick.clicked.connect(lambda _c=False, e=e: self._pick(e))
            g.addWidget(QtWidgets.QLabel(text), i, 0, 1, 2)
            g.addWidget(e, i, 2)
            g.addWidget(pick, i, 3)
            self.paths[k] = e
        self.btn_calc = QtWidgets.QPushButton("Compute calibration")
        self.btn_calc.clicked.connect(self._calibrate)
        g.addWidget(self.btn_calc, len(rows) + 1, 0, 1, 4)
        lay.addWidget(self.box_new)

        lay.addWidget(self._title("2. Frame offset of this take"))
        row = QtWidgets.QHBoxLayout()
        self.spin_offset = QtWidgets.QSpinBox()
        self.spin_offset.setRange(-OFFSET_MAX, OFFSET_MAX)
        self.spin_offset.setToolTip("Frame f of camera 1 was shot together with frame f + offset of camera 2")
        self.btn_sync = QtWidgets.QPushButton("Find from claps")
        self.btn_sync.clicked.connect(self._sync)
        row.addWidget(QtWidgets.QLabel("Camera 2 is later than camera 1 by"))
        row.addWidget(self.spin_offset)
        row.addWidget(QtWidgets.QLabel("frames"))
        row.addWidget(self.btn_sync)
        row.addStretch()
        lay.addLayout(row)
        self.lbl_sync = QtWidgets.QLabel("")
        self.lbl_sync.setWordWrap(True)
        self.lbl_sync.setObjectName("muted")
        lay.addWidget(self.lbl_sync)

        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 400)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.hide()
        lay.addWidget(self.bar)
        self.lbl_state = QtWidgets.QLabel("")
        self.lbl_state.setWordWrap(True)
        lay.addWidget(self.lbl_state)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        self.btn_ok = QtWidgets.QPushButton("Save", objectName="primary")
        self.btn_ok.clicked.connect(self._save)
        b = QtWidgets.QPushButton("Cancel")
        b.clicked.connect(self.reject)
        row.addWidget(b)
        row.addWidget(self.btn_ok)
        lay.addLayout(row)

        have = find_setup(self.root, self.v1, self.v2)
        self._fill_calibrations(have["calibration"] if have else None)
        if have:
            self.spin_offset.setValue(have["offset"])
            if have["cam"].parent.name and have["cam"].name == "cam2.npz":        # the other video is recorded first in the pair
                self.v1, self.v2 = self.v2, self.v1
                self.spin_offset.setValue(-have["offset"])
        self._show_cams()
        self._update()
        if not have:                                    # new pair: look for the offset right away so as not to save zero by mistake
            QtCore.QTimer.singleShot(0, self._sync)

    @staticmethod
    def _title(text: str) -> QtWidgets.QLabel:
        return QtWidgets.QLabel(text, objectName="cardTitle")

    def _show_cams(self):
        self.lbl_cams.setText(f"Camera 1: {self.v1.name}\nCamera 2: {self.v2.name}")

    def _swap(self):
        self.v1, self.v2 = self.v2, self.v1
        self.spin_offset.setValue(-self.spin_offset.value())
        self._show_cams()

    def _pick(self, edit: QtWidgets.QLineEdit):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Board video", edit.text() or str(self.v1.parent), VIDEO_FILTER)
        if f:
            edit.setText(f)

    def _fill_calibrations(self, select: str | None = None):
        self.cmb_cal.blockSignals(True)
        self.cmb_cal.clear()
        for name, s in _calibrations(self.root):
            self.cmb_cal.addItem(name, s)
        self.cmb_cal.addItem("New calibration…", None)
        i = self.cmb_cal.findText(select) if select else 0
        self.cmb_cal.setCurrentIndex(max(i, 0))
        self.cmb_cal.blockSignals(False)
        self._update()

    def _update(self, *_):
        s = self.cmb_cal.currentData()
        busy = self.proc is not None
        self.box_new.setVisible(s is None)
        if s:
            self.lbl_cal.setText(f"Lens: error {s['rms_px'][0]} and {s['rms_px'][1]} px. Between the cameras {s['between_cameras_m']} m, "
                                 f"angle {s['angle_deg']}°. Frame {s['size'][0]}×{s['size'][1]}.")
        else:
            self.lbl_cal.setText("")
        self.btn_calc.setEnabled(not busy and all(e.text().strip() for e in self.paths.values()))
        self.btn_sync.setEnabled(not busy)
        self.btn_ok.setEnabled(not busy and s is not None)
        self.adjustSize()

    # ------------------------------------------------------------ processes
    def _run(self, args: list, on_line) -> None:
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self._on_line, self._buf = on_line, b""
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.proc.start(str(self.python), [str(self.script), *args])
        self._update()

    def _read(self):
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for ln in lines:
            self._on_line(ln.decode("utf-8", "replace").strip())

    def _finished(self, *_):
        self._read()
        if self._buf.strip():
            self._on_line(self._buf.decode("utf-8", "replace").strip())
        self.proc = None
        self.bar.hide()
        self._update()

    def closeEvent(self, e):
        if self.proc is not None:
            self.proc.kill()
        super().closeEvent(e)

    def reject(self):
        if self.proc is not None:
            self.proc.kill()
        super().reject()

    # ------------------------------------------------------------ calibration
    def _calibrate(self):
        board = self.edit_board.text().strip().lower().replace("×", "x")
        if not re.fullmatch(r"\d+x\d+", board):
            self.lbl_state.setText("Board: the number of inner corners as 9x6.")
            return
        name = time.strftime("calib_%Y-%m-%d_%H-%M")
        self.bar.setValue(0)
        self.bar.show()
        self.lbl_state.setText("Computing calibration…")
        self._new_name = name
        args = ["--name", name, "--out", str(self.root), "--board", board, "--cell-mm", str(self.spin_cell.value())]
        for k, e in self.paths.items():
            args += [f"--{k}", e.text().strip()]
        self._run(args, self._cal_line)

    def _cal_line(self, ln: str):
        if ln.startswith("@@progress "):
            p = ln.split(" ", 5)
            k, tried, probes, n = int(p[1]), int(p[2]), int(p[3]), int(p[4])
            self.bar.setValue(k * 100 + 100 * tried // max(probes, 1))
            self.lbl_state.setText(f"{p[5]}: board found in {n} frames")
        elif ln.startswith("@@done "):
            s = json.loads(ln[7:])
            bad = max(s["rms_px"]) > 1.0 or max(s["place_px"]) > 1.5
            self.lbl_state.setText(("Calibration done, but the accuracy is low: check that the board is flat and sharp and the square size is measured correctly."
                                    if bad else "Calibration done."))
            self._fill_calibrations(self._new_name)
        elif ln.startswith("@@error "):
            self.lbl_state.setText("Error: " + ln[8:])

    # ------------------------------------------------------------ offset
    def _sync(self):
        self.lbl_sync.setText("Looking for claps…")
        self._run(["--sync", str(self.v1), str(self.v2)], self._sync_line)

    def _sync_line(self, ln: str):
        if ln.startswith("@@sync "):
            r = json.loads(ln[7:])
            self.spin_offset.setValue(r["offset"])
            text = (f"Claps matched: {r['matched']}. Camera 2 is later by {r['seconds']:+.3f} s.")
            if not r["sure"]:
                text += " Unreliable: make 3 sharp claps at the start of the take or check the offset manually."
            self.lbl_sync.setText(text)
        elif ln.startswith("@@error "):
            self.lbl_sync.setText(ln[8:])

    def _save(self):
        s = self.cmb_cal.currentData()
        if s is None:
            return
        _save_setup(self.root, self.v1, self.v2, s["name"], self.spin_offset.value())
        self.saved = True
        self.accept()
