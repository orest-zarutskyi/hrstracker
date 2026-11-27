"""The "Hoof contacts" strip under the timeline: a lane per hoof (LF, RF, LH, RH), frames enlarged - each frame has its own cell.

Dim - where the hoof is in stance according to the solver (from the skeleton file), bright - contacts marked by hand: in those frames the
solver puts the hoof on the floor and keeps it in place (file <video>.contacts.json next to the keypoints, for this video only;
the network does not learn from it). Solver stances are added to the marks only with the "Solver stance" button or a double click on a
segment: all stances of 239034 as marks - hooves in stance 1-3 cm above the floor instead of 1-8, but the leg keypoints fit worse
(error 8.4 → 11.4 px), so they are not added automatically.

Mouse: left button - drag to mark, right - erase (the video follows the mouse so you can see whether it is the right frame), the edge of a
marked segment can be dragged, double click - take the solver segment / remove the marked one, click on the ruler - go to the
frame, wheel - frame (Shift - 10), Ctrl+wheel - zoom. Keys 1-4 - hoof LF/RF/LH/RH in the current frame,
Ctrl+Z - undo. The strip shows a window of frames around the current one and follows it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt
HOOVES = ["l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back"]   # order as in the solver
LANES = ["LF", "RF", "LH", "RH"]      # left front, right front, left hind, right hind
# 0.8: lane color follows the hoof side, as for keypoints (left blue, right red)
LANE_COL = [QtGui.QColor("#5AA9FF"), QtGui.QColor("#FF6B7A"), QtGui.QColor("#5AA9FF"), QtGui.QColor("#FF6B7A")]
HEAD = QtGui.QColor("#E9BE5A")


def gait_text(stance) -> str:
    """Gait from hoof stances (LF, RF, LH, RH): trot - stance on diagonals, pace - on sides, walk - a hoof
    stays down for more than half of the cycle. Empty - no stances or nothing can be told from them."""
    if stance is None:
        return ""
    s = np.asarray(stance, bool)
    if s.ndim != 2 or s.shape[1] != 4 or s.sum(0).min() < 3:
        return ""

    def together(i, j):
        return float((s[:, i] & s[:, j]).sum()) / max(min(s[:, i].sum(), s[:, j].sum()), 1)
    diag = (together(0, 3) + together(1, 2)) / 2
    side = (together(0, 2) + together(1, 3)) / 2
    if diag > 0.6 and diag > side + 0.2:
        return "trot: stance on the diagonal pairs LF+RH and RF+LH"
    if side > 0.6 and side > diag + 0.2:
        return "pace: stance on the lateral pairs LF+LH and RF+RH"
    if float(s.mean()) >= 0.5:
        return "walk: each hoof is on the ground for more than half of the cycle"
    return ""
NICE_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000)
UNDO_MAX = 50


def contacts_path(points: Path | None) -> Path | None:
    """Manual contacts file of a video: next to its keypoints, named after the video (one for all network models)."""
    if points is None:
        return None
    return Path(points).parent / (Path(points).name.split(".")[0] + ".contacts.json")


def load_contacts(path: Path | None, n: int) -> np.ndarray:
    m = np.zeros((n, 4), bool)
    if path is None or not path.exists():
        return m
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return m
    for k, h in enumerate(HOOVES):
        for a, b in (d.get("legs") or {}).get(h, []):
            a, b = max(int(a), 0), min(int(b), n - 1)
            if b >= a:
                m[a:b + 1, k] = True
    return m


def save_contacts(path: Path, m: np.ndarray) -> None:
    legs = {h: [list(r) for r in segments(m[:, k])] for k, h in enumerate(HOOVES)}
    path.write_text(json.dumps({"format": "horse-contacts", "version": 1, "legs": legs}, ensure_ascii=False, indent=1),
                    encoding="utf-8")


def segments(m: np.ndarray) -> list[tuple[int, int]]:
    """Segments of True: [(first frame, last frame inclusive)]."""
    d = np.diff(np.r_[0, np.asarray(m, bool).astype(int), 0])
    return [(int(a), int(b) - 1) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def segment_at(m: np.ndarray, f: int) -> tuple[int, int] | None:
    if not 0 <= f < len(m) or not m[f]:
        return None
    a, b = f, f
    while a > 0 and m[a - 1]:
        a -= 1
    while b < len(m) - 1 and m[b + 1]:
        b += 1
    return a, b


class ContactCanvas(QtWidgets.QWidget):
    """The lanes themselves: a window of frames [f0, f0 + visible), ppf pixels per frame."""
    frameRequested = QtCore.Signal(int)
    edited = QtCore.Signal()                # manual contacts changed (mouse released / double click)

    LABEL_W = 52
    RIGHT = 14
    RULER_H = 15
    LANE_H = 15
    GAP = 3

    def __init__(self, track: "ContactTrack"):
        super().__init__(track)
        self.t = track
        self.ppf = 7.0                      # pixels per frame (Ctrl+wheel)
        self.f0 = 0.0                       # first frame in the window
        self._drag = None                   # ("paint", lane, start frame, mark?) / ("edge", lane, anchor frame) / ("scrub",)
        self._before = None
        self.setMouseTracking(True)
        self.setFixedHeight(self.RULER_H + 4 * (self.LANE_H + self.GAP) + 2)
        self.setMinimumWidth(200)

    # -------------------------------------------------------------- geometry
    def _w(self) -> float:
        return max(self.width() - self.LABEL_W - self.RIGHT, 10)

    def _scale(self) -> float:
        return max(self.ppf, self._w() / max(self.t.n, 1))      # the whole clip fits - stretch it to the width

    def visible(self) -> float:
        return self._w() / self._scale()

    def _clamp_f0(self):
        self.f0 = float(min(max(self.f0, 0.0), max(self.t.n - self.visible(), 0.0)))

    def follow(self, v: int):
        """The current frame went to the window edge - the window shifts, the frame goes to the middle."""
        vis = self.visible()
        if self._drag is None and not (self.f0 + 0.08 * vis <= v <= self.f0 + 0.92 * vis - 1):
            self.f0 = v - vis / 2
        self._clamp_f0()

    def _x(self, f: float) -> float:
        return self.LABEL_W + (f - self.f0) * self._scale()

    def _frame_at(self, x: float) -> int:
        return int(min(max(np.floor((x - self.LABEL_W) / self._scale() + self.f0), 0), self.t.n - 1))

    def _lane_at(self, y: float) -> int | None:
        if y < self.RULER_H:
            return None
        return int(min(max((y - self.RULER_H) // (self.LANE_H + self.GAP), 0), 3))

    def _edge_at(self, x: float, lane: int) -> tuple[int, int] | None:
        """Mouse at the edge of a marked segment (±5 px) -> (edge frame, frame of the other end)."""
        f = self._frame_at(x)
        best = None
        for a, b in segments(self.t.manual[:, lane]):
            if b < f - 40 or a > f + 40:
                continue
            for edge, other, xe in ((a, b, self._x(a)), (b, a, self._x(b + 1))):
                d = abs(x - xe)
                if d <= 5 and (best is None or d < best[0]):
                    best = (d, edge, other)
        return None if best is None else (best[1], best[2])

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e):
        if self.t.path is None:
            return
        x, y = e.position().x(), e.position().y()
        f, lane = self._frame_at(x), self._lane_at(y)
        left = e.button() == Qt.MouseButton.LeftButton
        if lane is None or e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if left:
                self._drag = ("scrub",)
                self.frameRequested.emit(f)
            return
        if e.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        self._before = self.t.manual.copy()
        edge = self._edge_at(x, lane) if left else None
        if edge is not None:
            self._drag = ("edge", lane, edge[1])
        else:
            self._drag = ("paint", lane, f, left)
        self._drag_to(f)

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._drag is not None:
            if x < self.LABEL_W and self.f0 > 0:                    # dragging past the edge - the window moves
                self.f0 -= max(1.0, 8 / self._scale())
            elif x > self.width() - self.RIGHT:
                self.f0 += max(1.0, 8 / self._scale())
            self._clamp_f0()
            self._drag_to(self._frame_at(x))
            return
        f, lane = self._frame_at(x), self._lane_at(y)
        if lane is None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(f"frame {f} - click: go to")
            return
        self.setCursor(Qt.CursorShape.SizeHorCursor if self._edge_at(x, lane) else Qt.CursorShape.ArrowCursor)
        self.setToolTip(f"{LANES[lane]}, frame {f}: {self.t.describe(lane, f)}")

    def _drag_to(self, f: int):
        kind = self._drag[0]
        if kind == "scrub":
            self.frameRequested.emit(f)
            return
        lane = self._drag[1]
        m = self._before.copy()
        if kind == "edge":                                          # segment edge: the other end stays in place
            other = self._drag[2]
            seg = segment_at(m[:, lane], other)
            if seg is not None:
                m[seg[0]:seg[1] + 1, lane] = False
            a, b = sorted((other, f))
            m[a:b + 1, lane] = True
        else:
            _, _, f0, on = self._drag
            a, b = sorted((f0, f))
            m[a:b + 1, lane] = on
        self.t.manual = m
        self.frameRequested.emit(f)                                 # the video goes to the frame under the mouse
        self.t.refresh()

    def mouseReleaseEvent(self, _e):
        if self._drag is None:
            return
        kind = self._drag[0]
        self._drag = None
        if kind != "scrub":
            self.t.commit(self._before)
        self.update()

    def mouseDoubleClickEvent(self, e):
        lane = self._lane_at(e.position().y())
        if lane is None or self.t.path is None or e.button() != Qt.MouseButton.LeftButton:
            return
        f = self._frame_at(e.position().x())
        before = self.t.manual.copy()
        seg = segment_at(before[:, lane], f)
        m = before.copy()
        if seg is not None:                                         # a marked segment - remove it
            m[seg[0]:seg[1] + 1, lane] = False
        else:                                                       # a solver segment - take it
            seg = segment_at(self.t.auto[:, lane], f)
            if seg is None:
                return
            m[seg[0]:seg[1] + 1, lane] = True
        self._drag = None
        self.t.manual = m
        self.t.commit(before)

    def wheelEvent(self, e):
        up = e.angleDelta().y() > 0
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:     # zoom around the frame under the mouse
            x = e.position().x()
            fx = (x - self.LABEL_W) / self._scale() + self.f0
            self.ppf = float(min(max(self._scale() * (1.25 if up else 0.8), 0.5), 40.0))
            self.f0 = fx - (x - self.LABEL_W) / self._scale()
            self._clamp_f0()
            self.update()
            return
        step = 10 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        self.frameRequested.emit(int(min(max(self.t.value + (-step if up else step), 0), self.t.n - 1)))

    # -------------------------------------------------------------- drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        font = p.font()
        font.setPointSizeF(7.5)
        p.setFont(font)
        fm = p.fontMetrics()
        sc = self._scale()
        lo, hi = max(int(self.f0), 0), min(int(self.f0 + self.visible()) + 1, self.t.n)
        x_left, x_right = self.LABEL_W, self.width() - self.RIGHT
        p.setClipRect(QtCore.QRectF(0, 0, x_right, self.height()))
        # ruler
        step = next((s for s in NICE_STEPS if s * sc >= 34), NICE_STEPS[-1])
        p.setPen(QtGui.QPen(QtGui.QColor("#2C2925"), 1))
        if sc >= 4:
            for f in range(lo, hi + 1):
                x = self._x(f)
                if x >= x_left:
                    p.drawLine(QtCore.QPointF(x, self.RULER_H - 3), QtCore.QPointF(x, self.RULER_H))
        for f in range((lo // step) * step, hi + 1, step):
            x = self._x(f)
            if x < x_left:
                continue
            p.setPen(QtGui.QPen(QtGui.QColor("#5A544C"), 1))
            p.drawLine(QtCore.QPointF(x, self.RULER_H - 7), QtCore.QPointF(x, self.RULER_H))
            p.setPen(QtGui.QColor("#8C8478"))
            p.drawText(QtCore.QPointF(x + 2, self.RULER_H - 5), str(f))
        # lanes
        for k in range(4):
            y = self.RULER_H + k * (self.LANE_H + self.GAP)
            lane = QtCore.QRectF(x_left, y, x_right - x_left, self.LANE_H)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor("#131211"))
            p.drawRect(lane)
            p.setPen(QtGui.QColor("#B3AA9C"))
            lane_font = QtGui.QFont("Bahnschrift")
            lane_font.setPointSizeF(8.5)
            p.setFont(lane_font)
            p.drawText(QtCore.QRectF(0, y, self.LABEL_W - 10, self.LANE_H),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, LANES[k])
            p.setFont(font)
            for m, alpha, label in ((self.t.auto[:, k], 60, False), (self.t.manual[:, k], 235, True)):
                col = QtGui.QColor(LANE_COL[k])
                col.setAlpha(alpha)
                for a, b in segments(m):
                    if b < lo or a > hi:
                        continue
                    x0, x1 = max(self._x(a), x_left), min(self._x(b + 1), x_right)
                    r = QtCore.QRectF(x0, y + (0 if label else 3), max(x1 - x0, 1.5), self.LANE_H - (0 if label else 6))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(col)
                    p.drawRect(r)
                    txt = f"{a}–{b}"
                    if label and fm.horizontalAdvance(txt) + 8 < r.width():
                        p.setPen(QtGui.QColor("#131211"))
                        p.drawText(r, Qt.AlignmentFlag.AlignCenter, txt)
            if sc >= 5:                                              # frame borders
                p.setPen(QtGui.QPen(QtGui.QColor(11, 13, 17, 90), 1))
                for f in range(lo, hi + 1):
                    x = self._x(f)
                    if x >= x_left:
                        p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y + self.LANE_H))
        # current frame - a cell over the full height
        xv = self._x(self.t.value)
        if x_left - sc <= xv <= x_right:
            col = QtGui.QColor(HEAD)
            col.setAlpha(55)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRect(QtCore.QRectF(xv, self.RULER_H, max(sc, 2.0), self.height() - self.RULER_H))
            p.setPen(QtGui.QPen(HEAD, 2))
            xc = xv + sc / 2
            p.drawLine(QtCore.QPointF(xc, 0), QtCore.QPointF(xc, self.height()))


class ContactTrack(QtWidgets.QWidget):
    """The contacts strip with a header: what is in the current frame, the "Solver stance" and "Erase all" buttons."""
    changed = QtCore.Signal(str)            # manual contacts changed (already written to the file); the string says what was done
    frameRequested = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.n = 1
        self.value = 0
        self.auto = np.zeros((1, 4), bool)
        self.manual = np.zeros((1, 4), bool)
        self.path: Path | None = None
        self._undo: list[np.ndarray] = []
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        title = QtWidgets.QLabel("Hoof stance", objectName="trackTitle")
        title.setMinimumWidth(0)
        self.lbl_now = QtWidgets.QLabel("", objectName="muted")
        self.lbl_now.setTextFormat(Qt.TextFormat.RichText)
        self.btn_auto = QtWidgets.QPushButton("Solver stance")
        self.btn_auto.setIcon(QtGui.QIcon(str(Path(__file__).resolve().parent / "assets" / "plus.svg")))
        self.btn_auto.setToolTip("Add to the marks all stances found by the solver (dim segments).\n"
                                 "A single solver segment - double click on it.")
        self.btn_auto.clicked.connect(self.add_auto)
        self.btn_clear = QtWidgets.QPushButton("Erase all")
        self.btn_clear.setToolTip("Remove all manual marks of this video (Ctrl+Z - restore)")
        self.btn_clear.clicked.connect(self.clear)
        for b in (self.btn_auto, self.btn_clear):
            b.setObjectName("ghost")
        self.btn_auto.setIcon(QtGui.QIcon())
        self.btn_auto.setText("Take solver stance")
        self.lbl_gait = QtWidgets.QLabel("", objectName="muted")
        head.addSpacing(ContactCanvas.LABEL_W - 8)
        head.addWidget(title)
        head.addSpacing(10)
        head.addWidget(self.lbl_now)
        head.addStretch(1)
        head.addWidget(self.lbl_gait)
        head.addSpacing(10)
        head.addWidget(self.btn_auto)
        head.addWidget(self.btn_clear)
        v.addLayout(head)
        self.canvas = ContactCanvas(self)
        self.canvas.frameRequested.connect(self.frameRequested)
        v.addWidget(self.canvas)
        hint = QtWidgets.QLabel("LMB - mark · RMB - erase · segment edge can be dragged · double click - take "
                                "the solver segment / remove · 1–4 - LF/RF/LH/RH in the current frame · Ctrl+wheel - "
                                "zoom · Ctrl+Z - undo", objectName="muted")
        hint.setVisible(False)                       # 0.8: the mouse hint is in the strip tooltip, not a line of text
        self._hint = hint.text()
        for k in range(4):
            QtGui.QShortcut(QtGui.QKeySequence(str(k + 1)), self, activated=lambda k=k: self.toggle(k),
                            context=Qt.ShortcutContext.WindowShortcut)
        QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Undo, self, activated=self.undo,
                        context=Qt.ShortcutContext.WindowShortcut)
        self.setToolTip("Hoof stance. Dim - the hoof is in stance according to the solver, bright - marked (the hoof is on the floor and in place).\n"
                        "Recompute the skeleton for the marks to take effect. Marks are for this video only, the network does not learn from them.\n\n"
                        + self._hint)
        self._update_buttons()

    # ---------------------------------------------------------------- data
    def set_length(self, n: int):
        n = max(int(n), 1)
        if n == self.n:
            return
        self.n = n
        self.auto = self._fit(self.auto)
        self.manual = load_contacts(self.path, n) if self.path else self._fit(self.manual)
        self.refresh()

    def _fit(self, m: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n, 4), bool)
        k = min(self.n, len(m))
        out[:k] = m[:k]
        return out

    def set_file(self, path: Path | None):
        if path == self.path:
            return
        self.path = path
        self.manual = load_contacts(path, self.n) if path else np.zeros((self.n, 4), bool)
        self.auto = np.zeros((self.n, 4), bool)                     # stances - from the skeleton of this video (set_auto)
        self._undo.clear()
        self.setEnabled(path is not None)
        self.refresh()

    def set_auto(self, stance: np.ndarray | None, frame0: int = 0):
        """Solver stances (skeleton frames starting at frame0) - dim segments; they are not added to the marks automatically."""
        if stance is not None:
            self.n = max(self.n, frame0 + len(stance))
            self.manual = self._fit(self.manual)
        self.auto = np.zeros((self.n, 4), bool)
        self.lbl_gait.setText(gait_text(stance))
        if stance is not None:
            s = np.asarray(stance, bool)
            a, b = max(frame0, 0), min(self.n, frame0 + len(s))
            if b > a:
                self.auto[a:b] = s[a - frame0:b - frame0]
        self.refresh()

    def set_value(self, v: int):
        self.value = int(v)
        self.canvas.follow(self.value)
        self.refresh()

    def has_marks(self) -> bool:
        return bool(self.manual.any())

    def describe(self, lane: int, f: int) -> str:
        seg = segment_at(self.manual[:, lane], f)
        if seg is not None:
            return f"contact {seg[0]}–{seg[1]} ({seg[1] - seg[0] + 1} fr.)"
        seg = segment_at(self.auto[:, lane], f)
        if seg is not None:
            return f"not marked, solver: stance {seg[0]}–{seg[1]}"
        return "in the air"

    # -------------------------------------------------------------- edits
    def commit(self, before: np.ndarray, what: str = ""):
        """Manual marks changed (self.manual): into undo, into the file, signal."""
        if self.path is None or np.array_equal(before, self.manual):
            self.refresh()
            return
        self._undo.append(before)
        del self._undo[:-UNDO_MAX]
        try:
            save_contacts(self.path, self.manual)
        except OSError:
            pass
        self.refresh()
        self.changed.emit(what)

    def toggle(self, lane: int):
        if self.path is None or not 0 <= self.value < self.n:
            return
        before = self.manual.copy()
        self.manual[self.value, lane] = not self.manual[self.value, lane]
        self.commit(before)

    def add_auto(self):
        before = self.manual.copy()
        self.manual = self.manual | self.auto
        self.commit(before, "solver stances added")

    def clear(self):
        before = self.manual.copy()
        self.manual = np.zeros_like(self.manual)
        self.commit(before, "all erased")

    def undo(self):
        if not self._undo or self.path is None:
            return
        m = self._undo.pop()
        self.manual = self._fit(m)
        try:
            save_contacts(self.path, self.manual)
        except OSError:
            pass
        self.refresh()
        self.changed.emit("undone")

    # ------------------------------------------------------------ labels
    def _update_buttons(self):
        self.btn_auto.setEnabled(self.path is not None and bool((self.auto & ~self.manual).any()))
        self.btn_clear.setEnabled(self.path is not None and self.has_marks())

    def refresh(self):
        f = self.value
        parts = []
        for k in range(4):
            col = LANE_COL[k].name()
            seg = segment_at(self.manual[:, k], f) if 0 <= f < self.n else None
            if seg is not None:
                parts.append(f"<span style='color:{col}'>{LANES[k]}</span> <b>{seg[0]}–{seg[1]}</b>")
            elif 0 <= f < self.n and self.auto[f, k]:
                parts.append(f"<span style='color:{col}'>{LANES[k]}</span> solver")
            else:
                parts.append(f"<span style='color:{col}'>{LANES[k]}</span> —")
        self.lbl_now.setText(f"frame {f}: " + " &nbsp;·&nbsp; ".join(parts) if self.path else "no keypoints for the video")
        self._update_buttons()
        self.canvas.update()
