"""HRStracker window timeline: frame ruler, current frame, "start-end" range and "what is computed" strips.

The API is similar to QSlider (value / setValue / maximum / setRange / valueChanged), so the window can use it as
a slider. In addition: a range (in_out / set_in_out / rangeChanged) and coverage strips (set_strips).
Mouse: click and drag go to a frame; the [ ] handles at the range ends can be dragged; Shift+drag selects a
new range; wheel - frame forward/back (with Ctrl - by 10).
Keys (when the timeline has focus): ← → - frame (with Shift - 10), Home / End - start / end of the range,
I / O - set the range start / end at the current frame.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt
ACCENT = QtGui.QColor("#ECE5D8")
HEAD = QtGui.QColor("#E9BE5A")
MUTED = QtGui.QColor("#8C8478")
NICE_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000)


class Timeline(QtWidgets.QWidget):
    valueChanged = QtCore.Signal(int)
    rangeChanged = QtCore.Signal(int, int)

    PAD = 14            # right margin, px
    LEFT = 52           # left - strip labels (0.8)
    RULER_H = 18        # ruler with frame numbers
    TRACK_H = 16        # track with the range
    STRIP_H = 5         # coverage strip

    def __init__(self, parent=None):
        super().__init__(parent)
        self._max = 0
        self._value = 0
        self._a, self._b = 0, 0
        self.fps = 30.0
        self.strips: list[tuple[str, np.ndarray, QtGui.QColor]] = []
        self._drag = None              # "scrub" / "a" / "b" / ("select", start frame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumHeight(self.RULER_H + self.TRACK_H + 3 * (self.STRIP_H + 6) + 10)

    # ------------------------------------------------------------ QSlider-like
    def value(self) -> int:
        return self._value

    def maximum(self) -> int:
        return self._max

    def minimum(self) -> int:
        return 0

    def setRange(self, lo: int, hi: int):
        """lo is always 0 (video frames start at 0); hi is the last frame. The range is clipped to the new bounds."""
        self._max = max(int(hi), 0)
        self._value = min(self._value, self._max)
        self._set_ab(self._a, self._b if self._b > 0 else self._max, emit=False)
        self.update()

    def setValue(self, v: int):
        v = int(min(max(int(v), 0), self._max))
        if v == self._value:
            return
        self._value = v
        self.update()
        if not self.signalsBlocked():
            self.valueChanged.emit(v)

    # ---------------------------------------------------------------- range
    def in_out(self) -> tuple[int, int]:
        return self._a, self._b

    def is_full(self) -> bool:
        return self._a == 0 and self._b == self._max

    def set_in_out(self, a: int, b: int):
        self._set_ab(a, b)

    def _set_ab(self, a: int, b: int, emit: bool = True):
        a = int(min(max(int(a), 0), self._max))
        b = int(min(max(int(b), 0), self._max))
        if b < a:
            a, b = b, a
        changed = (a, b) != (self._a, self._b)
        self._a, self._b = a, b
        self.update()
        if changed and emit and not self.signalsBlocked():
            self.rangeChanged.emit(a, b)

    def set_fps(self, fps: float):
        self.fps = float(fps) or 30.0
        self.update()

    def set_strips(self, strips: list[tuple[str, np.ndarray, QtGui.QColor]]):
        """[(label, bool (frames), color)] - what is computed per frame (2D keypoints, skeleton)."""
        self.strips = strips[:3]
        self.update()

    # -------------------------------------------------------------- geometry
    def _x(self, f: float) -> float:
        w = self.width() - self.LEFT - self.PAD
        return self.LEFT + (f / max(self._max, 1)) * w

    def _frame_at(self, x: float) -> int:
        w = self.width() - self.LEFT - self.PAD
        return int(round(min(max((x - self.LEFT) / max(w, 1), 0.0), 1.0) * self._max))

    def _track_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(self.LEFT, self.RULER_H + 2, self.width() - self.LEFT - self.PAD, self.TRACK_H)

    # ------------------------------------------------------------------ mouse
    def _near_handle(self, x: float):
        da, db = abs(x - self._x(self._a)), abs(x - self._x(self._b))
        if min(da, db) > 7:
            return None
        return "a" if da < db or (da == db and x < self._x(self._a)) else "b"

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        x = e.position().x()
        f = self._frame_at(x)
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._drag = ("select", f)
            self._set_ab(f, f)
            return
        h = self._near_handle(x)
        if h:
            self._drag = h
            return
        self._drag = "scrub"
        self.setValue(f)

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SizeHorCursor if self._near_handle(x) else Qt.CursorShape.ArrowCursor)
            return
        f = self._frame_at(x)
        if self._drag == "scrub":
            self.setValue(f)
        elif self._drag == "a":
            self._set_ab(min(f, self._b), self._b)
            self.setValue(self._a)
        elif self._drag == "b":
            self._set_ab(self._a, max(f, self._a))
            self.setValue(self._b)
        else:
            self._set_ab(self._drag[1], f)

    def mouseReleaseEvent(self, _e):
        self._drag = None

    def wheelEvent(self, e):
        step = 10 if e.modifiers() & Qt.KeyboardModifier.ControlModifier else 1
        self.setValue(self._value + (step if e.angleDelta().y() < 0 else -step))

    def keyPressEvent(self, e):
        k = e.key()
        step = 10 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        if k == Qt.Key.Key_Left:
            self.setValue(self._value - step)
        elif k == Qt.Key.Key_Right:
            self.setValue(self._value + step)
        elif k == Qt.Key.Key_Home:
            self.setValue(self._a)
        elif k == Qt.Key.Key_End:
            self.setValue(self._b)
        elif k == Qt.Key.Key_I:
            self._set_ab(self._value, max(self._value, self._b))
        elif k == Qt.Key.Key_O:
            self._set_ab(min(self._value, self._a), self._value)
        else:
            super().keyPressEvent(e)

    # -------------------------------------------------------------- drawing
    def _tick_step(self) -> int:
        w = max(self.width() - self.LEFT - self.PAD, 1)
        need = self._max * 64 / w                                              # labels no closer than ~64 px
        return next((s for s in NICE_STEPS if s >= need), NICE_STEPS[-1])

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPointSizeF(8)
        p.setFont(font)
        tr = self._track_rect()
        # track: the whole clip is dark, the range is colored
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor("#131211"))
        p.setBrush(QtGui.QColor("#26231F"))
        p.drawRect(tr)
        xa, xb = self._x(self._a), self._x(self._b)
        sel = QtGui.QColor(ACCENT)
        sel.setAlpha(38)
        p.setBrush(sel)
        p.drawRect(QtCore.QRectF(xa, tr.top(), max(xb - xa, 1.5), tr.height()))
        # ruler
        step = self._tick_step()
        minor = max(1, step // 5)
        p.setPen(QtGui.QPen(QtGui.QColor("#2C2925"), 1))
        if self._max / minor < 2000:
            for f in range(0, self._max + 1, minor):
                x = self._x(f)
                p.drawLine(QtCore.QPointF(x, self.RULER_H - 3), QtCore.QPointF(x, self.RULER_H))
        for f in range(0, self._max + 1, step):
            x = self._x(f)
            p.setPen(QtGui.QPen(QtGui.QColor("#5A544C"), 1))
            p.drawLine(QtCore.QPointF(x, self.RULER_H - 7), QtCore.QPointF(x, self.RULER_H))
            p.setPen(QtGui.QColor("#8C8478"))
            p.drawText(QtCore.QRectF(x - 30, 0, 60, self.RULER_H - 6), Qt.AlignmentFlag.AlignCenter, str(f))
        # range handles [ ]
        p.setPen(QtGui.QPen(ACCENT, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for x, d in ((xa, 1), (xb, -1)):
            p.drawLine(QtCore.QPointF(x, tr.top()), QtCore.QPointF(x, tr.bottom()))
            p.drawLine(QtCore.QPointF(x, tr.top()), QtCore.QPointF(x + 5 * d, tr.top()))
            p.drawLine(QtCore.QPointF(x, tr.bottom()), QtCore.QPointF(x + 5 * d, tr.bottom()))
        # "what is computed" strips
        y = tr.bottom() + 4
        lf = QtGui.QFont("Cascadia Mono")
        lf.setPointSizeF(7.5)
        for _name, mask, col in self.strips:
            p.setFont(lf)
            p.setPen(MUTED)
            p.drawText(QtCore.QRectF(0, y - 4, self.LEFT - 10, self.STRIP_H + 8),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, _name)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor("#131211"))
            p.drawRect(QtCore.QRectF(self.LEFT, y, self.width() - self.LEFT - self.PAD, self.STRIP_H))
            p.setBrush(col)
            m = np.asarray(mask, bool)
            if m.any():
                d = np.diff(np.r_[0, m.astype(int), 0])
                for s, t in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                    x0, x1 = self._x(s - 0.5), self._x(t - 0.5)
                    p.drawRect(QtCore.QRectF(x0, y, max(x1 - x0, 1.0), self.STRIP_H))
            y += self.STRIP_H + 6
        # current frame
        xv = self._x(self._value)
        p.setPen(QtGui.QPen(HEAD, 2))
        p.drawLine(QtCore.QPointF(xv, self.RULER_H - 2), QtCore.QPointF(xv, y))
        txt = str(self._value)
        w = p.fontMetrics().horizontalAdvance(txt) + 10
        bx = min(max(xv - w / 2, 0), self.width() - w)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(HEAD)
        p.drawRect(QtCore.QRectF(bx, tr.top() + 1, w, tr.height() - 2))
        p.setPen(QtGui.QColor("#131211"))
        p.drawText(QtCore.QRectF(bx, tr.top() + 1, w, tr.height() - 2), Qt.AlignmentFlag.AlignCenter, txt)
