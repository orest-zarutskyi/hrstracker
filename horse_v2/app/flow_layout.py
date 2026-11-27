"""HRStracker: a row of widgets that wraps onto the next line when the window is narrow (1366 px screen).

FlowLayout works like QHBoxLayout (addWidget, addSpacing, addStretch), but items that do not fit move
to a new line; within a line they are vertically centered. addStretch does nothing (there is nothing to
stretch in a wrapping row). glue(...) joins a label with its field so they do not end up on different lines.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class FlowLayout(QtWidgets.QLayout):
    def __init__(self, parent=None, hspacing: int = 8, vspacing: int = 6):
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h, self._v = hspacing, vspacing
        self.setContentsMargins(0, 0, 0, 0)

    # --- like QHBoxLayout
    def addWidget(self, w, stretch: int = 0, alignment=None):   # noqa: N802 (Qt name)
        super().addWidget(w)

    def addSpacing(self, n: int):                               # noqa: N802
        self.addItem(QtWidgets.QSpacerItem(n, 0, QtWidgets.QSizePolicy.Policy.Fixed,
                                           QtWidgets.QSizePolicy.Policy.Minimum))

    def addStretch(self, stretch: int = 0):                     # noqa: N802
        pass

    def setSpacing(self, n: int):                               # noqa: N802
        self._h = n

    # --- QLayout
    def addItem(self, item):                                    # noqa: N802
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):                                        # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):                                        # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):                              # noqa: N802
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self):                                # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:                # noqa: N802
        return self._place(QtCore.QRect(0, 0, width, 0), test=True)

    def setGeometry(self, rect):                                # noqa: N802
        super().setGeometry(rect)
        self._place(rect, test=False)

    def sizeHint(self):                                         # noqa: N802
        w = sum(it.sizeHint().width() + self._h for it in self._items if not it.isEmpty())
        m = self.contentsMargins()
        return QtCore.QSize(w + m.left() + m.right(), self.heightForWidth(w + m.left() + m.right()))

    def minimumSize(self):                                      # noqa: N802
        s = QtCore.QSize()
        for it in self._items:
            if it.widget() is not None and not it.isEmpty():
                s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect, test: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        lines, line, x = [], [], 0
        for it in self._items:
            if it.widget() is None:                              # spacing: only between items of the same line
                if line:
                    line.append((it, it.sizeHint().width()))
                    x += it.sizeHint().width()
                continue
            if it.isEmpty():
                continue
            w = it.sizeHint().width()
            if line and x + w > r.width():
                lines.append(line)
                line, x = [], 0
            line.append((it, w))
            x += w + self._h
        if line:
            lines.append(line)
        y = r.y()
        for ln in lines:
            while ln and ln[-1][0].widget() is None:            # no trailing spacing at the end of a line
                ln.pop()
            hgt = max((it.sizeHint().height() for it, _ in ln if it.widget() is not None), default=0)
            if not test:
                xx = r.x()
                for it, w in ln:
                    if it.widget() is None:
                        xx += w
                        continue
                    h = it.sizeHint().height()
                    it.setGeometry(QtCore.QRect(xx, y + (hgt - h) // 2, min(w, r.width()), h))
                    xx += w + self._h
            y += hgt + self._v
        return max(y - self._v - r.y(), 0) + m.top() + m.bottom()


def glue(*widgets, spacing: int = 6) -> QtWidgets.QWidget:
    """Several items as one piece (label + field) - they wrap together."""
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for w in widgets:
        lay.addWidget(w)
    return box
