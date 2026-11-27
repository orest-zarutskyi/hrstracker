"""HRStracker: window for labeling frames for network fine-tuning (frames and hints are prepared by scripts\\label_frames.py).

A keypoint can be "visible" (in its place - learned), "hidden" by the body (the network learns to say "not visible"),
or "unknown" (not learned at all). Network hints with confidence above the threshold are set as "visible" - they need checking.
Labels are written to labels.json in the frames folder on every frame change and when the window closes (format: own_labels.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import horse_points as hp
import own_labels as ol

Qt = QtCore.Qt
COLORS = {"L": QtGui.QColor("#4DA3FF"), "R": QtGui.QColor("#FF5C6C"), None: QtGui.QColor("#3DD6C4")}
ASSETS = Path(__file__).resolve().parent / "assets"


def _icon(name: str) -> QtGui.QIcon:
    """Icon from assets (HRStracker SVG)."""
    return QtGui.QIcon(str(ASSETS / name))


def _blank_icon() -> QtGui.QIcon:
    """Empty 16 px icon: a list row without an icon lines up with the others."""
    pm = QtGui.QPixmap(16, 16)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    return QtGui.QIcon(pm)
STATE_TEXT = {"v": "visible", "h": "hidden", "u": "unknown"}
HIT_PX = 10
UPPER = ("head", "neck", "body")                    # areas where the far side is usually hidden by the body
BONES = [(hp.POINTS.index(a), hp.POINTS.index(b)) for a, b in hp.SKELETON] + [
    (hp.POINTS.index(a), hp.POINTS.index(b)) for a, b in (
        ("C_Poll_1", "C_Forehead_2"), ("L_Neck_1_7", "L_Neck_2_8"), ("R_Neck_1_7", "R_Neck_2_8"),
        ("L_Neck_2_8", "L_Neck_3_9"), ("R_Neck_2_8", "R_Neck_3_9"), ("L_Jaw_5", "L_Chin_6"), ("R_Jaw_5", "R_Chin_6"),
        ("L_Pelvis_2_26", "L_HipJoint_27"), ("R_Pelvis_2_26", "R_HipJoint_27"),
        ("L_StifleJoint_28", "L_PointOfHock_29"), ("R_StifleJoint_28", "R_PointOfHock_29"))]
# order of points in the list and when placing by clicks: center, left side from the head to the hind hooves, right
ORDER = ([j for j, n in enumerate(hp.POINTS) if hp.SIDE[n] is None]
         + [j for j, n in enumerate(hp.POINTS) if hp.SIDE[n] == "L"]
         + [j for j, n in enumerate(hp.POINTS) if hp.SIDE[n] == "R"])
ROW = {j: r for r, j in enumerate(ORDER)}
HELP = ("<b>Mouse:</b> drag a point - it becomes \"visible\". Click on an empty spot places the selected point if it "
        "is not on the frame yet (then the next \"unknown\" is selected). Wheel - zoom, drag on empty space - pan the frame. "
        "If the network is wrong almost everywhere - \"Clear frame\" and place points by clicking in list order."
        "<br><b>Keys:</b> H - hidden, Del - unknown, V - visible, Shift+H - all \"unknown\" at head, neck and body → "
        "hidden, arrows - move 1 px (with Shift - 5 px), Tab - next point, Ctrl+Z - undo, F - whole frame."
        "<br><b>Enter</b> - frame checked, go to the next. PgUp / PgDn - frames. S - skip the frame (not learned)."
        "<br><b>How to label:</b> \"visible\" - you can see where the point is (through the coat - roughly, by the joint). The far side "
        "of the head, neck, body and the upper far legs - \"hidden\". The lower far legs (carpus, hock and below): place them "
        "if they are visible even roughly - this is how PFERD is labeled; not visible at all - \"unknown\".")


class Canvas(QtWidgets.QWidget):
    """Frame and points: wheel zoom, drag empty space to pan, points are dragged with the mouse."""
    picked = QtCore.Signal(int)          # a point was selected
    edited = QtCore.Signal(int, str)     # a point was changed: (index, what was done: move / place)
    aboutToEdit = QtCore.Signal()        # before a change - for undo

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(640, 420)
        self.img: QtGui.QImage | None = None
        self.xy: list = []
        self.st: list[str] = []
        self.sel = 0
        self.hover = -1
        self.scale, self.off = 1.0, QtCore.QPointF(0, 0)
        self.fitted = True            # whole frame (not zoomed or panned) - refitted when the window is resized
        self._drag = None             # ("point", j) / ("pan", start, offset) / ("maybe", start, offset)
        self.show_names = False

    # --- coordinates
    def fit(self):
        if self.img is None:
            return
        w, h = self.width(), self.height()
        self.scale = min(w / self.img.width(), h / self.img.height()) * 0.98
        self.off = QtCore.QPointF((w - self.img.width() * self.scale) / 2, (h - self.img.height() * self.scale) / 2)
        self.fitted = True
        self.update()

    def to_screen(self, p) -> QtCore.QPointF:
        return QtCore.QPointF(p[0] * self.scale + self.off.x(), p[1] * self.scale + self.off.y())

    def to_image(self, q: QtCore.QPointF) -> list[float]:
        x = (q.x() - self.off.x()) / self.scale
        y = (q.y() - self.off.y()) / self.scale
        if self.img is not None:
            x = min(max(x, 0.0), self.img.width() - 1.0)
            y = min(max(y, 0.0), self.img.height() - 1.0)
        return [round(x, 2), round(y, 2)]

    def hit(self, q: QtCore.QPointF) -> int:
        best, bd = -1, HIT_PX
        for j, p in enumerate(self.xy):
            if p is None:
                continue
            s = self.to_screen(p)
            d = ((s.x() - q.x()) ** 2 + (s.y() - q.y()) ** 2) ** 0.5 - (2 if j == self.sel else 0)
            if d < bd:
                best, bd = j, d
        return best

    # --- mouse
    def wheelEvent(self, e):
        if self.img is None:
            return
        k = 1.15 ** (e.angleDelta().y() / 120)
        pos = e.position()
        self.off = QtCore.QPointF(pos.x() - (pos.x() - self.off.x()) * k, pos.y() - (pos.y() - self.off.y()) * k)
        self.scale *= k
        self.fitted = False
        self.update()

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position()
        if e.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._drag = ("pan", pos, QtCore.QPointF(self.off))
            return
        if e.button() != Qt.MouseButton.LeftButton or self.img is None:
            return
        j = self.hit(pos)
        if j >= 0:
            self.aboutToEdit.emit()
            self.sel = j
            self.picked.emit(j)
            self._drag = ("point", j, pos, self.to_screen(self.xy[j]) - pos, False)
            self.update()
            return
        self._drag = ("maybe", pos, QtCore.QPointF(self.off))

    def mouseMoveEvent(self, e):
        pos = e.position()
        d = self._drag
        if d and d[0] == "point":
            if not d[4] and (pos - d[2]).manhattanLength() < 3:          # a plain click - do not move the point
                return
            self._drag = d = ("point", d[1], d[2], d[3], True)
            self.xy[d[1]] = self.to_image(pos + d[3])
            self.st[d[1]] = "v"
            self.update()
            return
        if d and d[0] in ("pan", "maybe"):
            if d[0] == "maybe" and (pos - d[1]).manhattanLength() < 5:
                return
            self._drag = ("pan", d[1], d[2])
            self.off = d[2] + (pos - d[1])
            self.fitted = False
            self.update()
            return
        h = self.hit(pos)
        if h != self.hover:
            self.hover = h
            self.update()

    def mouseReleaseEvent(self, e):
        d, self._drag = self._drag, None
        if d is None:
            return
        if d[0] == "point":
            self.edited.emit(d[1], "move" if d[4] else "pick")
        elif d[0] == "maybe" and self.img is not None and 0 <= self.sel < len(self.st) and self.st[self.sel] != "v":
            self.aboutToEdit.emit()
            self.xy[self.sel] = self.to_image(e.position())
            self.st[self.sel] = "v"
            self.edited.emit(self.sel, "place")
        self.update()

    def focusNextPrevChild(self, _next: bool) -> bool:          # Tab - the next point, not another widget
        return False

    def resizeEvent(self, e):
        # 02.11: after a point edit the label above the frame ("network: moved ...") wrapped onto a second line, the frame
        # became shorter - and the zoom was reset to the whole frame. A zoomed frame now stays as it was
        # (center in place), the whole frame is refitted to the new size.
        super().resizeEvent(e)
        if self.img is None or e.oldSize().width() <= 0:
            return
        if self.fitted:
            self.fit()
        else:
            d = e.size() - e.oldSize()
            self.off += QtCore.QPointF(d.width() / 2, d.height() / 2)

    # --- drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor("#0C0D10"))
        if self.img is None:
            p.setPen(QtGui.QColor("#5F646D"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No frames to label")
            return
        p.drawImage(QtCore.QRectF(self.off.x(), self.off.y(), self.img.width() * self.scale,
                                  self.img.height() * self.scale), self.img)
        scr = [self.to_screen(q) if q is not None else None for q in self.xy]
        for a, b in BONES:
            if scr[a] is not None and scr[b] is not None and self.st[a] == "v" and self.st[b] == "v":
                col = QtGui.QColor(COLORS[hp.SIDE[hp.POINTS[a]] or hp.SIDE[hp.POINTS[b]]])
                col.setAlpha(170)
                p.setPen(QtGui.QPen(col, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(scr[a], scr[b])
        font = p.font()
        font.setPointSizeF(9)
        p.setFont(font)
        for j, s in enumerate(scr):
            if s is None:
                continue
            col = QtGui.QColor(COLORS[hp.SIDE[hp.POINTS[j]]])
            stt = self.st[j]
            if stt == "v":
                p.setPen(QtGui.QPen(QtGui.QColor(10, 12, 16, 220), 1.2))
                p.setBrush(col)
                p.drawEllipse(s, 5, 5)
            elif stt == "u":
                col.setAlpha(160)
                p.setPen(QtGui.QPen(col, 1.5, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(s, 4.5, 4.5)
            else:
                p.setPen(QtGui.QPen(QtGui.QColor(170, 175, 185, 200), 1.8))
                p.drawLine(s + QtCore.QPointF(-4, -4), s + QtCore.QPointF(4, 4))
                p.drawLine(s + QtCore.QPointF(-4, 4), s + QtCore.QPointF(4, -4))
            if j == self.sel or j == self.hover or self.show_names:
                if j == self.sel:
                    p.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 2))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(s, 10, 10)
                text = ol.display_name(hp.POINTS[j]) + ("" if stt == "v" else f" ({STATE_TEXT[stt]})")
                r = QtCore.QRectF(s.x() + 12, s.y() - 18, 320, 18)
                p.setPen(QtGui.QColor(0, 0, 0, 200))
                p.drawText(r.translated(1, 1), Qt.AlignmentFlag.AlignLeft, text)
                p.setPen(QtGui.QColor("#FFFFFF") if j in (self.sel, self.hover) else QtGui.QColor(220, 220, 220, 200))
                p.drawText(r, Qt.AlignmentFlag.AlignLeft, text)


MODEL_FILE = Path(hp.__file__).resolve().parent / "horse_model.npz"     # scripts\build_horse_model.py
HEAD_ZOOM = {n for n in hp.POINTS if hp.REGION[n] == "head"} | {"C_Poll_1", "C_Forehead_2"}
CONF_COLORS = {"sure": QtGui.QColor("#3DDC84"), "unsure": QtGui.QColor("#FF9F43"), "none": QtGui.QColor("#8B9099")}
TAIL = ("C_Tail_1_16", "C_Tail_2_17", "C_Tail_3_18")


class Horse3DView(QtWidgets.QWidget):
    """Where this point is: a 3D model of the horse (the rig body) with the 54 points where they ideally belong. The point color is the
    network confidence on this frame: green - confident (not below the threshold), orange - unsure, gray - the network did not
    find it. Points behind the body are pale. Mouse as in Maya: Alt+LMB - orbit around the center, Alt+MMB - pan,
    Alt+RMB and wheel - closer/farther (without Alt - the same: LMB on empty space, MMB, RMB); F - to the selected point, A - the whole
    horse; click on a point - select; double click - the view becomes automatic again (turns to the side of the selected point,
    head points - close up)."""
    picked = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.V = self.F = self.P = None
        try:
            d = np.load(MODEL_FILE, allow_pickle=False)
            if [str(x) for x in d["names"]] == hp.POINTS:
                self.V, self.F, self.P = d["v"].astype(float), d["f"].astype(int), d["points"].astype(float)
        except (OSError, KeyError, ValueError):
            pass
        if self.V is not None:
            vn = np.zeros_like(self.V)                                          # vertex normals - for the points
            t = self.V[self.F]
            fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            for k in range(3):
                np.add.at(vn, self.F[:, k], fn)
            vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
            near = np.argmin(((self.P[:, None] - self.V[None]) ** 2).sum(-1), axis=1)
            self.PN = vn[near]
            self.center = 0.5 * (self.V.min(0) + self.V.max(0))
            self.radius = 0.55 * float((self.V.max(0) - self.V.min(0)).max())      # by horse length
            hj = [hp.POINTS.index(n) for n in HEAD_ZOOM]                      # head: from the poll to the nose
            hv = self.V[(self.V[:, 2] > self.P[hj, 2].min() - 5) & (self.V[:, 1] > self.P[hj, 1].min() - 5)]
            self.head_c = 0.5 * (hv.min(0) + hv.max(0))
            self.tail = [hp.POINTS.index(n) for n in TAIL]
        self.sel = 0
        self.hover = -1
        self.conf, self.thr = None, 0.2
        self.az, self.el, self.zoom = -90.0, 10.0, 1.0      # az -90 is the left side, head to the left (as the diagram was)
        self.auto = True                                    # the view turns by itself to the selected point
        self.focus = None                                   # view center (head - close up)
        self._drag = None
        self._cache = None
        self._scr: dict[int, QtCore.QPointF] = {}
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)       # F / A - when the view was clicked
        self.setMinimumSize(220, 180)
        self.setToolTip("As in Maya: Alt+LMB - orbit, Alt+MMB - pan, Alt+RMB / wheel - closer/farther\n"
                        "(also without Alt: LMB on empty space, MMB, RMB). F - to the selected point, A - the whole horse,\n"
                        "double click - automatic view. Click on a point - select.\n"
                        "Green - network confident, orange - unsure, gray - not found. Pale - behind the body.")

    # ------------------------------------------------------------- data
    def show_point(self, j: int):
        self.sel = j
        if self.auto and self.V is not None:
            name = hp.POINTS[j]
            side = hp.SIDE[name]
            self.az = -90.0 if side == "L" else 90.0 if side == "R" else -60.0
            self.el = 10.0 if side else 25.0
            head = name in HEAD_ZOOM
            self.zoom, self.focus = (2.2, self.head_c) if head else (1.0, None)
        self.update()

    def frame_selected(self):
        """F: center - the selected point, close up (the rotation does not change)."""
        if self.V is not None:
            self.focus, self.zoom, self.auto = self.P[self.sel].copy(), max(self.zoom, 2.5), False
            self.update()

    def frame_all(self):
        """A: the whole horse."""
        self.focus, self.zoom, self.auto = None, 1.0, False
        self.update()

    def set_confidence(self, conf, thr: float):
        """Network confidence per point on this frame (None - no hints)."""
        self.conf = None if conf is None else [float(c or 0.0) for c in conf]
        self.thr = float(thr)
        self.update()

    def _kind(self, j: int) -> str:
        if self.conf is None or self.conf[j] <= 0:
            return "none"
        return "sure" if self.conf[j] >= self.thr else "unsure"

    # ------------------------------------------------------------- view
    def _rot(self) -> np.ndarray:
        a, e = np.radians(self.az), np.radians(self.el)
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        return rx @ ry                                      # the viewer looks from +z

    def _project(self, pts):
        """-> screen (n, 2), depth (n,): larger - closer to the viewer."""
        q = (pts - (self.center if self.focus is None else self.focus)) @ self._rot().T
        r = QtCore.QRectF(self.rect()).adjusted(6, 20, -6, -24)
        k = self.zoom * 0.5 * min(r.width(), r.height()) / self.radius
        return np.stack([r.center().x() + k * q[:, 0], r.center().y() - k * q[:, 1]], 1), q[:, 2]

    def _mesh_image(self) -> QtGui.QImage:
        """The mesh as a picture; redrawn only on rotation / zoom (points are drawn on top)."""
        key = (self.az, self.el, self.zoom, self.width(), self.height(),
               None if self.focus is None else tuple(self.focus))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        img = QtGui.QImage(self.size(), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        s2, z = self._project(self.V)
        w = self.V[self.F] @ self._rot().T
        n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        vis = np.flatnonzero(n[:, 2] > 0)                   # faces towards the viewer
        order = vis[np.argsort(z[self.F[vis]].mean(1))]     # far ones first
        light = np.clip(n[order] @ np.array([-0.35, 0.55, 0.76]), 0.0, 1.0)
        p = QtGui.QPainter(img)
        p.setPen(Qt.PenStyle.NoPen)
        for t, lv in zip(s2[self.F[order]].tolist(), light.tolist()):
            g = 0.3 + 0.7 * lv
            p.setBrush(QtGui.QColor(int(22 + 70 * g), int(26 + 80 * g), int(34 + 100 * g)))
            p.drawPolygon([QtCore.QPointF(x, y) for x, y in t])
        p.end()
        self._cache = (key, img)
        return img

    # ------------------------------------------------------------- drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setBrush(QtGui.QColor("#0C0D10"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(0, 0, -1, -1), 8, 8)
        if self.V is None:
            p.setPen(QtGui.QColor("#5F646D"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       f"no 3D model ({MODEL_FILE.name}) - build it: scripts/build_horse_model.py")
            return
        p.drawImage(0, 0, self._mesh_image())
        s2, z = self._project(self.P)
        facing = (self.PN @ self._rot()[2]) > -0.15        # normal towards the viewer - the point is visible
        self._scr = {}
        for j in np.argsort(z):                             # far ones first
            j = int(j)
            front = bool(facing[j]) or j in self.tail       # the tail is thin - always visible
            q = QtCore.QPointF(*s2[j])
            c = QtGui.QColor(CONF_COLORS[self._kind(j)])
            if front:
                self._scr[j] = q
            else:
                c.setAlpha(70)
            p.setPen(QtGui.QPen(QtGui.QColor(10, 12, 16, 220 if front else 80), 1.0))
            p.setBrush(c)
            r = 3.6 if front else 2.4
            p.drawEllipse(q, r, r)
        q = QtCore.QPointF(*s2[self.sel])                   # the selected one - always (behind the body - dashed)
        self._scr.setdefault(self.sel, q)
        p.setBrush(CONF_COLORS[self._kind(self.sel)])
        p.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 2,
                            Qt.PenStyle.SolidLine if facing[self.sel] else Qt.PenStyle.DashLine))
        p.drawEllipse(q, 6, 6)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(q, 11, 11)
        font = p.font()
        font.setPointSizeF(8.0)
        p.setFont(font)
        x = 10.0
        for kind, text in (("sure", "confident"), ("unsure", "unsure"), ("none", "not found")):    # legend
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(CONF_COLORS[kind])
            p.drawEllipse(QtCore.QPointF(x + 4, 11), 3.5, 3.5)
            p.setPen(QtGui.QColor("#8B9099"))
            p.drawText(QtCore.QPointF(x + 11, 15), text)
            x += 22 + p.fontMetrics().horizontalAdvance(text)
        if self.conf is not None:
            p.drawText(QtCore.QRectF(0, 4, self.width() - 10, 16), Qt.AlignmentFlag.AlignRight, f"threshold {self.thr:.2f}")
        if 0 <= self.hover != self.sel and self.hover in self._scr:                  # label under the mouse
            hq = self._scr[self.hover]
            p.setPen(QtGui.QColor("#D9DCE1"))
            p.drawText(QtCore.QRectF(hq.x() - 120, hq.y() - 22, 240, 16), Qt.AlignmentFlag.AlignCenter,
                       ol.display_name(hp.POINTS[self.hover]))
        font.setBold(True)
        font.setPointSizeF(9.5)
        p.setFont(font)
        p.setPen(QtGui.QColor("#FFFFFF"))
        cf = "" if self.conf is None or self.conf[self.sel] <= 0 else f" · {self.conf[self.sel]:.2f}"
        p.drawText(QtCore.QRectF(8, self.height() - 22, self.width() - 16, 18), Qt.AlignmentFlag.AlignCenter,
                   ol.display_name(hp.POINTS[self.sel]) + cf)

    # ------------------------------------------------------------- mouse
    def _hit(self, pos) -> int:
        best, bd = -1, 9.0
        for j, q in self._scr.items():
            d = ((q.x() - pos.x()) ** 2 + (q.y() - pos.y()) ** 2) ** 0.5
            if d < bd:
                best, bd = j, d
        return best

    def mousePressEvent(self, e):
        if self.V is None:
            return
        b = e.button()
        alt = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        if b == Qt.MouseButton.LeftButton and not alt:
            j = self._hit(e.position())
            if j >= 0:
                self.picked.emit(j)
                return
        mode = {Qt.MouseButton.LeftButton: "orbit", Qt.MouseButton.MiddleButton: "pan",
                Qt.MouseButton.RightButton: "dolly"}.get(b)
        if mode:
            c = self.center if self.focus is None else self.focus
            self._drag = (mode, e.position(), self.az, self.el, self.zoom, np.array(c, float))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            mode, p0, az, el, zoom, c = self._drag
            d = e.position() - p0
            if mode == "orbit":                             # around the center (focus)
                self.az = (az - 0.5 * d.x() + 180.0) % 360.0 - 180.0
                self.el = float(np.clip(el + 0.5 * d.y(), -85.0, 85.0))
            elif mode == "pan":                             # the center follows the mouse in the screen plane
                r = QtCore.QRectF(self.rect()).adjusted(6, 20, -6, -24)
                k = self.zoom * 0.5 * min(r.width(), r.height()) / self.radius
                self.focus = c - self._rot().T @ np.array([d.x() / k, -d.y() / k, 0.0])
            else:                                           # right / down - closer
                self.zoom = float(np.clip(zoom * np.exp(0.006 * (d.x() + d.y())), 0.4, 8.0))
            self.auto = False
            self.update()
            return
        h = self._hit(e.position())
        if h != self.hover:
            self.hover = h
            self.setCursor(Qt.CursorShape.PointingHandCursor if h >= 0 else Qt.CursorShape.OpenHandCursor)
            self.update()

    def mouseReleaseEvent(self, _):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, e):
        if self.V is None:
            return
        self.zoom = float(np.clip(self.zoom * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15), 0.4, 8.0))
        self.auto = False
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.auto = True
        self.show_point(self.sel)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_F and not e.modifiers():
            self.frame_selected()
        elif e.key() == Qt.Key.Key_A and not e.modifiers():
            self.frame_all()
        else:
            e.ignore()                                      # other keys - to the labeling window

    def leaveEvent(self, _):
        self.hover = -1
        self.update()


MOVED_FRAC = 0.03       # a point moved farther than 3 % of the horse height - the network was wrong here


def net_errors(pred, conf, xy, state: str, thr: float) -> dict:
    """Where the network went wrong on this frame - by your points: moved (visible, and the network placed it farther than MOVED_FRAC
    of the horse height), missed (visible, and the network is below the threshold), extra (hidden, and the network is confident) -> {moved, missed,
    extra, max_px, n}."""
    out = {"moved": 0, "missed": 0, "extra": 0, "max_px": 0.0, "n": 0}
    if not pred or not xy:
        return out
    conf = conf or [0.0] * len(pred)
    ys = [p[1] for p, s in zip(xy, state) if p is not None and s == "v"]
    tol = max(5.0, MOVED_FRAC * (max(ys) - min(ys))) if len(ys) > 1 else 10.0
    for p, q, c, s in zip(pred, xy, conf, state):
        net = p is not None and (c or 0.0) >= thr
        if s == "v" and q is not None:
            if not net:
                out["missed"] += 1
            else:
                d = ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
                if d > tol:
                    out["moved"] += 1
                    out["max_px"] = max(out["max_px"], d)
        elif s == "h" and net:
            out["extra"] += 1
    out["n"] = out["moved"] + out["missed"] + out["extra"]
    return out


def mark_doubt(data: dict, training: Path) -> int:
    """Doubtful frames (frame_doubt.py) - also for frames chosen before the marks existed: from this video's network keypoints
    (and the skeleton, if computed). Marks are only added. -> how many frames were marked for the first time."""
    try:
        import frame_doubt as fd
        from video_2d import result_path
        video, model = data.get("video"), data.get("model")
        if not video or not model:
            return 0
        pts = result_path(training.parent, Path(video), model)
        d = np.load(pts, allow_pickle=False)
        if [str(x) for x in d["points"]] != hp.POINTS or "box" not in d.files:
            return 0
        rep, f0 = None, 0
        sk = training.parent / "skeleton" / f"{pts.name.replace('.points2d.npz', '')}_horse_2d.npz"
        if sk.exists():
            s = np.load(sk, allow_pickle=False)
            rep, f0 = s["reproj_px"], int(s["frame0"]) if "frame0" in s.files else 0
        score, why = fd.doubt(d["xy"].astype(float), d["conf"].astype(float), d["box"].astype(float),
                              float(data.get("thr", 0.2)), rep, f0)
    except Exception:  # noqa: BLE001 - no keypoints / another format: just no marks
        return 0
    n = 0
    for f in data.get("frames", []):
        k = int(f["frame"])
        if not f.get("doubt") and k < len(score) and score[k] >= fd.DOUBT_Z:
            f["doubt"] = fd.REASONS[int(why[k])]
            n += 1
    return n


class Reference(QtWidgets.QLabel):
    """An example from PFERD: where this point is on a labeled horse."""

    def __init__(self, training: Path, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.refs = {}
        for side in ("L", "R"):
            try:
                meta = json.loads((training / f"reference_{side}.json").read_text(encoding="utf-8"))
                img = QtGui.QImage(str(training / f"reference_{side}.jpg"))
                if not img.isNull():
                    self.refs[side] = (img, meta)
            except (OSError, ValueError):
                pass

    def show_point(self, j: int) -> str:
        if not self.refs:
            self.setText("no examples")
            return ""
        side = hp.SIDE[hp.POINTS[j]] or "L"
        order = [side, "R" if side == "L" else "L"]
        pick = None
        for s in order:                                    # where the point is visible; if nowhere - where it exists at all
            if s in self.refs:
                img, meta = self.refs[s]
                if meta["points"][j] is not None and not meta["hidden"][j]:
                    pick = (img, meta, False)
                    break
        if pick is None:
            for s in order:
                if s in self.refs and self.refs[s][1]["points"][j] is not None:
                    pick = (self.refs[s][0], self.refs[s][1], True)
                    break
        if pick is None:
            self.setText("no examples of this point")
            return ""
        img, meta, hidden = pick
        pm = QtGui.QPixmap.fromImage(img).scaled(max(self.width() - 4, 200), max(self.height() - 4, 120),
                                                 Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)
        k = pm.width() / img.width()
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for i, q in enumerate(meta["points"]):
            if q is None or meta["hidden"][i]:
                continue
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 110))
            p.drawEllipse(QtCore.QPointF(q[0] * k, q[1] * k), 2, 2)
        q = meta["points"][j]
        c = QtCore.QPointF(q[0] * k, q[1] * k)
        p.setBrush(COLORS[hp.SIDE[hp.POINTS[j]]])
        p.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 2, Qt.PenStyle.DashLine if hidden else Qt.PenStyle.SolidLine))
        p.drawEllipse(c, 6, 6)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, 12, 12)
        p.end()
        self.setPixmap(pm)
        src = meta.get("source", "")
        return src + (" · on this example the point is on the far side" if hidden else "")


class LabelDialog(QtWidgets.QDialog):
    def __init__(self, folder: Path, training: Path, parent=None):
        super().__init__(parent)
        self.folder = Path(folder)
        self.data = ol.load(self.folder) or {"frames": []}
        self.frames = self.data.get("frames", [])
        self.thr = float(self.data.get("thr", 0.2))
        self.n_doubt_new = mark_doubt(self.data, Path(training))         # doubtful - also for frames chosen earlier
        self.k = -1
        self.undo: list = []
        self.setWindowTitle(f"Labeling - {Path(self.data.get('video', self.folder.name)).name}")
        self.resize(1500, 920)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)

        h = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(QtWidgets.QLabel("Frames", objectName="muted"))
        self.lst_frames = QtWidgets.QListWidget()
        self.lst_frames.setFixedWidth(130)
        self.lst_frames.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.lst_frames.currentRowChanged.connect(self._frame_clicked)
        left.addWidget(self.lst_frames, 1)
        h.addLayout(left)

        mid = QtWidgets.QVBoxLayout()
        self.lbl_top = QtWidgets.QLabel("", objectName="cardTitle")
        mid.addWidget(self.lbl_top)
        self.canvas = Canvas()
        self.canvas.picked.connect(self._select)
        self.canvas.edited.connect(self._edited)
        self.canvas.aboutToEdit.connect(self._push_undo)
        mid.addWidget(self.canvas, 1)
        nav = QtWidgets.QHBoxLayout()
        b_prev = QtWidgets.QPushButton("Prev (PgUp)")
        b_prev.clicked.connect(lambda: self.go(self.k - 1))
        b_next = QtWidgets.QPushButton("Next (PgDn)")
        b_next.clicked.connect(lambda: self.go(self.k + 1))
        self.b_done = QtWidgets.QPushButton("Frame checked (Enter)", objectName="primary")
        self.b_done.clicked.connect(self.mark_done)
        self.b_skip = QtWidgets.QPushButton("Skip (S)")
        self.b_skip.setToolTip("The frame will not be used for training (no horse, all blurred, cannot be made out)")
        self.b_skip.clicked.connect(self.toggle_skip)
        b_reset = QtWidgets.QPushButton("Restore hints")
        b_reset.setToolTip("Points of this frame as the network placed them (frame edits are lost; Ctrl+Z - restore)")
        b_reset.clicked.connect(self.reset_frame)
        b_clear = QtWidgets.QPushButton("Clear frame")
        b_clear.setToolTip("All points of the frame become \"unknown\", without hints: place them by clicking in list order\n"
                           "(after each one the next is selected). Ctrl+Z - restore.")
        b_clear.clicked.connect(self.clear_frame)
        self.chk_names = QtWidgets.QCheckBox("Labels of all points")
        self.chk_names.toggled.connect(self._names_toggled)
        self.chk_names.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for w in (b_prev, b_next, self.b_done, self.b_skip, b_reset, b_clear):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            w.setAutoDefault(False)
            nav.addWidget(w)
        nav.addSpacing(12)
        nav.addWidget(self.chk_names)
        nav.addStretch()
        mid.addLayout(nav)
        hl = QtWidgets.QLabel(HELP, objectName="muted")
        hl.setWordWrap(True)
        hl.setTextFormat(Qt.TextFormat.RichText)
        mid.addWidget(hl)
        mid_w = QtWidgets.QWidget()
        mid_w.setLayout(mid)
        mid.setContentsMargins(0, 0, 0, 0)
        self.split_h = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.split_h.setChildrenCollapsible(False)
        self.split_h.addWidget(mid_w)
        h.addWidget(self.split_h, 1)

        right = QtWidgets.QVBoxLayout()                 # top of the right column: point list and buttons
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(QtWidgets.QLabel("Points", objectName="muted"))
        self.lst_pts = QtWidgets.QListWidget()
        self.lst_pts.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.lst_pts.currentRowChanged.connect(self._point_clicked)
        right.addWidget(self.lst_pts, 1)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        for text, st, tip in (("Visible  V", "v", "The point is in its place"),
                              ("Hidden  H", "h", "Covered by the horse's body: the network learns to say \"not visible\""),
                              ("Unknown  Del", "u", "Not learned at all")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, s=st: self.set_state(s))
            row.addWidget(b)
        right.addLayout(row)
        b_far = QtWidgets.QPushButton("Other \"?\" at head, neck, body → hidden")
        b_far.setToolTip("All \"unknown\" points at the head, neck and body (both sides) become \"hidden\".\n"
                         "First place the visible points of the near side, then press.")
        b_far.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b_far.setAutoDefault(False)
        b_far.clicked.connect(self.hide_rest_upper)
        right.addWidget(b_far)
        low = QtWidgets.QVBoxLayout()                    # bottom: 3D model and the PFERD example (the border can be dragged)
        low.setContentsMargins(0, 0, 0, 0)
        low.addWidget(QtWidgets.QLabel("Where this point is (3D as in Maya: Alt+mouse, F / A; click on a point - select)",
                                       objectName="muted"))
        self.scheme = Horse3DView()
        self.scheme.picked.connect(self._select)
        low.addWidget(self.scheme, 1)
        self.ref = Reference(Path(training))
        self.ref.setFixedHeight(220)
        self.ref.setMinimumWidth(260)
        if self.ref.refs:                                  # PFERD examples exist only next to the v2 training project
            low.addWidget(QtWidgets.QLabel("Example with PFERD labels", objectName="muted"))
            low.addWidget(self.ref)
        else:
            self.ref.hide()
        self.lbl_ref = QtWidgets.QLabel("", objectName="muted")
        self.lbl_ref.setWordWrap(True)
        low.addWidget(self.lbl_ref)
        top_w, low_w = QtWidgets.QWidget(), QtWidgets.QWidget()
        top_w.setLayout(right)
        low_w.setLayout(low)
        self.split_v = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self.split_v.setChildrenCollapsible(False)
        self.split_v.addWidget(top_w)
        self.split_v.addWidget(low_w)
        self.split_v.setMinimumWidth(300)
        self.split_h.addWidget(self.split_v)
        self.split_h.setStretchFactor(0, 1)
        self.split_h.setSizes([1000, 340])
        self.split_v.setSizes([520, 380])
        st = QtCore.QSettings("HRStracker", "LabelDialog")         # where the borders were last time
        for sp, key in ((self.split_h, "split_h"), (self.split_v, "split_v")):
            v = st.value(key)
            if v is not None:
                sp.restoreState(v)

        for j in ORDER:
            it = QtWidgets.QListWidgetItem("")
            it.setForeground(QtGui.QBrush(COLORS[hp.SIDE[hp.POINTS[j]]]))
            self.lst_pts.addItem(it)
        self.canvas.sel = ORDER[0]
        self._fill_frames()
        first = next((i for i, f in enumerate(self.frames) if f.get("status") == "todo"), 0)
        if self.frames:
            self.go(first)
        QtCore.QTimer.singleShot(0, self.canvas.fit)
        self.canvas.setFocus()

    # ------------------------------------------------------------- frames
    def _frame_item(self, it: QtWidgets.QListWidgetItem, f: dict) -> None:
        """Frame row: number, for a checked one - after the dot how many hint edits were made to the network hints. Icon - checked, gray -
        skipped, yellow - doubtful (frame_doubt.py); in words - in the tooltip."""
        st = f.get("status")
        t, tip = f"{int(f['frame']):05d}", {"done": "checked", "skip": "skipped"}.get(st, "not checked")
        if st == "done":
            e = net_errors(f.get("pred"), f.get("conf"), f.get("xy"), f.get("state", ""), self.thr)
            t += f" · {e['n']}" if e["n"] else ""
            tip += f", edits to network hints: {e['n']}"
        if f.get("doubt"):
            tip += f"\ndoubtful: {f['doubt']}"
        it.setText(t)
        it.setToolTip(tip)
        it.setIcon(_icon("done.svg") if st == "done" else _blank_icon())
        col = "#555A63" if st == "skip" else "#FFC45C" if f.get("doubt") else None
        it.setData(Qt.ItemDataRole.ForegroundRole, QtGui.QColor(col) if col else None)

    def _fill_frames(self):
        self.lst_frames.blockSignals(True)
        self.lst_frames.clear()
        for f in self.frames:
            it = QtWidgets.QListWidgetItem()
            self._frame_item(it, f)
            self.lst_frames.addItem(it)
        self.lst_frames.blockSignals(False)

    def _store(self):
        """Current frame -> data."""
        if 0 <= self.k < len(self.frames):
            f = self.frames[self.k]
            f["state"] = "".join(self.canvas.st)
            f["xy"] = [list(p) if p is not None else None for p in self.canvas.xy]

    def save(self):
        self._store()
        try:
            ol.save(self.folder, self.data)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Labeling", f"Not saved:\n{e}")

    def go(self, k: int):
        if not self.frames:
            return
        k = max(0, min(len(self.frames) - 1, k))
        if k != self.k and self.k >= 0:
            self.save()
        self.k = k
        f = self.frames[k]
        img = QtGui.QImage(str(self.folder / f["file"]))
        same = self.canvas.img is not None and not img.isNull() and img.size() == self.canvas.img.size()
        self.canvas.img = None if img.isNull() else img
        self.canvas.xy = [list(p) if p is not None else None for p in f.get("xy", [None] * len(hp.POINTS))]
        self.canvas.st = list(f.get("state", "u" * len(hp.POINTS)))
        self.undo = []
        self.lst_frames.blockSignals(True)
        self.lst_frames.setCurrentRow(k)
        self.lst_frames.blockSignals(False)
        self.scheme.set_confidence(f.get("conf"), float(self.data.get("thr", 0.2)))
        if not same:                                       # same frame size - zoom and pan stay
            self.canvas.fit()
        self._refresh()

    def _frame_clicked(self, row: int):
        if row >= 0 and row != self.k:
            self.go(row)

    def mark_done(self):
        if not self.frames:
            return
        f = self.frames[self.k]
        if "v" not in self.canvas.st:
            f["status"] = "skip"
        else:
            f["status"] = "done"
        self._frame_item(self.lst_frames.item(self.k), f)
        nxt = next((i for i in list(range(self.k + 1, len(self.frames))) + list(range(0, self.k))
                    if self.frames[i].get("status") == "todo"), None)
        if nxt is None:
            self.save()
            self._refresh()
            self.lbl_top.setText(self.lbl_top.text() + " · all frames checked - you can close the window and fine-tune")
            return
        self.go(nxt)

    def toggle_skip(self):
        if not self.frames:
            return
        f = self.frames[self.k]
        f["status"] = "todo" if f.get("status") == "skip" else "skip"
        self._frame_item(self.lst_frames.item(self.k), f)
        self.save()
        self._refresh()

    def clear_frame(self):
        if not self.frames:
            return
        self._push_undo()
        self.canvas.xy = [None] * len(hp.POINTS)
        self.canvas.st = ["u"] * len(hp.POINTS)
        self._select(ORDER[0])
        self._refresh()

    def reset_frame(self):
        if not self.frames:
            return
        self._push_undo()
        f = self.frames[self.k]
        thr = float(self.data.get("thr", 0.2))
        pred, conf = f.get("pred") or [None] * len(hp.POINTS), f.get("conf") or [0.0] * len(hp.POINTS)
        self.canvas.xy = [list(p) if p is not None else None for p in pred]
        self.canvas.st = ["v" if p is not None and c >= thr else "u" for p, c in zip(pred, conf)]
        self._refresh()

    # ------------------------------------------------------------- keypoints
    def _push_undo(self):
        self.undo.append((list(self.canvas.st), [list(p) if p is not None else None for p in self.canvas.xy]))
        if len(self.undo) > 200:
            self.undo.pop(0)

    def do_undo(self):
        if self.undo:
            self.canvas.st, self.canvas.xy = self.undo.pop()
            self._refresh()

    def _select(self, j: int):
        self.canvas.sel = j
        self.lst_pts.blockSignals(True)
        self.lst_pts.setCurrentRow(ROW[j])
        self.lst_pts.blockSignals(False)
        self.scheme.show_point(j)
        self.lbl_ref.setText(self.ref.show_point(j) if self.ref.refs else "")
        self.canvas.update()

    def _point_clicked(self, row: int):
        if row >= 0:
            self._select(ORDER[row])

    def _next_unknown(self, j: int) -> int | None:
        r = ROW[j]
        return next((ORDER[i % len(ORDER)] for i in range(r + 1, r + len(ORDER))
                     if self.canvas.st[ORDER[i % len(ORDER)]] == "u"), None)

    def _edited(self, j: int, how: str):
        if how == "place":                                  # a new point was placed - next the following "unknown"
            nxt = self._next_unknown(j)
            if nxt is not None:
                self._select(nxt)
        self._refresh()

    def set_state(self, s: str):
        j = self.canvas.sel
        if not (0 <= j < len(self.canvas.st)) or self.canvas.img is None:
            return
        if s == "v" and self.canvas.xy[j] is None:
            self.lbl_ref.setText("The point is not on the frame yet: click a spot on the frame to place it")
            return
        self._push_undo()
        self.canvas.st[j] = s
        if s in ("h", "u"):                                 # a decision was made about the point - next the following "unknown"
            nxt = self._next_unknown(j)
            if nxt is not None:
                self.canvas.sel = nxt
        self._refresh()

    def hide_rest_upper(self):
        self._push_undo()
        for j, name in enumerate(hp.POINTS):
            if self.canvas.st[j] == "u" and hp.REGION[name] in UPPER:
                self.canvas.st[j] = "h"
        self._refresh()

    def nudge(self, dx: float, dy: float):
        j = self.canvas.sel
        if not (0 <= j < len(self.canvas.xy)) or self.canvas.xy[j] is None:
            return
        self._push_undo()
        x, y = self.canvas.xy[j]
        self.canvas.xy[j] = self.canvas.to_image(self.canvas.to_screen([x + dx, y + dy]))
        self.canvas.st[j] = "v"
        self._refresh()

    def _names_toggled(self, on: bool):
        self.canvas.show_names = on
        self.canvas.update()

    def _refresh(self):
        st = self.canvas.st
        for j, name in enumerate(hp.POINTS):
            s = st[j] if j < len(st) else "u"
            self.lst_pts.item(ROW[j]).setText(f"{ol.display_name(name)} - {STATE_TEXT[s]}")
        done, total = ol.counts(self.data)
        if self.frames:
            f = self.frames[self.k]
            status = {"done": "checked", "skip": "skipped", "todo": "not checked"}.get(f.get("status"), "")
            nv, nh = st.count("v"), st.count("h")
            doubt = f" · doubtful: {f['doubt']}" if f.get("doubt") else ""
            e = net_errors(f.get("pred"), f.get("conf"), self.canvas.xy, "".join(st), self.thr)   # from the live edits
            if f.get("pred"):
                doubt += (" · network: " + ", ".join(x for x in (
                    f"moved {e['moved']} (up to {e['max_px']:.0f} px)" if e["moved"] else "",
                    f"missed {e['missed']}" if e["missed"] else "",
                    f"extra {e['extra']}" if e["extra"] else "") if x)) if e["n"] else " · network: no edits"
            self.lbl_top.setText(f"Frame {self.k + 1} of {len(self.frames)} (video frame {int(f['frame'])}) · {status}{doubt} · "
                                 f"visible {nv}, hidden {nh}, unknown {len(st) - nv - nh} · "
                                 f"frames checked: {done} of {total}")
            self.b_skip.setText("Restore frame (S)" if f.get("status") == "skip" else "Skip (S)")
        self._select(self.canvas.sel)

    # ------------------------------------------------------------- keys
    def event(self, e):
        if e.type() == QtCore.QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            step = -1 if e.key() == Qt.Key.Key_Backtab or e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            self._select(ORDER[(ROW[self.canvas.sel] + step) % len(ORDER)])
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        k, mod = e.key(), e.modifiers()
        shift = bool(mod & Qt.KeyboardModifier.ShiftModifier)
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.mark_done()
        elif k in (Qt.Key.Key_PageDown, Qt.Key.Key_N):
            self.go(self.k + 1)
        elif k in (Qt.Key.Key_PageUp, Qt.Key.Key_P):
            self.go(self.k - 1)
        elif k == Qt.Key.Key_H and shift:
            self.hide_rest_upper()
        elif k == Qt.Key.Key_H:
            self.set_state("h")
        elif k == Qt.Key.Key_V:
            self.set_state("v")
        elif k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_U):
            self.set_state("u")
        elif k == Qt.Key.Key_S:
            self.toggle_skip()
        elif k == Qt.Key.Key_F:
            self.canvas.fit()
        elif k == Qt.Key.Key_Z and mod & Qt.KeyboardModifier.ControlModifier:
            self.do_undo()
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            d = 5.0 if shift else 1.0
            self.nudge({Qt.Key.Key_Left: -d, Qt.Key.Key_Right: d}.get(k, 0.0),
                       {Qt.Key.Key_Up: -d, Qt.Key.Key_Down: d}.get(k, 0.0))
        elif k == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        self.save()
        st = QtCore.QSettings("HRStracker", "LabelDialog")
        st.setValue("split_h", self.split_h.saveState())
        st.setValue("split_v", self.split_v.saveState())
        super().closeEvent(e)

    def reject(self):                                       # Esc and the close button - save and close
        self.save()
        super().reject()
