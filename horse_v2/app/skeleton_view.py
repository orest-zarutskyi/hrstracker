"""3D view of the horse skeleton in the HRStracker window: the horse runs, the camera can be orbited around it.

Drawn with QPainter (no OpenGL): bones, joints, a floor grid and the skeleton shadow.
Controls:
  left mouse button - orbit the camera around the horse; right (or middle) - pan;
  wheel - closer/farther; double click - reset the view;
  view buttons (set by the window): front, back, left, right, 3/4 front, 3/4 back, top -
  computed from where the horse faces in this frame;
  "Follow the horse" - the camera moves with the pelvis and turns with the horse; without it the camera stays put and
  does not turn, the horse runs past.
Pelvis trajectory (root_path.RootPath): the pelvis path line and a floor shadow; in edit mode - keypoints:
  click - select a point (and go to its frame), Shift+click - select all points up to it, Ctrl+click -
  add/remove from the selection, drag - move the selected ones along the floor, Delete - delete the selected, Ctrl+Z - undo,
  Esc or click on empty space - clear the selection. The whole skeleton moves with the pelvis - along the floor only (X, Z),
  the pelvis height does not change.
Video camera (set_video_camera, one / two cameras): a pyramid at its position, a field-of-view wedge on the floor, a dashed
  view axis and a "depth" arrow at the pelvis - along the camera ray: the video cannot show anything in that direction.
Data: joint positions (frames, J, 3) in cm, Y up (the solver *_horse_<2d|3d>.npz file).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt

COL_L = QtGui.QColor("#5AA9FF")
COL_R = QtGui.QColor("#FF6B7A")
COL_C = QtGui.QColor("#43D9C6")
COL_PATH = QtGui.QColor("#E9BE5A")
BG = QtGui.QColor("#0E0D0C")

# camera azimuth relative to the horse's facing direction (0 - camera in front of the muzzle), elevation above the horizon
VIEWS = {"front": ("Front", 0.0, 8.0), "back": ("Back", 180.0, 8.0), "left": ("Left", 90.0, 6.0),
         "right": ("Right", -90.0, 6.0), "front34": ("3/4 front", 45.0, 12.0),
         "back34": ("3/4 back", 135.0, 12.0), "top": ("Top", 0.0, 80.0)}


def _side(name: str) -> QtGui.QColor:
    return COL_L if name.startswith("l_") else COL_R if name.startswith("r_") else COL_C


class Skeleton3DView(QtWidgets.QWidget):
    frameRequested = QtCore.Signal(int)
    pathEdited = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 300)
        self.setMouseTracking(False)
        self.J: np.ndarray | None = None          # (F, J, 3)
        self.names: list[str] = []
        self.parents: np.ndarray | None = None
        self.index = 0
        self.title = ""
        self.follow = True
        self.frozen_heading = 0.0                      # horse heading at the moment tracking was switched off
        self.az, self.el, self.dist = 90.0, 8.0, 520.0     # azimuth - relative to the muzzle
        self.pan = np.zeros(3)
        self.fixed_target = None
        self.fov = 40.0
        self._drag = None
        self.message = "No skeleton yet: \"Solve skeleton\" at the top right"
        self.J0: np.ndarray | None = None         # joints from the file (J is the same with the trajectory offset)
        self.path = None                            # root_path.RootPath
        self.show_path = True
        self.edit_path = False
        self.sel: set[int] = set()
        self._anchor = None
        self._kdrag = None
        self._cam_lock = None
        self.show_hint = True                       # mouse hint at the bottom (none in the video)
        self.maya_frames = False                    # frame label as in Maya (video frame + 1)
        self.frame0 = 0                             # video frame where the skeleton starts (range)
        self.outside = False                        # the current video frame is outside the skeleton
        self.vcam = None                            # video camera: (center, R axes by columns, field of view °)
        self.show_vcam = True
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    # ----------------------------------------------------------------- data
    def set_data(self, joints: np.ndarray | None, names: list[str] | None = None, parents=None, title: str = "",
                 frame0: int = 0):
        """frame0 - the video frame matching the first skeleton frame (the skeleton was computed for a range)."""
        self.frame0 = int(frame0)
        self.J = None if joints is None else np.asarray(joints, float)
        self.J0 = self.J
        self.path = None
        self.sel = set()
        self.names = list(names or [])
        self.parents = None if parents is None else np.asarray(parents, int)
        self.title = title
        if self.J is not None and len(self.J):
            pel = self.J[:, 0]
            ok = np.isfinite(pel).all(1)
            self.fixed_target = np.nanmedian(pel[ok], axis=0) if ok.any() else np.zeros(3)
            ext = np.nanpercentile(np.linalg.norm(self.J[0] - self.J[0, 0], axis=1), 95) if ok[0] else 150
            self.dist = float(max(300.0, 3.2 * ext))
        self.update()

    def set_video_camera(self, R=None, t=None, K=None):
        """The camera the video was shot with (from the skeleton file: point in camera coordinates = Rᵀ·(p − t), cm; K - camera
        matrix). None - not drawn (3D mocap)."""
        if R is None or t is None or K is None:
            self.vcam = None
        else:
            K = np.asarray(K, float)
            fov = 2 * math.degrees(math.atan2(K[0, 2], K[0, 0]))          # by frame width (cx is half of it)
            self.vcam = (np.asarray(t, float).ravel(), np.asarray(R, float), fov)
        self.update()

    def set_show_video_camera(self, on: bool):
        self.show_vcam = bool(on)
        self.update()

    def clear(self, message: str):
        self.J = self.J0 = None
        self.vcam = None
        self.path = None
        self.sel = set()
        self.message = message
        self.update()

    # ------------------------------------------------------------ trajectory
    def set_path(self, path):
        self.path = path
        self.sel = set()
        self._anchor = None
        self._apply_path()

    def _apply_path(self):
        if self.J0 is not None:
            self.J = self.J0 if self.path is None else self.J0 + self.path.delta()[:, None, :]
        self.update()

    def set_show_path(self, on: bool):
        self.show_path = bool(on)
        self.update()

    def set_edit_path(self, on: bool):
        self.edit_path = bool(on)
        if not on:
            self.sel = set()
        self.update()

    def _key_at(self, pos):
        if not (self.edit_path and self.show_path and self.path is not None and len(self.path.tk)):
            return None
        P = self._frame()
        if P is None:
            return None
        s, z = self._project(self.path.pk, self._camera(P))
        d = np.hypot(s[:, 0] - pos.x(), s[:, 1] - pos.y())
        d[z < 5] = np.inf
        i = int(np.argmin(d))
        return i if d[i] <= 10 else None

    def _floor_point(self, pos, cam, y0: float):
        """Point under the cursor on the horizontal plane of height y0 -> (x, z) or None."""
        eye, right, upv, fwd, _ = cam
        f = 0.5 * self.height() / math.tan(math.radians(self.fov) / 2)
        x = (pos.x() - self.width() / 2) / f
        y = -(pos.y() - self.height() / 2) / f
        d = fwd + x * right + y * upv
        if abs(d[1]) < 1e-6:
            return None
        t = (y0 - eye[1]) / d[1]
        if t <= 0:
            return None
        q = eye + t * d
        return np.array([q[0], q[2]])

    def set_index(self, i: int):
        """i - video frame; in the skeleton it is frame i − frame0 (outside the skeleton - its nearest end frame)."""
        k = int(i) - self.frame0
        n = len(self.J) if self.J is not None else 0
        self.outside = n > 0 and not 0 <= k < n
        self.index = min(max(k, 0), max(n - 1, 0))
        self.update()

    def set_follow(self, on: bool):
        """Follow: the camera moves with the pelvis and turns with the horse. Off: the camera stays put and
        does not turn - where it was when switched off."""
        P = self._frame()
        if not on and P is not None:
            self.frozen_heading = self._heading(P)
            if np.isfinite(P[0]).all():
                self.fixed_target = P[0].copy()
        self.follow = bool(on)
        self.update()

    def set_view(self, key: str):
        _, az, el = VIEWS[key]
        self.az, self.el = az, el
        self.pan[:] = 0
        self.update()

    # ----------------------------------------------------------------- camera
    def _frame(self):
        if self.J is None or not len(self.J):
            return None
        return self.J[min(self.index, len(self.J) - 1)]

    def _heading(self, P) -> float:
        """Where the horse faces (angle in the floor plane, from +Z to +X), from the pelvis and withers."""
        try:
            i3 = self.names.index("spine_3")
        except ValueError:
            i3 = min(3, len(P) - 1)
        f = P[i3] - P[0]
        if not np.isfinite(f).all() or abs(f[0]) + abs(f[2]) < 1e-6:
            return 0.0
        return math.atan2(f[0], f[2])

    def _camera(self, P):
        if self._cam_lock is not None:                                         # while a point is being dragged the camera stays put
            return self._cam_lock
        target = (P[0] if (self.follow and np.isfinite(P[0]).all()) else self.fixed_target) + self.pan
        target = np.array([target[0], max(60.0, target[1] * 0.75), target[2]])
        h = self._heading(P) if self.follow else self.frozen_heading
        a, e = math.radians(self.az) + h, math.radians(self.el)
        eye = target + self.dist * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([math.cos(a), 0.0, -math.sin(a)])
        right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        return eye, right, upv, fwd, target

    def _project(self, pts, cam):
        eye, right, upv, fwd, _ = cam
        d = pts - eye
        x, y, z = d @ right, d @ upv, d @ fwd
        f = 0.5 * self.height() / math.tan(math.radians(self.fov) / 2)
        zz = np.maximum(z, 1.0)
        sx = self.width() / 2 + f * x / zz
        sy = self.height() / 2 - f * y / zz
        return np.stack([sx, sy], -1), z

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        r = self.rect()
        p.setBrush(BG)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(r)
        P = self._frame()
        if P is None:
            p.setPen(QtGui.QColor("#8C8478"))
            p.drawText(r.adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.message)
            return
        cam = self._camera(P)
        self._draw_floor(p, cam)
        if self.show_vcam and self.vcam is not None:
            self._draw_video_camera(p, cam, P)
        if self.show_path and self.path is not None:
            self._draw_path(p, cam)
        ok = np.isfinite(P).all(1)
        # floor shadow
        if self.parents is not None:
            S = P.copy()
            S[:, 1] = 0.0
            s2, sz = self._project(S, cam)
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 110), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for j, par in enumerate(self.parents):
                if par >= 0 and ok[j] and ok[par] and sz[j] > 1 and sz[par] > 1:
                    p.drawLine(QtCore.QPointF(*s2[par]), QtCore.QPointF(*s2[j]))
        s2, sz = self._project(P, cam)
        f = 0.5 * self.height() / math.tan(math.radians(self.fov) / 2)
        if self.parents is not None:
            bones = [(j, par) for j, par in enumerate(self.parents) if par >= 0 and ok[j] and ok[par]]
            bones.sort(key=lambda b: -(sz[b[0]] + sz[b[1]]))                    # far ones first
            for j, par in bones:
                if sz[j] < 1 or sz[par] < 1:
                    continue
                w = max(1.5, min(9.0, f * 3.0 / ((sz[j] + sz[par]) / 2)))
                col = QtGui.QColor(_side(self.names[j]) if self.names else COL_C)
                col.setAlpha(235)
                p.setPen(QtGui.QPen(col, w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QtCore.QPointF(*s2[par]), QtCore.QPointF(*s2[j]))
        p.setPen(QtGui.QPen(QtGui.QColor(10, 12, 16, 220), 1.0))
        for j in np.argsort(-sz):
            if not ok[j] or sz[j] < 1:
                continue
            rad = max(2.0, min(7.0, f * 2.2 / sz[j]))
            p.setBrush(_side(self.names[j]) if self.names else COL_C)
            p.drawEllipse(QtCore.QPointF(*s2[j]), rad, rad)
        if self.show_path and self.edit_path and self.path is not None:
            self._draw_keys(p, cam)
        p.setPen(QtGui.QColor("#B3AA9C"))
        n = len(self.J)
        i = min(self.index, n - 1)
        p.drawText(r.adjusted(14, 10, -14, -10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                   f"{self.title}   " + (f"Maya frame {self.frame0 + i + 1}" if self.maya_frames else
                                          f"frame {self.frame0 + i}" + (" - outside the skeleton" if self.outside else "")))
        if not self.show_hint:
            return
        p.setPen(QtGui.QColor("#8C8478"))
        p.drawText(r.adjusted(14, 10, -14, -10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                   "point: click - select · Shift - up to it · Ctrl - add · drag - along the floor · Delete - remove · "
                   "Ctrl+Z - undo" if self.edit_path and self.show_path and self.path is not None else
                   "mouse: orbit · right button: pan · wheel: closer/farther · double click: reset")

    def _polyline(self, p, s2, good):
        pp = QtGui.QPainterPath()
        started = False
        for (x, y), g in zip(s2.tolist(), good.tolist()):
            if g:
                if started:
                    pp.lineTo(x, y)
                else:
                    pp.moveTo(x, y)
                    started = True
            else:
                started = False
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(pp)

    def _draw_path(self, p, cam):
        c = self.path.curve()
        ok = np.isfinite(c).all(1)
        sh = c.copy()
        sh[:, 1] = 0.0
        s2, z = self._project(sh, cam)
        p.setPen(QtGui.QPen(QtGui.QColor(242, 193, 78, 60), 2.0))
        self._polyline(p, s2, ok & (z > 5))
        s2, z = self._project(c, cam)
        p.setPen(QtGui.QPen(QtGui.QColor(242, 193, 78, 190), 1.6))
        self._polyline(p, s2, ok & (z > 5))
        i = min(self.index, len(c) - 1)
        if ok[i] and z[i] > 5:
            p.setPen(QtGui.QPen(COL_PATH, 2.0))
            p.drawEllipse(QtCore.QPointF(*s2[i]), 7, 7)

    def _seg(self, p, a, b, cam, n: int = 24):
        """Segment a-b in 3D (parts behind the viewing camera are not drawn)."""
        pts = np.linspace(a, b, n)
        s2, z = self._project(pts, cam)
        for i in range(n - 1):
            if z[i] > 5 and z[i + 1] > 5:
                p.drawLine(QtCore.QPointF(*s2[i]), QtCore.QPointF(*s2[i + 1]))

    def _label(self, p, pt, cam, text: str, color: QtGui.QColor, dx: float = 8, dy: float = -8):
        s2, z = self._project(np.asarray(pt, float)[None], cam)
        if z[0] > 5:
            p.setPen(color)
            tw = p.fontMetrics().horizontalAdvance(text)
            x = min(max(s2[0, 0] + dx, 8.0), self.width() - tw - 8.0)        # the label does not go past the window edge
            y = min(max(s2[0, 1] + dy, 34.0), self.height() - 28.0)
            p.drawText(QtCore.QPointF(x, y), text)

    def _draw_video_camera(self, p, cam, P):
        """Video camera: a pyramid at its position, a field-of-view wedge on the floor, the view axis and "depth" at the pelvis."""
        c, R, fov = self.vcam
        right, down, fwd = R[:, 0], R[:, 1], R[:, 2]
        flat = lambda v: np.array([v[0], 0.0, v[2]]) / max(np.hypot(v[0], v[2]), 1e-6)
        c0 = np.array([c[0], 0.0, c[2]])
        tgt = P[0] if np.isfinite(P[0]).all() else self.fixed_target
        L = float(np.hypot(*(tgt - c)[[0, 2]])) + 250.0                    # the wedge extends past the horse
        h = math.tan(math.radians(fov) / 2)
        gold = QtGui.QColor(255, 200, 87)
        # field-of-view wedge on the floor and the view axis
        edges = [flat(fwd + s * h * right) for s in (-1, 1)]
        wedge = np.array([c0] + [c0 + L * flat((1 - k) * edges[0] + k * edges[1]) for k in np.linspace(0, 1, 16)])
        s2, z = self._project(wedge, cam)
        if (z > 5).all():                                                   # filled only if the whole wedge is visible
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(255, 200, 87, 26))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*q) for q in s2]))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 200, 87, 150), 1.4))
        for e in edges:
            self._seg(p, c0, c0 + L * e, cam)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 200, 87, 110), 1.2, Qt.PenStyle.DashLine))
        self._seg(p, c0, c0 + L * flat(fwd), cam)
        self._seg(p, c0, c, cam, 2)                                          # camera stand
        # camera pyramid (60 cm)
        p.setPen(QtGui.QPen(gold, 1.8))
        d = 60.0
        hv = h * 9 / 16
        cor = [c + d * (fwd + sx * h * right + sy * hv * down) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in range(4):
            self._seg(p, c, cor[k], cam, 2)
            self._seg(p, cor[k], cor[(k + 1) % 4], cam, 2)
        self._label(p, c, cam, f"video camera · field of view {fov:.0f}°", gold, dy=-12)
        # "depth" at the pelvis: along the camera ray
        if np.isfinite(P[0]).all():
            ray = flat(P[0] - c)
            a, b = P[0] - 80 * ray, P[0] + 80 * ray
            a[1] = b[1] = 0.0
            white = QtGui.QColor(232, 234, 237, 200)
            p.setPen(QtGui.QPen(white, 1.6))
            self._seg(p, a, b, cam, 2)
            side = np.cross(ray, [0.0, 1.0, 0.0])
            for tip, s in ((a, 1), (b, -1)):                                 # arrow tips
                for w in (-1, 1):
                    self._seg(p, tip, tip + s * 18 * ray + w * 10 * side, cam, 2)
            self._label(p, b, cam, "depth (not visible in the video)", white)

    def _draw_keys(self, p, cam):
        s2, z = self._project(self.path.pk, cam)
        p.setPen(QtGui.QPen(QtGui.QColor(10, 12, 16, 230), 1.0))
        for k in range(len(s2)):
            if z[k] < 5:
                continue
            if k in self.sel:
                p.setBrush(COL_PATH)
                p.drawEllipse(QtCore.QPointF(*s2[k]), 6.0, 6.0)
            else:
                p.setBrush(QtGui.QColor(230, 232, 238, 210))
                p.drawEllipse(QtCore.QPointF(*s2[k]), 3.6, 3.6)

    def _draw_floor(self, p, cam):
        _, _, _, _, target = cam
        step, half = 50.0, 600.0
        cx = math.floor(target[0] / step) * step
        cz = math.floor(target[2] / step) * step
        ticks = np.arange(-half, half + 1, step)
        for k, axis in ((0, "x"), (1, "z")):
            for t in ticks:
                if axis == "x":
                    a = np.array([[cx + t, 0, cz - half], [cx + t, 0, cz + half]])
                else:
                    a = np.array([[cx - half, 0, cz + t], [cx + half, 0, cz + t]])
                pts = np.linspace(a[0], a[1], 24)
                s2, z = self._project(pts, cam)
                good = z > 5
                alpha = 70 if abs(t) < 1e-6 else 34
                p.setPen(QtGui.QPen(QtGui.QColor(140, 132, 120, alpha), 1.0))
                for i in range(len(pts) - 1):
                    if good[i] and good[i + 1]:
                        p.drawLine(QtCore.QPointF(*s2[i]), QtCore.QPointF(*s2[i + 1]))

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        k = self._key_at(e.position()) if e.button() == Qt.MouseButton.LeftButton else None
        if k is not None:
            mods = e.modifiers()
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
            if shift and self._anchor is not None:
                a, b = sorted((self._anchor, k))
                self.sel |= set(range(a, b + 1))
            elif ctrl:
                self.sel ^= {k}
                self._anchor = k
            else:
                if k not in self.sel:
                    self.sel = {k}
                self._anchor = k
            cam = self._camera(self._frame())
            self._cam_lock = cam
            y0 = float(self.path.pk[k, 1])
            self._kdrag = {"k": k, "pk": self.path.pk.copy(), "start": self._floor_point(e.position(), cam, y0),
                           "pos": e.position(), "y0": y0, "moved": False, "plain": not (shift or ctrl)}
            self.update()
            return
        self._drag = (e.position(), e.button(), self.az, self.el, self.pan.copy())

    def mouseMoveEvent(self, e):
        if self._kdrag:
            kd = self._kdrag
            if kd["start"] is None:
                return
            if not kd["moved"]:
                dd = e.position() - kd["pos"]
                if abs(dd.x()) + abs(dd.y()) < 4:
                    return
            q = self._floor_point(e.position(), self._cam_lock, kd["y0"])
            if q is None:
                return
            if not kd["moved"]:
                self.path.begin_move()
                kd["moved"] = True
            idx = self.sel if kd["k"] in self.sel else {kd["k"]}
            self.path.move(idx, kd["pk"], q - kd["start"])
            self._apply_path()
            return
        if not self._drag:
            return
        pos0, btn, az0, el0, pan0 = self._drag
        d = e.position() - pos0
        if btn == Qt.MouseButton.LeftButton:
            self.az = az0 - d.x() * 0.4
            self.el = float(np.clip(el0 + d.y() * 0.3, -5.0, 85.0))
        else:
            P = self._frame()
            if P is not None:
                _, right, upv, _, _ = self._camera(P)
                k = self.dist / max(self.height(), 1)
                self.pan = pan0 - right * d.x() * k + upv * d.y() * k
        self.update()

    def mouseReleaseEvent(self, e):
        if self._kdrag:
            kd, self._kdrag, self._cam_lock = self._kdrag, None, None
            if kd["moved"]:
                self.pathEdited.emit()
            elif kd["plain"]:
                self.frameRequested.emit(int(self.path.tk[kd["k"]]) + self.frame0)
            self.update()
            return
        if self._drag and self.edit_path and self._drag[1] == Qt.MouseButton.LeftButton:
            dd = e.position() - self._drag[0]
            if abs(dd.x()) + abs(dd.y()) < 4 and self.sel:                      # click on empty space - clear the selection
                self.sel = set()
                self.update()
        self._drag = None

    def keyPressEvent(self, e):
        if self.path is None:
            return super().keyPressEvent(e)
        if e.matches(QtGui.QKeySequence.StandardKey.Undo):                     # and without "Edit" (smoothing)
            if self.path.undo_last():
                self.sel = set()
                self._anchor = None
                self._apply_path()
                self.pathEdited.emit()
            return
        if not self.edit_path:
            return super().keyPressEvent(e)
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.sel and self.path.delete(self.sel):
                self.sel = set()
                self._anchor = None
                self._apply_path()
                self.pathEdited.emit()
            return
        if e.key() == Qt.Key.Key_Escape:
            self.sel = set()
            self.update()
            return
        super().keyPressEvent(e)

    def wheelEvent(self, e):
        k = 0.88 if e.angleDelta().y() > 0 else 1.0 / 0.88
        self.dist = float(np.clip(self.dist * k, 80.0, 5000.0))
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.set_view("left")
