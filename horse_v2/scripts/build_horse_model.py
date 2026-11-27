"""HRStracker: 3D horse model for the labelling window - a mesh and the 54 points on it, where they ideally belong.

    python build_horse_model.py [--abc <horse.abc>] [--rig <horsemen_base_rig_v014.mb>] [--mayapy <mayapy.exe>]
                                [--out horse_model.npz]

The mesh is the rig body (c_body_geo from horse.abc; the same as in the horsemen_base_rig_v014 rig, standing, muzzle at +Z, X is
left, Y is up, cm). mayapy exports the mesh, the rig joints (the skin follows them), eyes and ears. The points follow
anatomical rules from the rig joints (PFERD horse 1 labels are a joint + a skin offset; the rig has different joints
and the horse has a different build: 0.83 times as tall, neck raised, head pointing forward-down rather than vertical,
so they cannot be transferred "as is"; checked by eye on images from six sides):
  legs (shoulder, elbow, carpus, fetlocks, hip, stifle, hock) - skin on the outside at the height of the rig joint
    (a ray from outside to inside); heel of the hoof - rear wall of the hoof at ground level (a ray from back to front);
    point of hock - behind and above the hock; shoulder blade - from the shoulder joint up and back, as on horse 1 (x 0.83);
  pelvis - tuber coxae and tuber ischii from horse 1's offsets from the hip joint (x 0.83): tuber coxae at the side,
    tuber ischii at the back;
  back - on the midline from above, position along the length is a fraction of the path "hip -> shoulder", as on horse 1;
  neck - at mid height of the neck (a bit higher near the head), position along the length is a fraction of the path
    "shoulder -> poll";
  head - poll right behind the ears, forehead at the same distance from the poll as on horse 1 (x head size), temple -
    between the eye and the ear, jaw angle - the rear lower corner of the cheek; cheek and chin are horse 1 labels, rotated
    so that "poll -> chin" matches the rig;
  tail - tail base and two points along the tail.
The mesh for the window is simplified by merging vertices into MESH_CELL_CM cubes (QPainter, ~25 fps when rotating).
Writes --out: v (vertices), f (triangles), names, points (54, 3) in mesh axes, cm.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402

HERE = Path(__file__).resolve().parent
MESH_CELL_CM = 4.0
MAYA_EXPORT = r'''
import maya.standalone; maya.standalone.initialize()
import maya.cmds as cmds, maya.api.OpenMaya as om, json, sys
abc, rig, out = sys.argv[1:4]
cmds.loadPlugin("AbcImport", quiet=True)
cmds.AbcImport(abc, mode="open")
cmds.currentTime(1, update=True)
sel = om.MSelectionList(); sel.add("c_body_geo"); fn = om.MFnMesh(sel.getDagPath(0))
v = [[p.x, p.y, p.z] for p in fn.getPoints(om.MSpace.kWorld)]; _, f = fn.getTriangles()
cmds.file(rig, open=True, force=True)
skin = cmds.ls(cmds.listHistory("c_body_geo"), type="skinCluster")
names = cmds.skinCluster(skin[0], q=True, influence=True) + ["l_eye_joint", "r_eye_joint", "ear_L_joint", "ear_R_joint"]
J = {j: cmds.xform(j, q=True, ws=True, t=True) for j in names if cmds.objExists(j)}
json.dump({"v": v, "f": list(f), "joints": J}, open(out, "w"))
'''


def maya_export(abc: Path, rig: Path, mayapy: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        script, out = Path(tmp) / "export.py", Path(tmp) / "model.json"
        script.write_text(MAYA_EXPORT, encoding="utf-8")
        subprocess.run([str(mayapy), str(script), str(abc), str(rig), str(out)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.loads(out.read_text(encoding="utf-8"))


def place_points(V: np.ndarray, F: np.ndarray, RJ: dict) -> dict:
    sk = json.loads((HERE / "horse1_skeleton.json").read_text(encoding="utf-8"))
    rest = {j["name"]: np.array(j["rest"], float) for j in sk["joints"]}
    MK = {k: rest[sk["markers"][k]["joint"]] + np.array(sk["markers"][k]["offset"], float) for k in hp.POINTS}
    T0, T1, T2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = T1 - T0, T2 - T0
    sc = RJ["l_upLegBack_joint1"][1] / rest["l_hip"][1]                       # rig height / horse 1 height (0.83)

    def ray(o, d):
        """First intersection of the ray o + t*d (t > 0) with the skin (Moller-Trumbore) -> point or None."""
        o, d = np.asarray(o, float), np.asarray(d, float) / np.linalg.norm(d)
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - T0
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        w = (d * q).sum(1) * inv
        t = (e2 * q).sum(1) * inv
        hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-6)
        return o + t[hit].min() * d if hit.any() else None

    def snap(p):
        return V[np.argmin(((V - p) ** 2).sum(1))]

    def side(o, sg):                                  # skin at the side at this height: ray from outside to inside
        h = ray([sg * 90.0, o[1], o[2]], [-sg, 0, 0])
        return h if h is not None else snap(o)

    def from_back(o):                                 # skin at the back: ray backwards
        h = ray(o, [0, 0, -1])
        return h if h is not None else snap(o)

    def top(z):                                       # skin on top along the midline
        return ray([0.0, 300.0, z], [0, -1, 0])

    mid = V[np.abs(V[:, 0]) < 2.0]
    out = {}
    for S, sg in (("L", 1.0), ("R", -1.0)):
        s = S.lower()

        def J(n):
            return RJ[f"{s}_{n}"]
        out[f"{S}_ShoulderJoint_21"] = side(J("shoulderFront_joint"), sg)
        out[f"{S}_ElbowJoint_22"] = side(J("legFront_joint1"), sg)
        out[f"{S}_CarpalJoint_23"] = side(0.5 * (J("ancleFrontKnee_joint") + J("ancleFront_joint")), sg)
        out[f"{S}F_FetlockJoint_24"] = side(J("footFront_joint"), sg)
        out[f"{S}_HipJoint_27"] = side(J("upLegBack_joint1"), sg)
        out[f"{S}_StifleJoint_28"] = side(J("kneeBack_joint1"), sg)
        out[f"{S}_HockJoint_30"] = side(J("ancleBack_joint"), sg)
        out[f"{S}H_FetlockJoint_31"] = side(J("footBack_joint"), sg)
        for k, ft in ((f"{S}F_Hoof_Back_72", "footFront_joint"), (f"{S}H_Hoof_Back_75", "footBack_joint")):
            # heel: rear wall of the hoof at ground level. Previously the ray went backwards from a point 4 cm in front of the fetlock; on
            # the front leg the whole hoof lies in front of the fetlock (z 57-69 with the fetlock at 53), the ray missed and the front
            # leg heel ended up on the toe of the hind hoof (z -72)
            f = J(ft)
            g = V[(sg * V[:, 0] > 0) & (V[:, 1] < 8.0) & (np.abs(V[:, 2] - f[2]) < 30.0)]
            x = float(g[:, 0].mean()) if len(g) else f[0]
            out[k] = ray([x, 4.0, f[2] - 30.0], [0, 0, 1])
        out[f"{S}_PointOfHock_29"] = from_back(J("ancleBack_joint") + [0.0, 9.0, 0.0])
        d = (MK[f"{S}_ShoulderBlade_20"] - MK[f"{S}_ShoulderJoint_21"]) * sc
        out[f"{S}_ShoulderBlade_20"] = side(J("shoulderFront_joint") + [0.0, d[1], d[2]], sg)
        for k in (f"{S}_Pelvis_1_25", f"{S}_Pelvis_2_26"):
            d = (MK[k] - rest[f"{s}_hip"]) * sc
            o = J("upLegBack_joint1") + [0.0, d[1], d[2]]
            if k.endswith("_26"):                                              # tuber ischii - at the back
                out[k] = from_back([sg * abs(MK[k][0]) * sc, o[1], 0.0])
            else:                                                              # tuber coxae - at the side
                out[k] = side(o, sg)
    # head: poll behind the ears, forehead on the brow, temple between the eye and the ear, jaw angle - rear lower corner of the cheek
    ear, eye, hj = RJ["ear_L_joint"], RJ["l_eye_joint"], RJ["head_joint"]
    s_ = mid[(mid[:, 2] > 125) & (mid[:, 2] < 145) & (mid[:, 1] > 130) & (mid[:, 1] < 150)]
    chin = s_[np.argmin(s_[:, 1])]                                             # rig chin (bottom of the head)
    v1, v2 = rest["head_end"] - rest["head"], chin - hj
    a = np.arctan2(v2[1], v2[2]) - np.arctan2(v1[1], v1[2])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    sh = np.linalg.norm(v2) / np.linalg.norm(v1)                               # rig head size / horse 1 head size
    for k in ("L_Cheek_4", "R_Cheek_4", "L_Chin_6", "R_Chin_6"):
        p = hj + sh * (Rx @ (MK[k] - rest["head"]))
        c = V[V[:, 0] * (1 if hp.SIDE[k] == "L" else -1) > 0.3]
        out[k] = c[np.argmin(((c - p) ** 2).sum(1))]
    out["C_Poll_1"] = top(ear[2] - 6.0)
    d_pf = np.linalg.norm(MK["C_Forehead_2"] - MK["C_Poll_1"]) * sh
    z = out["C_Poll_1"][2]
    while np.linalg.norm(top(z) - out["C_Poll_1"]) < d_pf and z < 160:
        z += 0.5
    out["C_Forehead_2"] = top(z)
    zj = hj[2] + 5.0
    yb = mid[(np.abs(mid[:, 2] - zj) < 4) & (mid[:, 1] > 130)][:, 1].min()     # bottom of the head under the jaw angle
    for S, sg in (("L", 1.0), ("R", -1.0)):
        m = np.array([sg, 1.0, 1.0])
        out[f"{S}_Temple_3"] = side(0.5 * (eye * m + ear * m), sg)
        out[f"{S}_Jaw_5"] = side([0.0, yb + 8.0, zj], sg)
    # neck: at mid height (a bit higher near the head); along the length - a fraction of the path "shoulder -> poll", as on horse 1
    poll = out["C_Poll_1"]
    for S, sg in (("L", 1.0), ("R", -1.0)):
        sj, a1, b1 = RJ[f"{S.lower()}_shoulderFront_joint"], MK[f"{S}_ShoulderJoint_21"], MK["C_Poll_1"]
        for k in (f"{S}_Neck_3_9", f"{S}_Neck_2_8", f"{S}_Neck_1_7"):
            z = sj[2] + (MK[k][2] - a1[2]) / (b1[2] - a1[2]) * (poll[2] - sj[2])
            sl = V[(np.abs(V[:, 2] - z) < 1.5) & (np.abs(V[:, 0]) < 3.0) & (V[:, 1] > 95)]
            lo, hi = sl[:, 1].min(), sl[:, 1].max()
            out[k] = side([0.0, lo + (0.7 if k.endswith("_7") else 0.55) * (hi - lo), z], sg)
    # back: on the midline from above; along the length - a fraction of the path "hip -> shoulder", as on horse 1
    zh1, zs1 = rest["l_hip"][2], rest["l_shoulder"][2]
    zhm, zsm = RJ["l_upLegBack_joint1"][2], RJ["l_shoulderFront_joint"][2]
    for k in ("C_Back_1_10", "C_Back_2_11", "C_Back_3_12", "C_Back_4_13", "C_Back_5_14", "C_Back_6_15"):
        out[k] = top(zhm + (MK[k][2] - zh1) * (zsm - zhm) / (zs1 - zh1))
    # tail: base - rear top of the midline; then along the tail mesh, using horse 1 offsets
    s_ = mid[(mid[:, 2] < -84) & (mid[:, 1] > 110)]
    t1 = s_[np.argmax(s_[:, 1] - 0.3 * (s_[:, 2] + 84))]
    out["C_Tail_1_16"] = t1
    tail = V[(V[:, 2] < -88) & (np.abs(V[:, 0]) < 6) & (V[:, 1] < t1[1] - 3)]
    p = t1
    for a_, b_ in (("C_Tail_1_16", "C_Tail_2_17"), ("C_Tail_2_17", "C_Tail_3_18")):
        p = p + (MK[b_] - MK[a_]) * sc
        out[b_] = tail[np.argmin(((tail - p) ** 2).sum(1))]
        p = out[b_]
    # chest: the most forward point of the midline slightly below the shoulder joints
    out["C_Chestpoint_19"] = ray([0.0, RJ["l_shoulderFront_joint"][1] - 8 * sc, 300.0], [0, 0, -1])
    miss = [k for k in hp.POINTS if out.get(k) is None]
    if miss:
        raise RuntimeError(f"points not placed: {miss}")
    return {k: np.asarray(out[k], float) for k in hp.POINTS}


def decimate(V: np.ndarray, F: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices into cubes of size cell, cm; degenerate triangles are dropped."""
    _, inv, cnt = np.unique(np.floor(V / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    Vc = np.zeros((len(cnt), 3))
    np.add.at(Vc, inv, V)
    Vc /= cnt[:, None]
    Fc = inv[F]
    ok = (Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])
    return Vc, Fc[ok]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abc", default=str(Path.home() / "Desktop" / "horse.abc"))
    ap.add_argument("--rig", default=str(Path.home() / "Downloads" / "horsemen_base_rig_v014.mb"))
    ap.add_argument("--mayapy", default=r"C:\Program Files\Autodesk\Maya2024\bin\mayapy.exe")
    ap.add_argument("--out", default=str(HERE / "horse_model.npz"))
    args = ap.parse_args()
    d = maya_export(Path(args.abc), Path(args.rig), Path(args.mayapy))
    V, F = np.array(d["v"], float), np.array(d["f"], int).reshape(-1, 3)
    RJ = {k: np.array(v, float) for k, v in d["joints"].items()}
    P = place_points(V, F, RJ)
    Vl, Fl = decimate(V, F, MESH_CELL_CM)
    np.savez_compressed(args.out, v=Vl.astype(np.float32), f=Fl.astype(np.int32), names=np.array(hp.POINTS),
                        points=np.array([P[k] for k in hp.POINTS], np.float32))
    print(f"{args.out}: {len(Vl)} vertices, {len(Fl)} triangles, {len(P)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
