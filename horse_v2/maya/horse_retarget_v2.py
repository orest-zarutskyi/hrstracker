"""
HRStracker — transfers horse skeleton animation (a solver .ma scene) onto rig controls in Maya.

Usage (Script Editor, Python tab):
    import sys
    sys.path.append(r"<horse_v2 folder>\\maya")
    import horse_retarget_v2
    horse_retarget_v2.show()

Headless (Script Editor or mayapy):
    horse_retarget_v2.retarget(mocap_ns="hmc", rig_ns="", legs="both")

What it does:
  1. loads the mocap skeleton (*_horse_2d.ma / *_horse_3d.ma) into the scene with the rig, under a namespace (hmc:
     by default), and sets the scene frame rate to the mocap's;
  2. places the mocap skeleton on the rig: scale from leg height (shoulder and hip joints), mocap pelvis above the
     rig pelvis;
  3. frame 0 is the mocap rest pose and the rig rest pose (controls at zero): offsets are computed from this pair,
     so the rig and mocap bone axes can be anything. "Rest pose from rig" (on by default): first the mocap bones at
     frame 0 are rotated to point where the rig bones point in its rest pose (long leg bones; the rest_match table),
     so in the animation a rig bone points where the mocap bone does, instead of "rig rest pose + motion" (the rig's
     hind legs are set back in its rest pose). Head is poll -> chin (the rig's chin is the point RIG_CHIN), so that
     the rig's muzzle points along the mocap head bone. Pastern and neck are excluded: mocap and rig define them by
     different points (the mocap pastern end is the rear hoof marker, the head ID_1 is a guess); on the first run
     in Maya the 31-52° rotation on the pastern and 24-39° on the neck was a difference of points, not a pose;
  4. each control in the table repeats the world rotation of its mocap bone: "world" is orientation (leg bones
     since 1.30 aim at the next mocap joint, twist around the bone follows the pelvis heading),
     "line" is the back (since 1.15): the control looks along its segment of the mocap back line (pelvis -> spine_1 ->
     spine_2 -> spine_3), the segment is chosen by the fraction of the rig back length (spine_line in the preset).
     Before: spine1 <- spine_1, spine2..4 <- spine_2 (bone rotation): in a grazing horse the mocap back arches (rump
     up, front down; the pelvis -> withers line barely tilts, -0.7°), but on rig segments of different length the
     same arch gave a forward tilt of -5.8°: rig withers at 84% of rest height vs 92% in the mocap, rig front legs
     87/81% of length vs 94/90% in the mocap (IK feet at the mocap points). With the line: withers 92%, tilt -0.3°,
     legs 94/88/96/90% - like the mocap,
     "parent" is orientation and position from the rest pose (pelvis), "follow" is rotation like "world", and the
     position is the motion of the mocap joint relative to the neck base (mocap "base" / rig "rig_base") scaled by
     the rig / mocap neck length (head, since 1.14; muzzle along the bone - the RIG_CHIN fit). In this rig the neck
     is a spline behind the head control (head_control.ikFk is locked to IK, the neck FK controls do not move the
     joints), so the head position is the neck bend. In the rest pose the rig's head pivot is 47 cm from the mocap
     head joint and the necks differ in length, so offsets cannot be carried over as is: 1.12 (head exactly at the
     mocap joint) pushed into the neck; 1.13 (offset in head axes) made the head swing on an arc when nodding and
     pull the neck (neck -> head joint +5 cm median, up to 12); an offset in body axes compressed it (-4 cm, up to
     -14), "ik" is the IK foot (fetlock position + pastern rotation),
     "pole" is the IK knee (a point at the joint, offset in body axes), "point" is position only, "driven" is a
     control that does not rotate bones directly (in this rig heelFront: the carpus of the front leg is split
     between two joints by 0.5): its angles are computed from a probe "rotated by 10° - how much the bone rotated"
     and refined against the rig; such controls are keyed first - bToeFront sits under heelFront;
  5. baking keys onto controls, removing constraints, Euler filter (except driven). "Constraints only" (on by
     default, user decision of 15.10): constraints stay live, no baking - bake yourself (Edit → Keys → Bake
     Simulation), then delete the *_hrt_* constraints. There are no keys at all in this mode: driven (heelFront,
     FK metacarpus) cannot be made a constraint - it is skipped (1.4; in 1.3 it was keyed - user: "why are you
     baking"). Legs are IK by default (in FK the rig's metacarpus and shank diverge from the mocap by 17-30°);
  6. IK/FK switches: values are in the preset (from the rig analysis: 0 is FK, 1 is IK), the rig check in Maya
     compares them (rotate an FK control - does the rig bone move) and writes mismatches to the report;
  7. report: for each bone, how much the rig bone rotation differs from the mocap (°) over 24 frames, for IK feet
     the distance (cm). The report is in the window and in the file <mocap scene>_retarget_report.txt.
  8. (1.9) video camera: the mocap scene has video_cam (where the video was shot from; written by HRStracker); on
     transfer it travels with the mocap (alignment group + shift to the origin). "Look through video camera" gives
     the view as in the video; "Playblast + video" is a playblast through it, joined with the source video frame
     by frame (side by side, overlay or both; scripts\\compose_playblast.py in the dlc_env environment).

The default preset (mocap bone -> rig control) is for horsemen_base_rig_v014.mb (built from an analysis of the rig
file: control hierarchy, constraints, switches). Not verified in Maya: the rig check in the window ("Check rig")
shows which rows do not move their bones.

Versions: Maya 2024.2+ (PySide2) and 2025+ (PySide6) - through the shim below.
"""
from __future__ import annotations

import importlib
import json
import logging
import math
import os
import re
import sys

from maya import cmds
from maya.api import OpenMaya as om

log = logging.getLogger(__name__)

TOOL = "horse_retarget_v2"
WINDOW_NAME = "HorseRetargetV2Window"
VERSION = "v2-1.32"
# 1.28: head is halfway between the "follow" point (neck of its own length) and the real mocap head. The rig neck from
# the body is shorter than the mocap's, so the head lagged by 18-23 cm (rig proportions, not a transfer error); 0.5 -
# gap 9-11.5 cm, neck longer than in rest: median x1.07-1.19, max x1.43 (six PFERD recordings). 0 - as in 1.27, 1 -
# exactly at the head, neck up to x1.64.
HEAD_REACH = 0.5
CON_TAG = "_hrt_"            # in the names of the constraints this tool creates (that is how they are removed)
# "Hoof flat on the ground" (user decision 15.10; off by default since 1.6 - user: it became jittery; the real cause of
# bent hooves was found then - see match_rest): the IK foot rotation is a blend of "flat to the floor along the
# horse heading" and the mocap pastern rotation; the mocap weight grows with the mocap hoof height above the floor
# (cm, up to scale). The mocap pastern is the least accurate joint (error 10-16°, range halved), so on the ground
# the hoof bent because of it.
HOOF_STANCE_CM = 4.0         # hoof below this - standing: foot flat
HOOF_SWING_CM = 12.0         # above this - in swing: tilt from the mocap
# 1.7: in swing only the forward-backward pastern tilt is taken (around the body's transverse axis), without twist and
# sideways roll - the mocap pastern from one camera does not show them, and they made the hooves "go back and forth"
# (user, 16.10).
# IK knee (1.7): the point is not at the mocap knee but at the middle of the mocap "leg start - fetlock" line + an
# offset in pelvis axes (as in the rig rest pose, no closer than POLE_MIN_CM to the leg line): from one camera the
# mocap knee wanders sideways, and a point near it jumped to the other side of the leg - the leg turned around
# (user, 16.10).
POLE_MIN_CM = 30.0
# 1.18 (02.11, grazing 239034, "legs bent, hoof not on the floor at full contact"): (a) the IK foot followed the mocap
# fetlock with a constant rest offset, but the mocap fetlock in stance is higher than the rig's - the front right hoof
# hung 7 cm (the mocap itself 4 cm). Now in stance (same weight as the "flat" hoof: mocap hoof below HOOF_STANCE_CM)
# the foot height is on the floor, like the rig in rest pose; in swing it follows the mocap fetlock. (b) In stance the
# rig carpus bent to 150° (mocap 176°, rig rest 180°): the front leg IK passes the leg shortening to the carpus. The
# rig has a carpus lock (<side>_legFront_control.kneeLock) - enabled in stance with the same weight, off in swing
# (the carpus bends). Measured: carpus in stance 150 -> 173° (left front), 153 -> 166° (right front).
# 1.19 (02.11, 239034, frames 420-600: right front raised, "leg bent"): in swing the lock was off, but the mocap keeps
# the carpus straight (171°) and raises the leg with the elbow (103°) - the rig IK passed the shortening to the carpus
# (104-124°) and the pastern. Now the lock also follows the mocap carpus: off below CARPUS_FREE_DEG, on from
# CARPUS_LOCK_DEG (smooth in between), in stance on, as in 1.18. Measured, frames 440-620: right front carpus
# 104 -> 165° (mocap 171°), left front in stance 170° (173°). At 420 (mocap 161°, leg high) the lock is off: with it
# the rig hoof fell 16 cm short of the target.
# In swing the lock applies only to a short mocap leg ("shoulder - fetlock" shorter than LOCK_SHORT_FULL of the rest
# length, from LOCK_SHORT_NONE - none): on the trot (PFERD) at the end of swing the leg is stretched forward, the
# carpus is straight - the lock kept the rig foot from reaching (6 frames of the right front falling short by 15-23 cm).
# 1.21 (02.11, 239034): long stance - by the stance mark of the mocap scene (track_<hoof>.contact, no shorter than
# HOLD_FRAMES frames) - is stance at any mocap hoof height: right front 440-680 stands in the video, the solver keeps
# its leg straight, but from one camera the hoof is 10 cm above the floor - by height that was swing (FK, hoof in the
# air). In such a stance - IK, hoof on the floor; edges - smooth, HOLD_RAMP frames.
HOLD_FRAMES = 30
HOLD_RAMP = 6
# 1.22 (02.11, PFERD trot): the leg switch in "mix" followed the mocap hoof height - in stance the hoof trembles around
# HOOF_STANCE_CM, the switch flickered 11-29 times per clip, the hoof "shot" FK <-> IK. Now it follows the stance of the
# mocap scene (track_*.contact, solver stances), edges - SWITCH_RAMP frames; no marks - by height, as before.
SWITCH_RAMP = 2
# A gap in stance (up to GAP_FRAMES frames) where the mocap hoof did not move (less than GAP_MOVE_CM) is not swing:
# point noise in the video. 239034, left front 319-322: the stance broke, the hoof is in place (0.4 cm), the leg went FK - "opened".
GAP_FRAMES = 12
GAP_MOVE_CM = 3.0
SWITCH_MIN = 6               # a shorter stance - the switch is not touched (239034: right hind stances of 4 frames per stride - IK flashes)
CARPUS_FREE_DEG = 160.0
CARPUS_LOCK_DEG = 170.0
LOCK_SHORT_FULL = 0.90
LOCK_SHORT_NONE = 0.95
KNEE_LOCK = "kneeLock"
TOOL_NODES = ["decomposeMatrix", "remapValue", "reverse", "multiplyDivide", "blendColors", "distanceBetween",
              "condition"]   # *_hrt_* nodes without DAG
# v2 (21.10, from animator feedback): the heading of the "flat" hoof in stance - from the track_<hoof> locator of the
# mocap scene (pelvis heading at the moment of planting, held for the whole stance); no locator (old scene) - the pelvis
# heading, as in 1.7.
# Baking "by stride phase": all controls of one leg have keys on the same frames - planting, last stance frame, top of
# swing (from the hoof locators) + frames where the spline through the keys departs from the baked curve by more than
# the tolerance. Body (pelvis, back, neck, head, tail) - by the plantings of all legs + tolerance.
PHASE_TOL = 3.0              # tolerance, ° for rotations and cm for positions (1 - a key every ~2 frames, 3 - every ~3.5)
# IK foot in stance: key tangents are flat - between planting and lift-off the foot stands still (does not slide along the spline)
PHASE_MAX_ROUNDS = 40
# 1.16, "body without a permanent squat": from one camera the skeleton of horse 1 on a horse of a different build always
# bends the legs a little at the shoulder, elbow and knee - the network points require it, not the leg length (length
# fit in the solver, 01.11: legs shorter by 8-20% - the fraction of length in stance is the same 92-94%). Grazing 239034:
# legs in stance 88-96% of length, rig withers at 92% of rest height - the rig sits. The rig body (pelvis control) is
# raised so that a stance leg is at BODY_LIFT_TARGET of its length: per frame - the median over stance legs, the mean
# over BODY_LIFT_WINDOW_S - only the slow "mean posture" goes away, the stride, trot hops and lowering while grazing
# stay. No leg (even in swing) is longer than BODY_LIFT_MAX in any frame (the limit is a running minimum + the same
# mean): otherwise IK cannot reach. Feet are on the mocap hooves. Measured 01.11 (mayapy, no baking), without lift -> with lift:
#   239034 (grazing): stance legs LF/RF/LH/RH 92/96/96/90 -> 96/97/97/91 %, withers 93 -> 96 %, lift median 2.0 cm,
#     max 4.4; foot-control gap p99: LF 5.2 (same as before), RF 0.2 -> 2.2 cm; feet below rest - as before.
#     Without the limit over all legs it was 98/99/100/94 %, withers 98 %, but LF did not reach by 11 cm.
#   PFERD ID_1 0007 (trot): lift 0 - all as without it.
BODY_LIFT_TARGET = 0.98
BODY_LIFT_MAX = 0.995
BODY_LIFT_WINDOW_S = 2.5
BODY_LIFT_STANCE_CM = 5.0    # hoof no higher than the lowest by this much (mocap cm, up to scale) - leg in stance
BODY_LIFT_LEGS = (("l_shoulder", "l_fetlock_front", "l_hoof_front"), ("r_shoulder", "r_fetlock_front", "r_hoof_front"),
                  ("l_hip", "l_fetlock_back", "l_hoof_back"), ("r_hip", "r_fetlock_back", "r_hoof_back"))
BAKE_MODES = ("cons", "every", "phases")
BAKE_TEXT = {"cons": "constraints only (no keys)", "every": "bake: every frame", "phases": "bake: by stride phase"}
FRONT_JOINTS = ("scapula", "shoulder", "elbow", "carpus", "fetlock_front", "hoof_front")
BACK_JOINTS = ("hip", "stifle", "hock", "fetlock_back", "hoof_back")
KNEE_CHAIN = {"carpus": ("elbow", "fetlock_front"), "stifle": ("hip", "fetlock_back")}   # knee -> (start, end)

MODES = ("world", "line", "parent", "follow", "ik", "pole", "point", "driven", "off")
MODE_TEXT = {"world": "rotation", "line": "along back line", "parent": "rotation + position", "follow": "rotation + position from neck base",
             "ik": "IK foot", "pole": "IK knee",
             "point": "position", "driven": "rotation (via multiplier)", "off": "off"}
# 1.20 "mix" (02.11, 239034, right front 440-680 raised: "bone straight, leg crooked"): the rig IK in swing repeats the
# mocap badly - the chain decides itself where to bend: carpus 104° (mocap 171°), and with the carpus lock - the pastern
# 105° (rig rest 137°, mocap 177°), the hoof lands. FK in swing is bone to bone: forearm 0°, pastern as in rest
# (128-134°), hoof at mocap height. So: both sets are baked, the leg switch follows the stance weight (mocap hoof
# HOOF_STANCE_CM -> HOOF_SWING_CM): in stance IK (hoof on the floor, in place), in swing FK.
LEGS = ("mix", "fk", "ik", "both")
LEGS_TEXT = {"mix": "IK in stance, FK in swing (leg switches follow the hoof)",
             "fk": "FK (leg switches -> FK)", "ik": "IK (leg switches -> IK)",
             "both": "FK and IK (both sets, FK on)"}
QA_FRAMES = 24
PROBE_DEG = 10.0
PROBE_CM = 10.0
MOVE_DEG = 1.0               # a bone "moves" if it rotated by more than this
MOVE_CM = 0.5
DRIVEN_ITER = 8              # at most this many Newton steps for the angles of a "driven" control per frame
DRIVEN_TOL_DEG = 0.3         # ... while the residual is above this


# ---------------------------------------------------------------------------------------------- preset ---

def _side_rows(s: str) -> list:
    """Leg rows of one side (s = 'l' or 'r') for horsemen_base_rig_v014."""
    return [
        # FK front leg: humerus, forearm, metacarpus (via heel), pastern
        {"mocap": f"{s}_shoulder", "control": f"{s}_upLegFront", "mode": "world", "ref": f"{s}_shoulderFront_joint", "group": "fk"},
        {"mocap": f"{s}_elbow", "control": f"{s}_legFront", "mode": "world", "ref": f"{s}_legFront_joint1", "group": "fk"},
        # heelFront rotates the two FK carpus joints by 0.5 each - check against them (the rig's FK joints)
        {"mocap": f"{s}_carpus", "control": f"{s}_heelFront", "mode": "driven", "ref": f"{s}_fk_footFront_joint",
         "ref_parent": f"{s}_fk_legFront_joint", "group": "fk"},
        {"mocap": f"{s}_fetlock_front", "control": f"{s}_bToeFront", "mode": "world", "ref": f"{s}_footFront_joint", "group": "fk"},
        # FK hind leg: thigh, shank, metatarsus (heelBack), pastern
        {"mocap": f"{s}_hip", "control": f"{s}_upLegBack", "mode": "world", "ref": f"{s}_upLegBack_joint1", "group": "fk"},
        {"mocap": f"{s}_stifle", "control": f"{s}_legBack", "mode": "world", "ref": f"{s}_legBack_joint1", "group": "fk"},
        {"mocap": f"{s}_hock", "control": f"{s}_heelBack", "mode": "world", "ref": f"{s}_ancleBack_joint", "group": "fk"},
        {"mocap": f"{s}_fetlock_back", "control": f"{s}_bToeBack", "mode": "world", "ref": f"{s}_footBack_joint", "group": "fk"},
        # scapula: the shoulder control moves the leg base (IK chain root and shoulder rotation); off. 1.19 probe (02.11,
        # 239034): shifting the control after the mocap shoulder from the withers (like the "follow" head) - on the raised
        # right front the carpus 104 -> 124°, but left front in stance 170 -> 150°; the mocap carpus lock (CARPUS_LOCK_DEG) without the scapula - right front 165° (mocap 171°), left front 170°
        {"mocap": f"{s}_scapula", "control": f"{s}_shoulderFront", "mode": "off", "ref": f"{s}_shoulderFront_joint", "group": "body"},
        # IK: the rig foot rotates around the fetlock joint - it is placed by the mocap fetlock joint (position as in the
        # mocap, without the rig rest offset: the rig's hind legs in rest are set back by ~24 cm and would not reach in
        # push-off), rotation as the mocap pastern. The IK knee is a point at the middle joint of the mocap IK chain (rig front leg:
        # elbow -> carpus -> fetlock, knee = carpus; hind: stifle), offset in body axes.
        {"mocap": f"{s}_fetlock_front", "control": f"{s}_footFront", "mode": "ik", "ref": f"{s}_footFront_joint", "group": "ik"},
        {"mocap": f"{s}_carpus", "control": f"{s}_kneeFront", "mode": "pole", "ref": f"{s}_legFront_joint1", "group": "ik"},
        {"mocap": f"{s}_fetlock_back", "control": f"{s}_footBack", "mode": "ik", "ref": f"{s}_footBack_joint", "group": "ik"},
        {"mocap": f"{s}_stifle", "control": f"{s}_kneeBack", "mode": "pole", "ref": f"{s}_legBack_joint1", "group": "ik"},
    ]


# head: the mocap bone head -> head_end is poll -> chin (head_end between the Chin_6 markers), in horse 1's rest pose
# it hangs vertically; the rig has no "poll -> chin" bone (head_jointEnd points up, to the ears), the head in rest looks
# forward-down. Without the fit the rig head went "rig rest + mocap rotation" and looked past the mocap bone by ~50°
# (1.9, 1.11 - user 01.11: "wrong direction"). The rig chin is the lowest point of the c_body_geo head on the
# midline (0, 141.4, 136.4 in world) in head_joint axes, cm.
RIG_CHIN = [0.0, -31.23, 37.0]


def _rest_match_rows() -> list:
    """Rest pose from the rig: [mocap bone, its end, rig bone, its end ('' - first child joint; [x, y, z] -
    a point in the rig bone's axes, cm)], top to bottom. The rig bones are the ones the skin follows (rig file analysis).
    Legs: only bones whose ends are the same joints in the mocap and the rig: humerus, forearm, metacarpus,
    thigh, shank, metatarsus. Head: poll -> chin (RIG_CHIN)."""
    rows = [["head", "head_end", "head_joint", RIG_CHIN]]
    for s in ("l", "r"):
        rows += [[f"{s}_shoulder", f"{s}_elbow", f"{s}_shoulderFront_joint", f"{s}_legFront_joint1"],
                 [f"{s}_elbow", f"{s}_carpus", f"{s}_legFront_joint1", f"{s}_ancleFrontKnee_joint"],
                 [f"{s}_carpus", f"{s}_fetlock_front", f"{s}_ancleFrontKnee_joint", f"{s}_footFront_joint"],
                 [f"{s}_hip", f"{s}_stifle", f"{s}_upLegBack_joint1", f"{s}_legBack_joint1"],
                 [f"{s}_stifle", f"{s}_hock", f"{s}_legBack_joint1", f"{s}_ancleBack_joint"],
                 [f"{s}_hock", f"{s}_fetlock_back", f"{s}_ancleBack_joint", f"{s}_footBack_joint"]]
    return rows


def reset_mocap_rest(mocap_ns: str, root: str, t0: float) -> int:
    """Mocap frame t0 is the solver rest pose again (rotations 0, as the .ma export writes it): if the rest pose was already
    edited by a previous transfer, the edit does not accumulate. -> how many joints were reset."""
    joints = [root] + (cmds.listRelatives(root, allDescendents=True, type="joint", fullPath=True) or [])
    k = 0
    for j in joints:
        hit = False
        for ax in "xyz":
            plug = f"{j}.r{ax}"
            if _time_curves(plug) and abs(cmds.getAttr(plug, time=t0)) > 1e-9:
                cmds.setKeyframe(j, attribute="r" + ax, t=t0, value=0.0)
                hit = True
        k += hit
    return k


def default_preset() -> dict:
    rows = [
        {"mocap": "pelvis", "control": "pelvis", "mode": "parent", "ref": "spine_joint1", "group": "body", "lift": True},
        # hip - the FK pelvis control under spine1: holds the pelvis while the back bends
        {"mocap": "pelvis", "control": "hip", "mode": "world", "ref": "", "group": "body"},
        {"mocap": "spine_1", "control": "spine1", "mode": "line", "ref": "", "group": "body"},
        {"mocap": "spine_2", "control": "spine2", "mode": "line", "ref": "", "group": "body"},
        {"mocap": "spine_2", "control": "spine3", "mode": "line", "ref": "", "group": "body"},
        {"mocap": "spine_3", "control": "spine4", "mode": "line", "ref": "spine_joint9", "group": "body"},
        # neck: the rig has 3 segments (neckBase -> neck_joint1, neck1 -> neck_joint2, neck2 -> neck_joint3), the mocap also 3
        {"mocap": "neck_1", "control": "neckBase", "mode": "line", "ref": "neck_joint1", "group": "body"},
        {"mocap": "neck_2", "control": "neck1", "mode": "line", "ref": "neck_joint2", "group": "body"},
        {"mocap": "neck_3", "control": "neck2", "mode": "line", "ref": "neck_joint3", "group": "body"},
        {"mocap": "head", "control": "head", "mode": "follow", "ref": "head_joint", "group": "body",
         "base": "neck_1", "rig_base": "neck_joint1", "absolute": True},
        {"mocap": "tail_1", "control": "tail_curveFK_01", "mode": "world", "ref": "", "group": "body"},
        {"mocap": "tail_2", "control": "tail_curveFK_02", "mode": "world", "ref": "", "group": "body"},
        {"mocap": "tail_2", "control": "tail_curveFK_03", "mode": "world", "ref": "", "group": "body"},
    ]
    rows += _side_rows("l") + _side_rows("r")
    # switches: fk/ik - values from the rig analysis (set driven key curves: FK weight = 1 at 0); probe - a check
    # in Maya (rotate an FK control - does the bone move), a mismatch with the preset goes to the report.
    # spine_control.spine (FK:IK:Both) only switches control visibility - not touched.
    switches = [{"attr": "head_control.ikFk", "fk": 0, "ik": 1, "probe": ["neck1", "neck_joint3"], "group": "body"}]
    for s in ("l", "r"):
        switches += [
            {"attr": f"{s}_legFront_control.fkIk", "fk": 0, "ik": 1, "probe": [f"{s}_upLegFront", f"{s}_legFront_joint1"],
             "group": "legs"},
            {"attr": f"{s}_legBack_control.fkIk", "fk": 0, "ik": 1, "probe": [f"{s}_upLegBack", f"{s}_legBack_joint1"],
             "group": "legs"},
        ]
    return {
        "format": "horse-retarget-preset", "version": 1, "rig": "horsemen_base_rig_v014",
        "rows": rows, "switches": switches,
        # scale: height of the rig / mocap shoulder and hip joints (in rest pose, from the floor)
        "scale_refs": {"rig": ["l_shoulderFront_joint", "r_shoulderFront_joint", "l_upLegBack_joint1", "r_upLegBack_joint1"],
                       "mocap": ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]},
        "root_ref": ["l_upLegBack_joint1", "r_upLegBack_joint1"],   # mocap pelvis (middle of the thighs) - above the middle of these bones
        "mocap_root": "pelvis",
        "rest_match": _rest_match_rows(),
        # "line": the mocap back line and the rig back joints (for the length fractions of the spine1..4 controls)
        # 1.17: the neck is also by line, but along the mocap direction as is (absolute): the rig neck in rest is raised by 59°,
        # the mocap's by 26°, and "from rest" the middle points of the rig neck curve (carried by neck1, neck2) stayed raised
        "neck_line": {"mocap": ["neck_1", "neck_2", "neck_3", "head"],
                      "rig": ["neck_joint1", "neck_joint2", "neck_joint3", "head_joint"],
                      "controls": ["neckBase", "neck1", "neck2"], "absolute": True, "up": "pelvis"},
        "spine_line": {"mocap": ["pelvis", "spine_1", "spine_2", "spine_3"],
                       "rig": [f"spine_joint{i}" for i in range(1, 10)],
                       "controls": ["spine1", "spine2", "spine3", "spine4"]},
    }


def load_preset(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)
    if p.get("format") != "horse-retarget-preset":
        raise ValueError(f"not a transfer preset: {path}")
    return p


def save_preset(preset: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(preset, f, ensure_ascii=False, indent=1)


def mirror_rows(rows: list) -> list:
    """Rows l_ are copied to r_ (the right rows are replaced)."""
    left = [r for r in rows if r["mocap"].startswith("l_") or r["control"].startswith("l_")]
    keep = [r for r in rows if not (r["mocap"].startswith("r_") or r["control"].startswith("r_"))]

    def sw(v: str) -> str:
        return re.sub(r"(^|[|:])l_", r"\1r_", v) if v else v
    right = [{k: (sw(v) if isinstance(v, str) else v) for k, v in r.items()} for r in left]
    return keep + right


# ------------------------------------------------------------------------------------------- utilities ---

def _n(ns: str, name: str) -> str:
    """Name with a namespace (ns without a colon; '' - root)."""
    return f"{ns}:{name}" if ns else name


def _long(node: str) -> str | None:
    found = cmds.ls(node, long=True) or []
    if len(found) > 1:
        raise RuntimeError(f'name "{node}" is not unique in the scene: {found[:3]}')
    return found[0] if found else None


def _wmatrix(node: str, time=None) -> om.MMatrix:
    if time is None:
        return om.MMatrix(cmds.xform(node, q=True, ws=True, matrix=True))
    return om.MMatrix(cmds.getAttr(node + ".worldMatrix[0]", time=time))


def _rot(m: om.MMatrix) -> om.MMatrix:
    """Rotation only (without scale and translation) as a matrix. In Maya points are rows: p_world = p · M,
    so "first A, then B" is A * B."""
    return om.MTransformationMatrix(m).rotation(asQuaternion=True).asMatrix()


def _delta(r0: om.MMatrix, r: om.MMatrix) -> om.MMatrix:
    """Rotation in world axes that takes r0 to r: r = r0 · D."""
    return r0.inverse() * r


def _quat(m: om.MMatrix) -> om.MQuaternion:
    return om.MTransformationMatrix(m).rotation(asQuaternion=True)


def _pos(m: om.MMatrix) -> om.MVector:
    return om.MVector(m[12], m[13], m[14])


def _angle_deg(m: om.MMatrix) -> float:
    """Rotation angle (°) of a rotation matrix."""
    q = _quat(m)
    w = max(-1.0, min(1.0, abs(q.w)))
    return math.degrees(2.0 * math.acos(w))


def _rotvec(m: om.MMatrix) -> list:
    """Rotation matrix -> rotation vector (radians; the sign follows the Maya convention, the same everywhere in the file)."""
    q = _quat(m)
    if q.w < 0:
        q = om.MQuaternion(-q.x, -q.y, -q.z, -q.w)
    s = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    if s < 1e-12:
        return [0.0, 0.0, 0.0]
    a = 2.0 * math.atan2(s, q.w)
    return [q.x / s * a, q.y / s * a, q.z / s * a]


TIME_CURVES = ("animCurveTL", "animCurveTA", "animCurveTU")


def _time_curves(plug: str) -> list:
    """Plain keys (time curves without an input) on a channel; set driven key is not included."""
    out = []
    for c in cmds.listConnections(plug, s=True, d=False, skipConversionNodes=True) or []:
        if cmds.nodeType(c) in TIME_CURVES and not cmds.listConnections(c + ".input", s=True, d=False):
            out.append(c)
    return out


def _free_axes(node: str, kind: str) -> list:
    """t/r axes that can be keyed: not locked, keyable, nothing on the input except plain keys."""
    out = []
    for ax in "xyz":
        plug = f"{node}.{kind}{ax}"
        if cmds.getAttr(plug, lock=True) or not cmds.getAttr(plug, keyable=True):
            continue
        src = cmds.listConnections(plug, s=True, d=False, skipConversionNodes=True) or []
        if len(src) != len(_time_curves(plug)):
            continue
        out.append(ax)
    return out


def _mat_inverse3(m: list) -> list | None:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-6:
        return None
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


class _DGMode:
    """During checks and baking - graph evaluation without the parallel engine: values read
    right after setAttr are then guaranteed fresh."""

    def __enter__(self):
        self.mode = None
        try:
            self.mode = (cmds.evaluationManager(q=True, mode=True) or [None])[0]
            if self.mode and self.mode != "off":
                cmds.evaluationManager(mode="off")
        except (RuntimeError, TypeError) as e:
            log.debug("evaluationManager: %s", e)
        return self

    def __exit__(self, *exc):
        if self.mode and self.mode != "off":
            cmds.evaluationManager(mode=self.mode)
        return False


class _NoAutoKey:
    """Auto key is off during the work (the checks rotate controls via setAttr)."""

    def __enter__(self):
        self.state = cmds.autoKeyframe(q=True, state=True)
        if self.state:
            cmds.autoKeyframe(state=False)
        return self

    def __exit__(self, *exc):
        if self.state:
            cmds.autoKeyframe(state=True)
        return False


class _Undo:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        cmds.undoInfo(openChunk=True, chunkName=self.name)

    def __exit__(self, *exc):
        cmds.undoInfo(closeChunk=True)
        return False


# ------------------------------------------------------------------------------------------- mocap ---

def read_ma_info(path: str) -> dict:
    """Frame rate and range from the solver .ma header (without loading)."""
    unit, rng = None, None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            m = re.search(r"currentUnit .*-t (\S+?);", line)
            if m:
                unit = m.group(1)
            m = re.search(r"playbackOptions -min (\S+) -max (\S+)", line)
            if m:
                rng = (float(m.group(1)), float(m.group(2)))
            if i > 400 and unit and rng:
                break
    return {"time_unit": unit, "range": rng}


def import_mocap(path: str, ns: str = "hmc") -> str:
    """Load the mocap skeleton into the current scene. The scene gets the mocap frame rate. -> namespace."""
    info = read_ma_info(path)
    if info["time_unit"] and cmds.currentUnit(q=True, time=True) != info["time_unit"]:
        log.warning("scene frame rate %s -> %s (as in the mocap)", cmds.currentUnit(q=True, time=True), info["time_unit"])
        cmds.currentUnit(time=info["time_unit"])
    base, k = ns, 1
    while cmds.namespace(exists=ns):
        k += 1
        ns = f"{base}{k}"
    cmds.file(path, i=True, type="mayaAscii", namespace=ns, mergeNamespacesOnClash=False,
              ignoreVersion=True, preserveReferences=True)
    if info["range"]:
        a, b = info["range"]
        cmds.playbackOptions(min=a, max=b, animationStartTime=a, animationEndTime=b)
    log.info("mocap loaded: %s -> %s:", path, ns)
    return ns


def find_mocap_namespaces() -> list:
    out = []
    for j in cmds.ls("*:l_hoof_front", "l_hoof_front", type="joint") or []:
        out.append(j.rsplit(":", 1)[0] if ":" in j else "")
    return sorted(set(out))


def find_rig_namespaces(preset: dict) -> list:
    probe = preset["rows"][0]["control"]
    out = []
    for c in cmds.ls(f"*:{probe}", probe, f"*:*:{probe}", type="transform") or []:
        if cmds.nodeType(c) == "joint":
            continue
        out.append(c.rsplit(":", 1)[0] if ":" in c else "")
    return sorted(set(out))


def mocap_range(mocap_ns: str, root: str = "pelvis") -> tuple:
    curves = cmds.listConnections(_n(mocap_ns, root), s=True, d=False, type="animCurve") or []
    times = []
    for c in curves:
        times += cmds.keyframe(c, q=True, timeChange=True) or []
    if not times:
        raise RuntimeError("the mocap skeleton has no keys")
    return int(round(min(times))), int(round(max(times)))


# ---------------------------------------------------------------------------------------------- rig ---

def _clear_leg_keys(preset: dict, rig_ns: str) -> int:
    """Remove keys of the previous transfer from the leg switches and the carpus lock. Otherwise an attribute with keys was considered busy
    and skipped: on a transfer into the same scene FK/IK and the lock stayed from the previous mocap (02.11, 239034: right front FK on
    440-580 instead of IK, joints 16-18 cm from the clean rig). -> how many curves were removed."""
    plugs = [_n(rig_ns, sw["attr"]) for sw in preset.get("switches", []) if sw.get("group", "legs") == "legs"]
    plugs += [_n(rig_ns, f"{s}_legFront_control.{KNEE_LOCK}") for s in ("l", "r")]
    n = 0
    for plug in plugs:
        if not cmds.objExists(plug):
            continue
        for c in _time_curves(plug):
            cmds.delete(c)
            n += 1
    for s in ("l", "r"):                                       # keys of the IK -> FK pose transfer (FK hoof, fToe*)
        for k in ("Front", "Back"):
            for a in "xyz":
                plug = _n(rig_ns, f"{s}_fToe{k}.r{a}")
                if not cmds.objExists(plug):
                    continue
                for c in _time_curves(plug):
                    cmds.delete(c)
                    n += 1
                if cmds.getAttr(plug, settable=True):
                    cmds.setAttr(plug, 0.0)
    return n


def _reset_controls(controls: list) -> None:
    """Controls - to default values (rig rest pose). Keys on t/r are removed."""
    for c in controls:
        for kind in ("t", "r"):
            for ax in "xyz":
                plug = f"{c}.{kind}{ax}"
                if cmds.getAttr(plug, lock=True):
                    continue
                curves = _time_curves(plug)
                if curves:
                    try:
                        cmds.delete(curves)
                    except RuntimeError as e:                 # e.g. keys from a reference
                        log.warning("keys of %s not deleted: %s", plug, e)
                if not (cmds.listConnections(plug, s=True, d=False) or []):
                    try:
                        dv = cmds.attributeQuery(f"{kind}{ax}", node=c, listDefault=True)[0]
                        cmds.setAttr(plug, dv)
                    except RuntimeError as e:
                        log.debug("reset %s: %s", plug, e)


def _moves(ctrl: str, joint: str, kind: str = "r") -> tuple:
    """Rotate (or move) a control along the first free axis and see whether the bone moved.
    -> (bone rotation °, bone shift cm, axis) - the control is returned."""
    axes = _free_axes(ctrl, kind)
    if not axes:
        return 0.0, 0.0, None
    best = (0.0, 0.0, None)
    for ax in axes:
        plug = f"{ctrl}.{kind}{ax}"
        v0 = cmds.getAttr(plug)
        m0 = _wmatrix(joint)
        cmds.setAttr(plug, v0 + (PROBE_DEG if kind == "r" else PROBE_CM))
        m1 = _wmatrix(joint)
        cmds.setAttr(plug, v0)
        dr = _angle_deg(_delta(_rot(m0), _rot(m1)))
        dp = (_pos(m1) - _pos(m0)).length()
        if dr + dp > best[0] + best[1]:
            best = (dr, dp, ax)
    return best


def detect_switch(sw: dict, rig_ns: str) -> dict:
    """IK/FK switch. FK/IK values come from the preset (if present), the check only verifies them:
    at the FK value rotating the FK control should move the rig bone, at IK - not. Without values in the preset -
    FK is the value (from the attribute min/max or 0/1) at which the bone moves."""
    attr = _n(rig_ns, sw["attr"])
    node, a = attr.split(".", 1)
    res = {"attr": attr, "fk": sw.get("fk"), "ik": sw.get("ik"), "note": "", "group": sw.get("group", "legs"),
           "usable": False}
    if not cmds.objExists(attr):
        res["note"] = "no such attribute"
        return res
    if cmds.getAttr(attr, lock=True) or (cmds.listConnections(attr, s=True, d=False) or []):
        res["note"] = "locked or something is connected to it (keys?) - not touching"
        return res
    ctrl, joint = _n(rig_ns, sw["probe"][0]), _n(rig_ns, sw["probe"][1])
    if res["fk"] is not None and res["ik"] is not None:
        cands = [res["fk"], res["ik"]]
    elif sw.get("values"):
        cands = list(sw["values"])
    else:
        lo = cmds.attributeQuery(a, node=node, minimum=True)[0] if cmds.attributeQuery(a, node=node, minExists=True) else 0.0
        hi = cmds.attributeQuery(a, node=node, maximum=True)[0] if cmds.attributeQuery(a, node=node, maxExists=True) else 1.0
        cands = [lo, hi]
    moved = {}
    if cmds.objExists(ctrl) and cmds.objExists(joint):
        v0 = cmds.getAttr(attr)
        try:
            for v in cands:
                cmds.setAttr(attr, v)
                dr, dp, _ = _moves(ctrl, joint)
                moved[v] = dr + dp
        finally:
            cmds.setAttr(attr, v0)
    res["moved"] = moved
    if res["fk"] is None and moved:
        fk = max(moved, key=moved.get)
        res["fk"], res["ik"] = fk, next((v for v in cands if v != fk), None)
        if moved[fk] < MOVE_DEG:
            res["note"] = "the FK control does not move the bone at any value"
            return res
        if res["ik"] is not None and moved[res["ik"]] > 0.5 * moved[fk]:
            res["note"] = "the bone moves at both values - the switch is not determined"
            return res
    elif moved:
        f, i = moved.get(res["fk"], 0.0), moved.get(res["ik"], 0.0)
        if f < MOVE_DEG:
            res["note"] = f"check: at FK={res['fk']} the bone does not move - the preset is doubtful"
        elif i > 0.5 * f:
            res["note"] = "check: the bone moves at IK too (happens if the FK controls are parents of IK) - taking the preset"
    res["usable"] = res["fk"] is not None
    return res


def probe_rig(preset: dict, rig_ns: str, legs: str = "both") -> dict:
    """Rig check in rest pose: switches (which value is FK) and table rows (does the control move the bone)."""
    with _NoAutoKey(), _DGMode(), _Undo(f"{TOOL}_probe"):
        return _probe_rig(preset, rig_ns, legs)


def _probe_rig(preset: dict, rig_ns: str, legs: str) -> dict:
    rows = active_rows(preset, legs, include_off=True)
    rep = {"switches": [], "rows": []}
    sw_state = {}
    for sw in preset.get("switches", []):
        d = detect_switch(sw, rig_ns)
        rep["switches"].append(d)
        if d["usable"]:
            sw_state[d["attr"]] = d
    saved = {a: cmds.getAttr(a) for a in sw_state}
    try:
        for r in rows:
            ctrl, ref = _n(rig_ns, r["control"]), _n(rig_ns, r.get("ref") or "")
            item = {"control": r["control"], "mocap": r["mocap"], "mode": r["mode"], "ok": None, "note": ""}
            if not cmds.objExists(ctrl):
                item.update(ok=False, note="no control")
            elif not r.get("ref") or not cmds.objExists(ref):
                item.update(ok=None, note="no bone to check")
            else:
                _set_switches(sw_state, "ik" if r.get("group") == "ik" else "fk")
                kind = "t" if r["mode"] in ("ik", "pole", "point") else "r"
                if r["mode"] == "ik" and not _free_axes(ctrl, "t"):
                    kind = "r"
                dr, dp, ax = _moves(ctrl, ref, kind)
                if r["mode"] == "pole":
                    ok = dr > MOVE_DEG
                else:
                    ok = (dr > MOVE_DEG) if kind == "r" else (dp > MOVE_CM or dr > MOVE_DEG)
                item.update(ok=bool(ok), note=f"bone: {dr:.1f}°, {dp:.1f} cm (axis {kind}{ax})")
            rep["rows"].append(item)
    finally:
        for a, v in saved.items():
            cmds.setAttr(a, v)
    return rep


def _set_switches(sw_state: dict, legs_mode: str, skip=()) -> None:
    """Legs - FK or IK; back and neck - always FK (the table rotates their FK controls). skip - do not touch (with keys)."""
    for a, d in sw_state.items():
        if a in skip:
            continue
        mode = legs_mode if d.get("group") == "legs" else "fk"
        v = d["fk"] if mode == "fk" else d["ik"]
        if v is not None and not cmds.getAttr(a, lock=True):
            cmds.setAttr(a, v)


def active_rows(preset: dict, legs: str, include_off: bool = False) -> list:
    out = []
    for r in preset["rows"]:
        if r["mode"] == "off" and not include_off:
            continue
        g = r.get("group", "body")
        if g == "fk" and legs == "ik":                  # mix, both - both sets
            continue
        if g == "ik" and legs == "fk":
            continue
        out.append(r)
    return out


def _first_joint_child(node: str) -> str | None:
    ch = cmds.listRelatives(node, children=True, type="joint", fullPath=True) or []
    return ch[0] if ch else None


def _key_world_rotation(node: str, w: om.MMatrix, t: float) -> None:
    """Key a joint rotation at frame t so that its world rotation becomes w (a rotation matrix).
    Maya joint (rows): world = RA · R · JO · parent (scale does not affect rotation) -> R = RA⁻¹ · w · P⁻¹ · JO⁻¹."""
    par = cmds.listRelatives(node, parent=True, fullPath=True)
    P = _rot(_wmatrix(par[0])) if par else om.MMatrix()

    def euler_attr(attr):
        if not cmds.attributeQuery(attr, node=node, exists=True):
            return om.MMatrix()
        v = cmds.getAttr(f"{node}.{attr}")[0]
        return om.MEulerRotation(*[math.radians(a) for a in v]).asMatrix()
    JO, RA = euler_attr("jointOrient"), euler_attr("rotateAxis")
    R = RA.inverse() * w * P.inverse() * JO.inverse()
    e = om.MTransformationMatrix(R).rotation().reorder(int(cmds.getAttr(node + ".rotateOrder")))
    for ax, v in zip("xyz", (e.x, e.y, e.z)):
        cmds.setKeyframe(node, attribute="r" + ax, t=t, value=math.degrees(v))


def match_rest(preset: dict, rig_ns: str, mocap_ns: str, t0: float) -> list:
    """Rest pose from the rig: at frame t0 rotate the mocap bones (key) so that each looks where its rig bone looks
    (the rig is in rest pose, controls at zero). The rotation is the shortest (no twist around the bone). Top to bottom of the table:
    parent before child. Child joints with animation return to their previous world rotation after the parent
    is rotated (key at t0): otherwise a joint not in the table (pastern) got foreign parent rotation in rest pose
    (up to tens of degrees), and all its animation went with that offset - that is how hooves bent in 1.1-1.5.
    -> [{bone, rotated by (°), note}]."""
    out = []
    for mj, mc, rj, rc in preset.get("rest_match") or _rest_match_rows():
        M, C, RJ = _n(mocap_ns, mj), _n(mocap_ns, mc), _n(rig_ns, rj)
        point = isinstance(rc, (list, tuple))                  # the rig bone end is a point in its axes
        RC = None if point else (_n(rig_ns, rc) if rc else (_first_joint_child(RJ) if cmds.objExists(RJ) else None))
        item = {"mocap": mj, "rig": rj, "deg": None, "note": ""}
        out.append(item)
        if not all(x and cmds.objExists(x) for x in (M, C, RJ) + (() if point else (RC,))):
            item["note"] = "not in the scene - skipped"
            continue
        cmds.currentTime(t0, update=True)
        dm = _pos(_wmatrix(C)) - _pos(_wmatrix(M))
        end = om.MVector(om.MPoint(*rc) * _wmatrix(RJ)) if point else _pos(_wmatrix(RC))
        dr = end - _pos(_wmatrix(RJ))
        if dm.length() < 1e-6 or dr.length() < 1e-6:
            item["note"] = "zero-length bone - skipped"
            continue
        q = om.MQuaternion(dm.normal(), dr.normal())
        item["deg"] = round(_angle_deg(q.asMatrix()), 1)
        if item["deg"] < 0.05:
            continue
        kids = [c for c in cmds.listRelatives(M, children=True, type="joint", fullPath=True) or []
                if _time_curves(c + ".rx") or _time_curves(c + ".ry") or _time_curves(c + ".rz")]
        keep = [(c, _rot(_wmatrix(c))) for c in kids]
        _key_world_rotation(M, _rot(_wmatrix(M)) * q.asMatrix(), t0)
        cmds.currentTime(t0, update=True)
        for c, w in keep:
            _key_world_rotation(c, w, t0)
    cmds.currentTime(t0, update=True)
    return out


def auto_scale(preset: dict, rig_ns: str, mocap_ns: str, frame0: float) -> float:
    """Height of the rig leg joints (in rest pose) / mocap (rest frame), mean over pairs."""
    refs = preset["scale_refs"]
    ratios = []
    for rj, mj in zip(refs["rig"], refs["mocap"]):
        a, b = _n(rig_ns, rj), _n(mocap_ns, mj)
        if cmds.objExists(a) and cmds.objExists(b):
            hr = _pos(_wmatrix(a)).y
            hm = _pos(_wmatrix(b, frame0)).y
            if hm > 1:
                ratios.append(hr / hm)
    if not ratios:
        raise RuntimeError("scale not computed: no bones from scale_refs - set the scale by hand")
    return sum(ratios) / len(ratios)


# ------------------------------------------------------------------------------------------- transfer ---

def retarget(mocap_ns: str = "hmc", rig_ns: str = "", preset: dict | None = None, legs: str = "both",
             scale: float | None = None, start_at_origin: bool = True, euler_filter: bool = True,
             report_path: str | None = None, progress=None, rest_from_rig: bool = True, bake: bool = True,
             hoof_flat: bool = True, phase_keys: bool = False, key_tol: float = PHASE_TOL,
             body_lift: bool = True) -> dict:
    """Transfer mocap animation onto rig controls. -> report (dict). All in one undo step.
    body_lift - rig body without the mocap's permanent squat (BODY_LIFT_*)."""
    preset = preset or default_preset()
    if legs not in LEGS:
        raise ValueError(f"legs: {LEGS}")
    root = _n(mocap_ns, preset.get("mocap_root", "pelvis"))
    if not cmds.objExists(root):
        raise RuntimeError(f"no mocap skeleton: {root}")
    rows = active_rows(preset, legs)
    missing = [r["control"] for r in rows if not cmds.objExists(_n(rig_ns, r["control"]))]
    missing += [r["mocap"] for r in rows if not cmds.objExists(_n(mocap_ns, r["mocap"]))]
    rows = [r for r in rows if cmds.objExists(_n(rig_ns, r["control"])) and cmds.objExists(_n(mocap_ns, r["mocap"]))]
    if not rows:
        raise RuntimeError("none of the table controls is in the scene - check the rig namespace")
    t0, t1 = mocap_range(mocap_ns, preset.get("mocap_root", "pelvis"))
    rep = {"tool": f"{TOOL} {VERSION}", "mocap_ns": mocap_ns, "rig_ns": rig_ns, "legs": legs,
           "frames": [t0, t1], "missing": missing, "rows": [], "switches": [], "qa": []}
    controls = sorted({_n(rig_ns, r["control"]) for r in rows})

    def step(msg, k):
        log.info(msg)
        if progress:
            progress(msg, k)

    with _NoAutoKey(), _DGMode(), _Undo(f"{TOOL}_retarget"):
        cmds.currentTime(t0, update=True)
        step("rig controls to rest pose", 2)
        rep["removed_constraints"] = remove_tool_constraints(controls, mocap_ns)
        _reset_controls(controls)
        rep["cleared_leg_keys"] = _clear_leg_keys(preset, rig_ns)
        for s_ in ("l", "r"):                                     # lock - off, as in the rig rest pose
            lock_ = _n(rig_ns, f"{s_}_legFront_control.{KNEE_LOCK}")
            if cmds.objExists(lock_) and cmds.getAttr(lock_, settable=True):
                cmds.setAttr(lock_, 0)
        # switches: values from the preset, verified by the check
        sw_state = {}
        for sw in preset.get("switches", []):
            d = detect_switch(sw, rig_ns)
            rep["switches"].append({k: v for k, v in d.items() if k != "moved"})
            if d["usable"]:
                sw_state[d["attr"]] = d
        _set_switches(sw_state, "fk")
        carry_rest = _carry_rest(rig_ns, sw_state) if legs == "mix" else {}
        # mocap: alignment group (scale from the floor, mocap pelvis above the rig pelvis)
        step("mocap onto rig", 5)
        grp = _align_group(mocap_ns, root)                    # group at unit scale
        rep["rest_reset"] = reset_mocap_rest(mocap_ns, root, t0)
        if rest_from_rig:
            step("mocap rest pose - from the rig bones", 4)
            rep["rest_match"] = match_rest(preset, rig_ns, mocap_ns, t0)
        if scale is None:
            scale = auto_scale(preset, rig_ns, mocap_ns, t0)
        rep["scale"] = round(scale, 4)
        _place_mocap(grp, root, preset, rig_ns, scale, t0)
        if start_at_origin:
            rep["start_shift_cm"] = _shift_to_origin(root, t0, t1)
        rep["video_cam"] = _attach_video_cam(mocap_ns, grp, rep.get("start_shift_cm") or [0.0, 0.0], t0)
        cmds.currentTime(t0, update=True)
        items = {}
        for r in rows:
            ctrl = _n(rig_ns, r["control"])
            ta, ra = _free_axes(ctrl, "t"), _free_axes(ctrl, "r")
            items[id(r)] = {"control": r["control"], "mocap": r["mocap"], "mode": r["mode"],
                            "axes": f"t:{''.join(ta) or '-'} r:{''.join(ra) or '-'}", "note": ""}
        # 1) controls "via multiplier" go first: other controls can sit under them (bToeFront under heelFront),
        #    which are baked later with the right parent. The rest pose at t0 does not change (rotation 0 there).
        driven_plugs = []
        drv = [r for r in rows if r["mode"] == "driven"]
        if drv and not bake:
            for r in drv:
                items[id(r)]["note"] = "skipped: constraints-only mode has no keys, and a constraint cannot drive this control"
            drv = []
        if drv:
            step("controls via multiplier (heelFront)", 10)
            for r in drv:
                items[id(r)]["note"] = _bake_driven(r, rig_ns, mocap_ns, t0, t1)
                driven_plugs += [f"{_n(rig_ns, r['control'])}.r{a}" for a in _free_axes(_n(rig_ns, r["control"]), "r")]
            cmds.currentTime(t0, update=True)
        # 2) constraints with the rest offset (frame t0)
        step("constraints from controls to mocap bones", 25)
        cons, helpers, baked, baked_last = [], [], [], []
        mix_switches = set()
        mroot = _n(mocap_ns, preset.get("mocap_root", "pelvis"))
        line_src = {}
        if any(r["mode"] == "line" for r in rows):
            for key in ("spine_line", "neck_line"):
                line_src.update(_spine_line(preset, rig_ns, mocap_ns, key))
        helpers += [v[0] for v in line_src.values()]
        lift = None
        if body_lift and legs != "fk" and any(r.get("lift") for r in rows):
            step("body lift from stance legs", 20)
            lift = _body_lift(mocap_ns, scale, t0, t1)
            if lift:
                vals = sorted(lift[1:])
                rep["body_lift_cm"] = [round(vals[len(vals) // 2], 1), round(vals[-1], 1)]
        # "line" absolute (neck) go last: their constraints without offset change the pose in the rest frame at once, while the others
        # (head - rest offset and rig neck length) must remove the rig rest pose before that
        for r in sorted(rows, key=lambda r: line_src.get(_n(rig_ns, r["control"]), (None, False))[1]):
            if r["mode"] == "driven":
                continue
            ctrl, src = _n(rig_ns, r["control"]), _n(mocap_ns, r["mocap"])
            ta, ra = _free_axes(ctrl, "t"), _free_axes(ctrl, "r")
            skipt = [a for a in "xyz" if a not in ta] or "none"
            skipr = [a for a in "xyz" if a not in ra] or "none"
            it = items[id(r)]
            try:
                if r["mode"] == "world":
                    hoof_w = _n(mocap_ns, r["mocap"].replace("fetlock", "hoof"))
                    if ra and "fetlock" in r["mocap"] and hoof_flat and cmds.objExists(hoof_w):
                        # 1.26: FK hoof - without twist, as with the IK foot. The mocap fetlock has two points on the bone line:
                        # the solver does not see twist around it (ID_5 0003: LH axis -67...-90° to the body, RH about 0), the rig
                        # hoof in swing looked sideways (LH -75°, jerks up to 150° in 2 frames)
                        made = _hoof_flat_orient(ctrl, src, hoof_w, mroot, mocap_ns, scale, skipr)
                        cons.append(made[0])
                        helpers += made[1:]
                        baked += [f"{ctrl}.r{a}" for a in ra]
                        it["note"] = "mocap pastern tilt without twist"
                    elif ra and (child := _bone_child(r["mocap"], mocap_ns)):
                        # 1.30: FK leg bone - at the next mocap joint, twist around the bone - by the pelvis heading. The rotation of the
                        # whole mocap joint cannot be carried: the solver does not see twist around the bone from points, and the rig
                        # bone is not on the mocap axis - the twist became swing (see BONE_AIM_CHILD)
                        made = _bone_aim_orient(ctrl, src, child, mroot, mocap_ns, skipr)
                        cons.append(made[0])
                        helpers += made[1:]
                        baked += [f"{ctrl}.r{a}" for a in ra]
                        it["note"] = "bone aims at the next mocap joint, twist follows the pelvis heading"
                    elif ra:
                        cons += cmds.orientConstraint(src, ctrl, mo=True, skip=skipr, name=_con_name(ctrl, "orient"))
                        baked += [f"{ctrl}.r{a}" for a in ra]
                elif r["mode"] == "line":                       # along its segment of the mocap back line
                    src_l, absl = line_src.get(_n(rig_ns, r["control"]), (None, False))
                    if src_l is None:
                        it["note"] = "no line (spine_line / neck_line in the preset) - skipped"
                    elif ra:
                        cons += cmds.orientConstraint(src_l, ctrl, mo=not absl, skip=skipr, name=_con_name(ctrl, "orient"))
                        baked += [f"{ctrl}.r{a}" for a in ra]
                elif r["mode"] == "parent":
                    if ta or ra:
                        if r.get("lift") and lift:
                            made = _lift_pin(src, lift, t0, mocap_ns, r["control"])
                            src = made[0]
                            helpers += list(made)
                            it["note"] = (f"body above mocap: median {rep['body_lift_cm'][0]:g} cm, "
                                          f"up to {rep['body_lift_cm'][1]:g} cm (stance legs - up to {BODY_LIFT_TARGET:.0%})")
                        cons += cmds.parentConstraint(src, ctrl, mo=True, skipTranslate=skipt, skipRotate=skipr,
                                                      name=_con_name(ctrl, "parent"))
                        baked += [f"{ctrl}.t{a}" for a in ta] + [f"{ctrl}.r{a}" for a in ra]
                elif r["mode"] == "follow":                     # position - from the neck base, scaled; rotation - its own
                    if ta:
                        pin = _follow_pin(src, _n(mocap_ns, r.get("base", "")), _n(rig_ns, r.get("rig_base", "")),
                                          _n(rig_ns, r.get("ref", "")), mroot, mocap_ns, r["control"],
                                          absolute=bool(r.get("absolute")))
                        helpers.append(pin)
                        # absolute: the control is exactly at the point (with the rest offset the difference of rest poses would return)
                        cons += cmds.parentConstraint(pin, ctrl, mo=not r.get("absolute"), skipTranslate=skipt,
                                                      skipRotate=["x", "y", "z"], name=_con_name(ctrl, "pos"))
                        baked_last += [f"{ctrl}.t{a}" for a in ta]
                    if ra:
                        cons += cmds.orientConstraint(src, ctrl, mo=True, skip=skipr, name=_con_name(ctrl, "orient"))
                        baked += [f"{ctrl}.r{a}" for a in ra]
                elif r["mode"] == "pole" and ta and (made := _pole_body(ctrl, src, mroot, mocap_ns, scale, skipt)):
                    cons.append(made[0])
                    helpers += made[1:]
                    baked += [f"{ctrl}.t{a}" for a in ta]
                    it["note"] = "point: middle of the mocap leg + offset in pelvis axes (not at the mocap knee)"
                elif r["mode"] in ("ik", "pole", "point"):
                    if ta:
                        if r["mode"] == "ik":
                            # the foot is exactly at the mocap joint (without the rig rest offset), by height - like the rig
                            ground_y = _pos(_wmatrix(ctrl)).y
                            pin = _pin(src, None, name=f"{r['control']}_pin", ns=mocap_ns,
                                       lift=ground_y - _pos(_wmatrix(src, t0)).y)
                            hoof_m = _n(mocap_ns, r["mocap"].replace("fetlock", "hoof"))
                            if hoof_flat and cmds.objExists(hoof_m):   # 1.18: in stance - on the floor (see KNEE_LOCK)
                                rv, rev = _stance_weight(hoof_m, mocap_ns, r["control"], scale)
                                helpers.append(pin)
                                pin = _ground_pin(pin, ground_y, rv, mocap_ns, r["control"])
                                leg = _n(rig_ns, r["control"].replace("footFront", "legFront_control"))
                                if ("footFront" in r["control"] and cmds.objExists(f"{leg}.{KNEE_LOCK}")
                                        and cmds.getAttr(f"{leg}.{KNEE_LOCK}", settable=True)):
                                    s_ = r["mocap"].split("_")[0]
                                    mj = [_n(mocap_ns, f"{s_}_{j}") for j in ("shoulder", "elbow", "carpus")] + [src]
                                    lock = (_knee_lock_weight(rev, *mj, mocap_ns, r["control"])
                                            if all(cmds.objExists(x) for x in mj) else rev + ".outputX")
                                    cmds.connectAttr(lock, f"{leg}.{KNEE_LOCK}", force=True)
                                    baked.append(f"{leg}.{KNEE_LOCK}")
                                    it["note"] = (f"in stance: on the floor; carpus locked in stance and when the mocap one is straight "
                                                  f"({CARPUS_FREE_DEG:g}→{CARPUS_LOCK_DEG:g}°)")
                                else:
                                    it["note"] = "in stance: on the floor"
                                if legs == "mix":           # leg switch: IK in stance, FK in swing
                                    side, kind = r["control"].split("_", 1)
                                    sw = sw_state.get(_n(rig_ns, f"{side}_{kind.replace('foot', 'leg')}_control.fkIk"))
                                    if (sw and sw["fk"] is not None and sw["ik"] is not None
                                            and cmds.getAttr(sw["attr"], settable=True)):
                                        sv = cmds.createNode("remapValue", name=_n(mocap_ns, r["control"] + CON_TAG + "fkik"))
                                        cmds.setAttr(sv + ".outputMin", sw["fk"])
                                        cmds.setAttr(sv + ".outputMax", sw["ik"])
                                        ck = _hold_keys(hoof_m, mocap_ns, min_len=SWITCH_MIN, ramp=SWITCH_RAMP)
                                        if ck:                  # by solver stances (contact), smooth
                                            for fk_, v_ in sorted(ck.items()):
                                                cmds.setKeyframe(sv, attribute="inputValue", t=fk_, value=v_,
                                                                 inTangentType="linear", outTangentType="linear")
                                        else:
                                            cmds.connectAttr(rev + ".outputX", sv + ".inputValue")
                                        cmds.connectAttr(sv + ".outValue", sw["attr"], force=True)
                                        baked.append(sw["attr"])
                                        mix_switches.add(sw["attr"])
                                        it["note"] += "; switch: IK in stance, FK in swing"
                            mo = False
                        else:
                            # knee/point: the control offset from the joint is kept in the mocap body axes
                            pin = _pin(src, mroot, name=f"{r['control']}_pin", ns=mocap_ns)
                            mo = True
                        helpers.append(pin)
                        cons += cmds.parentConstraint(pin, ctrl, mo=mo, skipTranslate=skipt, skipRotate=["x", "y", "z"],
                                                      name=_con_name(ctrl, "pos"))
                        baked += [f"{ctrl}.t{a}" for a in ta]
                    hoof = _n(mocap_ns, r["mocap"].replace("fetlock", "hoof"))
                    if r["mode"] == "ik" and ra and hoof_flat and cmds.objExists(hoof):
                        made = _hoof_flat_orient(ctrl, src, hoof, mroot, mocap_ns, scale, skipr)
                        cons.append(made[0])
                        helpers += made[1:]
                        baked += [f"{ctrl}.r{a}" for a in ra]
                        it["note"] = ((it["note"] + "; ") if it.get("note") else "") + (
                            f"rotation: flat on the ground, in swing - mocap pastern tilt without twist "
                            f"(hoof {HOOF_STANCE_CM:g}→{HOOF_SWING_CM:g} cm)")
                    elif r["mode"] == "ik" and ra:
                        cons += cmds.orientConstraint(src, ctrl, mo=True, skip=skipr, name=_con_name(ctrl, "orient"))
                        baked += [f"{ctrl}.r{a}" for a in ra]
                if not (ta or ra):
                    it["note"] = "all axes are locked - skipped"
            except (RuntimeError, ValueError) as e:
                it["note"] = f"constraint not created: {e}"
                log.warning("%s <- %s: %s", ctrl, src, e)
        # 3) baking (or live constraints)
        baked_first = sorted(set(baked))
        baked = sorted(set(baked) | set(baked_last))
        rep["bake"] = bool(bake)
        if not bake:
            rep["constraints"] = len(cons)
            baked = []
        else:
            step(f"baking {len(baked)} channels, frames {t0}–{t1}", 35)
        if baked:
            cmds.refresh(suspend=True)
            try:
                if baked_first:
                    cmds.bakeResults(baked_first, t=(t0, t1), simulation=True, sampleBy=1, disableImplicitControl=True,
                                     preserveOutsideKeys=False, sparseAnimCurveBake=False, minimizeRotation=True,
                                     controlPoints=False, shape=False)
                _bake_by_frames(baked_last, t0, t1)
            finally:
                cmds.refresh(suspend=False)
        if bake:
            for n in cons + helpers:
                if cmds.objExists(n):
                    cmds.delete(n)
            if cmds.objExists(_n(mocap_ns, "retarget_pins")):
                cmds.delete(_n(mocap_ns, "retarget_pins"))
            for nd in cmds.ls(_n(mocap_ns, f"*{CON_TAG}*"), type=TOOL_NODES) or []:   # "follow", stance weight
                cmds.delete(nd)
        # 4) Euler filter - except driven: they have 360° and "another angle triple" after the 0.5 multiplier - no longer the same pose
        if euler_filter:
            curves = []
            for pl in baked:
                if pl.split(".")[-1].startswith("r"):
                    curves += _time_curves(pl)
            if curves:
                cmds.filterCurve(curves, filter="euler")
        carry_rows, carry_plugs = [], []
        if bake and legs == "mix" and mix_switches:
            step("legs: in stance FK = IK pose, the difference from the mocap fades within %d swing frames" % CARRY_FADE, 70)
            rep["carry"] = _carry_ik_to_fk(rig_ns, sw_state, mix_switches, t0, t1, carry_rest)
            carry_plugs = rep["carry"].pop("extra_plugs", [])
            carry_rows = [{"control": pl.rsplit(".", 1)[0].split(":")[-1], "mode": "carry",
                           "mocap": pl.split(":")[-1][:2] + ("hoof_front" if "Front" in pl else "hoof_back")} for pl in carry_plugs]
        if bake and phase_keys and baked:
            step("keys by stride phase", 75)
            rep["phase_keys"] = reduce_to_phases(rows + carry_rows, rig_ns, mocap_ns, baked + driven_plugs + carry_plugs, t0, t1,
                                                 key_tol)
        rep["rows"] = [items[id(r)] for r in rows]
        _set_switches(sw_state, "ik" if legs == "ik" else "fk", skip=mix_switches)
        step("check: rig bones vs mocap", 85)
        rep["qa"] = quality_report(preset, rig_ns, mocap_ns, legs, t0, t1, sw_state)
        rep["align_group"] = grp
        rep["driven_plugs"] = driven_plugs
    cmds.currentTime(t0 + 1, update=True)
    if report_path:
        try:
            write_report(rep, report_path)
        except OSError as e:                                   # the file is open in another program, the folder is read-only
            log.warning("report not written: %s", e)
            rep["report_error"] = f"{report_path}: {e}"
    step("done", 100)
    return rep


# ------------------------------------------------------------------------------ keys by stride phase ---

def _leg_of(mocap_joint: str) -> str:
    """Mocap joint -> key group: 'l_front', 'r_back', ... or 'body'."""
    base = mocap_joint.split("|")[-1].split(":")[-1]
    if base[:2] in ("l_", "r_"):
        j = base[2:]
        if j in FRONT_JOINTS:
            return base[0] + "_front"
        if j in BACK_JOINTS:
            return base[0] + "_back"
    return "body"


def _curve_values(curve: str) -> dict:
    """Curve keys: {frame: value}."""
    ts = cmds.keyframe(curve, q=True, timeChange=True) or []
    vs = cmds.keyframe(curve, q=True, valueChange=True) or []
    return {int(round(t)): float(v) for t, v in zip(ts, vs)}


def track_events(mocap_ns: str, t0: int, t1: int) -> dict:
    """From the hoof locators of the mocap scene -> {leg: {"contact": [...], "lift": [...], "apex": [...]}} (frames).
    contact - first stance frame, lift - last stance frame, apex - highest swing frame. No locators - {}."""
    out = {}
    for leg in ("l_front", "r_front", "l_back", "r_back"):
        side, fb = leg.split("_")
        track = _n(mocap_ns, f"track_{side}_hoof_{fb}")
        if not cmds.objExists(track):
            return {}
        cc, hc = _time_curves(track + ".contact"), _time_curves(track + ".hoofHeight")
        if not cc or not hc:
            return {}
        con, hgt = _curve_values(cc[0]), _curve_values(hc[0])
        frames = list(range(t0 + 1, t1 + 1))                      # t0 - rest pose, not a stride
        st = [con.get(f, 0.0) > 0.5 for f in frames]
        ev = {"contact": [], "lift": [], "apex": []}
        runs, a = [], None
        for i, on in enumerate(st + [False]):
            if on and a is None:
                a = i
            elif not on and a is not None:
                runs.append((frames[a], frames[i - 1]))
                a = None
        for a, b in runs:
            ev["contact"].append(a)
            ev["lift"].append(b)
        for (_, b0), (a1, _) in zip(runs[:-1], runs[1:]):
            sw = [f for f in range(b0 + 1, a1)]
            if sw:
                ev["apex"].append(max(sw, key=lambda f: hgt.get(f, 0.0)))
        out[leg] = ev
    return out


def _spline(tk: list, vk: list, frames: list, flat=None) -> list:
    """Spline values (slopes from neighbouring keys, like "spline" in Maya; at frames with flat - 0, like "flat")
    at frames (ascending)."""
    K = len(tk)
    if K == 1:
        return [vk[0]] * len(frames)
    m = []
    for i in range(K):
        a, b = max(i - 1, 0), min(i + 1, K - 1)
        m.append(0.0 if flat and tk[i] in flat else (vk[b] - vk[a]) / float(tk[b] - tk[a]))
    out, j = [], 0
    for t in frames:
        while j < K - 2 and t > tk[j + 1]:
            j += 1
        h = float(tk[j + 1] - tk[j])
        s = min(max((t - tk[j]) / h, 0.0), 1.0)
        s2, s3 = s * s, s * s * s
        out.append((2 * s3 - 3 * s2 + 1) * vk[j] + (s3 - 2 * s2 + s) * h * m[j]
                   + (-2 * s3 + 3 * s2) * vk[j + 1] + (s3 - s2) * h * m[j + 1])
    return out


def phase_key_frames(frames: list, channels: list, base: list, rounds: int = PHASE_MAX_ROUNDS) -> list:
    """Common key frames of a group: base (+ first and last frame), then, while the spline through the keys departs from
    the baked curve for at least one channel by more than its tolerance, a frame of the largest departure is added in each such gap.
    channels - [(values per frame in frames, tolerance, frames with a flat tangent or None)]. -> frames ascending."""
    pos = {f: i for i, f in enumerate(frames)}
    keys = sorted({f for f in base if f in pos} | {frames[0], frames[-1]})
    for _ in range(rounds):
        err = [0.0] * len(frames)
        for vals, tol, flat in channels:
            est = _spline(keys, [vals[pos[k]] for k in keys], frames, flat)
            for i, (e, v) in enumerate(zip(est, vals)):
                d = abs(e - v) / tol
                if d > err[i]:
                    err[i] = d
        add = []
        for a, b in zip(keys[:-1], keys[1:]):
            if b - a < 2:
                continue
            i = max(range(pos[a] + 1, pos[b]), key=lambda k: err[k])
            if err[i] > 1.0:
                add.append(frames[i])
        if not add:
            break
        keys = sorted(set(keys) | set(add))
    return keys


def reduce_to_phases(rows: list, rig_ns: str, mocap_ns: str, plugs: list, t0: int, t1: int,
                     tol: float = PHASE_TOL) -> dict:
    """Keys on every frame -> keys by stride phase (common frames for the controls of one leg), spline tangents."""
    events = track_events(mocap_ns, t0, t1)
    if not events:
        return {"note": "no hoof locators (track_*) in the mocap scene - solve the skeleton in v2; keys left on every frame"}
    group_of, ik_ctrl = {}, set()
    for r in rows:
        group_of[_n(rig_ns, r["control"])] = _leg_of(r["mocap"])
        if r["mode"] == "ik":
            ik_ctrl.add(_n(rig_ns, r["control"]))
    groups = {}
    for pl in sorted(set(plugs)):
        g = group_of.get(pl.rsplit(".", 1)[0])
        crv = _time_curves(pl)
        if g is None or not crv:
            continue
        groups.setdefault(g, []).append((pl, crv[0], pl.rsplit(".", 1)[0] in ik_ctrl))
    frames = list(range(int(t0), int(t1) + 1))
    body_base = sorted({f for ev in events.values() for f in ev["contact"]})
    out = {"tol": tol, "frames": len(frames), "groups": {}}
    for g, items in sorted(groups.items()):
        ev = events.get(g)
        base = (ev["contact"] + ev["lift"] + ev["apex"]) if ev else body_base
        base = base + [int(t0), int(t0) + 1]
        stance = set()
        if ev:
            for a, b in zip(ev["contact"], ev["lift"]):
                stance.update(range(a, b + 1))
        chans, curves = [], []
        for pl, crv, is_ik in items:
            kv = _curve_values(crv)
            if len(kv) < len(frames) // 2:
                continue                                         # not baked per frame - not touching
            vals = [kv.get(f, kv[min(kv, key=lambda k: abs(k - f))]) for f in frames]
            flat = stance if (is_ik and stance) else None
            chans.append((vals, tol, flat))
            curves.append((crv, flat))
        if not chans:
            continue
        keys = phase_key_frames(frames, chans, base)
        gaps = [(a + 0.5, b - 0.5) for a, b in zip(keys[:-1], keys[1:]) if b - a > 1]
        for crv, flat in curves:
            if gaps:
                try:
                    cmds.cutKey(crv, time=gaps, option="keys", clear=True)
                except (RuntimeError, TypeError):
                    for gp in gaps:
                        cmds.cutKey(crv, time=gp, option="keys", clear=True)
            cmds.keyTangent(crv, inTangentType="spline", outTangentType="spline")
            for f in (k for k in keys if flat and k in flat):           # foot in stance - stands still
                cmds.keyTangent(crv, time=(f, f), inTangentType="flat", outTangentType="flat")
        out["groups"][g] = {"keys": len(keys), "channels": len(curves)}
    return out


def _con_name(ctrl: str, kind: str) -> str:
    return ctrl.split("|")[-1].split(":")[-1] + CON_TAG + kind


def remove_tool_constraints(controls: list, mocap_ns: str) -> int:
    """Remove constraints of the previous transfer (name with CON_TAG under controls) and helper locators. -> how many constraints."""
    k = 0
    for c in controls:
        for ch in cmds.listRelatives(c, children=True, fullPath=True) or []:
            if CON_TAG in ch.split("|")[-1] and cmds.objExists(ch):
                cmds.delete(ch)
                k += 1
    grp = _n(mocap_ns, "retarget_pins")
    if cmds.objExists(grp):
        cmds.delete(grp)
    for nd in cmds.ls(_n(mocap_ns, f"*{CON_TAG}*"), type=TOOL_NODES) or []:
        cmds.delete(nd)
    return k


def _body_lift(mocap_ns: str, scale: float, t0: int, t1: int) -> list | None:
    """Body lift (scene cm, along world Y) on frames t0..t1 (0 at t0), see BODY_LIFT_*. No leg bones - None."""
    legs = [[_n(mocap_ns, j) for j in leg] for leg in BODY_LIFT_LEGS]
    if not all(cmds.objExists(j) for leg in legs for j in leg):
        return None
    rest = [(_pos(_wmatrix(a, t0)) - _pos(_wmatrix(b, t0))).length() for a, b, _ in legs]
    frames = list(range(t0 + 1, t1 + 1))
    need, caps = [], []
    for f in frames:
        pts = [[_pos(_wmatrix(j, f)) for j in leg] for leg in legs]
        low = min(h.y for _, _, h in pts)
        want, cap = [], []
        for (top, foot, hoof), L in zip(pts, rest):
            if L < 1e-6:
                continue
            v, hz = top.y - foot.y, math.hypot(top.x - foot.x, top.z - foot.z)
            up = [math.sqrt(max((k * L) ** 2 - hz * hz, 0.0)) - v for k in (BODY_LIFT_TARGET, BODY_LIFT_MAX)]
            cap.append(up[1])                         # any leg, even in swing, is no longer than BODY_LIFT_MAX
            if hoof.y - low <= BODY_LIFT_STANCE_CM * scale:
                want.append(up[0])
        caps.append(min(cap) if cap else 0.0)
        if want:
            want.sort()
            need.append(want[len(want) // 2])
        else:
            need.append(None)
    known = [i for i, x in enumerate(need) if x is not None]
    if not known:
        return None
    for i in range(len(need)):                        # frames without stance (trot flight) - from neighbours
        if need[i] is None:
            a = max((k for k in known if k < i), default=None)
            b = min((k for k in known if k > i), default=None)
            if a is None or b is None:
                need[i] = need[b if a is None else a]
            else:
                need[i] = need[a] + (need[b] - need[a]) * (i - a) / (b - a)
    half = max(1, int(round(BODY_LIFT_WINDOW_S * _fps() / 2)))
    n = len(need)

    def mean(x):                                      # moving average, window 2·half + 1
        acc = [0.0]
        for v in x:
            acc.append(acc[-1] + v)
        return [(acc[min(n, i + half + 1)] - acc[max(0, i - half)]) / (min(n, i + half + 1) - max(0, i - half))
                for i in range(n)]
    # limit: running minimum, then the same mean - smooth and in no frame above caps
    lim = mean([min(caps[max(0, i - half):i + half + 1]) for i in range(n)])
    return [0.0] + [max(0.0, min(a, b)) for a, b in zip(mean(need), lim)]


def _fps() -> float:
    from maya import mel
    try:
        return float(mel.eval("currentTimeUnitToFPS")) or 24.0
    except RuntimeError:
        return 24.0


def _lift_pin(src: str, lift: list, t0: int, ns: str, name: str) -> str:
    """Copy of joint src (position and rotation in world), raised along world Y by lift[frame - t0] cm. -> (locator, decomposeMatrix, group)."""
    short = name.split("|")[-1].split(":")[-1]
    grp = cmds.group(empty=True, name=_n(ns, f"{short}_lift"), parent=_pins_group(ns))
    for i, v in enumerate(lift):
        cmds.setKeyframe(grp, attribute="ty", t=t0 + i, value=v)
    cmds.keyTangent(grp, attribute="ty", itt="linear", ott="linear")
    loc = cmds.parent(cmds.spaceLocator(name=_n(ns, f"{short}_lift_pin"))[0], grp)[0]
    dm = cmds.createNode("decomposeMatrix", name=_n(ns, short + CON_TAG + "lift"))
    cmds.connectAttr(src + ".worldMatrix[0]", dm + ".inputMatrix")
    cmds.connectAttr(dm + ".outputTranslate", loc + ".t")
    cmds.connectAttr(dm + ".outputRotate", loc + ".r")
    return loc, dm, grp


def _pins_group(ns: str) -> str:
    grp = _n(ns, "retarget_pins")
    if not cmds.objExists(grp):
        grp = cmds.group(empty=True, name=grp, world=True)
    return grp


def _offset_child(parent: str, name: str, target_world_rot: om.MMatrix) -> str:
    """Locator under parent with such a local rotation that its world rotation now is target_world_rot."""
    loc = cmds.spaceLocator(name=name)[0]
    loc = cmds.parent(loc, parent, relative=True)[0]
    local = target_world_rot * _rot(_wmatrix(parent)).inverse()
    e = om.MTransformationMatrix(local).rotation()
    cmds.setAttr(loc + ".r", math.degrees(e.x), math.degrees(e.y), math.degrees(e.z), type="double3")
    return loc


# 1.29 (08.11, "knee clicks"): the leg switch in "mix" changed FK (mocap) to IK (rig) over 3 frames at every planting
# and lift-off, and the IK pose in stance differs from the mocap by up to 30° at the shoulder and 3-15 cm at the hoof - the joint jumped. Now in
# stance the FK controls are set to the IK pose (the switch blends the FK and IK chains), the switch is exactly IK in stance and FK
# in swing, switching changes nothing. The difference IK - mocap fades over CARRY_FADE frames from each edge of swing, further on swing is the
# mocap. Dragging it through the whole swing is not possible: the leg below the knee waves like a stick, the hoof turned sideways (user, 08.11).
# Six PFERD recordings on two cameras: knee clicks 2215 -> 1133, hoof jumps 723 -> 797, mid-swing from the mocap as in 1.28.
# The first pair of the leg is the root: the front control also has a free shift (in IK the leg root stands differently, up to 5 cm).
# On the right front leg the FK and IK carpus in rest pose are rotated by 180° - the rest correction is taken from the rig (_carry_rest).
CARRY_PAIRS = {
    "Front": (("upLegFront", (("fk_upLegFront_joint", "ik_upLegFront_joint"),)),
              ("legFront", (("fk_legFront_joint", "ik_legFront_joint"),)),
              ("heelFront", (("fk_kneeFront_joint", "ik_kneeFront_joint"), ("fk_footFront_joint", "ik_footFront_joint"))),
              ("bToeFront", (("fk_toeFront_joint", "ik_toeFront_joint"),)),
              ("fToeFront", (("fk_toeFrontMiddle_joint", "ik_toeFrontStart_joint"),))),
    "Back": (("upLegBack", (("fk_upLegBack_joint", "ik_upLegBack_joint"),)),
             ("legBack", (("fk_legBack_joint", "ik_legBack_joint"),)),
             ("heelBack", (("fk_footBack_joint", "ik_ankleBack_joint"),)),
             ("bToeBack", (("fk_toeBack_joint", "ik_footBack_joint"),)),
             ("fToeBack", (("fk_toeBackMiddle_joint", "ik_toeBack_joint"),))),
}
CARRY_FADE = 5               # frames at each edge of swing; further from stance the correction is 0 - mid-swing from the mocap
CARRY_LAMBDA = 1e-4          # at swing edges slightly pulls the correction to 0 (solution stability)
CARRY_TOL = 0.03             # ° for rotations, cm for shift
CARRY_ITER = 6


def _carry_newton(plugs: list, resfn, th: list) -> tuple:
    """Newton over channel values plugs (probe step 1): resfn(values) -> residual vector (sets the values itself).
    -> (values, residual length)."""
    nrm = lambda v: math.sqrt(sum(x * x for x in v))
    r = resfn(th)
    e, n = nrm(r), len(th)
    for _ in range(CARRY_ITER):
        if e < CARRY_TOL:
            break
        cols = []
        for k in range(n):
            t2 = list(th)
            t2[k] += 1.0
            cols.append([a - b for a, b in zip(r, resfn(t2))])
        Gi = _small_inverse([[sum(x * y for x, y in zip(cols[a], cols[b])) for b in range(n)] for a in range(n)])
        if Gi is None:
            break
        g = [sum(x * y for x, y in zip(cols[a], r)) for a in range(n)]
        st = [sum(Gi[a][b] * g[b] for b in range(n)) for a in range(n)]
        ok = False
        for dmp in (1.0, 0.5, 0.25):
            t2 = [th[k] + dmp * st[k] for k in range(n)]
            r2 = resfn(t2)
            e2 = nrm(r2)
            if e2 < e:
                th, r, e, ok = t2, r2, e2, True
                break
        if not ok:
            break
    resfn(th)
    return th, e


def _carry_rot_res(plugs: list, pairs: list, targets: list):
    """Rotation residual: FK joints pairs[i][0] vs targets (quaternions), ° as a vector."""
    def res(t_):
        for pl, v in zip(plugs, t_):
            cmds.setAttr(pl, v)
        out = []
        for (fk, _), q in zip(pairs, targets):
            out += [math.degrees(x) for x in _rotvec((_quat(_wmatrix(fk)).inverse() * q).asMatrix())]
        return out
    return res


def _carry_pos_res(plugs: list, joint: str, target):
    """Position residual: target - joint, cm."""
    def res(t_):
        for pl, v in zip(plugs, t_):
            cmds.setAttr(pl, v)
        d = target - _pos(_wmatrix(joint))
        return [d.x, d.y, d.z]
    return res


def _carry_spline(D: dict, frames: list, lam: float = CARRY_LAMBDA) -> dict:
    """Correction on all frames: in stance - D; in swing it fades within CARRY_FADE frames from each edge (minimum of the sum of squares
    of second differences together with two stance frames and zeros of mid-swing), further - 0 (mocap). A swing no longer than
    2 * CARRY_FADE - smooth over the whole swing."""
    import numpy as np
    S = set(D)
    out = dict(D)
    runs, run = [], []
    for f in frames:
        if f in S:
            if run:
                runs.append(run)
                run = []
        else:
            run.append(f)
    if run:
        runs.append(run)
    for run in runs:
        n, left, right = len(run), run[0] - 1 in S, run[-1] + 1 in S
        if left and right:
            zero = set(run[CARRY_FADE:n - CARRY_FADE]) if n > 2 * CARRY_FADE else set()
        elif left:
            zero = set(run[CARRY_FADE:])
        elif right:
            zero = set(run[:max(n - CARRY_FADE, 0)])
        else:
            zero = set(run)
        out.update({f: 0.0 for f in zero})
        free = [f for f in run if f not in zero]
        if not free:
            continue
        idx = {f: i for i, f in enumerate(free)}
        fixed = {f: 0.0 for f in zero}
        fixed.update({f: D[f] for f in (run[0] - 2, run[0] - 1, run[-1] + 1, run[-1] + 2) if f in S})
        A, b = [], []
        for c in range(run[0] - 1, run[-1] + 2):
            terms = ((c - 1, 1.0), (c, -2.0), (c + 1, 1.0))
            if any(f not in idx and f not in fixed for f, _ in terms) or all(f not in idx for f, _ in terms):
                continue
            row, rhs = np.zeros(len(free)), 0.0
            for f, w in terms:
                if f in idx:
                    row[idx[f]] += w
                else:
                    rhs -= w * fixed[f]
            A.append(row)
            b.append(rhs)
        A = np.array(A).reshape(-1, len(free))
        b = np.array(b)
        x = np.linalg.solve(A.T @ A + lam * np.eye(len(free)), A.T @ b)
        out.update({f: float(x[idx[f]]) for f in free})
    return out


# 1.31 (09.11, "right front jumps"): the stance correction faded per channel. At the shoulder of the front leg (upLegFront, order
# zyx) in stance the Y angle is 80-97°, near gimbal lock: fitting the IK pose (Newton) at the same pose drove X and Z to hundreds of
# degrees in opposite directions (max_shift_deg up to 3063 vs the usual 40-85), and fading per channel over CARRY_FADE frames
# spun the shoulder 1-2 turns - the rig hoof up to 115 cm from the mocap hoof (ID_2 0013, RF, lift-off at 1298 and 1366).
# Now for a control with three rotation axes the rotation fades (IK pose against mocap), the angles in a frame are those closest to the mocap.
# Six PFERD recordings on two cameras, vs 1.30, at the coronet: hoof jumps / jerks 350 / 198 -> 310 / 152 (RF
# 172 / 89 -> 141 / 57, LF 127 / 79 -> 119 / 65, hind as in 1.30; ID_2 0013 RF 21 / 24 -> 0 / 0), flyaways of the tip of the
# front hoof (40 cm farther than usual) 11 -> 5 (in 1.28 - 4), knee clicks 958 -> 960, sliding and swing as
# in 1.30. Remaining: where the shoulder Y in stance crosses 90°, the angle curves step by ~165° (the pose in the frame is right), ~5 per recording.
def _carry_fade_rot(ctrl: str, rp: list, F: dict, M: dict, stance: list, frames: list) -> tuple:
    """Control with three rotation axes: the stance correction is a rotation (IK pose against mocap in the control's parent axes), not an
    angle difference. The rotation vector fades like channels (_carry_spline); angles on correction spans are a path through equal
    triples of this rotation without flips (_carry_euler_path), outside them - mocap. -> ({channel: values per frame},
    largest correction angle, °)."""
    order = cmds.getAttr(ctrl + ".rotateOrder")
    idx = [("rx", "ry", "rz").index(pl.rsplit(".", 1)[1]) for pl in rp]

    def eul(src, f):
        v = [0.0, 0.0, 0.0]
        for pl, i in zip(rp, idx):
            v[i] = math.radians(src[pl][f])
        return om.MEulerRotation(v[0], v[1], v[2], order)
    rv = [{}, {}, {}]
    for f in stance:
        v = _rotvec(eul(F, f).asMatrix().inverse() * eul(M, f).asMatrix())
        for k in range(3):
            rv[k][f] = math.degrees(v[k])
    off = [_carry_spline(rv[k], frames) for k in range(3)]
    out, big = {pl: [] for pl in rp}, 0.0
    mid = EULER_MID[order]
    fe = {f: eul(F, f) for f in frames}
    tri = lambda e: (e.x, e.y, e.z)
    vals, run = {}, []

    def flush():
        if not run:
            return
        f0, f1 = run[0][0], run[-1][0]
        before = tri(fe[f0 - 1] if f0 - 1 in fe else fe[f0])
        after = tri(fe[f1 + 1] if f1 + 1 in fe else fe[f1])
        for (f, _), v in zip(run, _carry_euler_path([c for _, c in run], before, after)):
            vals[f] = v
        run.clear()
    for f in frames:
        w = om.MVector(*[math.radians(off[k][f]) for k in range(3)])
        a = w.length()
        big = max(big, math.degrees(a))
        if a > 1e-9:
            e = om.MEulerRotation.decompose(fe[f].asMatrix() * om.MQuaternion(a, w.normal()).asMatrix(), order).closestSolution(fe[f])
            run.append((f, _carry_euler_cands(e, mid)))
        else:
            flush()
            vals[f] = tri(fe[f])
    flush()
    for f in frames:
        for pl, i in zip(rp, idx):
            out[pl].append(math.degrees(vals[f][i]))
    return out, big


# 1.32 (09.11, "steps on the shoulder curves"): in 1.31 the angles of a control with three axes were taken closest to the mocap of the same frame. At
# the shoulder (order zyx, middle axis Y) in stance Y is about 90°, and the closest was now one, now another Euler solution
# (x+180, 180−y, z+180): at the edge of stance the curves flipped by ~165° and back after 4 frames (the pose in the frames is the same).
# Now on each correction span the angles are a path through equal triples of one rotation with the smallest steps (Viterbi), the edges
# are tied to the real mocap values (no 360° step at the joint), outside spans - the mocap as it was. Six PFERD recordings
# on two cameras, vs 1.31: flips 4 -> 0, steps over 120° at stance 9 -> 0, over 60° at stance (front)
# 18 -> 9; the pose without phase keys is the same (0.000 cm), angles change only in frames of former flips (2-8 per recording).
# Remaining: where the shoulder Y passes near 90°, X and Z turn in different directions up to 110° per frame (the pose nearly stands) - this is
# gimbal lock of order zyx; with order xzy the mean shoulder angle on the six recordings is no more than 75°.
EULER_MID = {0: 1, 1: 2, 2: 0, 3: 2, 4: 0, 5: 1}     # rotateOrder -> middle axis (xyz -> y, ..., zyx -> y)


def _carry_euler_cands(e, mid: int) -> list:
    """Angle triples of one rotation e (MEulerRotation, closest to the mocap) for _carry_euler_path: itself, itself with ±360°
    on the outer axes and the other solution (middle axis - π − angle) with ±180° on the outer axes. Radians, the first is e."""
    two = 2 * math.pi
    A = (e.x, e.y, e.z)
    ends = [k for k in range(3) if k != mid]
    out = []
    for i in (0, 1, -1):
        for j in (0, 1, -1):
            v = list(A)
            v[ends[0]] += two * i
            v[ends[1]] += two * j
            out.append(tuple(v))
    b = e.alternateSolution()
    B = [A[k] + ((v - A[k] + math.pi) % two - math.pi) for k, v in enumerate((b.x, b.y, b.z))]
    for s0 in (0, 1):
        for s1 in (0, 1):
            v = list(B)
            for s, k in ((s0, ends[0]), (s1, ends[1])):
                if s:
                    v[k] -= two * (1.0 if v[k] > A[k] else -1.0)
            out.append(tuple(v))
    return out


def _carry_euler_path(cands: list, before: tuple, after: tuple) -> list:
    """Angles on a correction span: in each frame one of the triples cands[i] (the same rotation), the path has the smallest
    sum of squares of steps of the real values between frames together with the step from the mocap frame before and to the frame after (Viterbi).
    On a tie - the triple closest to the mocap. -> [(x, y, z) per frame], radians."""
    cost = lambda u, v: (v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2 + (v[2] - u[2]) ** 2
    acc, back = [cost(before, c) for c in cands[0]], []
    for i in range(1, len(cands)):
        prev, nxt, bp = cands[i - 1], [], []
        for c in cands[i]:
            best, arg = None, 0
            for k, q in enumerate(prev):
                v = acc[k] + cost(q, c)
                if best is None or v < best:
                    best, arg = v, k
            nxt.append(best)
            bp.append(arg)
        acc = nxt
        back.append(bp)
    acc = [acc[k] + cost(c, after) for k, c in enumerate(cands[-1])]
    k = min(range(len(acc)), key=lambda j: (acc[j], j))
    path = [k]
    for bp in reversed(back):
        k = bp[k]
        path.append(k)
    path.reverse()
    return [c[k] for c, k in zip(cands, path)]


def _carry_write(plug: str, frames: list, vals: list) -> None:
    """Channel keys on every frame of frames (the curve is rewritten entirely)."""
    from maya.api import OpenMayaAnim as oma
    cc = _time_curves(plug)
    if not cc:
        cmds.setKeyframe(plug, t=frames[0], value=vals[0])
        cc = _time_curves(plug)
    sel = om.MSelectionList()
    sel.add(cc[0])
    fn = oma.MFnAnimCurve(sel.getDependNode(0))
    unit = om.MTime.uiUnit()
    ang = fn.animCurveType == oma.MFnAnimCurve.kAnimCurveTA
    ta, va = om.MTimeArray(), om.MDoubleArray()
    for f, v in zip(frames, vals):
        ta.append(om.MTime(f, unit))
        va.append(math.radians(v) if ang else v)
    fn.addKeys(ta, va, oma.MFnAnimCurve.kTangentLinear, oma.MFnAnimCurve.kTangentLinear, False)


def _carry_rest(rig_ns: str, sw_state: dict) -> dict:
    """Rest pose (controls at zero): rotations and positions in world of the FK joints of the pairs with the FK switch and of the IK joints with IK.
    On right legs the chains in rest pose are rotated differently (carpus 180°) - the rest correction is needed. -> {joint: (rotation, point)}."""
    out = {}
    legs = {a: d for a, d in sw_state.items() if d.get("group") == "legs" and d.get("fk") is not None and d.get("ik") is not None
            and not cmds.getAttr(a, lock=True)}
    for k, mode in enumerate(("fk", "ik")):
        for a, d in legs.items():
            cmds.setAttr(a, d[mode])
        for s in ("l", "r"):
            for rows in CARRY_PAIRS.values():
                for _, prs in rows:
                    for pr in prs:
                        n = _n(rig_ns, f"{s}_{pr[k]}")
                        if cmds.objExists(n):
                            m = _wmatrix(n)
                            out[n] = (_rot(m), _pos(m))
    for a, d in legs.items():
        cmds.setAttr(a, d["fk"])
    return out


def _carry_ik_to_fk(rig_ns: str, sw_state: dict, switches, t0, t1, rest: dict) -> dict:
    """Legs "mix": on stance frames (switch not FK) the FK controls go to the IK pose (solved with the FK switch: it rotates
    the root of the FK leg itself), the switch is exactly IK in stance and FK in swing; in swing - mocap + a correction fading
    within CARRY_FADE frames from the edges (_carry_spline; for a control with three axes the rotation fades - _carry_fade_rot)."""
    out = {"legs": {}, "extra_plugs": []}
    frames = list(range(int(t0), int(t1) + 1))
    for attr in sorted(switches):
        d = sw_state.get(attr) or {}
        node = attr.rsplit(".", 1)[0].split("|")[-1].split(":")[-1]
        side, kind = node.split("_", 1)[0], ("Front" if "Front" in node else "Back")
        crv = _time_curves(attr)
        if not crv or d.get("fk") is None or d.get("ik") is None or d["ik"] == d["fk"]:
            continue
        sv = _curve_values(crv[0])
        stance = [f for f in frames if (sv.get(f, d["fk"]) - d["fk"]) / (d["ik"] - d["fk"]) > 1e-3]
        if not stance:
            continue
        ctrls = []                                         # (control, r channels, pairs, t channels - only for the root)
        for i, (c, prs) in enumerate(CARRY_PAIRS[kind]):
            ctrl = _n(rig_ns, f"{side}_{c}")
            prs = [(_n(rig_ns, f"{side}_{a}"), _n(rig_ns, f"{side}_{b}")) for a, b in prs]
            if cmds.objExists(ctrl) and all(cmds.objExists(x) and x in rest for pr in prs for x in pr):
                rp = [f"{ctrl}.r{a}" for a in _free_axes(ctrl, "r")]
                tp = [f"{ctrl}.t{a}" for a in _free_axes(ctrl, "t")] if i == 0 else []
                if rp or tp:
                    ctrls.append((ctrl, rp, prs, tp))
        F = {}
        for ctrl, rp, _, tp in ctrls:
            for pl in rp + tp:
                cc = _time_curves(pl)
                kv = _curve_values(cc[0]) if cc else {}
                if any(f not in kv for f in frames):
                    kv = {f: cmds.getAttr(pl, time=f) for f in frames} if cc else {f: cmds.getAttr(pl) for f in frames}
                F[pl] = kv
        M = {pl: {} for pl in F}
        worst, worst_t, bad = 0.0, 0.0, 0
        roff = {a: rest[a][0] * rest[b][0].inverse() for _, _, prs, _ in ctrls for a, b in prs}
        poff = {a: rest[a][1] - rest[b][1] for _, _, prs, _ in ctrls for a, b in prs}
        th0 = lambda pls, f: [F[pl][f] + (M[pl][f - 1] - F[pl][f - 1] if f - 1 in M[pl] else 0.0) for pl in pls]
        for f in stance:
            cmds.currentTime(f, update=True)
            cmds.setAttr(attr, d["ik"])
            tq = {a: _quat(roff[a] * _rot(_wmatrix(b))) for _, _, prs, _ in ctrls for a, b in prs}
            tpos = {a: _pos(_wmatrix(b)) + poff[a] for _, _, prs, _ in ctrls for a, b in prs}
            cmds.setAttr(attr, d["fk"])
            for ctrl, rp, prs, tp in ctrls:
                for rnd in range(2 if tp else 1):
                    if tp:                                     # leg root - to the place of the IK root
                        th, e = _carry_newton(tp, _carry_pos_res(tp, prs[0][0], tpos[prs[0][0]]),
                                              th0(tp, f) if rnd == 0 else [cmds.getAttr(pl) for pl in tp])
                        for pl, v in zip(tp, th):
                            M[pl][f] = v
                        worst_t = max(worst_t, e)
                    if rp:
                        res = _carry_rot_res(rp, prs, [tq[a] for a, _ in prs])
                        th, e = _carry_newton(rp, res, th0(rp, f) if rnd == 0 else [cmds.getAttr(pl) for pl in rp])
                        if e > 1.0:                            # did not converge from the previous frame - from the mocap
                            th2, e2 = _carry_newton(rp, res, [F[pl][f] for pl in rp])
                            if e2 < e:
                                th, e = th2, e2
                            else:
                                res(th)
                            bad += e > 1.0
                        for pl, v in zip(rp, th):
                            M[pl][f] = v
                        worst = max(worst, e)
        Sset = set(stance)
        _carry_write(attr, frames, [d["ik"] if f in Sset else d["fk"] for f in frames])
        shift = 0.0
        for ctrl, rp, _, tp in ctrls:
            rot = _carry_fade_rot(ctrl, rp, F, M, stance, frames) if len(rp) == 3 else None
            for pl in rp + tp:
                if rot and pl in rp:
                    vals, sh = rot[0][pl], rot[1]
                else:
                    off = _carry_spline({f: M[pl][f] - F[pl][f] for f in stance}, frames)
                    vals, sh = [F[pl][f] + off[f] for f in frames], max(abs(off[f]) for f in frames)
                shift = max(shift, sh) if pl in rp else shift
                _carry_write(pl, frames, vals)
                if ctrl.endswith(("fToeFront", "fToeBack")) or pl in tp:
                    out["extra_plugs"].append(pl)
        out["legs"][node] = {"stance": len(stance), "worst_deg": round(worst, 3), "worst_cm": round(worst_t, 3), "bad": bad,
                              "max_shift_deg": round(shift, 1),
                              "rest_deg": {a.split(":")[-1]: round(_angle_deg(m), 1) for a, m in roff.items() if _angle_deg(m) > .5},
                              "rest_cm": {a.split(":")[-1]: round(v.length(), 2) for a, v in poff.items() if v.length() > .05}}
    cmds.currentTime(frames[0], update=True)
    return out


def _hold_keys(hoof: str, ns: str, min_len: int = HOLD_FRAMES, ramp: int = HOLD_RAMP) -> dict:
    """Stances by track_<hoof>.contact of the mocap scene: {frame: weight 0..1} - 1 inside a stance no shorter than min_len,
    edges - ramp frames (a short stance - a peak in the middle); empty - no locator or no such stances."""
    track = _n(ns, "track_" + hoof.split("|")[-1].split(":")[-1])
    cc = _time_curves(track + ".contact") if cmds.objExists(track) else []
    if not cc:
        return {}
    con = _curve_values(cc[0])
    fr = sorted(con)
    on = [f for f in fr if con[f] >= 0.5]
    for a, b in zip(on, on[1:]):                             # a gap without a step - stance
        if 1 < b - a <= GAP_FRAMES + 1:
            p0 = _pos(_wmatrix(hoof, a))
            if max((_pos(_wmatrix(hoof, f)) - p0).length() for f in range(a + 1, b + 1)) < GAP_MOVE_CM:
                con.update({f: 1.0 for f in range(a + 1, b)})
    out, run = {}, []
    for f in fr + [None]:
        if f is not None and con[f] >= 0.5 and (not run or f == run[-1] + 1):
            run.append(f)
            continue
        if len(run) >= min_len:
            a, b = run[0], run[-1]
            if a + ramp <= b - ramp:
                out.update({a - 1: 0.0, a + ramp: 1.0, b - ramp: 1.0, b + 1: 0.0})
            else:
                out.update({a - 1: 0.0, (a + b) // 2: 1.0, b + 1: 0.0})
        run = [f] if f is not None and con[f] >= 0.5 else []
    return out


def _stance_weight(hoof: str, ns: str, short: str, scale: float) -> tuple:
    """Stance weight by the mocap hoof height above the floor: remapValue.outValue - 0 on the ground (below HOOF_STANCE_CM),
    1 in swing (above HOOF_SWING_CM); in a long stance (_hold_keys) - 0 at any height; reverse.outputX - the opposite.
    One per foot (names by control). -> (rv, rev)."""
    rv, rev = _n(ns, short + CON_TAG + "swing"), _n(ns, short + CON_TAG + "stance")
    if cmds.objExists(rv) and cmds.objExists(rev):
        return rv, rev
    dm = cmds.createNode("decomposeMatrix", name=_n(ns, short + CON_TAG + "hoof"))
    cmds.connectAttr(hoof + ".worldMatrix[0]", dm + ".inputMatrix")
    hold = _hold_keys(hoof, ns)
    rh = cmds.createNode("remapValue", name=rv if not hold else _n(ns, short + CON_TAG + "swing_h"))
    cmds.setAttr(rh + ".inputMin", HOOF_STANCE_CM * scale)
    cmds.setAttr(rh + ".inputMax", HOOF_SWING_CM * scale)
    cmds.connectAttr(dm + ".outputTranslateY", rh + ".inputValue")
    rv = rh
    if hold:                                    # swing = by height · (1 − long stance)
        hn = cmds.createNode("remapValue", name=_n(ns, short + CON_TAG + "hold"))
        cmds.setAttr(hn + ".outputMin", 1.0)
        cmds.setAttr(hn + ".outputMax", 0.0)
        for f, v in sorted(hold.items()):
            cmds.setKeyframe(hn, attribute="inputValue", t=f, value=v, inTangentType="linear", outTangentType="linear")
        md = cmds.createNode("multiplyDivide", name=_n(ns, short + CON_TAG + "swing_hold"))
        cmds.connectAttr(rh + ".outValue", md + ".input1X")
        cmds.connectAttr(hn + ".outValue", md + ".input2X")
        rv = cmds.createNode("remapValue", name=_n(ns, short + CON_TAG + "swing"))
        cmds.connectAttr(md + ".outputX", rv + ".inputValue")
    rev = cmds.createNode("reverse", name=rev)
    cmds.connectAttr(rv + ".outValue", rev + ".inputX")
    return rv, rev


def _knee_lock_weight(rev: str, root: str, top: str, mid: str, end: str, ns: str, short: str) -> str:
    """Carpus lock weight: the larger of "in stance" (rev.outputX) and "mocap carpus is straight" - the ratio
    |top - end| / (|top - mid| + |mid - end|) (= sin(angle/2) for equal links; links - by the rest frame),
    0 at CARPUS_FREE_DEG, 1 from CARPUS_LOCK_DEG, - multiplied by "mocap leg is short" (|root - end| to rest:
    1 up to LOCK_SHORT_FULL, 0 from LOCK_SHORT_NONE). Call on the rest frame. -> output attribute (condition.outColorR)."""
    db = cmds.createNode("distanceBetween", name=_n(ns, short + CON_TAG + "carpus_d"))
    cmds.connectAttr(top + ".worldMatrix[0]", db + ".inMatrix1")
    cmds.connectAttr(end + ".worldMatrix[0]", db + ".inMatrix2")
    seg = (om.MVector(_pos(_wmatrix(top)) - _pos(_wmatrix(mid))).length()
           + om.MVector(_pos(_wmatrix(mid)) - _pos(_wmatrix(end))).length())
    md = cmds.createNode("multiplyDivide", name=_n(ns, short + CON_TAG + "carpus_k"))
    cmds.connectAttr(db + ".distance", md + ".input1X")
    cmds.setAttr(md + ".input2X", 1.0 / max(seg, 1e-6))
    rv = cmds.createNode("remapValue", name=_n(ns, short + CON_TAG + "carpus_straight"))
    cmds.setAttr(rv + ".inputMin", math.sin(math.radians(CARPUS_FREE_DEG) / 2))
    cmds.setAttr(rv + ".inputMax", math.sin(math.radians(CARPUS_LOCK_DEG) / 2))
    cmds.connectAttr(md + ".outputX", rv + ".inputValue")
    dl = cmds.createNode("distanceBetween", name=_n(ns, short + CON_TAG + "leg_d"))
    cmds.connectAttr(root + ".worldMatrix[0]", dl + ".inMatrix1")
    cmds.connectAttr(end + ".worldMatrix[0]", dl + ".inMatrix2")
    rl = cmds.createNode("remapValue", name=_n(ns, short + CON_TAG + "leg_short"))
    leg = om.MVector(_pos(_wmatrix(root)) - _pos(_wmatrix(end))).length()
    cmds.setAttr(rl + ".inputMin", LOCK_SHORT_FULL * leg)
    cmds.setAttr(rl + ".inputMax", LOCK_SHORT_NONE * leg)
    cmds.setAttr(rl + ".outputMin", 1.0)
    cmds.setAttr(rl + ".outputMax", 0.0)
    cmds.connectAttr(dl + ".distance", rl + ".inputValue")
    mw = cmds.createNode("multiplyDivide", name=_n(ns, short + CON_TAG + "carpus_w"))
    cmds.connectAttr(rv + ".outValue", mw + ".input1X")
    cmds.connectAttr(rl + ".outValue", mw + ".input2X")
    cn = cmds.createNode("condition", name=_n(ns, short + CON_TAG + "carpus_lock"))
    cmds.setAttr(cn + ".operation", 2)                                   # greater
    cmds.connectAttr(rev + ".outputX", cn + ".firstTerm")
    cmds.connectAttr(mw + ".outputX", cn + ".secondTerm")
    cmds.connectAttr(rev + ".outputX", cn + ".colorIfTrueR")
    cmds.connectAttr(mw + ".outputX", cn + ".colorIfFalseR")
    return cn + ".outColorR"


def _ground_pin(pin: str, ground_y: float, rv: str, ns: str, short: str) -> str:
    """IK foot: x, z - from pin (mocap fetlock), height - a blend of "on the floor, as in the rig rest pose" (ground_y) and the height of
    pin by the swing weight rv. -> foot target locator."""
    out = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_ground"))[0], _pins_group(ns))[0]
    cmds.pointConstraint(pin, out, mo=False, skip="y")
    bc = cmds.createNode("blendColors", name=_n(ns, short + CON_TAG + "ground"))
    cmds.connectAttr(rv + ".outValue", bc + ".blender")
    cmds.connectAttr(pin + ".translateY", bc + ".color1R")
    cmds.setAttr(bc + ".color2R", ground_y)
    cmds.connectAttr(bc + ".outputR", out + ".translateY")
    return out


# 1.30 (09.11, "hooves in swing"): the FK leg bones in "world" copied the whole mocap joint rotation, together with the twist
# around the bone, which the solver does not see from points. The rig bone is not on the mocap axis, and this twist became swing:
# ID_4 0011, left hind - where the rig hock jumps, the mocap stifle twists at 20°/frame (otherwise
# 4.6°), the rig shank turns 30°/frame against 15° for the mocap. Now the bone looks at the next joint of the
# mocap, the twist - by the pelvis heading (like the hoof in 1.26). Six PFERD recordings on two cameras, vs 1.29, at the coronet:
# hoof jumps / jerks 454 / 289 -> 350 / 198 (left hind 102 -> 28, right front 165 -> 172), knee clicks
# 1133 -> 958, sliding in stance and departure from the mocap in swing as in 1.29. Hoof jumps since 1.30 are counted at the coronet
# (the rig's toeFront_joint / toeBack_joint): the tip of the rig hoof is 8 cm farther than the mocap hoof point and on a fast bend always
# overtook it - by the tip in 1.29 it was 797.
BONE_AIM_CHILD = {"shoulder": "elbow", "elbow": "carpus", "hip": "stifle", "stifle": "hock", "hock": "fetlock_back"}


def _bone_child(mocap: str, ns: str):
    """Next mocap joint for a leg bone (BONE_AIM_CHILD) or None."""
    side, _, j = mocap.partition("_")
    c = BONE_AIM_CHILD.get(j)
    n = _n(ns, f"{side}_{c}") if c else None
    return n if n and cmds.objExists(n) else None


def _bone_aim_orient(ctrl: str, src: str, child: str, mroot: str, ns: str, skipr) -> list:
    """FK leg bone: direction - from mocap joint src to the next child, twist around the bone - by the mocap pelvis
    heading (the heading X axis is across the body), not the twist of the mocap joint: the solver does not see it from points. In the rest
    frame the control does not move (the offset is a child node). -> [constraint, helper nodes]."""
    short = ctrl.split("|")[-1].split(":")[-1]
    w_ctrl = _rot(_wmatrix(ctrl))
    grp = _pins_group(ns)
    head = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_head"))[0], grp)[0]
    cmds.setAttr(head + ".rotateOrder", 2)                     # zxy: Y last - without X/Z the heading remains
    cmds.orientConstraint(mroot, head, mo=False, skip=["x", "z"])
    bone = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_bone"))[0], grp)[0]
    cmds.pointConstraint(src, bone, mo=False)
    cmds.aimConstraint(child, bone, mo=False, aimVector=(0.0, -1.0, 0.0), upVector=(1.0, 0.0, 0.0),
                       worldUpType="objectrotation", worldUpObject=head, worldUpVector=(1.0, 0.0, 0.0))
    off = _offset_child(bone, _n(ns, short + "_bone_off"), w_ctrl)
    oc = cmds.orientConstraint(off, ctrl, mo=False, skip=skipr, name=_con_name(ctrl, "orient"))[0]
    return [oc, head, bone]


def _hoof_flat_orient(ctrl: str, src: str, hoof: str, mroot: str, ns: str, scale: float, skipr) -> list:
    """IK foot rotation: on the ground - flat to the floor (rig foot rotation in rest + mocap pelvis heading), in swing - the tilt of
    the mocap pastern forward-backward (only around the body's transverse axis). Two orientConstraint targets with the same
    rotation in the rest frame (offsets - locators), weights - by the mocap hoof height (remapValue).
    -> [constraint, helper nodes]."""
    short = ctrl.split("|")[-1].split(":")[-1]
    w_ctrl = _rot(_wmatrix(ctrl))
    grp = _pins_group(ns)
    flat = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_flat"))[0], grp)[0]
    cmds.setAttr(flat + ".rotateOrder", 2)                     # zxy: Y last - without X/Z the heading remains
    cmds.pointConstraint(src, flat, mo=False)                  # at the mocap fetlock joint
    track = _n(ns, "track_" + hoof.split("|")[-1].split(":")[-1])  # v2: hoof heading, in stance - from the moment of planting
    cmds.orientConstraint(track if cmds.objExists(track) else mroot, flat, mo=False, skip=["x", "z"])
    # tilt: a locator under the "flat" one (heading axes: X - across the body), looks at the hoof, rotates only about X
    fol = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_pitch"))[0], flat, relative=True)[0]
    aim = _pos(_wmatrix(hoof)) - _pos(_wmatrix(src))
    a_loc = om.MVector(*[aim * om.MVector(*[_rot(_wmatrix(flat))[4 * i + k] for k in range(3)]) for i in range(3)])
    if a_loc.length() < 1e-6:
        a_loc = om.MVector(0.0, -1.0, 0.0)
    a_loc = a_loc.normal()
    cmds.aimConstraint(hoof, fol, mo=False, aimVector=(a_loc.x, a_loc.y, a_loc.z), upVector=(1.0, 0.0, 0.0),
                       worldUpType="objectrotation", worldUpObject=flat, worldUpVector=(1.0, 0.0, 0.0),
                       skip=["y", "z"])
    t_flat = _offset_child(flat, _n(ns, short + "_flat_off"), w_ctrl)
    t_fol = _offset_child(fol, _n(ns, short + "_pitch_off"), w_ctrl)
    oc = cmds.orientConstraint(t_flat, t_fol, ctrl, mo=False, skip=skipr, name=_con_name(ctrl, "orient"))[0]
    cmds.setAttr(oc + ".interpType", 2)                        # shortest
    w_flat, w_fol = cmds.orientConstraint(oc, q=True, weightAliasList=True)
    rv, rev = _stance_weight(hoof, ns, short, scale)
    cmds.connectAttr(rv + ".outValue", f"{oc}.{w_fol}", force=True)
    cmds.connectAttr(rev + ".outputX", f"{oc}.{w_flat}", force=True)
    return [oc, flat, fol]


def _pole_body(ctrl: str, knee: str, mroot: str, ns: str, scale: float, skipt) -> list:
    """IK knee: point = middle of the mocap line "leg start - fetlock" + offset in mocap pelvis axes - such
    that in the rest frame the control stays in place (but no closer than POLE_MIN_CM · scale to the leg line).
    -> [constraint, helper nodes] or [] (no joints)."""
    short = ctrl.split("|")[-1].split(":")[-1]
    base = knee.split(":")[-1].split("|")[-1]
    side, kname = base.split("_", 1)
    if kname not in KNEE_CHAIN:
        return []
    root, end = (_n(ns, f"{side}_{x}") for x in KNEE_CHAIN[kname])
    if not (cmds.objExists(root) and cmds.objExists(end)):
        return []
    grp = _pins_group(ns)
    mid = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_legmid"))[0], grp)[0]
    cmds.pointConstraint(root, end, mid, mo=False)
    cmds.orientConstraint(mroot, mid, mo=False)
    p_ctrl, p_mid = _pos(_wmatrix(ctrl)), _pos(_wmatrix(mid))
    u = _pos(_wmatrix(end)) - _pos(_wmatrix(root))
    u = u.normal() if u.length() > 1e-6 else om.MVector(0.0, -1.0, 0.0)
    d = p_ctrl - p_mid
    d_par = u * (d * u)
    d_perp = d - d_par
    need = POLE_MIN_CM * scale
    if d_perp.length() < need:
        if d_perp.length() > 1e-3:
            d_perp = d_perp.normal() * need
        else:                                                      # point on the leg line: forward along the body
            fz = om.MVector(*[_rot(_wmatrix(mroot))[8 + k] for k in range(3)])
            d_perp = (fz - u * (fz * u)).normal() * need
    d = d_par + d_perp
    off = cmds.parent(cmds.spaceLocator(name=_n(ns, short + "_pole"))[0], mid, relative=True)[0]
    R = _rot(_wmatrix(mid)).inverse()
    loc = om.MVector(*[d * om.MVector(R[k], R[4 + k], R[8 + k]) for k in range(3)])
    cmds.setAttr(off + ".t", loc.x, loc.y, loc.z, type="double3")
    con = cmds.pointConstraint(off, ctrl, mo=False, skip=skipt, name=_con_name(ctrl, "pos"))[0]
    return [con, mid]


def _pin(src: str, mroot: str | None, name: str, ns: str, lift: float = 0.0) -> str:
    """Locator at mocap joint src (+ lift cm up); rotation - as the mocap body mroot (None - no rotation).
    Lies in the group <ns>:retarget_pins (without scale), removed by the next transfer."""
    loc = cmds.spaceLocator(name=_n(ns, name))[0]
    loc = cmds.parent(loc, _pins_group(ns))[0]
    cmds.pointConstraint(src, loc, mo=False, offset=(0.0, lift, 0.0))
    if mroot:
        cmds.orientConstraint(mroot, loc, mo=False)
    return loc


def _follow_pin(src: str, base: str, rig_base: str, rig_end: str, mroot: str, ns: str, name: str,
                absolute: bool = False) -> str:
    """Point for "follow": the mocap vector base -> src (neck base -> head) in body axes mroot, rotated and
    scaled so that in the rest frame it lies on the rig vector rig_base -> rig_end, - from the rig neck base
    rig_base (it moves with the rig back). The rig neck bends and stretches like the mocap's; in rest the point is at rig_end.
    absolute (1.17) - without the rest rotation: the direction base -> src as in the mocap, the length - the rig's (rest scale).
    In the rig rest pose the neck is raised by 59°, the mocap's by 26°: with the rest rotation the rig neck is always 33° above the mocap's -
    for a grazing horse (mocap −61°) only −31°, the head hangs, the middle of the rig neck is horizontal (scene 01.11).
    1.28: the final point is shifted toward joint src by the fraction HEAD_REACH.
    No base / rig_base - just joint src in body axes. -> locator (the control follows it - parentConstraint)."""
    if not all(x and cmds.objExists(x) for x in (base, rig_base, rig_end)):
        return _pin(src, mroot, name=f"{name}_pin", ns=ns)
    mframe = _pin(base, mroot, name=f"{name}_mbase", ns=ns)          # mocap neck base, body axes
    raw = cmds.parent(cmds.spaceLocator(name=_n(ns, f"{name}_raw"))[0], mframe, relative=True)[0]
    cmds.pointConstraint(src, raw, mo=False)                         # mocap head in these axes
    rframe = _pin(rig_base, mroot, name=f"{name}_rbase", ns=ns)      # rig neck base, same axes
    turn = cmds.parent(cmds.group(empty=True, name=_n(ns, f"{name}_turn")), rframe, relative=True)[0]
    out = cmds.parent(cmds.spaceLocator(name=_n(ns, f"{name}_pin"))[0], turn, relative=True)[0]
    cmds.connectAttr(raw + ".t", out + ".t")
    inv = _wmatrix(mframe).inverse()                                 # world -> body axes (vectors - without shift)
    vm = om.MVector(_pos(_wmatrix(src)) - _pos(_wmatrix(base))) * inv
    vr = om.MVector(_pos(_wmatrix(rig_end)) - _pos(_wmatrix(rig_base))) * inv
    if vm.length() > 1e-6 and vr.length() > 1e-6:                    # rest: mocap vector -> rig vector
        if not absolute:
            e = om.MQuaternion(vm.normal(), vr.normal()).asEulerRotation()
            cmds.setAttr(turn + ".r", math.degrees(e.x), math.degrees(e.y), math.degrees(e.z), type="double3")
        k = vr.length() / vm.length()
        cmds.setAttr(turn + ".s", k, k, k, type="double3")
    if HEAD_REACH <= 0.0:
        return out
    reach = cmds.parent(cmds.spaceLocator(name=_n(ns, f"{name}_reach"))[0], _pins_group(ns))[0]
    cmds.pointConstraint(out, reach, w=1.0 - HEAD_REACH, mo=False)
    cmds.pointConstraint(src, reach, w=HEAD_REACH, mo=False)
    cmds.orientConstraint(out, reach, mo=False)
    return reach


def _spine_line(preset: dict, rig_ns: str, mocap_ns: str, key: str = "spine_line") -> dict:
    """For "line": for each back (neck) control - a locator looking along its segment of the mocap line (points on the
    line - by length fraction, like the control and the next one on the rig line in rest; "up" - as the preset's up, none -
    at the first joint of the line). absolute - the locator such that a constraint without offset gives the control the segment direction as
    in the mocap (rig segment in rest -> mocap segment now), without the difference of rest poses. Call in the rest frame.
    -> {control (full name): (locator, absolute)}."""
    sl = preset.get(key) or {}
    mj = [_n(mocap_ns, n) for n in sl.get("mocap", [])]
    rj = [_n(rig_ns, n) for n in sl.get("rig", [])]
    ctr = [_n(rig_ns, n) for n in sl.get("controls", [])]
    if len(mj) < 2 or len(rj) < 2 or not ctr or not all(cmds.objExists(x) for x in mj + rj + ctr):
        return {}

    def lengths(nodes):
        pts = [_pos(_wmatrix(n)) for n in nodes]
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + (b - a).length())
        return pts, cum
    rp, rc = lengths(rj)
    mp, mc = lengths(mj)

    def frac(node):                                  # fraction of the rig back length at the joint nearest to the control
        q = _pos(_wmatrix(node))
        i = min(range(len(rp)), key=lambda k: (rp[k] - q).length())
        return rc[i] / rc[-1]
    fr = [frac(c) for c in ctr] + [1.0]
    grp = _pins_group(mocap_ns)

    def point_at(f, name):                           # point on the mocap line at fraction f of the length
        d = f * mc[-1]
        i = min(max(k for k in range(len(mc) - 1) if mc[k] <= d + 1e-9), len(mc) - 2)
        w = (d - mc[i]) / max(mc[i + 1] - mc[i], 1e-9)
        loc = cmds.parent(cmds.spaceLocator(name=_n(mocap_ns, name))[0], grp)[0]
        pc = cmds.pointConstraint(mj[i], mj[i + 1], loc, mo=False)[0]
        wa = cmds.pointConstraint(pc, q=True, weightAliasList=True)
        cmds.setAttr(f"{pc}.{wa[0]}", 1.0 - w)
        cmds.setAttr(f"{pc}.{wa[1]}", w)
        return loc
    def rig_at(f):                                   # point on the rig line (rest) at fraction f of the length
        d = f * rc[-1]
        i = min(max(k for k in range(len(rc) - 1) if rc[k] <= d + 1e-9), len(rc) - 2)
        w = (d - rc[i]) / max(rc[i + 1] - rc[i], 1e-9)
        return rp[i] * (1.0 - w) + rp[i + 1] * w
    up = _n(mocap_ns, sl["up"]) if sl.get("up") and cmds.objExists(_n(mocap_ns, sl["up"])) else mj[0]
    absolute = bool(sl.get("absolute"))
    out = {}
    for k, c in enumerate(ctr):
        short = c.split("|")[-1].split(":")[-1]
        a, b = point_at(fr[k], f"{short}_line_a"), point_at(fr[k + 1], f"{short}_line_b")
        cmds.aimConstraint(b, a, aimVector=(0, 0, 1), upVector=(0, 1, 0), worldUpType="objectrotation",
                           worldUpVector=(0, 1, 0), worldUpObject=up)
        if not absolute:
            out[c] = (a, False)
            continue
        dm = _pos(_wmatrix(b)) - _pos(_wmatrix(a))                  # mocap and rig segment in rest
        dr = rig_at(fr[k + 1]) - rig_at(fr[k])
        a0 = _rot(_wmatrix(a))
        rig0 = a0 * om.MQuaternion(dm.normal(), dr.normal()).asMatrix()   # "locator" looking along the rig segment
        off = _rot(_wmatrix(c)) * rig0.inverse()                    # control in the axes of such a locator
        out[c] = (_offset_child(a, _n(mocap_ns, f"{short}_line_abs"), off * a0), True)
    return out


def _align_group(mocap_ns: str, root: str) -> str:
    """Group above the mocap skeleton (created once), reset to identity: scale 1, shift 0."""
    grp_name = _n(mocap_ns, "retarget_align_grp")
    par = cmds.listRelatives(root, parent=True, fullPath=True)
    if par and par[0].split("|")[-1] == grp_name:
        grp = par[0]
    else:
        grp = cmds.group(empty=True, name=grp_name, world=True)
        grp = _long(grp)
        cmds.parent(root, grp)
    cmds.setAttr(grp + ".s", 1, 1, 1, type="double3")
    cmds.setAttr(grp + ".t", 0, 0, 0, type="double3")
    cmds.setAttr(grp + ".r", 0, 0, 0, type="double3")
    return grp


def _place_mocap(grp: str, root: str, preset: dict, rig_ns: str, scale: float, t0: float) -> None:
    """Scale from the floor (Y = 0 stays the floor), mocap pelvis in the rest frame - above the rig bone root_ref."""
    cmds.setAttr(grp + ".s", scale, scale, scale, type="double3")
    refs = preset.get("root_ref") or []
    refs = [refs] if isinstance(refs, str) else list(refs)
    pts = [_pos(_wmatrix(_n(rig_ns, x))) for x in refs if cmds.objExists(_n(rig_ns, x))]
    if pts:
        rx = sum(q.x for q in pts) / len(pts)
        rz = sum(q.z for q in pts) / len(pts)
        mp = _pos(_wmatrix(root, t0))
        cmds.setAttr(grp + ".t", rx - mp.x, 0.0, rz - mp.z, type="double3")


def _attach_video_cam(mocap_ns: str, grp: str, shift: list, t0: float | None = None) -> str | None:
    """The video camera (video_cam from the mocap scene) travels with the mocap: under the alignment group (scale and
    shift to the rig pelvis) and under its own group with the shift of the pelvis keys to the origin (shift: x, z) - so the view
    through it stays the view of the video camera on the animation. A repeated transfer - only new shift values.
    t0 - a key on the camera (position, rotation, focal length) at this frame: if you rotated the view through it, on a frame change it
    returns to its place (user 01.11)."""
    cam = _n(mocap_ns, "video_cam")
    if not cmds.objExists(cam):
        return None
    off_name = _n(mocap_ns, "video_cam_offset")
    if not cmds.objExists(off_name):
        off = cmds.group(empty=True, name=off_name, parent=grp)
    else:
        off = off_name
        if (cmds.listRelatives(off, parent=True, fullPath=True) or [""])[0] != grp:
            off = cmds.parent(off, grp, relative=True)[0]
    off = _long(off)
    cmds.setAttr(off + ".t", float(shift[0]), 0.0, float(shift[1]), type="double3")
    cmds.setAttr(off + ".r", 0, 0, 0, type="double3")
    cmds.setAttr(off + ".s", 1, 1, 1, type="double3")
    if (cmds.listRelatives(cam, parent=True, fullPath=True) or [""])[0] != off:
        cmds.parent(cam, off, relative=True)                  # own t/r - as in the file, in group axes
    if t0 is not None:
        cam = cmds.ls(cam, long=True)[0]
        for ch in ("tx", "ty", "tz", "rx", "ry", "rz"):
            if not _time_curves(f"{cam}.{ch}") and not cmds.getAttr(f"{cam}.{ch}", lock=True):
                cmds.setKeyframe(cam, attribute=ch, t=t0, value=cmds.getAttr(f"{cam}.{ch}"))
        for sh in cmds.listRelatives(cam, shapes=True, type="camera", fullPath=True) or []:
            if not _time_curves(f"{sh}.focalLength"):
                cmds.setKeyframe(sh, attribute="focalLength", t=t0, value=cmds.getAttr(f"{sh}.focalLength"))
    return cmds.ls(cam, long=True)[0]


def _shift_to_origin(root: str, t0: float, t1: float) -> list:
    """The 3d mocap stands where it was in the arena: shift the pelvis keys (from frame t0+1) so that the animation starts
    above the origin. The rest frame t0 is not touched."""
    if t1 <= t0:
        return [0.0, 0.0]
    shift = []
    for ax in ("x", "z"):
        plug = f"{root}.t{ax}"
        v = cmds.getAttr(plug, time=t0 + 1)
        rest = cmds.getAttr(plug, time=t0)
        d = rest - v
        cmds.keyframe(plug, edit=True, relative=True, valueChange=d, time=(t0 + 1, t1))
        shift.append(round(d, 2))
    return shift


def _bake_by_frames(plugs: list, t0: int, t1: int) -> None:
    """1.27: head position - per frame, in parallel evaluation, when the body is already in keys. With the engine off
    (_DGMode) the constraint gives wrong local t of the head control, and bakeResults writes them: ID_5 0004, frame 1: −1, −28, −275
    vs −1, 2, −0.5 (head jump 275 cm at frame 2), further 1-6 cm on each frame. The neck and other controls
    are baked exactly. The cause is in the coupling of this rig with the DG, not figured out, but the live constraint in parallel is right."""
    if not plugs:
        return
    vals = {p: [] for p in plugs}
    mode = cmds.evaluationManager(q=True, mode=True)[0]
    cmds.evaluationManager(mode="parallel")
    try:
        for t in range(int(t0), int(t1) + 1):
            cmds.currentTime(t, update=True)
            for p in plugs:
                vals[p].append(cmds.getAttr(p))
    finally:
        cmds.evaluationManager(mode=mode)
    for p in plugs:
        for c in set(cmds.listConnections(p, s=True, d=False, type="constraint") or []):
            cmds.delete(c)
    for p in plugs:
        for k, v in enumerate(vals[p]):
            cmds.setKeyframe(p, time=int(t0) + k, value=v)


def _bake_driven(r: dict, rig_ns: str, mocap_ns: str, t0: float, t1: float) -> str:
    """A control that rotates a bone not directly (heelFront: the carpus is split into two joints by 0.5).
    Needs the bone rotation relative to the parent E = D_bone · D_parent⁻¹ (world axes in rest) - as the mocap's.
    J - "E per degree of control" on each free axis, measured in rest; control angles = J⁻¹ · E_mocap
    (exact for bending about one axis, approximate for small sideways rotations)."""
    ctrl = _n(rig_ns, r["control"])
    ref, refp = _n(rig_ns, r.get("ref", "")), _n(rig_ns, r.get("ref_parent", ""))
    src = _n(mocap_ns, r["mocap"])
    srcp = cmds.listRelatives(src, parent=True, fullPath=True)
    if not (r.get("ref") and r.get("ref_parent") and cmds.objExists(ref) and cmds.objExists(refp) and srcp):
        return "no ref / ref_parent - skipped"
    axes = _free_axes(ctrl, "r")
    if not axes:
        return "axes are locked - skipped"
    cmds.currentTime(t0, update=True)
    rp0, rc0 = _rot(_wmatrix(refp)), _rot(_wmatrix(ref))

    def rel_rig():
        dp = _delta(rp0, _rot(_wmatrix(refp)))
        dc = _delta(rc0, _rot(_wmatrix(ref)))
        return _rotvec(dc * dp.inverse())
    cols = []                                         # bone rotation (° as a vector) per 1° of each free axis
    for ax in list(axes):
        plug = f"{ctrl}.r{ax}"
        v0 = cmds.getAttr(plug)
        cmds.setAttr(plug, v0 + PROBE_DEG)
        c = [math.degrees(x) / PROBE_DEG for x in rel_rig()]
        cmds.setAttr(plug, v0)
        if math.sqrt(sum(x * x for x in c)) < 0.05:   # this axis does not rotate the bone - not keyed
            axes.remove(ax)
        else:
            cols.append(c)
    n = len(axes)
    if not n:
        return "control does not rotate the bone (check 0°) - skipped"
    P = _pinv(cols)
    if P is None:
        return "control does not rotate the bone (check 0°) - skipped"
    gain = sum(math.sqrt(sum(c * c for c in col)) for col in cols) / n
    if gain < 0.05:
        return f"control barely rotates the bone ({gain:.2f}°/°) - skipped"
    mp0, mc0 = _rot(_wmatrix(srcp[0], t0)), _rot(_wmatrix(src, t0))
    plugs = [f"{ctrl}.r{ax}" for ax in axes]
    v0 = [cmds.getAttr(pl) for pl in plugs]

    def rel_rig_at(theta):
        """E of the rig at control angles theta: computed in rest (E is relative to the parent, does not depend on time)."""
        for pl, a0, th in zip(plugs, v0, theta):
            cmds.setAttr(pl, a0 + th)
        dp = _delta(rp0, _rot(_wmatrix(refp)))
        dc = _delta(rc0, _rot(_wmatrix(ref)))
        return dc * dp.inverse()
    keys = {ax: [] for ax in axes}
    worst = 0.0
    prev_theta = None
    try:
        for t in range(int(t0), int(t1) + 1):
            dp = _delta(mp0, _rot(_wmatrix(srcp[0], t)))
            dc = _delta(mc0, _rot(_wmatrix(src, t)))
            Et = dc * dp.inverse()
            v = [math.degrees(x) for x in _rotvec(Et)]
            # start: the previous frame or the rest J; then Newton on the real rig (J at the current point),
            # the step shrinks if the residual grows; the best is taken
            th_lin = [sum(P[k][i] * v[i] for i in range(3)) for k in range(n)]
            cands = [th_lin] + ([prev_theta] if prev_theta is not None else [])
            left, theta, E, R = None, None, None, None
            for th in cands:
                E1 = rel_rig_at(th)
                R1 = Et * E1.inverse()
                l1 = _angle_deg(R1)
                if left is None or l1 < left:
                    left, theta, E, R = l1, th, E1, R1
            for _ in range(DRIVEN_ITER):
                if left < DRIVEN_TOL_DEG:
                    break
                Jc = []
                for k in range(n):
                    th = list(theta)
                    th[k] += 1.0
                    Jc.append([math.degrees(x) for x in _rotvec(rel_rig_at(th) * E.inverse())])
                Pk = _pinv(Jc)
                if Pk is None:
                    break
                res = [math.degrees(x) for x in _rotvec(R)]
                step = [sum(Pk[k][i] * res[i] for i in range(3)) for k in range(n)]
                moved = False
                for damp in (1.0, 0.5, 0.25):
                    th2 = [theta[k] + damp * step[k] for k in range(n)]
                    E2 = rel_rig_at(th2)
                    R2 = Et * E2.inverse()
                    l2 = _angle_deg(R2)
                    if l2 < left:
                        left, theta, E, R, moved = l2, th2, E2, R2, True
                        break
                if not moved:
                    break
            prev_theta = theta
            worst = max(worst, left)
            for k, ax in enumerate(axes):
                keys[ax].append((t, v0[k] + theta[k]))
    finally:
        for pl, a0 in zip(plugs, v0):
            cmds.setAttr(pl, a0)
    for ax in axes:
        plug = f"{ctrl}.r{ax}"
        for t, val in keys[ax]:
            cmds.setKeyframe(plug, time=t, value=val)
    return f"bone rotates {gain:.2f}° per 1° of control (axes {''.join(axes)}), residual up to {worst:.1f}°"


def _pinv(cols: list) -> list | None:
    """Pseudo-inverse (JᵀJ)⁻¹Jᵀ for J with columns cols (n of 3): -> n × 3; None - degenerate."""
    n = len(cols)
    G = [[sum(cols[a][i] * cols[b][i] for i in range(3)) for b in range(n)] for a in range(n)]
    Gi = _small_inverse(G)
    if Gi is None:
        return None
    return [[sum(Gi[a][b] * cols[b][i] for b in range(n)) for i in range(3)] for a in range(n)]


def _small_inverse(G: list) -> list | None:
    """Inverse of 1×1, 2×2 or 3×3 (G = JᵀJ, J in °/°); None if degenerate (the control axis rotates nothing)."""
    n = len(G)
    if n == 1:
        return [[1.0 / G[0][0]]] if abs(G[0][0]) > 1e-6 else None
    if n == 2:
        det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
        return [[G[1][1] / det, -G[0][1] / det], [-G[1][0] / det, G[0][0] / det]] if abs(det) > 1e-6 else None
    return _mat_inverse3(G)


# ------------------------------------------------------------------------------------------- check ---

def quality_report(preset: dict, rig_ns: str, mocap_ns: str, legs: str, t0: float, t1: float,
                   sw_state: dict | None = None) -> list:
    """For rows with ref: rig bone rotation (from rest) vs mocap bone rotation, ° (median and maximum
    over QA_FRAMES frames). For IK feet - also the rig joint shift from rest vs the mocap, cm."""
    out = []
    frames = sorted({int(round(t0 + 1 + (t1 - t0 - 1) * k / max(QA_FRAMES - 1, 1))) for k in range(QA_FRAMES)})
    rows = [r for r in active_rows(preset, legs) if r.get("ref") and cmds.objExists(_n(rig_ns, r["ref"]))
            and cmds.objExists(_n(mocap_ns, r["mocap"]))]
    modes = ["fk", "ik"] if legs in ("both", "mix") else [legs]
    for mode in modes:
        if sw_state:
            _set_switches(sw_state, mode)
        groups = ("body", mode) if mode == modes[0] else (mode,)
        sel = [r for r in rows if r.get("group", "body") in groups]
        cmds.currentTime(t0, update=True)
        base = [(_wmatrix(_n(rig_ns, r["ref"])), _wmatrix(_n(mocap_ns, r["mocap"]), t0)) for r in sel]
        errs = [[] for _ in sel]
        perr = [[] for _ in sel]
        for t in frames:
            cmds.currentTime(t, update=True)
            for k, r in enumerate(sel):
                rm0, mm0 = base[k]
                rm = _wmatrix(_n(rig_ns, r["ref"]))
                mm = _wmatrix(_n(mocap_ns, r["mocap"]), t)
                if r["mode"] != "pole":
                    dr = _delta(_rot(rm0), _rot(rm))
                    dm = _delta(_rot(mm0), _rot(mm))
                    errs[k].append(_angle_deg(dm.inverse() * dr))
                if r["mode"] == "ik":
                    perr[k].append(((_pos(rm) - _pos(rm0)) - (_pos(mm) - _pos(mm0))).length())
        for k, r in enumerate(sel):
            item = {"legs": mode, "mocap": r["mocap"], "control": r["control"], "ref": r["ref"], "mode": r["mode"]}
            e = sorted(errs[k])
            if e:
                item.update(deg_med=round(e[len(e) // 2], 1), deg_max=round(e[-1], 1))
            pe = sorted(perr[k])
            if pe:
                item.update(cm_med=round(pe[len(pe) // 2], 1), cm_max=round(pe[-1], 1))
            out.append(item)
    if sw_state:
        _set_switches(sw_state, "ik" if legs == "ik" else "fk")
    cmds.currentTime(t0, update=True)
    return out


def format_report(rep: dict) -> str:
    L = [f"Animation transfer: {rep.get('tool', '')}",
         f"mocap: {rep.get('mocap_ns')}:   rig: {rep.get('rig_ns') or '(root)'}   legs: {LEGS_TEXT.get(rep.get('legs'), '')}",
         f"frames {rep['frames'][0]}–{rep['frames'][1]}   mocap scale {rep.get('scale')}"
         + (f"   shift to center, cm: {rep['start_shift_cm']}" if rep.get("start_shift_cm") else "")
         + (f"   body above mocap, cm: median {rep['body_lift_cm'][0]:g}, max {rep['body_lift_cm'][1]:g}"
            if rep.get("body_lift_cm") else "")]
    if rep.get("missing"):
        L.append("not in the scene: " + ", ".join(rep["missing"]))
    if rep.get("bake") is False:
        L.append(f"No baking, no keys: {rep.get('constraints', 0)} live constraints (names *{CON_TAG}*), locators in "
                 f"{rep.get('mocap_ns')}:retarget_pins. To bake: select the controls, Edit → Keys → Bake Simulation; "
                 "then delete the *_hrt_* constraints and the retarget_pins group.")
    pk = rep.get("phase_keys")
    if pk:
        if pk.get("note"):
            L.append("Keys by stride phase: " + pk["note"])
        else:
            names = {"l_front": "left front", "r_front": "right front", "l_back": "left hind",
                     "r_back": "right hind", "body": "body"}
            L.append(f"Keys by stride phase (tolerance {pk['tol']:g} °/cm), from {pk['frames']} frames: " + ", ".join(
                f"{names.get(g, g)} {v['keys']}" for g, v in pk["groups"].items()))
    if rep.get("rest_match"):
        L.append("")
        L.append("Rest pose from the rig (frame 0: how much a mocap bone is rotated to look like the rig bone):")
        for m in rep["rest_match"]:
            d = f"{m['deg']:5.1f}°" if m.get("deg") is not None else "   — "
            L.append(f"  {m['mocap']:16s} -> {m['rig']:24s} {d} {m.get('note', '')}")
    L.append("")
    L.append("Switches (FK / IK - from the preset, verified by the check):")
    for s in rep.get("switches", []):
        L.append(f"  {s['attr']}: FK={s.get('fk')} IK={s.get('ik')} {s.get('note', '')}")
    L.append("")
    L.append("Constraints:")
    for r in rep.get("rows", []):
        L.append(f"  {r['mocap']:16s} -> {r['control']:18s} {MODE_TEXT.get(r['mode'], r['mode']):24s} {r.get('axes', '')} {r.get('note', '')}")
    if rep.get("qa"):
        L.append("")
        L.append("Check (rig bone vs mocap bone; 0° - repeats exactly):")
        for q in rep["qa"]:
            s = f"  [{q['legs']}] {q['ref']:24s} <- {q['mocap']:16s}"
            if "deg_med" in q:
                s += f" rotation {q['deg_med']:5.1f}° (max {q['deg_max']:5.1f}°)"
            if "cm_med" in q:
                s += f"  shift {q['cm_med']:5.1f} cm (max {q['cm_max']:5.1f})"
            L.append(s)
    return "\n".join(L)


def format_probe(rep: dict) -> str:
    L = ["Rig check (in rest pose):", "", "Switches:"]
    for s in rep["switches"]:
        mv = ", ".join(f"{k}: {v:.1f}" for k, v in (s.get("moved") or {}).items())
        L.append(f"  {s['attr']}: FK={s.get('fk')} IK={s.get('ik')}  [{mv}] {s.get('note', '')}")
    L += ["", "Rows (does the control move its rig bone):"]
    for r in rep["rows"]:
        st = {True: "yes", False: "NO ", None: " ? "}[r["ok"]]
        L.append(f"  {st} {r['control']:18s} ({r['mocap']}, {MODE_TEXT.get(r['mode'], r['mode'])}) {r['note']}")
    return "\n".join(L)


def write_report(rep: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_report(rep) + "\n")
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


# ------------------------------------------------------------------------------------------------ window ---

def _qt():
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        from shiboken6 import wrapInstance
    except ImportError:
        from PySide2 import QtCore, QtGui, QtWidgets
        from shiboken2 import wrapInstance
    return QtCore, QtGui, QtWidgets, wrapInstance


def _main_window():
    from maya import OpenMayaUI as omui
    _, _, QtWidgets, wrapInstance = _qt()
    ptr = omui.MQtUtil.mainWindow()
    return wrapInstance(int(ptr), QtWidgets.QWidget) if ptr else None


_window = None


# ------------------------------------------------------------------------------------ playblast ---

PB_MODES = {"side": "side by side: video with points | rig", "overlay": "rig over video",
            "both": "video with points | rig over video"}
PB_MAX_W = 1920
HORSE_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLC_PY = os.path.join(os.path.dirname(HORSE_V2), "dlc_env", "python", "python.exe")
COMPOSE = os.path.join(HORSE_V2, "scripts", "compose_playblast.py")


def video_cam_info(mocap_ns: str) -> dict:
    """The video camera from the mocap scene (video_cam, written by HRStracker) and what is recorded on it."""
    cam = _n(mocap_ns, "video_cam")
    if not cmds.objExists(cam):
        raise RuntimeError("the mocap has no video camera (video_cam) - recompute the skeleton in HRStracker (Solve "
                           "skeleton): the camera is written by the new version, for one or two cameras (a 3D mocap has none)")

    def get(a, default=None):
        return cmds.getAttr(f"{cam}.{a}") if cmds.attributeQuery(a, node=cam, exists=True) else default
    return {"cam": cam, "video": get("videoPath", ""), "points": get("pointsPath", ""),
            "w": int(get("videoWidth", 1920)), "h": int(get("videoHeight", 1080)), "frame0": int(get("videoFrame0", 1))}


def playblast_with_video(mocap_ns: str, out_path: str, mode: str = "side", show_mocap: bool = False,
                         progress=None) -> str:
    """Playblast through the video camera (mocap animation frames) and joining with the source video frame by frame
    (compose_playblast.py in the dlc_env environment). Shot in a temporary window: user views are not touched;
    background - black (the join separates the rig from the background by it). show_mocap - show the mocap skeleton too. -> video file."""
    import shutil
    import subprocess
    import tempfile
    if mode not in PB_MODES:
        raise ValueError(f"mode: {list(PB_MODES)}")
    info = video_cam_info(mocap_ns)
    if not info["video"] or not os.path.isfile(info["video"]):
        raise RuntimeError(f"no source video: {info['video'] or '(path not recorded)'} - renamed or "
                           "moved? Recompute the skeleton in HRStracker")
    if not os.path.isfile(DLC_PY) or not os.path.isfile(COMPOSE):
        raise RuntimeError(f"joining environment not found: {DLC_PY}")
    t0, t1 = mocap_range(mocap_ns)
    a, b = t0 + 1, t1                                          # t0 - rest pose, video frames start at t0+1
    s = min(1.0, PB_MAX_W / info["w"])
    size = (int(info["w"] * s) // 2 * 2, int(info["h"] * s) // 2 * 2)
    shape = (cmds.listRelatives(info["cam"], shapes=True, fullPath=True) or [info["cam"]])[0]
    tmp = tempfile.mkdtemp(prefix="horse_pb_")
    bg = cmds.displayRGBColor("background", q=True)
    grad = cmds.displayPref(q=True, displayGradient=True)
    win = cmds.window(title="HRStracker: playblast", widthHeight=(size[0] // 2 + 20, size[1] // 2 + 20))
    try:
        if progress:
            progress("playblast through the video camera", 10)
        cmds.paneLayout()
        panel = cmds.modelPanel(camera=shape, menuBarVisible=False, label="horse_pb")
        cmds.showWindow(win)
        cmds.modelEditor(panel, e=True, allObjects=False, polymeshes=True, joints=bool(show_mocap), grid=False,
                         hud=False, displayAppearance="smoothShaded", displayTextures=True, headsUpDisplay=False,
                         manipulators=False, selectionHiliteDisplay=False, cameras=False)
        cmds.displayRGBColor("background", 0, 0, 0)
        cmds.displayPref(displayGradient=False)
        cmds.setFocus(panel)
        cmds.playblast(startTime=a, endTime=b, format="image", compression="jpg", quality=92,
                       filename=os.path.join(tmp, "pb"), framePadding=4, forceOverwrite=True, sequenceTime=False,
                       clearCache=True, viewer=False, showOrnaments=False, offScreen=True, percent=100,
                       widthHeight=size)
        if progress:
            progress("joining with the video", 70)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}    # Maya's Python interferes
        env["PYTHONUTF8"] = "1"
        r = subprocess.run([DLC_PY, "-I", COMPOSE, "--video", info["video"], "--playblast", tmp, "--out", out_path,
                            "--points", info["points"] or "", "--mode", mode],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        done = [ln[7:].strip() for ln in r.stdout.splitlines() if ln.startswith("@@done ")]
        if r.returncode != 0 or not done:
            raise RuntimeError("joining failed:\n" + (r.stdout + r.stderr)[-1500:])
        log.info("playblast + video: %s", done[-1])
        return done[-1]
    finally:
        cmds.displayRGBColor("background", *bg)
        cmds.displayPref(displayGradient=grad)
        if cmds.window(win, exists=True):
            cmds.deleteUI(win)
        shutil.rmtree(tmp, ignore_errors=True)


def _disk_version() -> str | None:
    """VERSION from the file on disk (None - cannot be read)."""
    try:
        with open(os.path.splitext(__file__)[0] + ".py", encoding="utf-8") as f:
            m = re.search(r'^VERSION = "([^"]+)"', f.read(), re.M)
        return m.group(1) if m else None
    except OSError:
        return None


def show():
    """Open the window (the old one is closed). If the file on disk is newer than the loaded module (Maya keeps the import until
    restart: on 02.11 a window opened after the update to 1.18 transferred 239034 with version 1.17 - legs bent, hoof
    not on the floor), the module is re-read and a window of the new version opens."""
    global _window
    disk = _disk_version()
    if disk and disk != VERSION and sys.modules.get(__name__) is not None:
        log.warning("%s: loaded %s, on disk %s - reloading", TOOL, VERSION, disk)
        return importlib.reload(sys.modules[__name__]).show()
    if cmds.about(batch=True):
        raise RuntimeError("the window does not open in batch - use retarget()")
    QtCore, QtGui, QtWidgets, _ = _qt()
    parent = _main_window()
    if parent is not None:
        for w in parent.findChildren(QtWidgets.QWidget, WINDOW_NAME):
            w.close()
            w.deleteLater()
    _window = _make_window(QtCore, QtGui, QtWidgets, parent)
    _window.show()
    return _window


def _make_window(QtCore, QtGui, QtWidgets, parent):
    Qt = QtCore.Qt

    class RetargetWindow(QtWidgets.QWidget):
        COLS = ("Mocap bone", "Rig control", "Mode", "Rig bone (check)", "Group")

        def __init__(self):
            super().__init__(parent)
            self.setObjectName(WINDOW_NAME)
            self.setWindowFlags(Qt.WindowType.Window)
            self.setWindowTitle(f"HRStracker — transfer to rig {VERSION}")
            self.resize(860, 760)
            self.preset = default_preset()
            lay = QtWidgets.QVBoxLayout(self)
            # mocap
            g1 = QtWidgets.QGridLayout()
            self.ma_edit = QtWidgets.QLineEdit()
            self.ma_edit.setPlaceholderText("mocap scene *_horse_2d.ma or *_horse_3d.ma")
            b_browse = QtWidgets.QPushButton("Browse…")
            b_browse.clicked.connect(self.browse)
            b_import = QtWidgets.QPushButton("Load mocap")
            b_import.clicked.connect(self.do_import)
            g1.addWidget(QtWidgets.QLabel("Mocap:"), 0, 0)
            g1.addWidget(self.ma_edit, 0, 1)
            g1.addWidget(b_browse, 0, 2)
            g1.addWidget(b_import, 0, 3)
            self.mocap_ns = QtWidgets.QComboBox()
            self.rig_ns = QtWidgets.QComboBox()
            b_ref = QtWidgets.QPushButton("Refresh")
            b_ref.clicked.connect(self.refresh_ns)
            g1.addWidget(QtWidgets.QLabel("Mocap skeleton (names):"), 1, 0)
            g1.addWidget(self.mocap_ns, 1, 1)
            g1.addWidget(QtWidgets.QLabel("Rig (names):"), 2, 0)
            g1.addWidget(self.rig_ns, 2, 1)
            g1.addWidget(b_ref, 1, 2)
            lay.addLayout(g1)
            # parameters
            g2 = QtWidgets.QHBoxLayout()
            self.legs = QtWidgets.QComboBox()
            for k in LEGS:
                self.legs.addItem(LEGS_TEXT[k], k)
            self.legs.setCurrentIndex(LEGS.index("mix"))
            self.auto_scale = QtWidgets.QCheckBox("auto scale")
            self.auto_scale.setChecked(True)
            self.scale = QtWidgets.QDoubleSpinBox()
            self.scale.setRange(0.05, 20.0)
            self.scale.setDecimals(3)
            self.scale.setSingleStep(0.01)
            self.scale.setValue(1.0)
            self.scale.setEnabled(False)
            self.auto_scale.toggled.connect(lambda on: self.scale.setEnabled(not on))
            self.origin = QtWidgets.QCheckBox("start at scene center")
            self.origin.setChecked(True)
            self.euler = QtWidgets.QCheckBox("Euler filter")
            self.euler.setChecked(True)
            self.bake_mode = QtWidgets.QComboBox()
            for k in BAKE_MODES:
                self.bake_mode.addItem(BAKE_TEXT[k], k)
            self.bake_mode.setCurrentIndex(BAKE_MODES.index("phases"))
            self.bake_mode.setToolTip("constraints only - live constraints, no keys (heelFront is skipped);\n"
                                      "every frame - a key on every frame, constraints are removed;\n"
                                      "by stride phase - all controls of a leg have keys on the same frames: planting, last\n"
                                      "frame on the ground, top of swing + where the curve departs from the mocap by more than the tolerance.")
            self.key_tol = QtWidgets.QDoubleSpinBox()
            self.key_tol.setRange(0.1, 10.0)
            self.key_tol.setDecimals(1)
            self.key_tol.setSingleStep(0.5)
            self.key_tol.setValue(PHASE_TOL)
            self.key_tol.setSuffix(" °/cm")
            self.key_tol.setToolTip("Key tolerance by stride phase: how far the curve may depart from the mocap")
            self.bake_mode.currentIndexChanged.connect(
                lambda _i: self.key_tol.setEnabled(self.bake_mode.currentData() == "phases"))
            self.hoof_flat = QtWidgets.QCheckBox("hoof: flat on the ground, tilt in swing")
            self.hoof_flat.setChecked(True)
            self.hoof_flat.setToolTip("IK foot: standing on the ground - flat to the floor along the horse heading; in the air - only the\n"
                                      "pastern tilt of the mocap forward-backward, without twist (smooth by hoof height, 4 → 12 cm).\n"
                                      "Off - the foot repeats the whole mocap pastern rotation.")
            self.rest_rig = QtWidgets.QCheckBox("rest pose from rig")
            self.rest_rig.setChecked(True)
            self.rest_rig.setToolTip("Mocap frame 0 is set to the rig rest pose: the long leg bones look like the rig's.\n"
                                     "Then the rig bone in the animation repeats the direction of the mocap bone.")
            g2.addWidget(QtWidgets.QLabel("Legs:"))
            g2.addWidget(self.legs)
            g2.addWidget(self.auto_scale)
            g2.addWidget(self.scale)
            g2.addWidget(self.origin)
            g2.addWidget(self.euler)
            g2.addWidget(self.rest_rig)
            g2.addWidget(self.bake_mode)
            g2.addWidget(self.key_tol)
            g2.addWidget(self.hoof_flat)
            g2.addStretch(1)
            lay.addLayout(g2)
            # table
            self.table = QtWidgets.QTableWidget(0, len(self.COLS))
            self.table.setHorizontalHeaderLabels(self.COLS)
            self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.table.verticalHeader().setVisible(False)
            lay.addWidget(self.table, 1)
            g3 = QtWidgets.QHBoxLayout()
            for text, fn in (("<< control from selection", self.from_selection), ("Mirror L → R", self.mirror),
                             ("Save preset…", self.save_preset), ("Load preset…", self.load_preset),
                             ("Default preset", self.reset_preset)):
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(fn)
                g3.addWidget(b)
            g3.addStretch(1)
            lay.addLayout(g3)
            g4 = QtWidgets.QHBoxLayout()
            b_probe = QtWidgets.QPushButton("Check rig")
            b_probe.clicked.connect(self.do_probe)
            self.b_go = QtWidgets.QPushButton("Transfer animation")
            self.b_go.setMinimumHeight(34)
            self.b_go.clicked.connect(self.do_retarget)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setRange(0, 100)
            g4.addWidget(b_probe)
            g4.addWidget(self.b_go)
            g4.addWidget(self.bar, 1)
            lay.addLayout(g4)
            # playblast through the video camera and joining with the source video
            g5 = QtWidgets.QHBoxLayout()
            self.b_pb = QtWidgets.QPushButton("Playblast + video")
            self.b_pb.setToolTip("Playblast through the video camera (video_cam) on the animation frames and joining with the source\n"
                                 "video frame by frame. The file is in the HRStracker video folder (horse_mocap_v2\\video).\n"
                                 "Shot in a temporary window, black background; scene views do not change.")
            self.b_pb.clicked.connect(self.do_playblast)
            self.pb_mode = QtWidgets.QComboBox()
            for k, text in PB_MODES.items():
                self.pb_mode.addItem(text, k)
            self.pb_mocap = QtWidgets.QCheckBox("and mocap skeleton")
            self.pb_mocap.setToolTip("Show the mocap bones besides the rig geometry")
            b_pb_open = QtWidgets.QPushButton("Open")
            b_pb_open.setToolTip("Open the latest playblast of this mocap (the newest *_maya_*.mp4)")
            b_pb_open.clicked.connect(self.open_playblast)
            b_pb_dir = QtWidgets.QPushButton("Folder")
            b_pb_dir.setToolTip("Open the playblast folder (horse_mocap_v2\\video)")
            b_pb_dir.clicked.connect(self.open_playblast_dir)
            b_look = QtWidgets.QPushButton("Look through video camera")
            b_look.setToolTip("Active view through video_cam (the view as in the video)")
            b_look.clicked.connect(self.look_through)
            g5.addWidget(self.b_pb)
            g5.addWidget(self.pb_mode)
            g5.addWidget(self.pb_mocap)
            g5.addWidget(b_pb_open)
            g5.addWidget(b_pb_dir)
            g5.addStretch(1)
            g5.addWidget(b_look)
            lay.addLayout(g5)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMinimumHeight(200)
            f = QtGui.QFont("Consolas")
            f.setStyleHint(QtGui.QFont.StyleHint.Monospace)
            self.log.setFont(f)
            lay.addWidget(self.log, 1)
            self.fill_table()
            self.refresh_ns()

        # --- table
        def fill_table(self):
            rows = self.preset["rows"]
            self.table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                for c, key in enumerate(("mocap", "control", None, "ref", "group")):
                    if key is None:
                        cb = QtWidgets.QComboBox()
                        for m in MODES:
                            cb.addItem(MODE_TEXT[m], m)
                        cb.setCurrentIndex(MODES.index(r["mode"]) if r["mode"] in MODES else 0)
                        self.table.setCellWidget(i, c, cb)
                    else:
                        self.table.setItem(i, c, QtWidgets.QTableWidgetItem(str(r.get(key, ""))))

        def read_table(self) -> dict:
            rows = []
            old = self.preset["rows"]
            for i in range(self.table.rowCount()):
                def txt(c):
                    it = self.table.item(i, c)
                    return it.text().strip() if it else ""
                r = dict(old[i]) if i < len(old) else {}
                r.update(mocap=txt(0), control=txt(1), mode=self.table.cellWidget(i, 2).currentData(),
                         ref=txt(3), group=txt(4) or "body")
                rows.append(r)
            p = dict(self.preset)
            p["rows"] = rows
            self.preset = p
            return p

        def from_selection(self):
            sel = cmds.ls(selection=True) or []
            row = self.table.currentRow()
            if not sel or row < 0:
                self.say("select a control in the scene and a row in the table")
                return
            name = sel[0].split("|")[-1].rsplit(":", 1)[-1]
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(name))

        def mirror(self):
            p = self.read_table()
            p["rows"] = mirror_rows(p["rows"])
            self.preset = p
            self.fill_table()

        def save_preset(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Preset", "", "Preset (*.json)")
            if path:
                save_preset(self.read_table(), path)
                self.say(f"preset saved: {path}")

        def load_preset(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Preset", "", "Preset (*.json)")
            if path:
                try:
                    self.preset = load_preset(path)
                except (ValueError, OSError, json.JSONDecodeError) as e:
                    self.say(f"failed to load: {e}")
                    return
                self.fill_table()

        def reset_preset(self):
            self.preset = default_preset()
            self.fill_table()

        # --- scene
        def browse(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Mocap scene", self.ma_edit.text(), "Maya ASCII (*.ma)")
            if path:
                self.ma_edit.setText(path)

        def do_import(self):
            path = self.ma_edit.text().strip()
            if not os.path.isfile(path):
                self.say("mocap file not found")
                return
            try:
                ns = import_mocap(path)
            except (RuntimeError, ValueError) as e:
                self.say(f"failed to load: {e}")
                return
            self.refresh_ns()
            i = self.mocap_ns.findText(ns)
            if i >= 0:
                self.mocap_ns.setCurrentIndex(i)
            self.say(f"mocap loaded: {ns}:")

        def refresh_ns(self):
            for cb, items in ((self.mocap_ns, find_mocap_namespaces()), (self.rig_ns, find_rig_namespaces(self.preset))):
                cur = cb.currentText()
                cb.clear()
                for x in items:
                    cb.addItem(x if x else "(root)", x)
                i = cb.findText(cur)
                if i >= 0:
                    cb.setCurrentIndex(i)

        def _ns(self):
            if self.mocap_ns.count() == 0:
                raise RuntimeError("no mocap skeleton in the scene - use Load mocap")
            if self.rig_ns.count() == 0:
                raise RuntimeError("rig not found (the control from the first table row)")
            return self.mocap_ns.currentData(), self.rig_ns.currentData()

        def do_probe(self):
            try:
                _, rig = self._ns()
                rep = probe_rig(self.read_table(), rig, self.legs.currentData())
            except (RuntimeError, ValueError) as e:
                self.say(f"error: {e}")
                return
            self.say(format_probe(rep), clear=True)

        def do_retarget(self):
            try:
                mocap, rig = self._ns()
            except (RuntimeError, ValueError) as e:
                self.say(f"error: {e}")
                return
            preset = self.read_table()
            ctrls = [_n(rig, r["control"]) for r in active_rows(preset, self.legs.currentData())]
            keyed = [c for c in ctrls if cmds.objExists(c) and cmds.keyframe(c, q=True, keyframeCount=True)]
            if keyed:
                ans = cmds.confirmDialog(title="Transfer", message=f"{len(keyed)} controls already have keys. Replace?",
                                         button=["Replace", "Cancel"], defaultButton="Cancel", cancelButton="Cancel")
                if ans != "Replace":
                    return
            ma = self.ma_edit.text().strip()
            report = (os.path.splitext(ma)[0] + "_retarget_report.txt") if os.path.isfile(ma) else None
            busy = self._set_busy(True)
            try:
                rep = retarget(mocap, rig, preset, legs=self.legs.currentData(),
                               scale=None if self.auto_scale.isChecked() else self.scale.value(),
                               start_at_origin=self.origin.isChecked(), euler_filter=self.euler.isChecked(),
                               report_path=report, progress=self.progress,
                               rest_from_rig=self.rest_rig.isChecked(), bake=self.bake_mode.currentData() != "cons",
                               hoof_flat=self.hoof_flat.isChecked(),
                               phase_keys=self.bake_mode.currentData() == "phases", key_tol=self.key_tol.value())
            except (RuntimeError, ValueError) as e:
                log.exception("transfer")
                self.say(f"error: {e}")
                return
            finally:
                self._set_busy(False, busy)
            if rep.get("scale"):
                self.scale.setValue(rep["scale"])
            if rep.get("report_error"):
                tail = f"\n\nreport NOT written (file open in another program?): {rep['report_error']}"
            else:
                tail = f"\n\nreport: {report}" if report else ""
            self.say(format_report(rep) + tail, clear=True)

        def _pb_out(self, mocap: str, info: dict, mode: str) -> str:
            """Where to write the join: the video folder next to the 2D points (HRStracker), otherwise next to the mocap scene."""
            ma = self.ma_edit.text().strip()
            stem = os.path.splitext(os.path.basename(ma))[0] if os.path.isfile(ma) else mocap.replace(":", "_")
            pts = info.get("points") or ""
            folder = os.path.join(os.path.dirname(pts), "video") if pts and os.path.isdir(os.path.dirname(pts)) else \
                (os.path.dirname(ma) if os.path.isfile(ma) else cmds.workspace(q=True, rootDirectory=True))
            return os.path.join(folder, f"{stem}_maya_{mode}.mp4")

        def _pb_find(self):
            """-> (playblast folder, the newest file of this mocap or None)."""
            try:
                mocap, _ = self._ns()
            except (RuntimeError, ValueError):
                mocap = ""
            try:
                info = video_cam_info(mocap) if mocap else {}
            except (RuntimeError, ValueError):
                info = {}
            out = self._pb_out(mocap or "hmc", info, "side")
            stem = os.path.basename(out).rsplit("_maya_", 1)[0]
            # mocap not loaded - the video folder next to the skeleton folder (horse_mocap_v2\skeleton -> horse_mocap_v2\video)
            ma = self.ma_edit.text().strip()
            folders = [os.path.dirname(out)] + ([os.path.join(os.path.dirname(os.path.dirname(ma)), "video")] if ma else [])
            folders = [f for f in folders if os.path.isdir(f)] or folders[:1]
            files = [os.path.join(d, f) for d in folders for f in os.listdir(d) if os.path.isdir(d)
                     and f.startswith(stem + "_maya_") and f.lower().endswith((".mp4", ".avi"))]
            best = max(files, key=os.path.getmtime) if files else None
            return (os.path.dirname(best) if best else folders[-1]), best

        def open_playblast(self):
            folder, f = self._pb_find()
            if not f:
                self.say(f"no playblasts of this mocap in {folder}")
                return
            self.say(f"opening: {f}")
            os.startfile(f)

        def open_playblast_dir(self):
            folder, f = self._pb_find()
            if f:
                import subprocess
                subprocess.Popen(["explorer", "/select,", os.path.normpath(f)])
            elif os.path.isdir(folder):
                os.startfile(folder)
            else:
                self.say(f"no folder: {folder}")
                return
            self.say(f"playblasts: {folder}")

        def do_playblast(self):
            try:
                mocap, _ = self._ns()
                info = video_cam_info(mocap)
            except (RuntimeError, ValueError) as e:
                self.say(f"error: {e}")
                return
            mode = self.pb_mode.currentData()
            busy = self._set_busy(True)
            try:
                out = playblast_with_video(mocap, self._pb_out(mocap, info, mode), mode,
                                           show_mocap=self.pb_mocap.isChecked(), progress=self.progress)
            except (RuntimeError, ValueError, OSError) as e:
                log.exception("playblast")
                self.say(f"error: {e}")
                return
            finally:
                self._set_busy(False, busy)
            self.progress("done", 100)
            self.say(f"Playblast + video: {out}")
            if cmds.confirmDialog(title="Playblast", message=f"Done:\n{out}", button=["Open", "OK"],
                                  defaultButton="Open", cancelButton="OK") == "Open":
                os.startfile(out)

        def look_through(self):
            try:
                mocap, _ = self._ns()
                cam = video_cam_info(mocap)["cam"]
            except (RuntimeError, ValueError) as e:
                self.say(f"error: {e}")
                return
            panel = cmds.getPanel(withFocus=True)
            if cmds.getPanel(typeOf=panel) != "modelPanel":
                panel = next((p for p in cmds.getPanel(visiblePanels=True) or []
                              if cmds.getPanel(typeOf=p) == "modelPanel"), None)
            if not panel:
                self.say("error: no open view (modelPanel)")
                return
            cmds.lookThru(panel, cam)
            self.say(f"view {panel} - through {cam}")

        def _set_busy(self, on, saved=None):
            """During the transfer the window is repainted (processEvents) - without blocking one could press
            "Check rig" or change the table in the middle of a transfer. The log and the progress bar stay as they are."""
            if on:
                saved = {}
                for w in self.findChildren(QtWidgets.QWidget):
                    if w in (self.log, self.bar) or not isinstance(
                            w, (QtWidgets.QAbstractButton, QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox,
                                QtWidgets.QLineEdit, QtWidgets.QTableWidget)):
                        continue
                    saved[w] = w.isEnabled()
                    w.setEnabled(False)
                return saved
            for w, was in (saved or {}).items():
                w.setEnabled(was)
            return None

        def progress(self, msg, k):
            self.bar.setValue(int(k))
            self.bar.setFormat(f"{msg}  %p%")
            QtWidgets.QApplication.processEvents()

        def say(self, text, clear=False):
            if clear:
                self.log.clear()
            self.log.appendPlainText(text)

    return RetargetWindow()
