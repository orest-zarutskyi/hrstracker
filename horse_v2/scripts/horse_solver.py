"""Horse skeleton solver: 54 points -> horse 1 skeleton (horse1_skeleton.json) -> Maya scene (.ma).

Two modes (--mode switch):
  3d - from PFERD 3D mocap (markers, several cameras): an ordinary mocap solve, the reference;
  2d - from the network's 2D points of one camera (the *.points2d.npz file of the HRStracker window). Depth comes from
       the known bone lengths, and the extra degrees of freedom are held by the "horse pose prior": which joint angles
       horse 1 can have (learned from her 3D mocap, horse1_pose_prior.json). Invisible points (low network
       confidence) hardly take part in the fit - the skeleton places them.

    python horse_solver.py --mode 2d --points <video>.points2d.npz [--camera Camera_Miqus_Video_<id>.npz]
                           [--fov 58] [--smooth 8] [--gait 0|1] [--foot-lock 0|1] [--out <folder>]
                           [--points2 <second video>.points2d.npz --camera2 <its camera>.npz]   (two cameras)
    python horse_solver.py --mode 3d --mocap <trial>_2Dkp.npz [--smooth 8] [--out <folder>]
    both modes: [--start N] [--end M] - only frames N..M; in the Maya scene frame N is the rest pose, video frame K is frame K + 1

How it is computed:
  1) frame by frame: joint rotations + pelvis position and rotation are fitted to the points (least squares,
     outliers softened), with smoothness from the previous frame and the "horse pose prior"; the first frame (and a frame where the previous
     solution does not fit) starts from 8 horse orientations relative to the camera, the best one is taken;
  2) 2d: "full pose" (horse1_pose_full.npz, W_FULL_2D): joint couplings from horse 1's 3D mocap - in the trot
     the elbow, carpus and fetlock flex together and the legs do not drift apart (without it each joint was held
     on its own - in the trot the legs "buckled" and the horse looked lame). Without that file - hinges
     (HINGE_SIGMA_DEG). A leg whose confident points are far from the skeleton restarts (LEG_RESCUE_SIG).
     The floor (plane under the hooves) is estimated afterwards - only for the scene; the "with floor" pass (GROUND_PASSES)
     is off: it straightened the legs. Optionally (--gait 1) - a pass where the far legs follow the near ones.
     Check on PFERD (ID_1 0007, camera 21386, 2400 frames, horse at 9-18 m, network v2 best-018; the trial was
     in the network's training, the "full pose" is from other trials of the same horse): leg joint angle error -
     walk/standing 6.8 deg, trot 8.6 deg (was 9.1 / 16.4 deg); by view (near / far side, median) side-on
     4.8 / 5.1 deg, oblique 6.3 / 6.3 deg, front-back 7.4 / 8.2 deg; angle jerk like mocap (p99 9.5 and
     10.2 deg/frame^2); pelvis depth 12 cm; 0.08 s/frame on 2 cores. Not checked on another horse;
  3) smoothing: Butterworth filter over joint quaternions and pelvis position (--smooth, Hz; 0 - none);
  4) 2d: the scene is rotated so that the floor is horizontal (Y = 0).
Output in --out: <name>_horse_<2d|3d>.json (MoCap Studio skeleton format), .ma (Maya scene: frame 0 is the rest pose,
animation from frame 1) and .npz (joint positions per frame - for 3D viewing in the window).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
import horse_skeleton as hs  # noqa: E402

HERE = Path(__file__).resolve().parent
PRIOR_FILE = HERE / "horse1_pose_prior.json"
PRIOR_FULL_FILE = HERE / "horse1_pose_full.npz"   # "full pose": mean and inverse spread of all joints together

# weights (all in "residual units": 1 = one sigma)
SIGMA_3D_CM = 2.0          # noise of a 3D mocap marker
SIGMA_2D_FRAC = 0.008      # noise of a 2D point - a fraction of the horse height in the frame
CONF_MIN = 0.10            # below this confidence a point does not take part (the network says "not visible")
CONF_RAMP = 0.30           # point weight rises from (threshold - 0.1) to (threshold + 0.2), full after that
W_TEMP_ROT = 0.6           # smoothness of rotations from the previous frame (per radian ~ 1/W)
W_TEMP_POS = 0.08          # smoothness of pelvis position (per cm)
W_PRIOR_2D = 0.35          # "horse pose prior" in 2d mode (Mahalanobis per joint)
W_PRIOR_3D = 0.05          # in 3d mode - only to avoid impossible poses when markers are missing
W_FULL_2D = 2.0            # "full pose" in 2d mode (if horse1_pose_full.npz exists); tuned on the trot: 0.35 -> 1 -> 2 -> 3.5
W_RIDGE = 0.02             # weak pull to the rest pose (undetermined rotations, e.g. twist)
LOSS_F_SCALE = 2.0         # threshold of the "soft" loss function (in sigmas)
NFEV_FIRST = 80            # iterations on the first frame (from scratch)
NFEV_WARM = 20             # on the others (start from the previous frame)
# 2d, second pass - the floor is known from the first one (plane under the hooves):
TILT_SIGMA_DEG = 8.0       # the body hardly tilts relative to the floor (pelvis pitch and roll)
FLOOR_SIGMA_CM = 2.0       # hoof below the floor
CONTACT_SIGMA_CM = 4.0     # the lowest hoof is on the floor (soft: in the flight phase of trot/gallop there is none)
CONTACT_TAU_CM = 2.0       # "soft minimum" over the four hooves
GROUND_PASSES = 0          # passes "with floor" after the first (0 - floor only for the scene; see solve_2d_passes)
# 2d: leg joints are almost hinges. With one camera the sideways swing of a leg and bone twist along its axis go
# along the camera ray and are not visible in the points; the "horse pose prior" from 3D mocap holds them weakly (twist is hard to see in markers
# too: spread up to 35 deg). On PFERD without this the legs in 2d drifted sideways by +-30-60 deg (mocap: +-10 deg).
# Rotations about the Y and Z axes (vertical and forward at rest): sigma from the pose mean, deg (in the fit also x 1/W_PRIOR_2D,
# i.e. effectively ~3x wider). Tuned on PFERD (ID_1 0007, a side-on segment): 8-3 deg -> 4-1.5 deg - near legs 6.3 -> 4.4 cm,
# sideways swing 27 deg -> 18 deg (mocap 16 deg); did not clamp harder - sideways leg motion does occur in horses.
HINGE_SIGMA_DEG = {"scapula": 4.0, "shoulder": 3.0, "elbow": 2.0, "carpus": 1.5, "fetlock_front": 2.0,
                   "hip": 3.0, "stifle": 2.0, "hock": 1.5, "fetlock_back": 2.0}
HINGE_SCALE = 1.0          # multiplier for these degrees (for tuning)
# v2: limit of backward carpus bend (hyperextension in stance). Animator: "the knees bend backwards when planted"; measured 21.10:
# in stance our right carpus is -10.0 deg (mocap -4.2 deg), left -6.1 deg (-3.9 deg). The angle is between the forearm and the cannon,
# "-" = backwards. One-sided penalty: beyond the limit the residual is (angle - limit) / sigma. --carpus-limit 0 - off.
CARPUS_LIMIT_DEG = 5.0
CARPUS_LIMIT_SIGMA_DEG = 1.0
# 2d: the "horse pose prior" is weaker for the neck and head. Horse 1 was filmed in an arena with her head up; there is no grazing (head at
# the ground) there - the prior did not let the neck go down. In the trot a weak pose everywhere made the legs "buckle" (tuning of W_FULL_2D
# on 3D mocap), so it is weaker only for the neck and head. Measured 01.11 on a grazing horse (own video, 302 frames),
# miss of neck and head / lower legs, px, and neck rotation away from horse 1's pose (p95, sigmas): 1 - 29.4 / 6.7, 3.7;
# 0.5 - 20.3 / 6.6, 6.1; 0.25 - 19.5 / 6.7, 10.8 (almost no gain, and the neck goes far from what is plausible).
# 3D not checked on the reference. 1 - as before (--neck-prior).
NECK_PRIOR_SCALE = 0.5
NECK_JOINTS = ("neck_1", "neck_2", "neck_3", "head")
# 2d: the body bends sideways following the neck. Body bend towards / away from the camera is not visible with a single side camera
# (weaken the back pose - the bend jumps anywhere: on straight frames up to 23 deg, in a turn the other way),
# and horse 1 in the arena hardly bent her back (lumbar +-2 deg) - the whole head turn went into the neck base, the body
# stayed straight. Rule: the lateral bend of the loin and back (spine_1 + spine_2, from horse 1's mean) ~ BODY_FOLLOW x
# bend of the withers and neck (spine_3 + neck_1..3), softly (sigma BODY_FOLLOW_SIGMA_DEG); the lateral back pose x BODY_SIDE_PRIOR.
# Measured 01.11 on a grazing horse (808 frames), body bend pelvis -> withers at a head turn (frames 75/125/430)
# and on a straight stance (600/700/775), deg; miss of neck / body / lower legs, px:
#   without the rule -11/-10/-9, 0/7/-1; 20.3/21.1/5.6.  0.35 -17/-16/-14, -2/5/-1; 20.6/21.5/5.7 (chosen).
#   0.5 -21/-18/-15, but a straight stance is already -16 deg (775). Do not weaken the withers (spine_3) - the neck breaks in a zigzag.
# This is an assumption (how a horse bends), not a measurement: not checked on the 3D reference. --body-follow 0 - off.
BODY_FOLLOW = 0.35
BODY_FOLLOW_SIGMA_DEG = 3.0
BODY_SIDE_PRIOR = 0.5
BODY_JOINTS = ("spine_1", "spine_2")
BODY_LEAD_JOINTS = ("spine_3", "neck_1", "neck_2", "neck_3")
# 2d, one camera: "stiffness" (--stiff, 0..1). Everything along the camera ray is invisible in the points, and the solver spends
# it on fitting: it drops the shoulders (roll), spreads and crosses the legs in depth, the pelvis wanders in depth. The "horse 1
# pose prior" allows it: back twist +-21 deg (loin) ... +-35 deg (middle), legs in the "full pose" without hinges.
# With stiffness s: back twist (spine_1..3, Z axis) x (1 + STIFF_TWIST*s), withers (spine_3) roll (Z)
# x (1 + STIFF_WITHERS*s), sideways leg swing and twist (Y, Z) x (1 + STIFF_LEGS*s), and the hoof is kept in the plane of
# its leg: the hoof offset across the body (X axis of the withers / pelvis) from the scapula / hip against the rest pose -
# sigma STIFF_LEG_PLANE_CM / s. Measured 01.11 on a grazing horse (one camera, 808 frames): hoof across the body
# (p90 over legs LF/RF/LH/RH, cm), withers roll (median), pelvis depth (p5-p95), miss of neck / body / lower legs, px:
#   no stiffness 53/39/20/26, 21 deg, 70 cm; 20.6/21.5/5.7.
#   twist 7, withers 2, legs 2, sigma 8: 14/26/9/3, 9 deg, 63 cm; 20.5/21.7/7.5.
#   twist 20, withers 5, legs 4, sigma 5: 6/12/5/3, 7 deg, 62 cm; 18.8/21.7/8.1 (chosen). Harder (twist 40,
#   withers 10) - the roll is the same 7 deg: it is held by the pelvis (~5 deg) and horse 1's mean pose (loin twisted by +8.5 deg);
#   the rule "sum of twists to zero" did not help. Leg hinges (HINGE_SIGMA_DEG) instead - worse in everything.
# Price: the lower legs fit the points worse (by 2.4 px), on a straight stance with a raised head the body bends up to 12 deg.
# The withers are held only in roll: stiff in side bend too, they did not let the back follow the neck, and the whole horse swayed
# from side to side (body yaw from the 1 s / 3 s mean, p95: no stiffness 2.2 / 3.5 deg, withers in
# side bend and roll 3.3 / 6.3 deg, roll only 2.4 / 4.4 deg). The remainder is from the stiff legs (without STIFF_LEGS 2.1 / 3.7 deg,
# but hooves across the body 12/35/16/6 cm). A "smooth body" (penalty on the acceleration of yaw and pelvis depth) was tried:
# on the PFERD trot the error went 4.3 -> 14-25 cm, on the grazing horse the sway is larger - not suitable.
# PFERD reference (ID_1 0007, one camera Miqus 63, frames 0-899, trot; points against 3D mocap after aligning one
# frame, median, cm; lower legs relative to the body - median / p90): s 0 - all 4.1, lower legs 7.9, lower legs from
# the body 9.0 / 25.7, body 3.5, head and neck 3.3; s 0.5 - 4.1, 7.1, 8.2 / 21.3, 3.6, 3.4; s 1 - 4.3, 7.4,
# 8.5 / 22.6, 3.7, 3.5; s 1 with the withers only in roll (as now) - 4.3, 7.6, 8.6 / 24.5, 3.7, 3.5. --stiff 0 - off.
STIFF_DEFAULT = 1.0
STIFF_TWIST = 20.0
STIFF_WITHERS = 5.0
STIFF_LEGS = 4.0
STIFF_LEG_PLANE_CM = 5.0
STIFF_TWIST_JOINTS = ("spine_1", "spine_2", "spine_3")
STIFF_LEG_TOPS = {"l_hoof_front": ("l_scapula", "spine_3"), "r_hoof_front": ("r_scapula", "spine_3"),
                  "l_hoof_back": ("l_hip", "pelvis"), "r_hoof_back": ("r_hip", "pelvis")}
# 2d, "no hoof sliding" (optional, --foot-lock): with one camera the pelvis depth trembles and the horse slides over the floor
# (ID_1 0007: a hoof moves 13 cm during a stance, in mocap 1 cm). A stance is visible in the video: the hoof point almost
# stands still (< 0.5 % of the horse height per frame; against mocap: correct 89 %, finds 82 % of stances) and the hoof is low. Then
# one more pass: the hoof is held at one point (median of pass 1 over that stance).
FOOT_LOCK_PX = 0.005       # fraction of the horse height in the video per frame
FOOT_LOCK_MIN = 4          # a stance is at least this many frames in a row
FOOT_LOCK_HIGH_CM = 12.0   # a hoof higher than the lowest by more than this is not a stance
# ...except a long stance: a hoof that stands still in the video for at least FOOT_LOCK_LONG frames in a row is a stance at any height
# of pass 1 (02.11, 239034 grazing: RH stands on the ground in the video frames 440-680, pass 1 lifted it by 12-13 cm -
# with one camera the far leg "hung" bent at the elbow, the leg at 83 % of rest length; with the stance - 95 %, hoof 10.5 cm, miss of
# body points 28.6 -> 28.0 px). A horse does not hold a raised leg still for a second; in the trot stances are shorter.
# We do not put such a stance hard on the floor (like a manual mark): RH stance 466-807 as one point, the hoof for it in pass 1
# moves - the pelvis drifted 40 cm sideways (frames 700-800), "the horse walked". The Maya transfer (contact) puts the hoof on the floor.
FOOT_LOCK_LONG = 30
FOOT_LOCK_SIGMA_CM = 2.0   # how hard to hold
HOOF_POINTS = ["LF_Hoof_Back_72", "RF_Hoof_Back_72", "LH_Hoof_Back_75", "RH_Hoof_Back_75"]   # same order as HOOVES
# 2d, "hooves on one floor" (optional, --hooves-level): with one camera the hooves in stance stand at different heights
# (hoof depth along the camera ray is not visible: farther along the ray - higher / lower). Then one more pass: a hoof in stance (as in
# "no hoof sliding" - the point in the video stands still, the hoof is low) - at floor height, sigma LEVEL_SIGMA_CM; any hoof -
# not under the floor (FLOOR_SIGMA_CM). Hooves in swing are not touched. The floor - through the stance hooves of pass 1, tilt only
# along the frame (fit_ground_stance). Measured 01.11, grazing horse (one camera, 808 frames), height of the stance hooves
# LF/RF/LH/RH (median, cm) | front - hind | left - right | camera | withers roll | point miss:
#   off.                          6.5/13/1.1/5.2 | 6.6 | -5.3 | 1.6 m | 6 deg | 17.1 px
#   floor as a full plane          3.3/1.4/4.5/3.4 | -1.6 | 1.5 | 0.1 m (!) | 15 deg | 17.4 px - rolls the floor sideways
#   floor along the frame (chosen) 4.2/11.1/1.4/5.1 | 4.4 | -5.3 | 1.6 m | 5 deg | 17.3 px
#   same, sigma 0.7 cm            1.5/7.7/1.0/3.4 | - | - | 1.6 m | 4 deg | 19.2 px - pulls against the points
# The near hooves (LF - LH 2.8 cm) get aligned, the far ones do not: with one camera the far legs stand closer to the camera
# than they should and hang (RF 8-11 cm); lowering them is possible only against the points or by rolling the whole floor. PFERD reference (trot): pose
# the same (lower legs 7.5 cm), hoof under the floor p5 -10.6 -> -8.7 cm, floor tilt against calibration 1.9 deg -> 1.3 deg.
LEVEL_SIGMA_CM = 2.0
# Manual contacts (--contacts, the <video>.contacts.json file next to the points - window, "Hoof contacts" strip): the hoof
# in the marked frames is in stance, even if not found from the video; it stays in place and on the floor, even with
# "no hoof sliding" / "on the floor" off (then only in the marked frames). The stance point of a marked hoof is first
# lowered to the floor along the camera ray (the point in the video is the same): otherwise "stays in place" holds it where it hung in
# pass 1, and "on the floor" pulls it down - with the same force, the hoof stays in the middle (239034, RH on frames 436-460 -
# 13 cm above the floor with the hoof on the ground in the video). For all stances at once (measured 01.11) - not suitable: RH 13 -> 9 cm,
# but leg points 8.4 -> 10.2 px, the PFERD reference is worse (all 4.2 -> 4.5 cm, lower legs 7.5 -> 7.9) - manual only.
# A manual mark holds harder (sigma MANUAL_SIGMA_CM): with the strength of the automatic rule RH came down only to 6-9 cm.
MANUAL_SIGMA_CM = 0.5
# 2d, "stance legs straight" (--straight-legs): with one camera the solver "squatted" a grazing horse - legs in stance
# bent (239034: LF 87 %, RH 88 % of rest length, elbow 111 deg instead of 144 deg), pelvis and withers 13 cm below the rest pose; the rig
# repeated it. In a horse a leg in stance is almost straight (PFERD, mocap: 99-100 %). A leg in stance (the same stances as in "hooves
# in place") is not shorter than STRAIGHT_TARGET of the rest length "shoulder / hip - fetlock": penalty only for
# shortening, sigma STRAIGHT_SIGMA_CM; the solver can bend the leg further only if the points require it.
# Measured 02.11 (239034 with the window settings; PFERD ID_1 0007 Miqus 63 against 3D mocap): leg in stance while grazing
# LF/RF/LH/RH, % of rest; pelvis above the hooves, cm; miss of all points / legs, px (4K); PFERD all / lower legs, cm:
#   off: 89/96/99/90, 131; 18.5/8.4; 4.3/7.6.   sigma 2 cm: 93/97/99/91, 132; 18.9/9.2; 4.3/7.6.
#   sigma 0.5 cm: 98/98/101/95, 135; 20.2/12.2; 4.3/7.6 (chosen: +3.8 px - ~0.3 % of the horse height at 4K).
STRAIGHT_TARGET = 0.98
STRAIGHT_SIGMA_CM = 0.5
STRAIGHT_LEGS = (("l_shoulder", "l_fetlock_front"), ("r_shoulder", "r_fetlock_front"),
                 ("l_hip", "l_fetlock_back"), ("r_hip", "r_fetlock_back"))      # same order as HOOVES
# 2d, "gait" (optional, --gait): a far leg that the network does not see is pulled towards the near leg of the same pair
# (front to front, hind to hind) with a half-stride shift. Correct for walk and trot; in gallop/canter the pair
# does not move half a stride apart - switch it off there. The stride is found from the near legs (repeat of the hoof motion); where there is
# no repeat (standing, shuffling, turning) the rule does not act by itself.
GAIT_SIGMA_DEG = 10.0      # how softly to pull (sigma per joint rotation axis)
GAIT_WIN_S = 3.0           # stride search window, s
GAIT_LAG_S = (0.3, 1.5)    # stride (period) within these limits, s
GAIT_MIN_CORR = 0.5        # a repeat counts as found if the correlation of the signal with itself one stride later is above this
LEG_JOINTS = {"front": ["scapula", "shoulder", "elbow", "carpus", "fetlock_front"],
              "back": ["hip", "stifle", "hock", "fetlock_back"]}
# from which points the bone of a joint is visible (on the far side the network usually sees the lower leg, not the upper)
JOINT_POINTS = {"scapula": ["{S}_ShoulderBlade_20", "{S}_ShoulderJoint_21"],
                "shoulder": ["{S}_ShoulderJoint_21", "{S}_ElbowJoint_22"],
                "elbow": ["{S}_ElbowJoint_22", "{S}_CarpalJoint_23"],
                "carpus": ["{S}_CarpalJoint_23", "{S}F_FetlockJoint_24"],
                "fetlock_front": ["{S}F_FetlockJoint_24", "{S}F_Hoof_Back_72"],
                "hip": ["{S}_HipJoint_27", "{S}_StifleJoint_28"],
                "stifle": ["{S}_StifleJoint_28", "{S}_PointOfHock_29", "{S}_HockJoint_30"],
                "hock": ["{S}_HockJoint_30", "{S}H_FetlockJoint_31"],
                "fetlock_back": ["{S}H_FetlockJoint_31", "{S}H_Hoof_Back_75"]}

NAMES = hs.NAMES
JIDX = {n: i for i, n in enumerate(NAMES)}
ROT = hs.ROT
RIDX = {n: i for i, n in enumerate(ROT)}
NPARAM = 3 + 3 * len(ROT)


def _rodrigues(rv):
    th = np.linalg.norm(rv, axis=-1)[..., None, None]
    small = th < 1e-9
    k = rv / np.where(small[..., 0], 1.0, th[..., 0])
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = np.sin(th), np.cos(th)
    R = np.eye(3) + s * K + (1 - c) * (K @ K)
    return np.where(small, np.eye(3), R)


class HorseModel:
    """Horse 1 skeleton: batched forward kinematics and the positions of the 54 points on it."""

    def __init__(self, skeleton: dict | None = None, prior: dict | None = None, hinge: bool = False,
                 full: dict | None = None):
        sk = skeleton or hs.load()
        self.sk = sk
        js = {j["name"]: j for j in sk["joints"]}
        self.parent = np.array([JIDX[js[n]["parent"]] if js[n]["parent"] else -1 for n in NAMES])
        self.offset = np.array([js[n]["offset"] for n in NAMES], float)        # (J, 3) cm, world axes at rest
        self.rest = np.array([js[n]["rest"] for n in NAMES], float)
        self.m_joint = np.array([JIDX[sk["markers"][m]["joint"]] for m in hp.POINTS])
        self.m_off = np.array([sk["markers"][m]["offset"] for m in hp.POINTS], float)
        self.rot_of_joint = np.array([RIDX.get(n, -1) for n in NAMES])
        self.prior = prior
        if prior:
            self.p_mean = np.array([prior["mean"][n] for n in ROT], float)          # (R, 3)
            self.p_isd = np.array([prior["inv_std"][n] for n in ROT], float)
        else:
            self.p_mean = np.zeros((len(ROT), 3))
            self.p_isd = np.zeros((len(ROT), 3))
        # "full pose" (2d): joints are coupled - in the trot the elbow, carpus and fetlock flex together, etc.
        # Residual w*W*(rotations - mean): W is a "whitening" from horse 1's 3D mocap (Mahalanobis with the full covariance)
        self.full_mean = None if full is None else np.asarray(full["mean"], float)
        self.full_W = None if full is None else np.asarray(full["whiten"], float)
        # hinges are needed only without the "full pose": with it the joint couplings hold the sideways swing and twist
        # (tuned on the trot: with full pose and hinges 12.0 / 10.3 / 9.7 deg, without hinges 11.0 / 7.6 / 8.1 deg)
        self.hinge = bool(hinge and prior and full is None)
        if self.hinge:
            for n, sd in HINGE_SIGMA_DEG.items():
                for side in ("l", "r"):
                    i = RIDX[f"{side}_{n}"]
                    self.p_isd[i, 1:] = np.maximum(self.p_isd[i, 1:], 1.0 / np.radians(sd * HINGE_SCALE))

    def set_neck_prior(self, scale: float):
        """The "horse pose prior" for the neck and head x scale (1 - as for the other joints): the pose residual of these rotations
        is multiplied by scale, i.e. their spread is treated as 1/scale times wider - both in the per-joint pose and in the "full pose"."""
        s = np.ones((len(ROT), 3))
        for n in NECK_JOINTS:
            s[RIDX[n]] = float(scale)
        self.prior_scale = s

    def set_body_follow(self, follow: float):
        """The body bends sideways following the neck (follow - the fraction of the withers and neck bend, 0 - off); the lateral back pose
        x BODY_SIDE_PRIOR. Call after set_neck_prior."""
        self.body_follow = float(follow or 0.0)
        if self.body_follow <= 0:
            return
        if getattr(self, "prior_scale", None) is None:
            self.prior_scale = np.ones((len(ROT), 3))
        for n in BODY_JOINTS:
            self.prior_scale[RIDX[n], 1] *= BODY_SIDE_PRIOR
        self.body_idx = np.array([RIDX[n] for n in BODY_JOINTS])
        self.body_lead_idx = np.array([RIDX[n] for n in BODY_LEAD_JOINTS])

    def set_stiffness(self, s: float):
        """One camera: back and legs stiffer (s 0..1, 0 - off; see STIFF_*). Call after set_body_follow."""
        self.stiff = float(s or 0.0)
        if self.stiff <= 0:
            return
        if getattr(self, "prior_scale", None) is None:
            self.prior_scale = np.ones((len(ROT), 3))
        for n in STIFF_TWIST_JOINTS:
            self.prior_scale[RIDX[n], 2] *= 1 + STIFF_TWIST * self.stiff
        self.prior_scale[RIDX["spine_3"], 2] *= 1 + STIFF_WITHERS * self.stiff
        for n in HINGE_SIGMA_DEG:
            for side in ("l", "r"):
                self.prior_scale[RIDX[f"{side}_{n}"], 1:] *= 1 + STIFF_LEGS * self.stiff
        # hoof in the leg plane: (hoof - top of the leg) . body side ~ as at rest (the rest X axis is the side)
        self.plane_foot = np.array([JIDX[f] for f in STIFF_LEG_TOPS])
        self.plane_top = np.array([JIDX[t] for t, _ in STIFF_LEG_TOPS.values()])
        self.plane_frame = np.array([JIDX[b] for _, b in STIFF_LEG_TOPS.values()])
        self.plane_rest = self.rest[self.plane_foot, 0] - self.rest[self.plane_top, 0]
        self.plane_isd = self.stiff / STIFF_LEG_PLANE_CM

    def leg_plane(self, pw: np.ndarray, Rw: np.ndarray) -> np.ndarray:
        """Residual "hoof in the leg plane" (B, 4); pw, Rw - from markers_full."""
        lat = np.einsum("bki,bki->bk", pw[:, self.plane_foot] - pw[:, self.plane_top], Rw[:, self.plane_frame][..., 0])
        return (lat - self.plane_rest) * self.plane_isd

    def set_carpus_limit(self, deg: float):
        """The carpus does not bend backwards beyond deg (0 - no limit). Carpus flexion is a rotation about X (side);
        flexion angle = rest angle + the x component of the joint rotation."""
        self.carpus_idx = None
        if not deg or deg <= 0:
            return
        idx, lo = [], []
        for side in ("l", "r"):
            u = self.offset[JIDX[f"{side}_carpus"]]                     # elbow -> carpus (rest, world axes)
            v = self.offset[JIDX[f"{side}_fetlock_front"]]              # carpus -> fetlock
            rest = np.arctan2(np.cross(u, v)[0], u @ v)                 # "+" - flexion (cannon backwards), "-" - hyperextension
            idx.append(RIDX[f"{side}_carpus"])
            lo.append(-np.radians(deg) - rest)
        self.carpus_idx, self.carpus_lo = np.array(idx), np.array(lo)
        self.carpus_isd = 1.0 / np.radians(CARPUS_LIMIT_SIGMA_DEG)

    def rest_x(self) -> np.ndarray:
        x = np.zeros(NPARAM)
        x[:3] = self.rest[0]
        return x

    def fk(self, X: np.ndarray):
        """X (B, NPARAM) -> joint positions (B, J, 3), their world rotations (B, J, 3, 3)."""
        B = X.shape[0]
        Rl = _rodrigues(X[:, 3:].reshape(B, len(ROT), 3))
        J = len(NAMES)
        pw = np.zeros((B, J, 3))
        Rw = np.zeros((B, J, 3, 3))
        eye = np.broadcast_to(np.eye(3), (B, 3, 3))
        for j in range(J):
            r = self.rot_of_joint[j]
            Rloc = Rl[:, r] if r >= 0 else eye
            p = self.parent[j]
            if p < 0:
                pw[:, j] = X[:, :3]
                Rw[:, j] = Rloc
            else:
                pw[:, j] = pw[:, p] + np.einsum("bij,j->bi", Rw[:, p], self.offset[j])
                Rw[:, j] = Rw[:, p] @ Rloc
        return pw, Rw

    def markers(self, X: np.ndarray, with_joints=False):
        pw, Rw = self.fk(X)
        M = pw[:, self.m_joint] + np.einsum("bmij,mj->bmi", Rw[:, self.m_joint], self.m_off)
        return (M, pw) if with_joints else M

    def markers_full(self, X: np.ndarray):
        """-> points (B, 54, 3), joints (B, J, 3), world rotations of the joints (B, J, 3, 3)."""
        pw, Rw = self.fk(X)
        M = pw[:, self.m_joint] + np.einsum("bmij,mj->bmi", Rw[:, self.m_joint], self.m_off)
        return M, pw, Rw

    def regularization(self, X: np.ndarray, prev: np.ndarray | None, w_prior: float) -> np.ndarray:
        B = X.shape[0]
        rv = X[:, 3:].reshape(B, len(ROT), 3)
        parts = [W_RIDGE * rv[:, 1:].reshape(B, -1)]                    # without the root: its rotation is free
        if w_prior > 0:
            ps = getattr(self, "prior_scale", None)
            ps = np.ones((len(ROT) - 1, 3)) if ps is None else ps[1:]
            d = (rv[:, 1:] - self.p_mean[1:]) * self.p_isd[1:] * ps
            parts.append(w_prior * d.reshape(B, -1))
            if self.full_W is not None:
                dev = (rv[:, 1:].reshape(B, -1) - self.full_mean) * ps.reshape(-1)
                parts.append(W_FULL_2D * (dev @ self.full_W.T))
            if getattr(self, "body_follow", 0.0) > 0:
                y = rv[..., 1] - self.p_mean[:, 1]                     # lateral bend from horse 1's mean
                c = y[:, self.body_idx].sum(1) - self.body_follow * y[:, self.body_lead_idx].sum(1)
                parts.append(c[:, None] / np.radians(BODY_FOLLOW_SIGMA_DEG))
        if getattr(self, "carpus_idx", None) is not None:
            parts.append(np.maximum(0.0, self.carpus_lo - rv[:, self.carpus_idx, 0]) * self.carpus_isd)
        if prev is not None:
            parts.append(W_TEMP_ROT * (X[:, 3:] - prev[3:]))
            parts.append(W_TEMP_POS * (X[:, :3] - prev[:3]))
        return np.concatenate(parts, axis=1)


# ------------------------------------------------------------------ fitting ---

_H = 1e-5


def _solve_frame(fun_batch, x0, max_nfev=NFEV_WARM):
    eye = np.eye(NPARAM) * _H

    def fun(x):
        return fun_batch(x[None])[0]

    def jac(x):
        R = fun_batch(np.vstack([x[None], x[None] + eye]))
        return ((R[1:] - R[0]) / _H).T

    res = least_squares(fun, x0, jac=jac, method="trf", loss="soft_l1", f_scale=LOSS_F_SCALE,
                        max_nfev=max_nfev, xtol=1e-6, ftol=1e-6)
    return res.x, float(np.mean(res.fun[: res.fun.size] ** 2))


def _predict(prev, prev2):
    """Start of the next frame: previous + the same velocity (for the pelvis position; rotations - the previous ones)."""
    if prev2 is None:
        return prev.copy()
    x = prev.copy()
    x[:3] = 2 * prev[:3] - prev2[:3]
    return x


def _project(K, P):
    """P (..., 3) in the camera frame, cm -> pixels (..., 2), depth."""
    z = np.maximum(P[..., 2], 1.0)
    u = K[0, 0] * P[..., 0] / z + K[0, 2]
    v = K[1, 1] * P[..., 1] / z + K[1, 2]
    return np.stack([u, v], -1), z


def _root_from_frame(fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Rotation vector of the rotation that takes the skeleton axes (Z forward, Y up) to the given directions."""
    z = fwd / np.linalg.norm(fwd)
    y = up - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_rotvec()


REINIT_CM = 8.0             # 3d: if the previous frame fits worse - restart the frame from the markers


def _init_3d(model: HorseModel, obs: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Initial pose from markers: a rigid rotation and shift of the rest pose onto the visible markers (Kabsch method)."""
    x0 = model.rest_x()
    A = model.markers(x0[None])[0][ok]                 # rest-pose markers
    B = obs[ok]
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    x0[3:6] = Rotation.from_matrix(R).as_rotvec()
    x0[:3] = R @ (model.rest[0] - ca) + cb
    return x0


def solve_3d(model: HorseModel, M3: np.ndarray, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """M3 (F, 54, 3) cm, Y up; NaN - no marker. -> parameters (F, NPARAM), residual (F,) cm."""
    F = len(M3)
    X = np.zeros((F, NPARAM))
    err = np.full(F, np.nan)
    prev = prev2 = None
    for t in range(F):
        obs = M3[t]
        ok = np.isfinite(obs).all(1)
        if ok.sum() < 8:
            X[t] = prev if prev is not None else model.rest_x()
            continue
        fresh = prev is None or not np.isfinite(err[t - 1]) or err[t - 1] > REINIT_CM
        x0 = _init_3d(model, obs, ok) if fresh else _predict(prev, prev2)

        def fb(Xb, obs=obs, ok=ok, prev=prev):
            M = model.markers(Xb)
            d = ((M[:, ok] - obs[ok]) / SIGMA_3D_CM).reshape(len(Xb), -1)
            return np.concatenate([d, model.regularization(Xb, prev, W_PRIOR_3D)], axis=1)
        X[t], _ = _solve_frame(fb, x0, NFEV_FIRST if fresh else NFEV_WARM)
        M = model.markers(X[t][None])[0]
        err[t] = float(np.median(np.linalg.norm(M[ok] - obs[ok], axis=1)))
        prev2, prev = prev, X[t]
        if progress and (t % 25 == 0 or t == F - 1):
            progress(t + 1, F)
    _fill_leading(X, err)
    return X, err


def _fill_leading(X: np.ndarray, err: np.ndarray) -> None:
    """Frames before the first solved one (the horse is not in the frame yet) - a copy of the first solved one. Otherwise there the rest pose
    is at the origin (in 2d - inside the camera), and smoothing gives a depth jerk on the first frames with the horse."""
    ok = np.flatnonzero(np.isfinite(err))
    if len(ok) and ok[0] > 0:
        X[:ok[0]] = X[ok[0]]


YAWS_2D = np.radians(np.arange(0, 360, 45))   # initial horse orientations relative to the camera
# 2d: "stuck leg". If the confident points of a leg (weight > 0.5) are on average farther than LEG_RESCUE_SIG sigmas from the skeleton,
# the leg tries to restart: from the middle of the "horse pose prior" and from the mirror of the other leg of the pair; the best
# fit is taken. Without this (checked on PFERD, ID_1 0007) in 30 % of frames one of the legs got stuck in a wrong bend for
# 2-2.5 s (straightened "stilts"), the leg point miss 15-50 px with a network accuracy of 1-4 px.
LEG_RESCUE_SIG = 4.0
RESCUE_LEGS = {
    "lf": (["l_shoulder", "l_elbow", "l_carpus", "l_fetlock_front"],
           ["L_ShoulderJoint_21", "L_ElbowJoint_22", "L_CarpalJoint_23", "LF_FetlockJoint_24", "LF_Hoof_Back_72"]),
    "rf": (["r_shoulder", "r_elbow", "r_carpus", "r_fetlock_front"],
           ["R_ShoulderJoint_21", "R_ElbowJoint_22", "R_CarpalJoint_23", "RF_FetlockJoint_24", "RF_Hoof_Back_72"]),
    "lh": (["l_hip", "l_stifle", "l_hock", "l_fetlock_back"],
           ["L_HipJoint_27", "L_StifleJoint_28", "L_PointOfHock_29", "L_HockJoint_30", "LH_FetlockJoint_31",
            "LH_Hoof_Back_75"]),
    "rh": (["r_hip", "r_stifle", "r_hock", "r_fetlock_back"],
           ["R_HipJoint_27", "R_StifleJoint_28", "R_PointOfHock_29", "R_HockJoint_30", "RH_FetlockJoint_31",
            "RH_Hoof_Back_75"]),
}
PAIR_OF = {"lf": "rf", "rf": "lf", "lh": "rh", "rh": "lh"}
REINIT_2D_SIG = 4.0         # 2d: if the frame residual is more than this many sigmas - recheck the pose from scratch
# Two cameras: each frame starts from the previous one, and the solution can get stuck in a "normal but worse" one (02.11, ID_5 0003:
# the points of two runs agree to 1 px, yet the shoulder differs by 17 cm, carpus 162 deg vs 172 deg, miss 3.8 vs 3.3 px, lower
# legs 8.8 vs 4.9 cm - and so for the whole clip). Once every REPROBE_FRAMES frames - one more attempt from the mean pose with the same
# body position; it is taken only if the cost is lower by a factor of REPROBE_GAIN. With one camera depth is not visible and
# such a jump is dangerous (the horse changes distance) - only for two.
REPROBE_FRAMES = 15
REPROBE_GAIN = 0.97


def _init_2d(model: HorseModel, uv, w, K, height_px, ground=None):
    """Initial poses for a frame without a good previous one: the rest pose rotated to 8 directions about the vertical
    (side-on, muzzle to the camera, away from the camera and oblique), at the depth where horse 1 gives such a height in the frame."""
    ok = w > 0
    body_h = float(model.rest[JIDX["spine_3"], 1])                            # height at the withers, cm
    depth = K[1, 1] * body_h / max(height_px, 10.0)
    c = uv[ok].mean(0) if ok.any() else np.array([K[0, 2], K[1, 2]])
    ray = np.array([(c[0] - K[0, 2]) / K[0, 0], (c[1] - K[1, 2]) / K[1, 1], 1.0]) * depth
    center_rest = model.rest.mean(0) - model.rest[0]
    x0s = []
    up = np.array([0.0, -1.0, 0.0]) if ground is None else np.asarray(ground[0], float)
    side = np.cross(up, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    ahead = np.cross(side, up)                                                # away from the camera, along the floor
    for yaw in YAWS_2D:
        fwd = np.cos(yaw) * side + np.sin(yaw) * ahead
        x0 = model.rest_x()
        x0[3:6] = _root_from_frame(fwd, up)
        Rr = Rotation.from_rotvec(x0[3:6]).as_matrix()
        x0[:3] = ray - Rr @ center_rest
        if ground is not None:
            # lower/raise along the ray so that the rest-pose hooves stand on the floor
            n, dd = np.asarray(ground[0], float), float(ground[1])
            hoof = x0[:3] + Rr @ (model.rest[JIDX["l_hoof_front"]] - model.rest[0])
            r = ray / np.linalg.norm(ray)
            if abs(n @ r) > 0.05:
                x0[:3] += r * ((dd - n @ hoof) / (n @ r))
        x0s.append(x0)
    return x0s


def _ground_terms(pw, Rw, ground, hoof_idx, hoof_rest):
    """Floor residuals (batched): body tilt, hooves under the floor, the lowest hoof on the floor."""
    n, d = np.asarray(ground[0], float), float(ground[1])
    u = Rw[:, 0, :, 1]                                                         # pelvis "up" axis
    tilt = (u - n) / np.radians(TILT_SIGMA_DEG)
    h = pw[:, hoof_idx] @ n - d - hoof_rest                                    # height of the hooves above the floor, cm
    below = np.minimum(h, 0.0) / FLOOR_SIGMA_CM
    tau = CONTACT_TAU_CM
    hm = h.min(1, keepdims=True)
    soft = hm - tau * np.log(np.exp(-(h - hm) / tau).sum(1, keepdims=True))
    contact = soft / CONTACT_SIGMA_CM
    return [tilt, below, contact]


GROUND_SPREAD_CM = (40.0, 160.0)   # spread of hooves along the floor axis (cm): less - "the camera stands level", more - by the hooves


def fit_ground(model: HorseModel, X: np.ndarray, info: dict | None = None):
    """Floor from the solution in the camera frame: through the lowest hoof of the frames (lowest 60 %).
    The floor tilt along a direction is taken from the hooves only if over the clip the hooves in that direction
    spread enough (40 -> 160 cm: weight 0 -> 1); along a direction with no spread (the horse stands, walks along
    a line) the floor is taken horizontal for the camera ("the camera stands level": up = -y of the camera). On a PFERD check
    without this the tilt error reached 11 deg on short segments. -> (n, d): n - "up", n.p = d."""
    pw, _ = model.fk(X)
    hoof_idx = [JIDX[h] for h in HOOVES]
    rest_h = model.rest[hoof_idx, 1] - model.rest[hoof_idx, 1].min()
    hv = pw[:, hoof_idx]                                                       # (F, 4, 3)
    level = np.array([0.0, -1.0, 0.0])
    n = level.copy()
    for _ in range(3):
        h = hv @ n - rest_h
        k = np.argmin(h, axis=1)
        low = hv[np.arange(len(hv)), k] - rest_h[k][:, None] * n
        hl = low @ n
        keep = hl <= np.percentile(hl, 60)
        Q = low[keep]
        _, sv, vt = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
        rms = sv / np.sqrt(max(len(Q), 1))
        nn = level.copy()
        ws = []
        for i in range(2):                                                     # two floor axes
            w = float(np.clip((rms[i] - GROUND_SPREAD_CM[0]) / (GROUND_SPREAD_CM[1] - GROUND_SPREAD_CM[0]), 0, 1))
            nn = nn - w * (nn @ vt[i]) * vt[i]
            ws.append(w)
        if info is not None:
            info["spread_cm"] = [round(float(x), 1) for x in rms[:2]]
            info["weights"] = [round(x, 2) for x in ws]
        nn /= np.linalg.norm(nn)
        if np.degrees(np.arccos(np.clip(nn @ level, -1, 1))) > 35:               # bad estimate
            nn = level
        n = nn
    h = hv @ n - rest_h
    d = float(np.percentile(h.min(axis=1), 10))
    return n, d


LEVEL_MAX_TILT_DEG = 20.0   # floor through the stance hooves: farther than this from the previous one - not trusted


def fit_ground_stance(model: HorseModel, X: np.ndarray, stance: np.ndarray, n0: np.ndarray):
    """Floor through the stance hooves (stance (F, 4) - the hoof is standing; all four at once, not only the lowest as in fit_ground):
    the tilt along the frame is visible even when the horse does not walk - the hooves are spread over the body length. n0 - the previous "up".
    The tilt is only along the horizontal of the frame: a full plane on a grazing horse rolled the floor by 12 deg sideways (in
    depth, where the hooves are wrong with one camera) - the camera "sank" to 0.1 m, withers roll 6 deg -> 15 deg; along the frame
    - 0.9 deg, camera 1.6 m (measurements - at LEVEL_SIGMA_CM). PFERD ID_1 0007: tilt against calibration 1.9 deg -> 1.3 deg.
    -> (n, d) as in fit_ground."""
    hoof_idx = [JIDX[h] for h in HOOVES]
    rest_h = model.rest[hoof_idx, 1] - model.rest[hoof_idx, 1].min()
    hv = model.fk(X)[0][:, hoof_idx]
    n0 = np.asarray(n0, float)
    old = (n0, float(np.percentile((hv @ n0 - rest_h).min(axis=1), 10)))
    if stance.sum() < 12:
        return old
    # the tilt is only along the horizontal of the frame (camera x axis on the floor): across, in depth, the hooves with one camera
    # stand wrong (near / far), and a full plane rolled the floor - the camera "sank" by 0.1 m
    f = np.array([1.0, 0.0, 0.0]) - n0[0] * n0
    f /= np.linalg.norm(f)
    h = (hv @ n0 - rest_h)[stance]
    s = (hv @ f)[stance]
    keep = np.ones(len(h), bool)
    for _ in range(3):                                                         # line h = c + k*s, without outliers
        k, c = np.polyfit(s[keep], h[keep], 1)
        r = h - (c + k * s)
        mad = float(np.median(np.abs(r[keep]))) * 1.4826 + 1e-6
        keep = np.abs(r) < 3 * mad
    m = n0 - k * f
    if np.degrees(np.arctan(abs(k))) > LEVEL_MAX_TILT_DEG:
        return old
    return m / np.linalg.norm(m), float(c / np.linalg.norm(m))


def point_weights(conf: np.ndarray, thr: float = 0.2) -> np.ndarray:
    """Point weight from network confidence: 0 below (threshold - 0.1), 1 above (threshold + 0.2), linear in between.
    The threshold is the same as in the window (v2: 0.2; v1: 0.5): the confidence scale differs between models."""
    lo = max(CONF_MIN, thr - 0.1)
    return np.clip((conf - lo) / CONF_RAMP, 0.0, 1.0)


def relative_pose(cam1: dict, cam2: dict):
    """Two PFERD cameras (R, T: p_cam = R*X_world + T, metres) -> pose of the second in the frame of the first: p2 = R21*p1 + t21 (cm)."""
    R1, T1 = np.asarray(cam1["R"], float), np.asarray(cam1["T"], float).ravel()
    R2, T2 = np.asarray(cam2["R"], float), np.asarray(cam2["T"], float).ravel()
    R21 = R2 @ R1.T
    return R21, (T2 - R21 @ T1) * 100.0


# Two cameras know the true size of the horse, but the model is one (the size of horse ID_1). 02.11, ID_5 0003 (a horse unfamiliar to the network):
# the horse is 0.78 times smaller than the model - the model did not fit the points: miss 5 px, head + neck 15 cm, although direct triangulation
# of the same points gives 3.8 cm. The size is from segments that do not bend in the body (triangulation of confident points of both cameras,
# median over frames and segments); the camera baseline and the floor are divided by it: the solver works in the model's size, the position of the
# cameras in the axes of the first camera does not change. ID_1 0007: 0.987 - closer to 1 than TWO_CAM_SIZE_TOL we do not touch.
TWO_CAM_SIZE_PAIRS = (("L_CarpalJoint_23", "LF_FetlockJoint_24"), ("R_CarpalJoint_23", "RF_FetlockJoint_24"),
                      ("L_HockJoint_30", "LH_FetlockJoint_31"), ("R_HockJoint_30", "RH_FetlockJoint_31"),
                      ("LF_FetlockJoint_24", "LF_Hoof_Back_72"), ("RF_FetlockJoint_24", "RF_Hoof_Back_72"),
                      ("LH_FetlockJoint_31", "LH_Hoof_Back_75"), ("RH_FetlockJoint_31", "RH_Hoof_Back_75"),
                      ("C_Back_1_10", "C_Back_6_15"))
TWO_CAM_SIZE_CONF = 0.5
TWO_CAM_SIZE_MIN = 30      # frames per segment
TWO_CAM_SIZE_TOL = 0.03
TWO_CAM_BAD_PX = 15.0      # own calibration: leg triangulation miss larger than this - warn


def two_cam_size(model: HorseModel, uv, conf, uv2, conf2, cam1: dict, cam2: dict) -> float:
    """Horse size relative to the model from two PFERD cameras (R, T - metres; K, D). Nothing to measure with -> 1.0."""
    import cv2
    F, N = uv.shape[:2]
    und = lambda xy, c: cv2.undistortPoints(np.asarray(xy, float).reshape(-1, 1, 2), np.asarray(c["K"], float),
                                            np.asarray(c["D"], float)).reshape(F, N, 2)
    u1, u2 = und(uv, cam1), und(uv2, cam2)
    ok = (conf >= TWO_CAM_SIZE_CONF) & (conf2 >= TWO_CAM_SIZE_CONF) & np.isfinite(u1).all(-1) & np.isfinite(u2).all(-1)
    if not ok.any():
        return 1.0
    pose = lambda c: np.hstack([np.asarray(c["R"], float), np.asarray(c["T"], float).reshape(3, 1)])
    h = cv2.triangulatePoints(pose(cam1), pose(cam2), u1[ok].T, u2[ok].T)
    X = np.full((F, N, 3), np.nan)
    X[ok] = (h[:3] / h[3]).T * 100.0
    rest = model.markers(np.zeros((1, NPARAM)))[0]
    idx = {n: i for i, n in enumerate(hp.POINTS)}
    ratios = []
    for a, b in TWO_CAM_SIZE_PAIRS:
        d = np.linalg.norm(X[:, idx[a]] - X[:, idx[b]], axis=1)
        d = d[np.isfinite(d)]
        if len(d) >= TWO_CAM_SIZE_MIN:
            ratios.append(np.median(d) / np.linalg.norm(rest[idx[a]] - rest[idx[b]]))
    return float(np.median(ratios)) if ratios else 1.0


def _undistort_points(uv: np.ndarray, K, D) -> np.ndarray:
    """Points (F, N, 2) px -> without lens distortion, in the same matrix K."""
    import cv2
    F, N = uv.shape[:2]
    K = np.asarray(K, float)
    out = cv2.undistortPoints(np.nan_to_num(uv).reshape(-1, 1, 2), K, np.asarray(D, float), P=K).reshape(F, N, 2)
    out[~np.isfinite(uv).all(-1)] = np.nan
    return out


def _pair_error_px(uv, conf, uv2, conf2, cam1: dict, cam2: dict) -> float:
    """Agreement of two cameras: triangulation miss of confident leg points, px, median (points already undistorted)."""
    import cv2
    legs = [i for i, n in enumerate(hp.POINTS) if hp.REGION[n] == "lower_leg"]
    ok = (conf[::5][:, legs] >= TWO_CAM_SIZE_CONF) & (conf2[::5][:, legs] >= TWO_CAM_SIZE_CONF)
    a, b = uv[::5][:, legs][ok], uv2[::5][:, legs][ok]
    good = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if good.sum() < 20:
        return float("nan")
    a, b = a[good], b[good]
    pose = lambda c: np.asarray(c["K"], float) @ np.hstack([np.asarray(c["R"], float), np.asarray(c["T"], float).reshape(3, 1)])
    P1, P2 = pose(cam1), pose(cam2)
    h = cv2.triangulatePoints(P1, P2, a.T, b.T)
    e = []
    for P, q in ((P1, a), (P2, b)):
        r = (P @ h).T
        e.append(np.linalg.norm(r[:, :2] / r[:, 2:] - q, axis=1))
    return float(np.median(np.concatenate(e)))


def board_flip(uv, conf, uv2, conf2, cam1: dict, cam2: dict) -> tuple[dict, float, bool]:
    """Own calibration: the board is symmetric under a 180 deg rotation, so the origin and axes of the two cameras may not match. Camera 2
    in two variants, the one where the horse points converge stays. -> (camera 2, miss px, whether it was flipped)."""
    alt = dict(cam2)
    alt["R"] = np.asarray(cam2["R"], float) @ np.diag([-1.0, -1.0, 1.0])
    e0, e1 = _pair_error_px(uv, conf, uv2, conf2, cam1, cam2), _pair_error_px(uv, conf, uv2, conf2, cam1, alt)
    if np.isfinite(e1) and (not np.isfinite(e0) or e1 < 0.5 * e0):
        return alt, e1, True
    return cam2, e0, False


FLOOR_INLIER_CM = 4.0      # robust floor: a stance hoof closer than this to the plane is on the floor
FLOOR_TRIES = 4000         # how many triples of stances to try
FLOOR_MIN_COS = 0.85       # a plane farther than this from the previous "up" (~32 deg) is not a floor
FLOOR_MIN_SHARE = 0.5      # fewer than this share of stances on the plane - keep the previous floor


def fit_ground_robust(model: HorseModel, X: np.ndarray, stance: np.ndarray, old: tuple, info: dict | None = None):
    """Two cameras, own calibration: the floor is the plane on which most stance hooves stand (brute force over triples).
    fit_ground looks only at the lowest hoof and keeps the tilt from the spread: one bad segment rolled the floor (ID_5 0004:
    by 9.2 deg, 0008: by 13.4 deg, front hooves "in the air" by 15-40 cm). Here such frames simply do not land on the plane:
    stance height spread 170.7 -> 27.0 and 41.6 -> 4.2 cm; on trials with a correct floor the rotation is 0.1-0.6 deg.
    stance (F, 4) - the hoof is standing, old - the previous floor (n, d). -> (n, d) as in fit_ground."""
    n0 = np.asarray(old[0], float)
    hoof_idx = [JIDX[h] for h in HOOVES]
    rest_h = model.rest[hoof_idx, 1] - model.rest[hoof_idx, 1].min()
    P = (model.fk(X)[0][:, hoof_idx] - rest_h[None, :, None] * n0)[stance[:len(X)]]
    if len(P) < 12:
        return old
    rng = np.random.default_rng(0)                                             # the same result on the same trial
    tri = P[rng.integers(len(P), size=(FLOOR_TRIES, 3))]
    N = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    L = np.linalg.norm(N, axis=1)
    ok = L > 1e-3
    N, a = N[ok] / L[ok, None], tri[ok, 0]
    N *= np.sign(N @ n0)[:, None]
    ok = N @ n0 >= FLOOR_MIN_COS
    best, inl = 0, None
    for n, q in zip(N[ok], a[ok]):
        m = np.abs((P - q) @ n) < FLOOR_INLIER_CM
        if m.sum() > best:
            best, inl = int(m.sum()), m
    if inl is None or inl.mean() < FLOOR_MIN_SHARE:
        return old
    c = P[inl].mean(0)
    n = np.linalg.svd(P[inl] - c, full_matrices=False)[2][-1]
    n = n * np.sign(n @ n0)
    if info is not None:
        info["floor_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(n @ n0, -1, 1)))), 1)
        info["floor_share"] = round(float(inl.mean()), 2)
    return n, float(c @ n)


def calibrated_ground(cam1: dict):
    """Floor from the PFERD calibration (world: Z up, floor Z = 0, metres) in the frame of the first camera -> (n, d) as in fit_ground.
    Check on ID_1 0007: the lowest hoof markers - median Z -0.2 cm, tilt of the plane under them 1.3 deg."""
    R1, T1 = np.asarray(cam1["R"], float), np.asarray(cam1["T"], float).ravel()
    n = R1 @ np.array([0.0, 0.0, 1.0])
    return n, float(n @ T1) * 100.0


START_FRAME = 10           # two cameras: the frame to start solving from
START_MIN_FRAMES = 40      # on a shorter trial - from zero


def solve_2d(model: HorseModel, uv: np.ndarray, conf: np.ndarray, K: np.ndarray, box_h: np.ndarray,
             progress=None, ground: tuple | None = None, thr: float = 0.2,
             gait: tuple | None = None, extra: list | None = None,
             pins: tuple | None = None, level: tuple | None = None,
             straight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """uv (F, 54, 2) px, conf (F, 54), K - camera matrix. The solution is in the camera frame (x right, y down, z forward).
    ground - the floor (n, d): n - "up" in the camera frame, the floor is the points p with n.p = d; then the body is held
    parallel to the floor, the hooves do not go under the floor, and the lowest hoof stands on it.
    extra - more cameras (synchronous, calibrated): a list of {uv, conf, K, R, t, box_h}; a point in the frame of
    that camera = R*p + t (p - in the frame of the first, cm). Then depth is given by the points themselves.
    pins - hoof stances (foot_pins): (points (F, 4, 3) cm, weights (F, 4)); the hoof is held at its point.
    level - "hooves on one floor": (n "up", floor height, stances (F, 4) bool); a hoof in stance is at floor height,
    no hoof is under the floor.
    straight - "stance legs straight": weights (F, 4) (HOOVES order), see STRAIGHT_TARGET.
    -> parameters (F, NPARAM), residual (F,) px (median over all cameras)."""
    F = len(uv)
    X = np.zeros((F, NPARAM))
    err = np.full(F, np.nan)
    prev = None
    cams = [{"uv": uv, "W": point_weights(conf, thr), "K": K, "R": np.eye(3), "t": np.zeros(3), "box_h": box_h}]
    for e in extra or []:
        cams.append({"uv": e["uv"], "W": point_weights(e["conf"], thr), "K": e["K"], "R": np.asarray(e["R"], float),
                     "t": np.asarray(e["t"], float), "box_h": e.get("box_h", np.full(F, np.nan))})
    for c in cams:
        c["W"][~np.isfinite(c["uv"]).all(-1)] = 0.0
    reinit = reprobed = 0
    hoof_idx = [JIDX[h] for h in HOOVES]
    hoof_rest = model.rest[hoof_idx, 1] - model.rest[hoof_idx, 1].min()          # 0 and ~2 cm
    st_top = [JIDX[a] for a, _ in STRAIGHT_LEGS]
    st_end = [JIDX[b] for _, b in STRAIGHT_LEGS]
    st_len = STRAIGHT_TARGET * np.linalg.norm(model.rest[st_top] - model.rest[st_end], axis=-1)
    legs = {k: ([3 + 3 * RIDX[j] for j in js], [hp.POINTS.index(n) for n in ns])
            for k, (js, ns) in RESCUE_LEGS.items()}
    mirror = np.array([1.0, -1.0, -1.0])
    rescued = 0
    # two cameras: the trial starts from frame START_FRAME back to zero, then forward: on the very first frames the horse is often
    # poorly visible, and the solution started from a wrong depth (ID_5 0008: the whole clip off by 35 cm)
    order = list(range(START_FRAME, -1, -1)) + list(range(1, F)) if extra and F > START_MIN_FRAMES else range(F)
    for t in order:
        views = []
        for c in cams:
            w = c["W"][t]
            ok = w > 0
            if ok.sum() < 3:
                continue
            obs = c["uv"][t]
            hpx = float(c["box_h"][t]) if np.isfinite(c["box_h"][t]) and c["box_h"][t] > 10 else \
                float(np.nanmax(obs[ok, 1]) - np.nanmin(obs[ok, 1]))
            views.append({"K": c["K"], "R": c["R"], "t": c["t"], "obs": obs, "ok": ok, "w": w, "hpx": hpx,
                          "sig": max(2.0, SIGMA_2D_FRAC * hpx), "first": c is cams[0]})
        if sum(int(v["ok"].sum()) for v in views) < 6:
            X[t] = prev if prev is not None else model.rest_x()
            continue

        g_idx = np.flatnonzero(gait[1][t] > 0.01) if gait is not None else np.zeros(0, int)

        def proj(v, M):
            Mc = M if v["first"] else M @ v["R"].T + v["t"]
            return _project(v["K"], Mc)[0]

        def fb(Xb, views=views, prev=prev, t=t, g_idx=g_idx):
            M, pw, Rw = model.markers_full(Xb)
            parts = []
            for v in views:
                p = proj(v, M)
                parts.append(((p[:, v["ok"]] - v["obs"][v["ok"]]) / v["sig"] * v["w"][v["ok"]][:, None]).reshape(len(Xb), -1))
            parts.append(model.regularization(Xb, prev, W_PRIOR_2D))
            if getattr(model, "stiff", 0.0) > 0:
                parts.append(model.leg_plane(pw, Rw))
            if getattr(model, "depth_target", 0.0) > 0:                     # "the horse is about N m away"
                parts.append((Xb[:, 2:3] - model.depth_target) / model.depth_sigma)
            if ground is not None:
                parts += _ground_terms(pw, Rw, ground, hoof_idx, hoof_rest)
            if pins is not None and pins[1][t].any():
                parts.append(((pw[:, hoof_idx] - pins[0][t]) * (pins[1][t] / FOOT_LOCK_SIGMA_CM)[:, None])
                             .reshape(len(Xb), -1))
            if level is not None:
                hh = pw[:, hoof_idx] @ level[0] - hoof_rest - level[1]           # height of the hooves above the floor, cm
                parts.append(hh * (level[2][t] / LEVEL_SIGMA_CM))
                parts.append(np.minimum(hh, 0.0) / FLOOR_SIGMA_CM)
            if straight is not None and straight[t].any():                   # a leg in stance - not shorter
                ln = np.linalg.norm(pw[:, st_top] - pw[:, st_end], axis=-1)
                parts.append(np.maximum(st_len - ln, 0.0) * (straight[t] / STRAIGHT_SIGMA_CM))
            if len(g_idx):
                rv = Xb[:, 3:].reshape(len(Xb), len(ROT), 3)[:, g_idx]
                gr = (rv - gait[0][t, g_idx]) * (gait[1][t, g_idx] / np.radians(GAIT_SIGMA_DEG))[:, None]
                parts.append(gr.reshape(len(Xb), -1))
            return np.concatenate(parts, axis=1)

        def miss_px(x):
            M = model.markers(x[None])[0]
            ds = [np.linalg.norm(proj(v, M[None])[0][v["ok"]] - v["obs"][v["ok"]], axis=1) for v in views]
            return float(np.median(np.concatenate(ds)))

        sig0 = min(v["sig"] for v in views)
        best = None
        if prev is not None:
            x, c = _solve_frame(fb, prev)
            best = (x, c, miss_px(x))
        if best is None or best[2] > REINIT_2D_SIG * sig0:
            # no previous frame or it does not fit: try the directions from scratch on the camera with more points
            v0 = max(views, key=lambda v: int(v["ok"].sum()))
            for x0 in _init_2d(model, v0["obs"], v0["w"], v0["K"], v0["hpx"], ground if v0["first"] else None):
                if not v0["first"]:                                            # from the frame of this camera to the first
                    Rt = v0["R"].T
                    x0 = x0.copy()
                    x0[:3] = Rt @ (x0[:3] - v0["t"])
                    x0[3:6] = Rotation.from_matrix(Rt @ Rotation.from_rotvec(x0[3:6]).as_matrix()).as_rotvec()
                x, c = _solve_frame(fb, x0, max_nfev=NFEV_FIRST)
                if best is None or c < best[1]:
                    best = (x, c, miss_px(x))
            reinit += 1
        elif len(views) > 1 and t % REPROBE_FRAMES == 0:
            x0 = best[0].copy()
            x0[6:] = model.p_mean[1:].ravel() if model.prior else 0.0
            x, c = _solve_frame(fb, x0, NFEV_FIRST)
            if c < REPROBE_GAIN * best[1]:
                best = (x, c, miss_px(x))
                reprobed += 1
        # stuck legs: restart a leg if its confident points (in any camera) are far from the skeleton
        for k, (pidx, ptx) in legs.items():
            leg_mask = np.zeros(len(hp.POINTS), bool)
            leg_mask[ptx] = True
            sure = sum(int((v["ok"] & leg_mask & (v["w"] > 0.5)).sum()) for v in views)
            if sure < 2:
                continue
            M = model.markers(best[0][None])[0]
            ds = []
            for v in views:
                sel = v["ok"] & leg_mask & (v["w"] > 0.5)
                if sel.any():
                    ds.append(np.linalg.norm(proj(v, M[None])[0][sel] - v["obs"][sel], axis=1) / v["sig"])
            if float(np.median(np.concatenate(ds))) <= LEG_RESCUE_SIG:
                continue
            starts = []
            x0 = best[0].copy()
            for q in pidx:
                ri = (q - 3) // 3
                x0[q:q + 3] = model.p_mean[ri] if model.prior else 0.0
            starts.append(x0)
            x1 = best[0].copy()
            for q, q2 in zip(pidx, legs[PAIR_OF[k]][0]):
                x1[q:q + 3] = best[0][q2:q2 + 3] * mirror
            starts.append(x1)
            for x0 in starts:
                x, c = _solve_frame(fb, x0, NFEV_FIRST)
                if c < best[1]:
                    best = (x, c, miss_px(x))
                    rescued += 1
        X[t], err[t] = best[0], best[2]
        prev = X[t]
        if progress and (t % 25 == 0 or t == F - 1):
            progress(t + 1, F)
    _fill_leading(X, err)
    return X, err


# ---------------------------------------------------------------- after fitting ---

# 2d, one camera: the pelvis depth (along the camera ray) is taken from the horse size in the frame and sways - on the PFERD
# reference (ID_1 0007, Miqus 63, trot, frames 0-899; body depth against mocap in the camera frame) sway
# faster than 1 Hz, p95: the solver 27 cm, mocap 2 cm. Depth is smoothed separately and harder (2nd-order Butterworth,
# forward-backward), the horse moves along the camera ray - in the image it stays in place. Depth error
# (without a constant shift), median / p95, cm: none 10.6 / 44.4; 2 Hz 8.4 / 36.6; 1 Hz 6.5 / 31.4;
# 0.5 Hz 5.9 / 28.5 (chosen); 0.25 Hz 13.0 / 43.5. --depth-smooth 0 - off.
DEPTH_SMOOTH_HZ = 0.5
# 2d, one camera, optional (--fixed-distance 1): the horse at one distance from the camera. The solver takes the distance
# itself - the median pelvis depth of pass 1 (from the horse size in the frame), in the next pass the pelvis is held at it,
# sigma DISTANCE_SIGMA_CM. Entering your own number is not allowed: depth with one camera comes from horse 1's size, a foreign number makes
# the horse "of the wrong size", and the solver compensates with the pose (measured: at 20 m it gave 7.05 m instead of 6.8, worse pose).
# Only when the horse hardly moves towards / away from the camera (grazing, standing). Measured 01.11 on a grazing one (808 frames),
# pelvis at 6.8 m: pelvis depth p5-p95 / jump when she raises her head (frames 630-650 -> 700-720) / body yaw
# over 3 s / point miss median, p95: none 66 cm / +55 cm / 4.4 deg / 17.1, 21.9 px; only holding the pelvis - 27 / +24 /
# 4.6 deg / 17.0, 21.6 ("no hoof sliding" stances from pass 1, where the horse still walked, pulled it back);
# hold the pelvis and shift pass 1 there along the ray (as now) - 7 cm / +6 cm / 2.5 deg / 17.9, 21.6 px.
DISTANCE_SIGMA_CM = 2.0


def smooth_depth(X: np.ndarray, fps: float, cutoff: float) -> np.ndarray:
    """X in the camera frame: pelvis depth through a filter with cutoff, Hz; the pelvis moves along its ray (x, y x z'/z)."""
    from scipy.signal import butter, filtfilt
    if not cutoff or cutoff <= 0 or len(X) < 16 or cutoff >= fps / 2:
        return X
    b, a = butter(2, cutoff / (fps / 2))
    z = X[:, 2]
    zs = filtfilt(b, a, z)
    Y = X.copy()
    Y[:, :3] *= (zs / np.where(np.abs(z) > 1e-6, z, 1.0))[:, None]
    return Y


def smooth(X: np.ndarray, fps: float, cutoff: float) -> np.ndarray:
    """4th-order Butterworth without time shift: over the pelvis position and the joint quaternions."""
    from scipy.signal import butter, filtfilt
    F = len(X)
    if not cutoff or cutoff <= 0 or F < 16 or cutoff >= fps / 2:
        return X.copy()
    b, a = butter(4, cutoff / (fps / 2))
    Y = X.copy()
    Y[:, :3] = filtfilt(b, a, X[:, :3], axis=0)
    for r in range(len(ROT)):
        q = Rotation.from_rotvec(X[:, 3 + 3 * r:6 + 3 * r]).as_quat()
        for t in range(1, F):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        q = filtfilt(b, a, q, axis=0)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        Y[:, 3 + 3 * r:6 + 3 * r] = Rotation.from_quat(q).as_rotvec()
    return Y


HOOVES = ["l_hoof_front", "r_hoof_front", "l_hoof_back", "r_hoof_back"]


HOOF_FLOOR_CM = 0.9        # lowest hoof above the floor, median over frames (PFERD mocap ID_1 0007: 0.9 cm)


def camera_to_world(model: HorseModel, X: np.ndarray, ground: tuple | None = None, from_hooves: bool = True):
    """2d mode: solution in the camera frame -> world with a horizontal floor (Y up, Y = 0 - the floor).
    The floor is ground (n, d) or the fit_ground estimate from the hooves. The world X axis is along the camera x axis, the pelvis in the first frame
    above the origin. -> (X in the world, rotation world<-camera R (3, 3), shift t: p_world = R @ p_cam + t).
    from_hooves - floor height from the hooves: the lowest hoof of a frame is, in the median, HOOF_FLOOR_CM above the floor. Previously
    the 10th percentile was used - the horse hung 15 cm above the floor (ID_1 0007: pelvis 155.6 cm against 138.6 in mocap,
    lowest hoof 15.4 cm against 0.9); with the median the pelvis is 141.1 cm. False - the floor is given exactly (calibration): Y = 0 is
    it."""
    n, d = ground if ground is not None else fit_ground(model, X)
    y = np.asarray(n, float) / np.linalg.norm(n)
    x = np.array([1.0, 0.0, 0.0]) - y[0] * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    R = np.stack([x, y, z], axis=0)                                            # rows - the world axes in the camera
    pw, _ = model.fk(X[:1])
    t = -R @ pw[0, 0]
    if from_hooves:
        low = model.fk(X)[0][:, [JIDX[h] for h in HOOVES]] @ y                  # height of the hooves along "up"
        t[1] = -float(np.median(low.min(axis=1))) + HOOF_FLOOR_CM
    else:
        t[1] = -float(d)
    Xw = X.copy()
    Xw[:, :3] = X[:, :3] @ R.T + t
    Rr = Rotation.from_rotvec(X[:, 3:6]).as_matrix()
    Xw[:, 3:6] = Rotation.from_matrix(R @ Rr).as_rotvec()
    return Xw, R, t


def to_json(model: HorseModel, X: np.ndarray, fps: float, meta: dict) -> dict:
    rot = {}
    for n in ROT:
        e = Rotation.from_rotvec(X[:, 3 + 3 * RIDX[n]:6 + 3 * RIDX[n]]).as_euler("xyz", degrees=True)
        e = np.degrees(np.unwrap(np.radians(e), axis=0))
        rot[n] = np.round(e, 4).tolist()
    return {
        "format": "mocapstudio-skeleton", "version": 1, "rig": "horse",
        "units": "cm", "up": "Y", "forward": "Z", "rotate_order": "xyz",
        "fps": fps, "start_frame": int(meta.get("frame0", 0)), "frames": len(X),
        "joints": [{"name": n, "parent": hs.PARENT[n], "offset": np.round(model.offset[JIDX[n]], 4).tolist(),
                    "animated": n in RIDX} for n in NAMES],
        "root_translation": np.round(X[:, :3], 4).tolist(),
        "rotations": rot,
        "info": meta,
    }


def write_outputs(model: HorseModel, X: np.ndarray, fps: float, out_dir: Path, stem: str, mode: str, meta: dict,
                  extra: dict | None = None, camera: dict | None = None) -> dict:
    """camera - the video camera (R, t: p_world = R*p_cam + t; K; size; video; points): in the Maya scene - video_cam."""
    import horse_maya_export as hme
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{stem}_horse_{mode}"
    data = to_json(model, X, fps, meta)
    if camera:
        data["camera"] = camera
    if extra is not None and "stance" in extra:          # solver stances -> track_*.contact of the Maya scene
        data["stance"] = np.asarray(extra["stance"], bool).astype(int).T.tolist()
    Path(str(base) + ".json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    ma = Path(str(base) + ".ma")
    ma.write_text(hme.skeleton_to_ma(data, ma.stem), encoding="utf-8", newline="\n")
    pw, _ = model.fk(X)
    np.savez_compressed(Path(str(base) + ".npz"), joints=pw.astype(np.float32), names=np.array(NAMES),
                        parents=model.parent, fps=fps, mode=mode, rest=model.rest.astype(np.float32),
                        **(extra or {}))
    return {"json": str(base) + ".json", "ma": str(ma), "npz": str(base) + ".npz"}


# ---------------------------------------------------------------------- run ---

def load_prior() -> dict | None:
    return json.loads(PRIOR_FILE.read_text(encoding="utf-8")) if PRIOR_FILE.exists() else None


def load_full_prior() -> dict | None:
    if not PRIOR_FULL_FILE.exists():
        return None
    d = np.load(PRIOR_FULL_FILE)
    return {"mean": d["mean"], "whiten": d["whiten"]}


def _log_ground(ground, k):
    import os
    if os.environ.get("HORSE_DEBUG_GROUND"):
        print(f"[ground {k}] n={np.round(ground[0], 3)} d={ground[1]:.1f}", file=sys.stderr, flush=True)


def foot_pins(model: HorseModel, X: np.ndarray, views: list, ground: tuple, thr: float = 0.2, info: dict | None = None,
              force: np.ndarray | None = None):
    """Hoof stances from the video. views - cameras [(uv, conf, box_h)]; X - pass 1 (smoothed), ground - the floor (n, d).
    A hoof is in stance if in at least one camera its confident point almost stands still and it is not higher than the lowest hoof by
    FOOT_LOCK_HIGH_CM (stands for at least FOOT_LOCK_LONG frames - at any height); segments shorter than FOOT_LOCK_MIN frames are not taken, a 1-frame gap is filled.
    force - manual contacts (F, 4) bool: in these frames the hoof is in stance without checks (any length).
    -> (points (F, 4, 3) - median of pass 1 over the stance, weights (F, 4): 1, on the edge frames of a stance 0.5)."""
    F = len(X)
    pw, _ = model.fk(X)
    hv = pw[:, [JIDX[h] for h in HOOVES]]
    hi = [hp.POINTS.index(n) for n in HOOF_POINTS]
    still = np.zeros((F, 4), bool)
    for uv, conf, box_h in views:
        W = point_weights(conf, thr)
        hpx = np.asarray(box_h, float).copy()
        bad = ~(np.isfinite(hpx) & (hpx > 10))
        if bad.any():
            y = np.where(W > 0.5, uv[..., 1], np.nan)
            with np.errstate(all="ignore"):
                hpx[bad] = (np.nanmax(y, axis=1) - np.nanmin(y, axis=1))[bad]
        sp = np.linalg.norm(np.gradient(uv[:, hi], axis=0), axis=-1)
        ok = (W[:, hi] > 0.5) & np.isfinite(sp) & np.isfinite(hpx)[:, None]
        with np.errstate(invalid="ignore"):
            still |= ok & (sp < FOOT_LOCK_PX * hpx[:, None])
    h = hv @ np.asarray(ground[0], float)
    rest_h = model.rest[[JIDX[x] for x in HOOVES], 1] - model.rest[[JIDX[x] for x in HOOVES], 1].min()
    h = h - rest_h
    long_ = np.zeros_like(still)
    for k in range(4):
        e = np.flatnonzero(np.diff(np.r_[0, still[:, k].astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            long_[a:b, k] = b - a >= FOOT_LOCK_LONG
    still &= ((h - h.min(axis=1, keepdims=True)) < FOOT_LOCK_HIGH_CM) | long_
    if force is not None:
        still |= force
    pins, w = np.zeros((F, 4, 3)), np.zeros((F, 4))
    for k in range(4):
        s = still[:, k].copy()
        s[1:-1] |= s[:-2] & s[2:]                                              # a one-frame gap
        e = np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a < FOOT_LOCK_MIN and not (force is not None and force[a:b, k].any()):
                continue
            pins[a:b, k] = np.median(hv[a:b, k], axis=0)
            w[a:b, k] = 1.0
            w[a, k] = w[b - 1, k] = 0.5
    if info is not None:
        info["foot_lock_share"] = round(float((w > 0).mean()), 2)
    return pins, w


def load_contacts(path: Path | None, s0: int, n: int) -> np.ndarray | None:
    """Manual hoof contacts: json {"legs": {hoof: [[frame_from, frame_to], ...]}} (video frames, inclusive) ->
    (n, 4) bool for frames s0 .. s0 + n - 1 (HOOVES order); no file / empty -> None."""
    if not path or not Path(path).exists():
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    m = np.zeros((n, 4), bool)
    for k, h in enumerate(HOOVES):
        for a, b in (d.get("legs") or {}).get(h, []):
            a, b = max(int(a) - s0, 0), min(int(b) - s0, n - 1)
            if b >= a:
                m[a:b + 1, k] = True
    return m if m.any() else None


JUMP_PELVIS_CM = 35.0      # breakdown: the pelvis is farther than this from its median within a second
JUMP_HEAD_CM = 60.0        # breakdown: the head is farther than this
JUMP_MAX_S = 1.5           # a longer segment is not a breakdown, leave it


def drop_jumps(model: HorseModel, X: np.ndarray, fps: float, info: dict | None = None) -> np.ndarray:
    """Two cameras: frames where the pelvis or head broke away from their median within a second are replaced by a smooth transition between
    neighbouring correct frames. ID_5 0008: pelvis jumps 102 -> 0, ID_4 0011: 56 -> 26, ID_1 0012: 27 -> 18 (together with the
    start from frame 10); real motion does not shift the median: a monotonic one goes along with it."""
    F = len(X)
    win = max(int(round(fps)) | 1, 5)
    head_i = [i for i, n in enumerate(hp.POINTS) if hp.REGION[n] == "head"]
    M = np.vstack([model.markers(X[i:i + 200]) for i in range(0, F, 200)])
    head = np.nanmedian(M[:, head_i], axis=1)
    pel = X[:, :3]
    med = lambda A: np.stack([median_filter(A[:, k], size=win, mode="nearest") for k in range(3)], 1)
    bad = (np.linalg.norm(pel - med(pel), axis=1) > JUMP_PELVIS_CM) | (np.linalg.norm(head - med(head), axis=1) > JUMP_HEAD_CM)
    bad = bad | np.r_[False, bad[:-1]] | np.r_[bad[1:], False]                 # and one frame on each side
    e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    out, fixed = X.copy(), 0
    rows = [3 + 3 * i for i in range((X.shape[1] - 3) // 3)]
    for a, b in zip(e[::2], e[1::2]):
        if a == 0 or b >= F or b - a > fps * JUMP_MAX_S:
            continue
        s = (np.arange(a, b) - (a - 1))[:, None] / (b - (a - 1))
        out[a:b, :3] = (1 - s) * X[a - 1, :3] + s * X[b, :3]
        for q in rows:
            R0, R1 = Rotation.from_rotvec(X[a - 1, q:q + 3]), Rotation.from_rotvec(X[b, q:q + 3])
            out[a:b, q:q + 3] = (R0 * Rotation.from_rotvec(s * (R0.inv() * R1).as_rotvec())).as_rotvec()
        fixed += b - a
    if info is not None:
        info["jump_frames"] = int(fixed)
    return out


def solve_2d_passes(model: HorseModel, uv, conf, K, box_h, progress=None, passes: int | None = None,
                    fps: float = 30.0, thr: float = 0.2, use_gait: bool = False, force_ground: tuple | None = None,
                    extra: list | None = None, foot_lock: bool = False, hooves_level: bool = False,
                    fixed_distance: bool = False, contacts: np.ndarray | None = None,
                    straight_legs: bool = False):
    """Pass 1 - frame by frame from the points; from it the floor (the plane under the hooves, needed for the scene: where "up" is).
    passes - how many "with floor" passes (body to the floor, hooves on the floor) to do afterwards; 0 by default: on
    PFERD with the floor the legs straightened - the solver pulled the hooves to the floor, straightening the knees (check ID_1 0007,
    frames 0-400: miss of confident leg points > 10 px 0.4 % without the floor against 19.7 % with the floor).
    use_gait - one more pass where the far legs follow the near ones (gait_targets from pass 1).
    foot_lock - one more pass where the hooves in stance stand still (foot_pins from pass 1).
    hooves_level - one more pass where the hooves in stance stand at one height - on the floor (LEVEL_SIGMA_CM).
    fixed_distance - one more pass where the pelvis is at one distance from the camera (median of pass 1).
    contacts - manual contacts (F, 4) bool (HOOVES order): the hoof is in stance, in place and on the floor.
    straight_legs - one more pass where the legs in stance (foot_pins) are not shorter than STRAIGHT_TARGET of the rest pose.
    -> X, residual px, floor (n, d), how many passes with the floor, info (floor, gait)."""
    passes = GROUND_PASSES if passes is None else passes
    F = len(uv)
    manual = contacts if contacts is not None and contacts.any() else None
    n_more = passes if passes > 0 else (1 if (use_gait or foot_lock or hooves_level or fixed_distance or straight_legs or manual is not None) else 0)
    total = F * (1 + n_more)

    def prog(k):
        return None if progress is None else (lambda i, n: progress(k * F + i, total))
    X, err = solve_2d(model, uv, conf, K, box_h, prog(0), thr=thr, extra=extra)
    ginfo = {}
    if fixed_distance:                                  # the horse at one distance - its own (pass 1)
        model.depth_target, model.depth_sigma = float(np.median(X[:, 2])), DISTANCE_SIGMA_CM
        ginfo["distance_m"] = round(model.depth_target / 100.0, 2)
        X = X.copy()                                    # and pass 1 - the same way (along the ray): hoof stances and floor
        X[:, :3] *= (model.depth_target / np.where(np.abs(X[:, 2]) > 1e-6, X[:, 2], 1.0))[:, None]   # are from it
    ground = fit_ground(model, smooth(X, fps, 6.0), ginfo) if force_ground is None else force_ground
    gait = None
    if use_gait:
        gait = gait_targets(model, smooth(X, fps, 6.0), point_weights(conf, thr), fps, ginfo)
    pins = level = straight = None
    if foot_lock or hooves_level or straight_legs or manual is not None:
        Xs = smooth(X, fps, 6.0)
        made = foot_pins(model, Xs, [(uv, conf, box_h)] + [(e["uv"], e["conf"], e.get("box_h", np.full(F, np.nan)))
                                                            for e in extra or []], ground, thr, ginfo, force=manual)
        stance = made[1] > 0
        ginfo["stance"] = stance
        if straight_legs:
            straight = stance.astype(float)
        if hooves_level or manual is not None:
            if hooves_level and force_ground is None:                   # the floor - through the stance hooves
                old = np.asarray(ground[0], float)
                ground = fit_ground_stance(model, Xs, stance, old)
                ginfo["level_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(ground[0] @ old, -1, 1)))), 1)
            n = np.asarray(ground[0], float)
            hoof_idx = [JIDX[h] for h in HOOVES]
            rest_h = model.rest[hoof_idx, 1] - model.rest[hoof_idx, 1].min()
            floor = float(np.median((model.fk(Xs)[0][:, hoof_idx] @ n - rest_h).min(axis=1)))
            on = (stance if hooves_level else manual).astype(float)
            if manual is not None:
                on[manual] = LEVEL_SIGMA_CM / MANUAL_SIGMA_CM
            level = (n, floor, on)
            ginfo["level_share"] = round(float((on > 0).mean()), 2)
            if manual is not None:      # manual: the stance point - to the floor along the camera ray (p*k is the same point in the video)
                pts = made[0].copy()
                with np.errstate(divide="ignore", invalid="ignore"):
                    k = (floor + rest_h[None, :]) / (pts @ n)
                ok = manual & np.isfinite(k) & (k > 0.7) & (k < 1.4)
                pts[ok] *= k[ok][:, None]
                made = (pts, made[1])
        if manual is not None:
            w = made[1] if foot_lock else made[1] * manual
            made = (made[0], np.where(manual, FOOT_LOCK_SIGMA_CM / MANUAL_SIGMA_CM, w))
        if foot_lock or manual is not None:
            pins = made
    for k in range(n_more):
        _log_ground(ground, k)
        X, err = solve_2d(model, uv, conf, K, box_h, prog(k + 1), ground=ground if passes > 0 else None,
                          thr=thr, gait=gait, extra=extra, pins=pins, level=level, straight=straight)
        if passes > 0:
            ground = fit_ground(model, smooth(X, fps, 6.0), ginfo)
    return X, err, ground, passes, ginfo


def _pearson_lags(x: np.ndarray, kmin: int, kmax: int) -> np.ndarray:
    """Correlation of a signal with itself at shift k (Pearson over the overlap), k = 0..kmax."""
    r = np.full(kmax + 1, np.nan)
    for k in range(kmin - 1, kmax + 1):
        a, b = x[:len(x) - k], x[k:]
        if len(a) < 8:
            break
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        r[k] = (a * b).sum() / den if den > 1e-9 else np.nan
    return r


def gait_period(sigs: list, fps: float):
    """Stride (period, frames) and confidence in it per frame: in a window of GAIT_WIN_S the correlation of leg signals with
    themselves at a shift, the first peak above GAIT_MIN_CORR within GAIT_LAG_S."""
    F = len(sigs[0])
    half = int(GAIT_WIN_S * fps / 2)
    kmin, kmax = max(2, int(GAIT_LAG_S[0] * fps)), int(GAIT_LAG_S[1] * fps)
    cs, Ts, Cs = [], [], []
    for c in range(0, F, 3):
        a, b = max(0, c - half), min(F, c + half)
        rs = [_pearson_lags(sg[a:b], kmin, kmax) for sg in sigs if np.nanstd(sg[a:b]) > 1e-6]
        rs = [r for r in rs if np.isfinite(r[kmin:kmax]).any()]
        cs.append(c)
        if not rs:
            Ts.append(np.nan)
            Cs.append(0.0)
            continue
        r = np.nanmean(np.stack(rs), axis=0)
        best = None
        for k in range(kmin, kmax):
            if np.isfinite(r[k - 1:k + 2]).all() and r[k] >= r[k - 1] and r[k] >= r[k + 1] and r[k] > GAIT_MIN_CORR:
                best = k
                break
        Ts.append(float(best) if best else np.nan)
        Cs.append(float(r[best]) if best else 0.0)
    cs, Ts, Cs = np.array(cs), np.array(Ts), np.array(Cs)
    t = np.arange(F)
    ok = np.isfinite(Ts)
    T = np.interp(t, cs[ok], Ts[ok]) if ok.any() else np.full(F, np.nan)
    C = np.interp(t, cs, Cs)
    return T, C


def gait_targets(model: HorseModel, X: np.ndarray, W: np.ndarray, fps: float, info: dict | None = None):
    """Gait targets from the first pass: for a far leg (fewer network points) - the mirrored joint rotations of the
    near leg of the same pair, taken half a stride earlier and later (average). Weight = confidence in the stride x how much
    worse the far leg is visible than the near one. -> (targets (F, R, 3), weights (F, R))."""
    F = len(X)
    pw, Rw = model.fk(X)
    rv = X[:, 3:].reshape(F, len(ROT), 3)
    mirror = np.array([1.0, -1.0, -1.0])                                       # left <-> right reflection
    tgt = np.zeros((F, len(ROT), 3))
    wts = np.zeros((F, len(ROT)))
    P = hp.POINTS
    sigs = {}
    for pair in ("front", "back"):
        hoof = "hoof_front" if pair == "front" else "hoof_back"
        for sd in ("l", "r"):
            d = pw[:, JIDX[f"{sd}_{hoof}"]] - pw[:, 0]
            sigs[pair, sd] = np.einsum("fij,fi->fj", Rw[:, 0], d)[:, 2]          # hoof forward-back in the pelvis axes

    def vis(jn, S_):
        idx = [P.index(x.format(S=S_)) for x in JOINT_POINTS[jn] if x.format(S=S_) in P]
        return W[:, idx].mean(1)
    T, C = gait_period(list(sigs.values()), fps)
    conf = np.clip((C - GAIT_MIN_CORR) / 0.3, 0.0, 1.0)
    t_all = np.arange(F)
    used = []
    h = np.round(np.nan_to_num(T, nan=0.0) / 2).astype(int)
    ta, tb = np.clip(t_all - h, 0, F - 1), np.clip(t_all + h, 0, F - 1)
    for pair in ("front", "back"):
        # which side is far - by the whole leg; the weight - by the points near the bone of each joint
        vl = np.mean([vis(j, "L") for j in LEG_JOINTS[pair]], axis=0)
        vr = np.mean([vis(j, "R") for j in LEG_JOINTS[pair]], axis=0)
        far_l = vl < vr
        for jn in LEG_JOINTS[pair]:
            jl, jr = vis(jn, "L"), vis(jn, "R")
            vfar, vnear = np.where(far_l, jl, jr), np.where(far_l, jr, jl)
            wfar = np.clip(1.0 - vfar / np.maximum(vnear, 1e-3), 0.0, 1.0) * conf
            wfar[~np.isfinite(T)] = 0.0
            il, ir = RIDX[f"l_{jn}"], RIDX[f"r_{jn}"]
            # far = l: the target is the mirrored r; and vice versa
            src_for_l = 0.5 * (rv[ta, ir] + rv[tb, ir]) * mirror
            src_for_r = 0.5 * (rv[ta, il] + rv[tb, il]) * mirror
            tgt[:, il] = np.where(far_l[:, None], src_for_l, 0.0)
            tgt[:, ir] = np.where(~far_l[:, None], src_for_r, 0.0)
            wts[:, il] = np.where(far_l, wfar, 0.0)
            wts[:, ir] = np.where(~far_l, wfar, 0.0)
            used.append(float((wfar > 0.3).mean()))
    if info is not None:
        ok = np.isfinite(T) & (conf > 0)
        info["gait_period_s"] = round(float(np.median(T[ok]) / fps), 2) if ok.any() else None
        info["gait_frames_share"] = round(max(used), 2)
    return tgt, wts


def _frame_range(F: int, start: int = 0, end: int | None = None) -> tuple[int, int]:
    """Frame range [s0, s1) from --start / --end (end inclusive)."""
    s0 = min(max(int(start or 0), 0), max(F - 1, 0))
    s1 = F if end is None else min(max(int(end) + 1, s0 + 1), F)
    if s1 - s0 < 2:
        raise RuntimeError(f"fewer than two frames in the range {s0}-{s1 - 1}")
    return s0, s1


def guess_K(w: int, h: int, fov_deg: float) -> np.ndarray:
    fx = (w / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])


def run_2d(points_npz: Path, out_dir: Path, camera: Path | None = None, fov: float = 58.0,
           cutoff: float = 8.0, point_smooth: float = 0.0, point_threshold: float = 0.2, progress=None,
           gait: bool = False, points2: Path | None = None, camera2: Path | None = None, offset2: int = 0,
           foot_lock: bool = False, carpus_limit: float = 0.0, start: int = 0, end: int | None = None,
           neck_prior: float = NECK_PRIOR_SCALE, body_follow: float = BODY_FOLLOW,
           stiff: float = STIFF_DEFAULT, depth_smooth: float = DEPTH_SMOOTH_HZ, fixed_distance: bool = False,
           hooves_level: bool = False, contacts: Path | None = None, straight_legs: bool = False) -> dict:
    """points2/camera2 - the second video of the same trial and its camera; the files of both cameras are needed (PFERD or own calibration:
    two_cam_setup.py). offset2 - frame f of the first video was shot together with frame f + offset2 of the second (own cameras, claps).
    start / end - the video frame range (end inclusive): the skeleton only for them, in the Maya scene frame start is
    the rest pose, video frame N is frame N + 1 (as without a range). stiff - back and leg stiffness, only for one camera."""
    d = np.load(points_npz, allow_pickle=False)
    names = [str(x) for x in d["points"]]
    if names != hp.POINTS:
        raise RuntimeError("the file does not have the 54 points of our network - the skeleton is built only from them (model v1 or v2)")
    uv = d["xy"].astype(float)
    conf = d["conf"].astype(float)
    fps = float(d["fps"]) or 30.0
    w, h = [int(v) for v in d["size"]]
    if camera:
        c = np.load(camera)
        K = np.asarray(c["K"], float)
        cam_src = Path(camera).name
    else:
        K = guess_K(w, h, fov)
        cam_src = f"field of view {fov:g} deg (assumed)"
    box = d["box"] if "box" in d.files else np.full((len(uv), 5), np.nan)
    box_h = box[:, 3] if box.shape[1] >= 4 else np.full(len(uv), np.nan)
    s0, s1 = _frame_range(len(uv), start, end)
    uv, conf, box_h = uv[s0:s1], conf[s0:s1], box_h[s0:s1]
    import point_filters
    if point_smooth and point_smooth > 0:
        uv, conf = point_filters.smooth_points(uv, conf, fps, point_smooth, on=point_threshold + 0.05,
                                               off=max(point_threshold - 0.05, 0.01))
    extra, mode, ground_cal = None, "2d", None
    if points2:
        if not (camera and camera2):
            raise RuntimeError("two cameras need the files of both cameras: PFERD calibration or your own from a chessboard")
        d2 = np.load(points2, allow_pickle=False)
        if [str(x) for x in d2["points"]] != hp.POINTS:
            raise RuntimeError("the second file does not have the 54 points of our network")
        uv2, conf2 = d2["xy"].astype(float), d2["conf"].astype(float)
        c1, c2 = np.load(camera), np.load(camera2)
        own_cal = "undistort" in c1.files and "undistort" in c2.files
        if not own_cal and abs(len(d["xy"]) - len(uv2)) > 2:
            raise RuntimeError(f"different number of frames: {len(d['xy'])} and {len(uv2)} - not videos of the same trial?")
        box2 = d2["box"] if "box" in d2.files else np.full((len(uv2), 5), np.nan)
        if own_cal or offset2:                                   # frame f of the first -> frame f + offset2 of the second
            at = np.arange(len(d["xy"])) + int(offset2)
            there = (at >= 0) & (at < len(uv2))
            su, sc, sb = np.full((len(at), uv2.shape[1], 2), np.nan), np.zeros((len(at), conf2.shape[1])), np.full((len(at), box2.shape[1]), np.nan)
            su[there], sc[there], sb[there] = uv2[at[there]], conf2[at[there]], box2[at[there]]
            uv2, conf2, box2 = su, sc, sb
        uv2, conf2, box2 = uv2[s0:s1], conf2[s0:s1], box2[s0:s1]
        n = min(len(uv), len(uv2))
        uv, conf, box_h, uv2, conf2, box2 = uv[:n], conf[:n], box_h[:n], uv2[:n], conf2[:n], box2[:n]
        if point_smooth and point_smooth > 0:
            uv2, conf2 = point_filters.smooth_points(uv2, conf2, fps, point_smooth, on=point_threshold + 0.05,
                                                     off=max(point_threshold - 0.05, 0.01))
        flipped, pair_px = False, None
        if own_cal:                                              # the solver camera has no distortion: correct the points
            sizes = ((d, c1, points_npz), (d2, c2, points2))
            for dd, cc, nm in sizes:
                if "size" in cc.files and [int(v) for v in dd["size"]] != [int(v) for v in cc["size"]]:
                    raise RuntimeError(f"{Path(nm).name}: frame {[int(v) for v in dd['size']]}, but the calibration was taken at "
                                       f"{[int(v) for v in cc['size']]}. The camera resolution must not change: a new calibration is needed.")
            uv = _undistort_points(uv, c1["K"], c1["D"])
            uv2 = _undistort_points(uv2, c2["K"], c2["D"])
            c1, c2 = {**dict(c1), "D": np.zeros(5)}, {**dict(c2), "D": np.zeros(5)}
            c2, pair_px, flipped = board_flip(uv, conf, uv2, conf2, c1, c2)
            pair_px = round(pair_px, 1) if np.isfinite(pair_px) else None
            print(f"Own calibration: the cameras agree to {pair_px} px" + ("; the board of camera 2 is flipped by 180 deg" if flipped else ""), flush=True)
            if pair_px is None or pair_px > TWO_CAM_BAD_PX:
                print(f"WARNING: the points of the two cameras do not agree ({pair_px} px). Check the calibration and the frame offset.", flush=True)
        R21, t21 = relative_pose(c1, c2)
        # floor for the scene - from the PFERD calibration; with own calibration the world is the board, the floor is found from the hooves
        ground_cal = None if own_cal else calibrated_ground(c1)
        extra = [{"uv": uv2, "conf": conf2, "K": np.asarray(c2["K"], float), "R": R21, "t": t21, "box_h": box2[:, 3]}]
        mode = "2cam"
        cam_src = f"{Path(camera).name} + {Path(camera2).name}"
    model = HorseModel(prior=load_prior(), hinge=True, full=load_full_prior())
    horse_size = 1.0
    if points2:
        horse_size = two_cam_size(model, uv, conf, uv2, conf2, c1, c2)
        if abs(horse_size - 1.0) > TWO_CAM_SIZE_TOL:
            extra[0]["t"] = extra[0]["t"] / horse_size
            if ground_cal is not None:
                ground_cal = (ground_cal[0], ground_cal[1] / horse_size)
    model.set_carpus_limit(carpus_limit)
    model.set_neck_prior(neck_prior)
    model.set_body_follow(body_follow)
    stiff = 0.0 if extra else float(stiff or 0.0)      # with two cameras the points give depth
    model.set_stiffness(stiff)
    fixed_distance = bool(fixed_distance) and not extra                  # with two cameras depth is visible
    manual = load_contacts(contacts, s0, len(uv))
    t0 = time.time()
    X, err, ground, passes, ginfo = solve_2d_passes(model, uv, conf, K, box_h, progress, fps=fps,
                                                    thr=point_threshold, use_gait=gait, extra=extra,
                                                    force_ground=ground_cal, foot_lock=foot_lock,
                                                    hooves_level=hooves_level, fixed_distance=fixed_distance,
                                                    contacts=manual, straight_legs=straight_legs)
    if extra:
        X = drop_jumps(model, X, fps, ginfo)
    depth_smooth = 0.0 if extra else float(depth_smooth or 0.0)      # with two cameras depth is visible
    Xs = smooth(smooth_depth(X, fps, depth_smooth), fps, cutoff)
    if extra and ground_cal is None and "stance" in ginfo:
        ground = fit_ground_robust(model, Xs, ginfo["stance"], ground, ginfo)
    Xw, R, t = camera_to_world(model, Xs, ground, from_hooves=ground_cal is None)
    meta = {"mode": mode, "points": Path(points_npz).name, "camera": cam_src, "fps": fps,
            "frame0": s0, "frame_range": [s0, s0 + len(X) - 1],
            "points2": Path(points2).name if points2 else "",
            "smooth_hz": cutoff, "point_smooth_hz": point_smooth, "median_reproj_px": float(np.nanmedian(err)),
            "ground_passes": passes, "camera_height_cm": round(float(-ground[1]), 1),
            "camera_tilt_deg": round(float(np.degrees(np.arccos(np.clip(-ground[0][1], -1, 1)))), 1),
            "ground_from_hooves": ginfo.get("weights", [0.0, 0.0]),
            "ground_source": "calibration" if ground_cal is not None else "hooves",
            "carpus_limit_deg": float(carpus_limit or 0.0), "neck_prior_scale": float(neck_prior), "body_follow": float(body_follow or 0.0),
            "stiff": stiff, "depth_smooth_hz": depth_smooth, "fixed_distance": fixed_distance, "distance_m": ginfo.get("distance_m"),
            "distance_solved_m": round(float(np.median(X[:, 2])) / 100.0, 2),
            "horse_size": round(horse_size, 3), "offset2": int(offset2), "own_calibration": bool(points2 and own_cal), "pair_px": pair_px if points2 and own_cal else None, "board_flipped": bool(points2 and own_cal and flipped), "contacts_manual": int(manual.sum()) if manual is not None else 0, "straight_legs": bool(straight_legs),
            "foot_lock": bool(foot_lock), "foot_lock_share": ginfo.get("foot_lock_share"),
            "hooves_level": bool(hooves_level), "level_share": ginfo.get("level_share"),
            "level_tilt_deg": ginfo.get("level_tilt_deg"),
            "jump_frames": ginfo.get("jump_frames"), "floor_tilt_deg": ginfo.get("floor_tilt_deg"), "floor_share": ginfo.get("floor_share"),
            "gait": bool(gait), "gait_period_s": ginfo.get("gait_period_s"), "gait_frames_share": ginfo.get("gait_frames_share"),
            "seconds": round(time.time() - t0, 1), "snapshot": str(d["snapshot"]) if "snapshot" in d.files else ""}
    stem = Path(points_npz).name.replace(".points2d.npz", "")
    cam_info = {"R": np.round(R, 8).tolist(), "t": np.round(t, 4).tolist(), "K": np.round(K, 4).tolist(),
                "size": [w, h], "video": str(d["video"]) if "video" in d.files else "",
                "points": str(Path(points_npz).resolve())}
    outs = write_outputs(model, Xw, fps, out_dir, stem, mode, meta,
                         extra={"cam_R": R, "cam_t": t, "K": K, "reproj_px": err, "frame0": s0,
                                **({"stance": ginfo["stance"]} if "stance" in ginfo else {}),
                                **({"contacts": manual} if manual is not None else {})}, camera=cam_info)
    return {**outs, **meta}


def run_3d(mocap_npz: Path, out_dir: Path, cutoff: float = 8.0, progress=None, start: int = 0,
           end: int | None = None) -> dict:
    from common import load_kp2d
    kp = load_kp2d(mocap_npz)
    X3 = hs.mocap_to_y_up(kp["mocap3d"])
    M3 = np.stack([X3[:, kp["labels"].index(n)] if n in kp["labels"] else np.full((len(X3), 3), np.nan)
                   for n in hp.POINTS], 1)
    s0, s1 = _frame_range(len(M3), start, end)
    M3 = M3[s0:s1]
    fps = float(kp["fps"])
    model = HorseModel(prior=load_prior())
    t0 = time.time()
    X, err = solve_3d(model, M3, progress)
    Xs = smooth(X, fps, cutoff)
    # mocap world: the PFERD floor is about Y = 0, the horse where she was in the arena
    meta = {"mode": "3d", "mocap": Path(mocap_npz).name, "fps": fps, "smooth_hz": cutoff,
            "frame0": s0, "frame_range": [s0, s0 + len(X) - 1],
            "median_marker_cm": float(np.nanmedian(err)), "seconds": round(time.time() - t0, 1)}
    stem = Path(mocap_npz).name.replace("_2Dkp.npz", "")
    outs = write_outputs(model, Xs, fps, out_dir, stem, "3d", meta, extra={"marker_err_cm": err, "frame0": s0})
    return {**outs, **meta}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("2d", "3d"), required=True)
    ap.add_argument("--points", help="2d: *.points2d.npz from the HRStracker window")
    ap.add_argument("--camera", help="2d: PFERD camera file (if the video is from PFERD) - exact K")
    ap.add_argument("--points2", help="2d: points of the second video of the same trial (two cameras)")
    ap.add_argument("--offset2", type=int, default=0, help="2d, two cameras: frame f of the first video is frame f + N of the second")
    ap.add_argument("--camera2", help="2d: camera file of the second video (PFERD)")
    ap.add_argument("--fov", type=float, default=58.0, help="2d without a camera file: horizontal field of view, deg")
    ap.add_argument("--mocap", help="3d: PFERD 2D points file with mocap3d (<trial>_<camera>_2Dkp.npz)")
    ap.add_argument("--smooth", type=float, default=8.0, help="skeleton smoothing, Hz (0 - off)")
    ap.add_argument("--point-smooth", type=float, default=0.0, help="2d: keypoint smoothing before the solver, Hz (0 - off)")
    ap.add_argument("--gait", type=int, choices=(0, 1), default=0,
                    help="2d: far legs follow the near ones with a half-stride shift (walk, trot; 1 - on)")
    ap.add_argument("--hooves-level", type=int, choices=(0, 1), default=0,
                    help="2d: hooves in stance on one height, on the floor (none under the floor; 1 - on)")
    ap.add_argument("--straight-legs", type=int, choices=(0, 1), default=0,
                    help="2d: legs in stance almost straight (not shorter than 98 %% of the rest pose) - the horse does not \"squat\"")
    ap.add_argument("--foot-lock", type=int, choices=(0, 1), default=0,
                    help="2d: hooves in stance (the hoof point stands still in the video) stay in place - less sliding")
    ap.add_argument("--carpus-limit", type=float, default=0.0,
                    help="2d: the carpus does not bend backwards beyond this many degrees (0 - no limit; 5 in the v2 window)")
    ap.add_argument("--point-threshold", type=float, default=0.2,
                    help="2d: the window's confidence threshold - for the visibility hysteresis when smoothing points")
    ap.add_argument("--neck-prior", type=float, default=NECK_PRIOR_SCALE,
                    help="2d: the \"horse pose prior\" for the neck and head x this (less - the neck is freer; 1 - as for the other joints)")
    ap.add_argument("--body-follow", type=float, default=BODY_FOLLOW,
                    help="2d: the body bends sideways following the neck, a fraction of the neck bend (0 - off, the body almost straight)")
    ap.add_argument("--stiff", type=float, default=STIFF_DEFAULT,
                    help="2d, one camera: back and legs stiffer (0..1; 0 - off): less shoulder roll and legs spreading in depth")
    ap.add_argument("--depth-smooth", type=float, default=DEPTH_SMOOTH_HZ,
                    help="2d, one camera: pelvis depth smoothing (along the camera ray), Hz (0 - off)")
    ap.add_argument("--fixed-distance", type=int, choices=(0, 1), default=0,
                    help="2d, one camera: the horse at one distance from the camera (its own, from pass 1; 1 - on)")
    ap.add_argument("--contacts", help="2d: manual hoof contacts (<video>.contacts.json from the window)")
    ap.add_argument("--start", type=int, default=0, help="first frame of the range")
    ap.add_argument("--end", type=int, default=None, help="last frame of the range (inclusive); none - to the end")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    def progress(i, n):
        print(f"@@progress 0 {i} {n}", flush=True)
    if args.mode == "2d":
        r = run_2d(Path(args.points), Path(args.out), Path(args.camera) if args.camera else None, args.fov,
                   args.smooth, args.point_smooth, args.point_threshold, progress, gait=bool(args.gait),
                   points2=Path(args.points2) if args.points2 else None,
                   camera2=Path(args.camera2) if args.camera2 else None, offset2=args.offset2, foot_lock=bool(args.foot_lock),
                   hooves_level=bool(args.hooves_level), straight_legs=bool(args.straight_legs),
                   carpus_limit=args.carpus_limit, start=args.start, end=args.end, neck_prior=args.neck_prior,
                   body_follow=args.body_follow, stiff=args.stiff, depth_smooth=args.depth_smooth,
                   fixed_distance=bool(args.fixed_distance),
                   contacts=Path(args.contacts) if args.contacts else None)
        print(f"Skeleton from {'two cameras' if r['mode'] == '2cam' else 'one camera'}: residual "
              f"{r['median_reproj_px']:.1f} px (median), {r['seconds']} s")
        if r["mode"] == "2d":
            print(f"Distance to the horse (pelvis, median): {r['distance_solved_m']:.1f} m"
                  + (" - held at one distance" if r["fixed_distance"] else " - from her size in the frame"))
        wmin = min(r["ground_from_hooves"])
        how = "from the camera calibration" if r["ground_source"] == "calibration" else ("from the hooves" if wmin > 0.9 else "the camera is assumed level: the horse moved little across the frame, the floor tilt "
               "cannot be determined from the hooves" if max(r["ground_from_hooves"]) < 0.1 else "partly from the hooves, partly \"camera level\"")
        print(f"Floor: {how}; camera tilt {r['camera_tilt_deg']:.0f} deg, height {r['camera_height_cm'] / 100:.1f} m "
              + ("" if r["ground_source"] == "calibration" else "(estimate, scale - from the size of horse 1)"))
        if r["carpus_limit_deg"] > 0:
            print(f"Carpus bend limit: {r['carpus_limit_deg']:g} deg")
        if r["hooves_level"]:
            print(f"Hooves on one floor: stance in {100 * (r['level_share'] or 0):.0f} % of hoof-frames"
                  + (f", the floor from the stance hooves is tilted by {r['level_tilt_deg']:g} deg from the previous one"
                     if r.get("level_tilt_deg") is not None else ""))
        if r.get("straight_legs"):
            print(f"Stance legs straight: not shorter than {STRAIGHT_TARGET:.0%} of the rest pose")
        if r.get("contacts_manual"):
            print(f"Manual hoof contacts: {r['contacts_manual']} hoof-frames - the hoof stands on the floor")
        if r["foot_lock"]:
            print(f"No hoof sliding: stance found in {100 * (r['foot_lock_share'] or 0):.0f} % of hoof-frames")
        if r["gait"]:
            if r["gait_period_s"]:
                print(f"Far legs from near legs: stride {r['gait_period_s']:.2f} s, the rule acted in "
                      f"{100 * (r['gait_frames_share'] or 0):.0f} % of frames")
            else:
                print("Far legs from near legs: no repeating stride found - the rule did not act")
    else:
        r = run_3d(Path(args.mocap), Path(args.out), args.smooth, progress, args.start, args.end)
        print(f"Skeleton from 3D mocap: residual {r['median_marker_cm']:.1f} cm (median), {r['seconds']} s")
    print(f"Maya scene: {r['ma']}")
    print(f"@@done 0 {r['npz']}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.")
        sys.exit(1)
