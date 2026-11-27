"""Choosing the horse box when the detector finds several "animals" in a frame.

Why (measured 14.10, PFERD horse 1, recording 0012, camera 23348): the SuperAnimal detector also outlines
the person next to the horse, sometimes with confidence 1.00 - higher than the horse, especially when the
horse is seen from behind. With one box per frame (the most confident) the keypoints jumped to the person in ~9 % of frames.

How it chooses: the detector returns up to 5 boxes. On the first frame (and after a loss) the box with the largest
"confidence × square root of area" is taken - the horse is usually larger than a person. After that
the box that overlaps most with the previously chosen one is taken: the horse moves little from frame to frame,
a jump to the person is an abrupt box change. If no box resembles the previous one, the frame is skipped
(better no keypoints than keypoints on the person), and after max_lost such frames in a row the choice
starts over. If another box appears near the tracked one that is noticeably "larger and more confident"
(switch_ratio), the choice switches to it: this is how the box returns to the horse if it latched
onto a person while the horse was absent.
Limitation: when there is no horse in the frame but there is a person, the SuperAnimal detector may keep the person.
The COCO "horse" detector does not outline people at all.
"""
from __future__ import annotations

import numpy as np


def iou_xywh(boxes: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """IoU of each box (n, 4) x, y, w, h with a single box ref (4,)."""
    if len(boxes) == 0:
        return np.zeros(0)
    x0 = np.maximum(boxes[:, 0], ref[0])
    y0 = np.maximum(boxes[:, 1], ref[1])
    x1 = np.minimum(boxes[:, 0] + boxes[:, 2], ref[0] + ref[2])
    y1 = np.minimum(boxes[:, 1] + boxes[:, 3], ref[1] + ref[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = boxes[:, 2] * boxes[:, 3] + ref[2] * ref[3] - inter
    return inter / np.maximum(union, 1e-9)


class BoxTracker:
    def __init__(self, min_score: float = 0.3, min_iou: float = 0.2, max_lost: int = 10,
                 switch_ratio: float = 1.5):
        self.min_score, self.min_iou, self.max_lost = min_score, min_iou, max_lost
        self.switch_ratio = switch_ratio
        self.prev: np.ndarray | None = None
        self.lost = 0

    def pick(self, boxes, scores) -> int | None:
        """Index of the chosen box or None (a frame without a horse)."""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        scores = np.asarray(scores, np.float64).reshape(-1)
        ok = np.flatnonzero((scores >= self.min_score) & (boxes[:, 2] > 1) & (boxes[:, 3] > 1))
        if len(ok) == 0:
            return self._miss()
        size = scores[ok] * np.sqrt(boxes[ok, 2] * boxes[ok, 3])          # "confidence × size"
        if self.prev is not None:
            ious = iou_xywh(boxes[ok], self.prev)
            k = int(np.argmax(ious + 0.05 * scores[ok]))
            if ious[k] >= self.min_iou:
                other = iou_xywh(boxes[ok], boxes[ok[k]]) < 0.3
                if other.any() and size[other].max() > self.switch_ratio * size[k]:
                    return self._take(int(ok[other][int(np.argmax(size[other]))]), boxes)
                return self._take(int(ok[k]), boxes)
            return self._miss()
        return self._take(int(ok[int(np.argmax(size))]), boxes)

    def _take(self, i: int, boxes: np.ndarray) -> int:
        self.prev, self.lost = boxes[i].copy(), 0
        return i

    def _miss(self) -> None:
        self.lost += 1
        if self.lost >= self.max_lost:
            self.prev = None
        return None


def select(dets: list[dict], tracker: BoxTracker) -> list[dict]:
    """Keeps one box per frame (or none) in the DeepLabCut detector output."""
    out = []
    for d in dets:
        b = np.asarray(d.get("bboxes", np.zeros((0, 4))), np.float32).reshape(-1, 4)
        s = np.asarray(d.get("bbox_scores", np.zeros(0)), np.float32).reshape(-1)
        i = tracker.pick(b, s) if len(b) else tracker.pick(np.zeros((0, 4)), np.zeros(0))
        nd = dict(d)
        nd["bboxes"] = b[i:i + 1] if i is not None else np.zeros((0, 4), np.float32)
        nd["bbox_scores"] = s[i:i + 1] if i is not None else np.zeros(0, np.float32)
        out.append(nd)
    return out
