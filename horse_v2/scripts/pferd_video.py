"""Reads frames of PFERD videos (MJPG in AVI) by frame number straight from the file.

Why: OpenCV reads video sequentially and, at a damaged spot in the file, stops or loses sync
(e.g. ID_3 20201128_ID_3_0001, camera 23348). Here frame N is taken from the AVI index (idx1):
the N-th frame of the file is the N-th frame of the PFERD 2D points. A damaged or empty frame -> None;
neighbouring frames are not affected.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _is_video(cid: bytes) -> bool:
    return cid[:2] == b"00" and cid[2:] in (b"dc", b"db")


class AviFrames:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.width = self.height = self.avih_frames = None
        self.fps = None
        self.truncated = False
        self.walk_frames: list[tuple[int, int]] = []    # (data offset, size): sequential scan of chunks
        self.idx1_frames: list[tuple[int, int]] = []    # same, from the idx1 index
        self._movi = None
        self._idx1_raw = []
        with open(self.path, "rb") as f:
            self._f = f
            self._walk(0, self.size, False)
            self._resolve_idx1()
            self._f = None
        # the index is more reliable than the sequential scan: the scan stops at the first corrupt chunk header
        self.frames = self.idx1_frames if len(self.idx1_frames) >= len(self.walk_frames) else self.walk_frames
        self.source = "idx1" if self.frames is self.idx1_frames and self.idx1_frames else "scan"

    def _walk(self, start, end, in_movi):
        f = self._f
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                self.truncated = True
                return
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            body = pos + 8
            if body + size > self.size:
                self.truncated = True
            if cid in (b"RIFF", b"LIST"):
                typ = f.read(4)
                if typ == b"movi" and self._movi is None:
                    self._movi = body          # idx1 offsets are usually counted from the 'movi' word
                self._walk(body + 4, min(body + size, self.size), in_movi or typ == b"movi")
            elif cid == b"avih":
                v = struct.unpack("<10I", f.read(40))
                self.avih_frames, self.width, self.height = v[4], v[8], v[9]
            elif cid == b"strh":
                d = f.read(56)
                if d[:4] == b"vids":
                    scale, rate = struct.unpack("<2I", d[20:28])
                    self.fps = rate / scale if scale else None
            elif cid == b"idx1" and not in_movi:
                raw = f.read(min(size, self.size - body))
                n = len(raw) // 16
                self._idx1_raw = [struct.unpack("<4sIII", raw[16 * i:16 * i + 16]) for i in range(n)]
            elif in_movi and _is_video(cid):
                self.walk_frames.append((body, size))
            pos = body + size + (size & 1)

    def _resolve_idx1(self):
        ents = [(off, size) for cid, _flags, off, size in self._idx1_raw if _is_video(cid)]
        if not ents or self._movi is None:
            return
        # offset from 'movi' or from the file start: checked on the first non-empty frame
        f = self._f
        base = None
        for off, size in ents:
            if size == 0:
                continue
            for b in (self._movi, 0):
                f.seek(b + off)
                h = f.read(8)
                if len(h) == 8 and _is_video(h[:4]) and struct.unpack("<I", h[4:])[0] == size:
                    base = b
                    break
            break
        if base is not None:
            self.idx1_frames = [(base + off + 8, size) for off, size in ents]

    def __len__(self):
        return len(self.frames)

    def read(self, i: int, f=None) -> np.ndarray | None:
        """Frame i (BGR) or None: no such frame, it is empty, the chunk header is wrong or the JPEG cannot be decoded."""
        import cv2

        if not (0 <= i < len(self.frames)):
            return None
        off, size = self.frames[i]
        if size == 0 or off + size > self.size:
            return None
        own = f is None
        if own:
            f = open(self.path, "rb")
        try:
            f.seek(off - 8)
            h = f.read(8)
            if len(h) < 8 or not _is_video(h[:4]) or struct.unpack("<I", h[4:])[0] != size:
                return None
            buf = np.frombuffer(f.read(size), np.uint8)
        finally:
            if own:
                f.close()
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
