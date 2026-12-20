"""
Track bookkeeping on top of ByteTrack.
ByteTrack (via Ultralytics model.track) supplies IDs. This module keeps per-ID history
(foot points, boxes, first/last seen) and gives a simple fallback ID when the tracker
returns no ID for a detection, so downstream logic never crashes on missing IDs.
"""
import math
from collections import deque

import config


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def foot_point(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, float(bbox[3]))


class TrackBook:
    def __init__(self, history_s=None):
        self.history_s = history_s or config.TRACK_HISTORY_S
        self.tracks = {}          # id -> {cls, first_t, last_t, hist: deque[(t, foot, bbox)]}
        self._fallback = -1

    def update(self, t, dets):
        """dets: list of {cls, bbox, conf, id|None}. Fills in missing ids, updates histories."""
        claimed = set()
        for d in dets:
            if d.get("id") is not None:
                d["id"] = int(d["id"])
                claimed.add(d["id"])
        for d in dets:
            if d.get("id") is None:
                d["id"] = self._match_fallback(t, d, claimed)
                claimed.add(d["id"])
        for d in dets:
            tid, bbox = d["id"], tuple(float(x) for x in d["bbox"])
            tr = self.tracks.get(tid)
            if tr is None:
                tr = {"cls": d["cls"], "first_t": t, "last_t": t, "hist": deque()}
                self.tracks[tid] = tr
            tr["last_t"] = t
            tr["hist"].append((t, foot_point(bbox), bbox))
            while tr["hist"] and tr["hist"][0][0] < t - self.history_s:
                tr["hist"].popleft()
        for tid in [k for k, v in self.tracks.items() if v["last_t"] < t - self.history_s]:
            del self.tracks[tid]
        return dets

    def _match_fallback(self, t, d, claimed):
        best, best_score = None, 0.0
        for tid, tr in self.tracks.items():
            if tid >= 0 or tid in claimed or tr["cls"] != d["cls"]:
                continue
            if tr["last_t"] < t - config.FALLBACK_MAX_GAP_S:
                continue
            last_box = tr["hist"][-1][2]
            score = box_iou(last_box, d["bbox"])
            if score <= 0.05:
                cx1, cy1 = (last_box[0] + last_box[2]) / 2, (last_box[1] + last_box[3]) / 2
                cx2, cy2 = (d["bbox"][0] + d["bbox"][2]) / 2, (d["bbox"][1] + d["bbox"][3]) / 2
                size = max(last_box[2] - last_box[0], last_box[3] - last_box[1])
                if math.hypot(cx1 - cx2, cy1 - cy2) < 0.75 * size:
                    score = 0.05
            if score > best_score:
                best, best_score = tid, score
        if best is None:
            best = self._fallback
            self._fallback -= 1
        return best

    def velocity_px(self, tid, window_s=0.5):
        """Foot-point velocity in pixels/second over the last window_s seconds."""
        tr = self.tracks.get(tid)
        if not tr or len(tr["hist"]) < 2:
            return (0.0, 0.0)
        t_last, f_last, _ = tr["hist"][-1]
        first = tr["hist"][0]
        for h in tr["hist"]:
            if h[0] >= t_last - window_s:
                first = h
                break
        dt = t_last - first[0]
        if dt < 0.1:
            return (0.0, 0.0)
        return ((f_last[0] - first[1][0]) / dt, (f_last[1] - first[1][1]) / dt)

    def first_seen(self, tid):
        tr = self.tracks.get(tid)
        return tr["first_t"] if tr else None
