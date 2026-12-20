"""
Motorcycle speed from calibrated ground-plane positions (least-squares line over a short window).
Speed is NEVER derived from raw pixel movement. Without calibration it is reported as unavailable.
"""
from collections import deque

import numpy as np

import config
from modules.tracking import foot_point


class SpeedEstimator:
    def __init__(self, calib):
        self.calib = calib
        self.hist = {}   # id -> deque[(t, X, Y)]

    def update(self, t, motos):
        seen = set()
        for m in motos:
            seen.add(m["id"])
            if self.calib is None:
                continue
            X, Y = self.calib.to_world(foot_point(m["bbox"]))
            dq = self.hist.setdefault(m["id"], deque())
            dq.append((t, X, Y))
            while dq and dq[0][0] < t - config.SPEED_WINDOW_S:
                dq.popleft()
        for tid in [k for k, dq in self.hist.items() if k not in seen and dq and dq[-1][0] < t - 1.0]:
            del self.hist[tid]

    def estimate(self, tid):
        out = {"reliable": False, "reason": "uncalibrated", "speed_ms": 0.0, "speed_kmh": 0.0,
               "pos": None, "vel": (0.0, 0.0)}
        if self.calib is None:
            return out
        dq = self.hist.get(tid)
        if not dq:
            out["reason"] = "no data"
            return out
        arr = np.array(dq, dtype=float)
        out["pos"] = (float(arr[-1, 1]), float(arr[-1, 2]))
        span = arr[-1, 0] - arr[0, 0]
        if len(arr) < config.SPEED_MIN_SAMPLES or span < config.SPEED_MIN_SPAN_S:
            out["reason"] = "warming up"
            return out
        ts = arr[:, 0] - arr[-1, 0]
        px = np.polyfit(ts, arr[:, 1], 1)
        py = np.polyfit(ts, arr[:, 2], 1)
        resid = np.hypot(arr[:, 1] - np.polyval(px, ts), arr[:, 2] - np.polyval(py, ts))
        vx, vy = float(px[0]), float(py[0])
        out["pos"] = (float(px[1]), float(py[1]))
        out["vel"] = (vx, vy)
        out["speed_ms"] = float(np.hypot(vx, vy))
        out["speed_kmh"] = out["speed_ms"] * 3.6
        if float(np.sqrt(np.mean(resid ** 2))) > config.SPEED_MAX_RESIDUAL_M:
            out["reason"] = "noisy track"
        elif out["speed_kmh"] > config.SPEED_MAX_PLAUSIBLE_KMH:
            out["reason"] = "implausible speed"
        else:
            out["reliable"], out["reason"] = True, "ok"
        return out
