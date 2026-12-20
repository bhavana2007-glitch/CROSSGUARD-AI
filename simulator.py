"""
Synthetic scenarios that feed the REAL decision pipeline with scripted detections.
These test the logic (memory, alighting prior, thresholds). They do NOT test YOLO/ByteTrack
or real-world detection quality, and must always be labelled SIMULATED.

World frame (metres): X across the road, Y along the road towards the bus stop.
Bus footprint X[-3,-0.2] Y[22,34]; conflict zone X[-0.5,3.5] Y[34,38] (in front of the bus).
"""
import math
import random

import numpy as np

from modules.distance_estimation import Calibration

FPS = 15
SIZE = (1280, 720)   # (w, h)
BUS_FOOT = [(-3.0, 22.0), (-0.2, 22.0), (-0.2, 34.0), (-3.0, 34.0)]
ZONE_WORLD = [(-0.5, 34.0), (3.5, 34.0), (3.5, 38.0), (-0.5, 38.0)]
CAL_WORLD = [(-3, 0), (5, 0), (5, 50), (-3, 50)]
CAL_IMAGE = [(260, 700), (1020, 700), (760, 230), (520, 230)]


def make_calibration():
    tmp = Calibration(CAL_IMAGE, CAL_WORLD, [(0, 0), (1, 0), (1, 1)])
    zone_px = [tmp.to_image(p) for p in ZONE_WORLD]
    return Calibration(CAL_IMAGE, CAL_WORLD, zone_px)


def _scale(cal, X, Y):
    a, b = cal.to_image((X, Y)), cal.to_image((X + 1.0, Y))
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _box(cal, X, Y, w_m, h_m):
    fx, fy = cal.to_image((X, Y))
    s = _scale(cal, X, Y)
    return (fx - w_m * s / 2, fy - h_m * s, fx + w_m * s / 2, fy)


def _bus_box(cal):
    pts = [cal.to_image(p) for p in BUS_FOOT]
    s = _scale(cal, -1.6, 28.0)
    return (min(p[0] for p in pts), min(p[1] for p in pts) - 3.0 * s, max(p[0] for p in pts), max(p[1] for p in pts))


def _interp(keys, t):
    if t < keys[0][0] or t > keys[-1][0]:
        return None
    for (t0, x0, y0), (t1, x1, y1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return (x0 + f * (x1 - x0), y0 + f * (y1 - y0))
    return (keys[-1][1], keys[-1][2])


# moto: (start_t, Y0, speed m/s, X lane).  ped: keyframes (t, X, Y), hidden intervals.
SCENARIOS = {
    "test1_normal": dict(desc="Normal traffic: stopped bus, motorcycle passes, no pedestrian",
        dur=7.0, moto=(0.5, 2.0, 8.33, 1.5), ped=None, hidden=[], must_reach=None, max_allowed=0),
    "test2_alighting": dict(desc="Passenger alights at bus edge while motorcycle approaches",
        dur=8.0, moto=(2.0, 2.0, 6.94, 1.5), ped=[(2.6, -0.1, 26.0), (3.4, 0.5, 26.8), (7.6, 0.5, 31.0)], hidden=[],
        must_reach=1, max_allowed=1),
    "test3_emergence": dict(desc="Pedestrian steps out in front of the bus into the rider's path",
        dur=5.0, moto=(0.0, 2.0, 8.33, 1.5), ped=[(1.0, -0.1, 34.5), (4.0, 4.1, 34.5)], hidden=[],
        must_reach=2, max_allowed=2),
    "test4_stale": dict(desc="Pedestrian seen leaving the zone, then hidden; rider arrives later",
        dur=7.0, moto=(3.5, 2.0, 8.33, 1.5), ped=[(0.0, -0.1, 34.5), (3.2, 4.4, 34.5)], hidden=[],
        must_reach=None, max_allowed=0),
    "test5_hidden": dict(desc="Pedestrian in zone, hidden ~4 s, rider approaches",
        dur=7.0, moto=(0.0, 3.0, 5.56, 1.5), ped=[(0.5, -0.1, 34.5), (1.0, 0.3, 34.5), (7.0, 0.3, 34.5)],
        hidden=[(1.0, 5.0)], must_reach=2, max_allowed=2),
    # extra edge cases documenting known behaviour
    "test4b_expiry": dict(desc="Pedestrian vanishes in zone, rider arrives after memory expired",
        dur=13.0, moto=(10.5, 2.0, 8.33, 1.5), ped=[(0.0, -0.1, 34.5), (1.0, 0.8, 34.5), (1.5, 0.8, 34.5)],
        hidden=[], must_reach=None, max_allowed=0),
    "test5b_late_rider": dict(desc="LIMIT: rider arrives after confidence fell below threshold (no alert expected)",
        dur=11.0, moto=(6.0, 3.0, 5.56, 1.5), ped=[(0.5, -0.1, 34.5), (1.0, 0.3, 34.5), (10.0, 0.3, 34.5)],
        hidden=[(1.0, 99.0)], must_reach=None, max_allowed=0),
}


def scenario_frames(name, seed=1, noise_px=1.0):
    sc = SCENARIOS[name]
    cal = make_calibration()
    rng = random.Random(seed)
    bus = _bus_box(cal)

    def jit(box):
        return tuple(v + rng.gauss(0, noise_px) for v in box)

    for k in range(int(sc["dur"] * FPS)):
        t = k / FPS
        dets = [{"cls": "bus", "bbox": jit(bus), "conf": 0.95, "id": 1}]
        m_t0, y0, v, lane = sc["moto"]
        if t >= m_t0:
            Y = y0 + v * (t - m_t0)
            if Y < 44:
                dets.append({"cls": "motorcycle", "bbox": jit(_box(cal, lane, Y, 0.8, 1.4)), "conf": 0.88, "id": 2})
        if sc["ped"]:
            pos = _interp(sc["ped"], t)
            hidden = any(a <= t < b for a, b in sc["hidden"])
            if pos is not None and not hidden:
                dets.append({"cls": "person", "bbox": jit(_box(cal, pos[0], pos[1], 0.6, 1.7)), "conf": 0.9, "id": 3})
        yield t, dets, cal
