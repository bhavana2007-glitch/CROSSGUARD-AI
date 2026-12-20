"""
Conflict prediction for one motorcycle against the conflict zone (ground-plane metres).
TTC = distance / closing speed, where closing speed is the component of the rider's velocity
along the direction to the nearest point of the zone (not simply the rider's speed).
The pedestrian is treated as stationary relative to the zone; this is a simplification.
TTC alone never produces a danger alert: the risk engine also needs pedestrian evidence and
a rider path that actually intersects the zone.
"""
import numpy as np

from modules.distance_estimation import nearest_point_on_polygon, signed_distance


def predict_conflict(pos, vel, zone_world, horizon_s, lateral_buffer_m, step_s=0.1):
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    sd = signed_distance(pos, zone_world)
    inside = sd >= 0
    dist = 0.0 if inside else -sd
    if inside:
        closing = float(np.linalg.norm(vel))
    else:
        q = nearest_point_on_polygon(pos, zone_world)
        direction = q - pos
        n = np.linalg.norm(direction)
        closing = float(vel @ (direction / n)) if n > 1e-6 else 0.0
    ttc = 0.0 if inside else (dist / closing if closing > 0.05 else None)
    hit_time = None
    for k in range(int(horizon_s / step_s) + 1):
        tt = k * step_s
        if signed_distance(pos + vel * tt, zone_world) >= -lateral_buffer_m:
            hit_time = tt
            break
    return {"distance_m": float(dist), "closing_ms": closing, "ttc_s": ttc,
            "path_hits": hit_time is not None, "path_hit_time_s": hit_time}
