"""
Pedestrian occlusion memory (rule-based; NOT machine-learned prediction).

A pedestrian becomes "armed" only after the camera has SEEN them inside the conflict zone.
If an armed pedestrian then disappears next to a bus, the system keeps a decaying
"possible presence" state:  confidence = max(0, 1 - elapsed / MEMORY_WINDOW_S).
The memory is cleared by evidence (pedestrian seen leaving the zone) or by expiry.
Pedestrians the camera has never seen cannot be remembered.

Calibration utility (bottom of file): feed annotated occlusion durations, get mean/median/p90.
SURVIVORSHIP BIAS: durations are only observed for pedestrians who REAPPEAR. Those who stay hidden
or leave unseen give incomplete (censored) durations, so the estimates are biased towards short
occlusions. Treat the result as an initial value to validate, not an optimum.
"""
import math

import cv2
import numpy as np

import config


def _inside(foot, zone_px, margin_px=0.0):
    return cv2.pointPolygonTest(np.asarray(zone_px, np.float32).reshape(-1, 1, 2),
                                (float(foot[0]), float(foot[1])), True) >= -margin_px


def _box_gap(a, b):
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


class OcclusionMemory:
    def __init__(self, zone_px, window_s=None):
        self.zone_px = np.asarray(zone_px, np.float32)
        self.window_s = window_s or config.MEMORY_WINDOW_S
        self.entries = {}
        self._log = []

    def update(self, t, peds, buses):
        """peds: [{id, foot, bbox, vel}], buses: [{bbox}]. Returns list of armed-pedestrian threats."""
        seen = set()
        for p in peds:
            pid = p["id"]
            seen.add(pid)
            if pid not in self.entries:
                armed = self._reassociate(t, pid, p["foot"])
                self.entries[pid] = {"id": pid, "armed": armed, "state": "visible", "last_t": t,
                                     "occluded_since": None}
            e = self.entries[pid]
            if e["state"] == "occluded":
                self._log.append({"t": t, "event": "recovered", "old_id": pid, "new_id": pid,
                                  "duration_s": t - e["occluded_since"], "via": "same_id"})
                e["state"], e["occluded_since"] = "visible", None
            e.update(last_t=t, foot=p["foot"], bbox=p["bbox"], vel=p.get("vel", (0, 0)))
            if _inside(p["foot"], self.zone_px, 0.0):
                e["armed"] = True
            elif e["armed"] and not _inside(p["foot"], self.zone_px, config.ZONE_EXIT_MARGIN_PX):
                e["armed"] = False
                self._log.append({"t": t, "event": "cleared_visible_exit", "old_id": pid, "new_id": pid,
                                  "duration_s": 0.0, "via": "evidence"})
        for pid in [k for k in self.entries if k not in seen]:
            e = self.entries[pid]
            if not e["armed"]:
                del self.entries[pid]
                continue
            if e["state"] == "visible":
                near_bus = any(_box_gap(e["bbox"], b["bbox"]) <= config.BUS_PROXIMITY_PX for b in buses)
                if not near_bus:
                    del self.entries[pid]
                    self._log.append({"t": t, "event": "dropped_not_near_bus", "old_id": pid,
                                      "new_id": pid, "duration_s": 0.0, "via": "no_bus_context"})
                    continue
                e["state"], e["occluded_since"] = "occluded", t
                self._log.append({"t": t, "event": "occluded", "old_id": pid, "new_id": pid,
                                  "duration_s": 0.0, "via": ""})
            if self._conf(e, t) <= 0.0:
                self._log.append({"t": t, "event": "expired", "old_id": pid, "new_id": pid,
                                  "duration_s": t - e["occluded_since"], "via": "decay"})
                del self.entries[pid]
        return [{"id": e["id"], "conf": 1.0 if e["state"] == "visible" else self._conf(e, t),
                 "state": e["state"], "foot": e["foot"], "bbox": e["bbox"], "source": "memory"}
                for e in self.entries.values() if e["armed"]]

    def _conf(self, e, t):
        return max(0.0, 1.0 - (t - e["last_t"]) / self.window_s)

    def _reassociate(self, t, new_id, foot):
        """A new track ID appearing where an armed, occluded pedestrian vanished = same person."""
        best, best_d = None, config.REASSOC_RADIUS_PX
        for pid, e in self.entries.items():
            if e["state"] == "occluded" and e["armed"]:
                d = math.hypot(e["foot"][0] - foot[0], e["foot"][1] - foot[1])
                if d <= best_d:
                    best, best_d = pid, d
        if best is None:
            return False
        e = self.entries.pop(best)
        self._log.append({"t": t, "event": "recovered", "old_id": best, "new_id": new_id,
                          "duration_s": t - e["occluded_since"], "via": "reassociation"})
        return True

    def drain_log(self):
        out, self._log = self._log, []
        return out


def summarize_durations(durations):
    d = np.asarray(durations, dtype=float)
    if d.size == 0:
        raise ValueError("No durations supplied")
    return {"n": int(d.size), "mean_s": float(d.mean()), "median_s": float(np.median(d)),
            "p90_s": float(np.percentile(d, 90))}


def _cli():
    import csv
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m modules.occlusion_memory durations.csv   (one column: duration_s)")
        return
    with open(sys.argv[1], newline="") as f:
        vals = [float(r[0]) for r in csv.reader(f) if r and r[0].replace(".", "", 1).isdigit()]
    s = summarize_durations(vals)
    print(f"n={s['n']}  mean={s['mean_s']:.2f}s  median={s['median_s']:.2f}s  p90={s['p90_s']:.2f}s")
    print("WARNING: only pedestrians who reappeared are observed (survivorship bias): "
          "true occlusion times are likely longer. Use as an initial value and validate.")
    print("Suggested: set MEMORY_WINDOW_S so that eligible time = window*(1-PED_CONF_THRESHOLD) "
          "covers roughly the p90 value, then check the false-alert cost on your clips.")


if __name__ == "__main__":
    _cli()
