"""Drawing helpers: boxes, IDs, confidence, zone, HUD, simulated-scene watermark."""
import cv2
import numpy as np

from modules.warning_system import LEVEL_COLORS_BGR

CLASS_COLORS = {"person": (255, 160, 0), "motorcycle": (0, 220, 220), "bus": (200, 200, 200)}


def draw_overlay(frame, state, calib, simulated=False):
    if calib is not None:
        cv2.polylines(frame, [calib.zone_px.astype(np.int32)], True, (0, 255, 255), 2)
        cv2.putText(frame, "conflict zone", tuple(calib.zone_px[0].astype(int) + [0, -6]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    for d in state["dets"]:
        x1, y1, x2, y2 = map(int, d["bbox"])
        col = CLASS_COLORS.get(d["cls"], (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"{d['cls']} #{d['id']} {d.get('conf', 0):.2f}", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    for th in state["threats"]:
        if th["state"] == "occluded":
            x1, y1, x2, y2 = map(int, th["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2, cv2.LINE_4)
            cv2.putText(frame, f"remembered #{th['id']} conf {th['conf']:.2f}", (x1, y2 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
    lvl = state["level"]
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), LEVEL_COLORS_BGR[lvl], -1)
    cv2.putText(frame, f"CROSSGUARD AI  |  {state['level_name']}  |  beacon: SIMULATED (software)", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    p = state["primary"]
    if not state["calibrated"]:
        speed = "UNCALIBRATED - run tools/calibrate.py"
    elif p and p["reliable"]:
        speed = f"{p['speed_kmh']:.0f} km/h"
    else:
        speed = f"unavailable ({p['reason'] if p else 'no motorcycle'})"
    rows = [f"Speed: {speed}",
            f"Dist to zone: {p['distance_m']:.1f} m" if p and p["distance_m"] is not None else "Dist to zone: n/a",
            f"TTC: {p['ttc_s']:.1f} s" if p and p["ttc_s"] is not None else "TTC: n/a",
            f"D_stop {p['d_stop_m']:.1f} m / D_req {p['d_required_m']:.1f} m" if p and p["d_stop_m"] is not None else "D_stop / D_req: n/a",
            f"Ped memory conf: {state['ped_conf']:.2f}",
            f"Alighting indicator: {'ACTIVE' if state['alight']['active'] else 'inactive'}"
            f" (bus {'stopped' if state['alight']['bus_stationary'] else 'moving/absent'})",
            f"Latency: {state['latency_ms']:.0f} ms"]
    for i, r in enumerate(rows):
        cv2.putText(frame, r, (10, 60 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, r, (10, 60 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
    if simulated:
        cv2.putText(frame, "SIMULATED SCENE (synthetic detections, not real video)",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame
