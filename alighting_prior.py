"""
Alighting activity INDICATOR (a risk prior, not proof, and NOT bus-door detection).

Logic (all inferred from boxes):
  1. A bus box that has barely moved for BUS_STATIONARY_S seconds is "stationary".
  2. A NEW pedestrian track whose foot point first appears at the lower edge of that bus box
     (foot band, so people seen through windows are ignored) becomes a candidate.
  3. The candidate is confirmed only if it then moves away from its origin point.
  4. Confirmation raises an "alighting active" flag for ALIGHT_ACTIVE_S seconds.
Known weaknesses: waiting pedestrians who walk past the bus edge, tracker restarts, and
crowded stops can trigger it. Measure caution alerts per bus-stop event.
"""
import math
from collections import deque

import config


class AlightingPrior:
    def __init__(self):
        self.bus_hist = {}
        self.stationary = {}          # bus id -> t when stationary period began
        self.candidates = {}
        self.registered = set()
        self.active_until = -1.0
        self.events = 0
        self.stop_event_id = 0

    def update(self, t, buses, peds, trackbook):
        live = set()
        for b in buses:
            bid, (x1, y1, x2, y2) = b["id"], b["bbox"]
            live.add(bid)
            dq = self.bus_hist.setdefault(bid, deque())
            dq.append((t, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1))
            while dq and dq[0][0] < t - config.BUS_STATIONARY_S - 0.5:
                dq.popleft()
            self._update_stationary(t, bid, dq)
        for bid in [k for k in self.bus_hist if k not in live]:
            self.bus_hist.pop(bid, None)
            self.stationary.pop(bid, None)

        stationary_buses = [b for b in buses if b["id"] in self.stationary]
        for p in peds:
            pid = p["id"]
            if pid in self.registered or not stationary_buses:
                continue
            first = trackbook.first_seen(pid)
            if first is None or first < t - config.ALIGHT_NEW_TRACK_S:
                continue
            if any(self._at_bus_edge(p["foot"], b["bbox"]) for b in stationary_buses):
                h = p["bbox"][3] - p["bbox"][1]
                self.candidates[pid] = {"t0": t, "origin": p["foot"], "h": h}
                self.registered.add(pid)

        by_id = {p["id"]: p for p in peds}
        for pid in list(self.candidates):
            c = self.candidates[pid]
            p = by_id.get(pid)
            if t - c["t0"] > config.ALIGHT_CONFIRM_S:
                del self.candidates[pid]
            elif p is not None:
                moved = math.hypot(p["foot"][0] - c["origin"][0], p["foot"][1] - c["origin"][1])
                if moved >= config.ALIGHT_AWAY_FRACTION * c["h"]:
                    self.active_until = t + config.ALIGHT_ACTIVE_S
                    self.events += 1
                    del self.candidates[pid]
        return {"bus_stationary": bool(self.stationary), "active": t < self.active_until,
                "bus_stop_event_id": self.stop_event_id, "events_confirmed": self.events}

    def _update_stationary(self, t, bid, dq):
        span = dq[-1][0] - dq[0][0]
        recent = [h for h in dq if h[0] >= t - config.BUS_STATIONARY_S]
        still = False
        if span >= config.BUS_STATIONARY_S - 1e-6 and len(recent) >= 2:
            w = max(recent[-1][3], 1.0)
            move = max(math.hypot(h[1] - recent[-1][1], h[2] - recent[-1][2]) for h in recent)
            still = move <= config.BUS_STATIONARY_TOL * w
        if still and bid not in self.stationary:
            self.stationary[bid] = t
            self.stop_event_id += 1
            self.registered.clear()
        elif not still and bid in self.stationary:
            del self.stationary[bid]

    @staticmethod
    def _at_bus_edge(foot, bbox):
        x1, y1, x2, y2 = bbox
        m = config.ALIGHT_BOUNDARY_MARGIN_PX
        band_top = y2 - config.ALIGHT_FOOT_BAND * (y2 - y1)
        return (x1 - m) <= foot[0] <= (x2 + m) and band_top <= foot[1] <= (y2 + m)
