"""CROSSGUARD AI decision pipeline: detections in -> warning level + diagnostics out."""
import csv
import time

import config
from modules.alighting_prior import AlightingPrior
from modules.collision_prediction import predict_conflict
from modules.distance_estimation import distance_to_zone
from modules.occlusion_memory import OcclusionMemory, _inside
from modules.speed_estimation import SpeedEstimator
from modules.stopping_distance import required_distance, stopping_distance
from modules.tracking import TrackBook, foot_point
from modules.warning_system import LEVEL_NAMES, WarningManager, evaluate_risk

FRAME_FIELDS = ["frame", "t", "level", "reasons", "moto_id", "speed_kmh", "speed_reliable", "speed_note",
                "distance_m", "ttc_s", "d_stop_m", "d_required_m", "ped_conf", "ped_source",
                "bus_stationary", "alighting_active", "bus_stop_event_id", "latency_ms",
                "n_person", "n_moto", "n_bus"]
DET_FIELDS = ["frame", "t", "cls", "id", "conf", "x1", "y1", "x2", "y2"]
MEM_FIELDS = ["t", "event", "old_id", "new_id", "duration_s", "via"]


class EvalLogger:
    def __init__(self, run_name):
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.paths, self._f, self._w = {}, {}, {}
        for key, fields in (("frames", FRAME_FIELDS), ("detections", DET_FIELDS), ("memory", MEM_FIELDS)):
            p = config.OUTPUT_DIR / f"{run_name}_{key}.csv"
            self.paths[key] = p
            self._f[key] = open(p, "w", newline="")
            self._w[key] = csv.DictWriter(self._f[key], fieldnames=fields)
            self._w[key].writeheader()

    def write(self, key, row):
        self._w[key].writerow(row)

    def close(self):
        for f in self._f.values():
            f.close()


class CrossGuardPipeline:
    def __init__(self, calib, run_name="run", esp=None, log=True):
        self.calib = calib
        self.tracks = TrackBook()
        self.speed = SpeedEstimator(calib)
        zone = calib.zone_px if calib is not None else []
        self.memory = OcclusionMemory(zone) if calib is not None else None
        self.alight = AlightingPrior()
        self.warn = WarningManager(esp)
        self.logger = EvalLogger(run_name) if log else None
        self.latency_ema = None
        self.frame = 0
        self.max_level = 0

    def process(self, t, dets, detect_latency_s=0.0):
        t_start = time.perf_counter()
        dets = self.tracks.update(t, dets)
        people = [d for d in dets if d["cls"] == "person"]
        motos = [d for d in dets if d["cls"] == "motorcycle"]
        buses = [d for d in dets if d["cls"] == "bus"]
        ped_in = [{"id": d["id"], "foot": foot_point(d["bbox"]), "bbox": d["bbox"],
                   "vel": self.tracks.velocity_px(d["id"])} for d in people]

        self.speed.update(t, motos)
        threats = self.memory.update(t, ped_in, buses) if self.memory else []
        alight = self.alight.update(t, buses, ped_in, self.tracks)

        # visible pedestrians about to enter the zone count as threats too
        armed_ids = {th["id"] for th in threats}
        if self.memory:
            for p in ped_in:
                if p["id"] in armed_ids:
                    continue
                lead = (p["foot"][0] + p["vel"][0] * config.PED_ENTER_LOOKAHEAD_S,
                        p["foot"][1] + p["vel"][1] * config.PED_ENTER_LOOKAHEAD_S)
                if _inside(lead, self.calib.zone_px, 0.0):
                    threats.append({"id": p["id"], "conf": 1.0, "state": "visible", "foot": p["foot"],
                                    "bbox": p["bbox"], "source": "entering"})
        ped_conf = max((th["conf"] for th in threats), default=0.0)

        latency_eff = max(config.LATENCY_S, self.latency_ema or 0.0)
        moto_info = []
        for m in motos:
            est = self.speed.estimate(m["id"])
            info = {"id": m["id"], "reliable": est["reliable"], "reason": est["reason"],
                    "speed_kmh": est["speed_kmh"], "speed_ms": est["speed_ms"], "distance_m": None,
                    "ttc_s": None, "closing_ms": 0.0, "path_hits": False, "d_stop_m": None,
                    "d_required_m": None}
            if est["pos"] is not None and self.calib is not None:
                info["distance_m"] = distance_to_zone(est["pos"], self.calib.zone_world)
            if est["reliable"]:
                pred = predict_conflict(est["pos"], est["vel"], self.calib.zone_world,
                                        config.PREDICTION_HORIZON_S, config.LATERAL_BUFFER_M)
                info.update(distance_m=pred["distance_m"], ttc_s=pred["ttc_s"], closing_ms=pred["closing_ms"],
                            path_hits=pred["path_hits"],
                            d_stop_m=stopping_distance(est["speed_ms"]),
                            d_required_m=required_distance(est["speed_ms"], t_latency=latency_eff))
            moto_info.append(info)

        raw, reasons, trig = evaluate_risk(alight["bus_stationary"],
                                           alight["active"], moto_info, ped_conf)
        level, buzz = self.warn.update(t, raw)
        self.max_level = max(self.max_level, level)

        primary = self._primary(moto_info, trig)
        proc = time.perf_counter() - t_start
        total = detect_latency_s + proc
        self.latency_ema = total if self.latency_ema is None else 0.9 * self.latency_ema + 0.1 * total
        state = {"frame": self.frame, "t": t, "level": level, "level_name": LEVEL_NAMES[level],
                 "raw_level": raw, "reasons": reasons, "dets": dets, "motos": moto_info,
                 "primary": primary, "threats": threats, "ped_conf": ped_conf, "alight": alight,
                 "buzz": buzz, "latency_ms": total * 1000.0, "latency_eff_s": latency_eff,
                 "calibrated": self.calib is not None}
        self._log(state)
        self.frame += 1
        return state

    @staticmethod
    def _primary(motos, trig):
        if trig is not None:
            return next(m for m in motos if m["id"] == trig)
        rel = [m for m in motos if m["reliable"] and m["ttc_s"] is not None]
        if rel:
            return min(rel, key=lambda m: m["ttc_s"])
        return motos[0] if motos else None

    def _log(self, s):
        if not self.logger:
            return
        p = s["primary"] or {}
        src = ",".join(sorted({th["source"] if th["state"] == "visible" else "memory:" + th["state"]
                               for th in s["threats"]}))
        self.logger.write("frames", {
            "frame": s["frame"], "t": round(s["t"], 3), "level": s["level"], "reasons": " | ".join(s["reasons"]),
            "moto_id": p.get("id", ""), "speed_kmh": round(p.get("speed_kmh", 0) or 0, 2),
            "speed_reliable": int(bool(p.get("reliable", False))), "speed_note": p.get("reason", ""),
            "distance_m": _r(p.get("distance_m")), "ttc_s": _r(p.get("ttc_s")),
            "d_stop_m": _r(p.get("d_stop_m")), "d_required_m": _r(p.get("d_required_m")),
            "ped_conf": round(s["ped_conf"], 3), "ped_source": src,
            "bus_stationary": int(s["alight"]["bus_stationary"]), "alighting_active": int(s["alight"]["active"]),
            "bus_stop_event_id": s["alight"]["bus_stop_event_id"], "latency_ms": round(s["latency_ms"], 2),
            "n_person": sum(d["cls"] == "person" for d in s["dets"]),
            "n_moto": sum(d["cls"] == "motorcycle" for d in s["dets"]),
            "n_bus": sum(d["cls"] == "bus" for d in s["dets"])})
        for d in s["dets"]:
            x1, y1, x2, y2 = d["bbox"]
            self.logger.write("detections", {"frame": s["frame"], "t": round(s["t"], 3), "cls": d["cls"],
                                             "id": d["id"], "conf": round(d.get("conf", 0), 3),
                                             "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
        if self.memory:
            for ev in self.memory.drain_log():
                self.logger.write("memory", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()})

    def close(self):
        if self.logger:
            self.logger.close()


def _r(x):
    return "" if x is None else round(float(x), 3)


def format_console(s):
    p = s["primary"]
    lines = [f"Frame: {s['frame']}"]
    if p:
        sp = f"{p['speed_kmh']:.0f} km/h" if p["reliable"] else f"unavailable ({p['reason']})"
        ttc = f"{p['ttc_s']:.1f} seconds" if p["ttc_s"] is not None else "n/a"
        lines += ["Object: Motorcycle", f"Track ID: {p['id']}", f"Speed: {sp}", f"TTC: {ttc}"]
        if p["d_stop_m"] is not None:
            lines.append(f"Stopping distance: {p['d_stop_m']:.1f} m (required warning range {p['d_required_m']:.1f} m)")
    mem = [f"#{th['id']} {th['state']} conf {th['conf']:.2f}" for th in s["threats"]]
    lines += [f"Pedestrian Threat: {'Active (' + '; '.join(mem) + ')' if mem else 'None'}",
              f"Alighting indicator: {'ACTIVE' if s['alight']['active'] else 'inactive'}",
              f"Warning: {s['level_name']}"]
    return "\n".join(lines)
