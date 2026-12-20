"""
Compute evaluation metrics from logged CSVs. Reports only what the data supports; nothing is invented.

  python evaluate.py --run sim_test3_emergence
  python evaluate.py --run clip1 --conflicts ground_truth/clip1_conflicts.csv \
                     --gt-boxes ground_truth/clip1_boxes.csv

ground truth files (you annotate them):
  conflicts.csv : event_id,expect,t_start_s,t_end_s,t_conflict_s     expect = danger | caution
  gt_boxes.csv  : frame,cls,x1,y1,x2,y2[,gt_id]                      (for detection P/R, ID switches)
"""
import argparse
import csv
import statistics as st

import config


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def episodes(frames, level):
    """Rising edges of `level` as (t_start, t_end)."""
    eps, start, prev = [], None, None
    for r in frames:
        on = int(r["level"]) == level
        if on and start is None:
            start = float(r["t"])
        if not on and start is not None:
            eps.append((start, prev))
            start = None
        prev = float(r["t"])
    if start is not None:
        eps.append((start, prev))
    return eps


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--conflicts")
    ap.add_argument("--gt-boxes")
    a = ap.parse_args()
    out = config.OUTPUT_DIR
    frames = read(out / f"{a.run}_frames.csv")
    mem = read(out / f"{a.run}_memory.csv")
    lat = [float(r["latency_ms"]) for r in frames]
    print(f"== {a.run}: {len(frames)} frames")
    qs = st.quantiles(lat, n=20) if len(lat) >= 20 else [max(lat)] * 19
    print(f"Processing latency (ms): mean {st.mean(lat):.1f}  median {st.median(lat):.1f}  p95 {qs[18]:.1f}")

    d_eps, c_eps = episodes(frames, 2), episodes(frames, 1)
    stops = {r["bus_stop_event_id"] for r in frames if r["bus_stop_event_id"] not in ("", "0")}
    print(f"Danger episodes: {len(d_eps)}   Caution episodes: {len(c_eps)}   Bus-stop events: {len(stops)}")
    if stops:
        print(f"Caution alerts per bus-stop event: {len(c_eps) / len(stops):.2f}")
    occ = [m for m in mem if m["event"] == "occluded"]
    rec = [m for m in mem if m["event"] == "recovered"]
    exp = [m for m in mem if m["event"] == "expired"]
    if occ:
        print(f"Occlusion recovery: {len(rec)} recovered / {len(occ)} occlusions ({len(exp)} expired unrecovered)")

    if a.conflicts:
        gt = read(a.conflicts)
        leads, missed, matched = [], 0, set()
        for g in gt:
            lvl = 2 if g["expect"] == "danger" else 1
            t0, t1, tc = float(g["t_start_s"]), float(g["t_end_s"]), float(g["t_conflict_s"])
            hits = [r for r in frames if int(r["level"]) >= lvl and t0 <= float(r["t"]) <= t1]
            if hits:
                leads.append(tc - float(hits[0]["t"]))
                matched.add(g["event_id"])
            elif lvl == 2:
                missed += 1
            # TTC error against annotated conflict time
        n_d = sum(g["expect"] == "danger" for g in gt)
        print(f"Missed conflicts: {missed}/{n_d}")
        if leads:
            print(f"Warning lead time (s): mean {st.mean(leads):.2f}  min {min(leads):.2f}  max {max(leads):.2f}  (n={len(leads)})")
        windows = [(float(g["t_start_s"]), float(g["t_end_s"])) for g in gt if g["expect"] == "danger"]
        false_d = [e for e in d_eps if not any(w[0] <= e[0] <= w[1] for w in windows)]
        print(f"False danger alerts: {len(false_d)}")
        errs, rng = [], []
        for g in gt:
            if g["expect"] != "danger":
                continue
            tc = float(g["t_conflict_s"])
            for r in frames:
                if r["ttc_s"] and r["speed_reliable"] == "1" and float(r["t"]) < tc and float(r["t"]) >= float(g["t_start_s"]):
                    errs.append(abs(float(r["ttc_s"]) - (tc - float(r["t"]))))
                    rng.append(float(r["distance_m"]))
        if errs:
            print(f"TTC error vs annotated conflict time (s): mean abs {st.mean(errs):.2f}  max {max(errs):.2f}")
            print(f"Detection range: farthest reliable-speed distance to zone before conflict {max(rng):.1f} m")
    else:
        print("(No --conflicts file: false-alert / missed-conflict / lead-time metrics need annotated ground truth.)")

    if a.gt_boxes:
        dets = read(out / f"{a.run}_detections.csv")
        gts = read(a.gt_boxes)
        for cls in ("person", "motorcycle", "bus"):
            tp = fp = fn = 0
            for fr in {int(g["frame"]) for g in gts} | {int(d["frame"]) for d in dets}:
                G = [tuple(float(g[k]) for k in ("x1", "y1", "x2", "y2")) for g in gts if int(g["frame"]) == fr and g["cls"] == cls]
                D = [tuple(float(d[k]) for k in ("x1", "y1", "x2", "y2")) for d in dets if int(d["frame"]) == fr and d["cls"] == cls]
                used = set()
                for d in D:
                    best = max(((iou(d, g), i) for i, g in enumerate(G) if i not in used), default=(0, None))
                    if best[0] >= 0.5:
                        tp += 1
                        used.add(best[1])
                    else:
                        fp += 1
                fn += len(G) - len(used)
            p = tp / (tp + fp) if tp + fp else float("nan")
            r_ = tp / (tp + fn) if tp + fn else float("nan")
            print(f"Detection {cls}: precision {p:.3f}  recall {r_:.3f}  (TP {tp} FP {fp} FN {fn})")
        if gts and "gt_id" in gts[0]:
            last, switches = {}, 0
            for fr in sorted({int(g["frame"]) for g in gts}):
                D = [d for d in dets if int(d["frame"]) == fr]
                for g in (x for x in gts if int(x["frame"]) == fr):
                    gb = tuple(float(g[k]) for k in ("x1", "y1", "x2", "y2"))
                    best = max(((iou(gb, tuple(float(d[k]) for k in ("x1", "y1", "x2", "y2"))), d["id"]) for d in D if d["cls"] == g["cls"]), default=(0, None))
                    if best[0] >= 0.5:
                        if g["gt_id"] in last and last[g["gt_id"]] != best[1]:
                            switches += 1
                        last[g["gt_id"]] = best[1]
            print(f"Tracking: {switches} ID switches against annotated gt_id")
    else:
        print("(No --gt-boxes file: detection precision/recall and tracking accuracy not computed.)")


if __name__ == "__main__":
    main()
