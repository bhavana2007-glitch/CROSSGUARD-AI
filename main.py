"""
CROSSGUARD AI - entry point.

  python main.py --video road_videos/clip.mp4 [--show] [--save] [--serial COM3]
  python main.py --simulate test3_emergence [--save]      (synthetic scene, logic test only)
  python main.py --simulate all                            (runs every scenario, prints PASS/FAIL)
"""
import argparse
import sys
import time

import cv2
import numpy as np

import config
from modules.distance_estimation import Calibration
from modules.overlay import draw_overlay
from modules.pipeline import CrossGuardPipeline, format_console
from modules.simulator import FPS, SCENARIOS, SIZE, scenario_frames
from modules.warning_system import ESP32Link


def run_video(args):
    from modules.detection import Detector
    if not args.video.exists():
        sys.exit(f"Video not found: {args.video}\nPut a clip in {config.VIDEO_DIR} and pass --video <path>.")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    calib = Calibration.load(args.calib)
    if calib is None:
        print(f"[WARN] No calibration at {args.calib}. Detection/tracking will run, but speed, distance, "
              f"TTC and warnings are UNAVAILABLE. Run: python tools/calibrate.py {args.video}")
    esp = ESP32Link(args.serial) if args.serial else None
    detector = Detector()
    pipe = CrossGuardPipeline(calib, run_name=args.video.stem, esp=esp)
    writer = None
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and n >= args.max_frames):
                break
            dets, det_s = detector.detect(frame)
            state = pipe.process(n / fps, dets, det_s)
            draw_overlay(frame, state, calib)
            if n % config.CONSOLE_EVERY_N_FRAMES == 0 or state["level"] > 0:
                print(format_console(state), "\n")
            if args.save:
                if writer is None:
                    config.OUTPUT_DIR.mkdir(exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(config.OUTPUT_DIR / f"{args.video.stem}_annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if args.show:
                cv2.imshow("CROSSGUARD AI (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        pipe.close()
        if esp:
            esp.close()
        cv2.destroyAllWindows()
    print(f"Processed {n} frames. Logs: {pipe.logger.paths['frames'].parent}")


def run_simulation(name, save=False, quiet=False):
    sc = SCENARIOS[name]
    pipe = CrossGuardPipeline(None, run_name=f"sim_{name}", log=True)
    writer, timeline, first = None, [], {}
    for t, dets, cal in scenario_frames(name):
        if pipe.calib is None:                       # simulated scene supplies its own calibration
            pipe.calib = cal
            pipe.speed.calib = cal
            from modules.occlusion_memory import OcclusionMemory
            pipe.memory = OcclusionMemory(cal.zone_px)
        state = pipe.process(t, dets, 0.0)
        timeline.append(state["level"])
        first.setdefault(state["level"], t)
        if save:
            frame = np.full((SIZE[1], SIZE[0], 3), 70, np.uint8)
            draw_overlay(frame, state, cal, simulated=True)
            if writer is None:
                config.OUTPUT_DIR.mkdir(exist_ok=True)
                writer = cv2.VideoWriter(str(config.OUTPUT_DIR / f"sim_{name}.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
            writer.write(frame)
        if not quiet and state["level"] > 0 and state["frame"] % 10 == 0:
            print(format_console(state), "\n")
    if writer:
        writer.release()
    pipe.close()
    peak = max(timeline)
    ok = peak <= sc["max_allowed"] and (sc["must_reach"] is None or peak >= sc["must_reach"])
    return {"name": name, "desc": sc["desc"], "peak": peak, "first": first, "ok": ok}


def main():
    ap = argparse.ArgumentParser(description="CROSSGUARD AI prototype")
    ap.add_argument("--video", type=lambda p: __import__("pathlib").Path(p))
    ap.add_argument("--simulate", help="scenario name or 'all'")
    ap.add_argument("--calib", type=lambda p: __import__("pathlib").Path(p), default=config.CALIBRATION_FILE)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--serial", help="ESP32 serial port, e.g. COM3")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    if args.simulate:
        names = list(SCENARIOS) if args.simulate == "all" else [args.simulate]
        bad = [n for n in names if n not in SCENARIOS]
        if bad:
            sys.exit(f"Unknown scenario {bad}. Options: {', '.join(SCENARIOS)}")
        print("SIMULATED scenarios: synthetic detections test the decision logic only.\n")
        results = [run_simulation(n, args.save, quiet=len(names) > 1) for n in names]
        names_l = {0: "NORMAL", 1: "CAUTION", 2: "DANGER"}
        for r in results:
            print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['name']:<20} peak={names_l[r['peak']]:<8} {r['desc']}")
        sys.exit(0 if all(r["ok"] for r in results) else 1)
    if args.video:
        run_video(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
