"""Optional Streamlit demo:  streamlit run app.py   (core prototype works without it; UI not tested here)."""
import tempfile

import cv2
import streamlit as st

import config
from modules.detection import Detector
from modules.distance_estimation import Calibration
from modules.overlay import draw_overlay
from modules.pipeline import CrossGuardPipeline

st.title("CROSSGUARD AI - Warn Before the Bus Hides the Risk")
st.caption("Prototype. Beacon is simulated on screen. Not validated for real-world crash reduction.")
up = st.file_uploader("Road video", type=["mp4", "avi", "mov"])
calib = Calibration.load(config.CALIBRATION_FILE)
if calib is None:
    st.warning("No calibration.json: speed, TTC and warnings are unavailable. Run tools/calibrate.py first.")
if up and st.button("Start processing"):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(up.read())
    tmp.close()
    cap = cv2.VideoCapture(tmp.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det, pipe = Detector(), CrossGuardPipeline(calib, run_name="streamlit_run")
    box, status, n = st.empty(), st.empty(), 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        dets, ds = det.detect(frame)
        s = pipe.process(n / fps, dets, ds)
        draw_overlay(frame, s, calib)
        box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        status.markdown(f"**Warning: {s['level_name']}** | frame {n} | latency {s['latency_ms']:.0f} ms")
        n += 1
    pipe.close()
    st.success(f"Done. CSV logs written to {config.OUTPUT_DIR}")
