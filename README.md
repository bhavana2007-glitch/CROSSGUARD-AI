# CROSSGUARD AI - "Warn Before the Bus Hides the Risk."
Infrastructure-based collision-risk warning prototype for pedestrian-motorcycle conflicts around stopped buses.

**Status (read this first)**
| Part | Status |
|---|---|
| Decision logic (memory, alighting indicator, stopping distance, TTC, two-level warning) | Implemented; verified on **synthetic scenarios** (`python main.py --simulate all`, `python tests/test_scenarios.py`) |
| YOLO11n + ByteTrack on real video | Code written (`modules/detection.py`, `main.py --video`); **not yet run on real footage** |
| Calibration, speed accuracy, detection range, false-alert rate | **Not measured.** Must be validated on your clips |
| ESP32 beacon | Sketch written, **not tested on hardware**; software indicator is labelled SIMULATED |
| Streamlit UI | Written, **not tested** |
| Real-world crash reduction | **No claim.** Needs a proper field study |

## Install (Windows, Python 3.10+)
```
cd CROSSGUARD_AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
The first run downloads `yolo11n.pt` (or place it in `models/`).

## Run
1. Logic check without video: `python main.py --simulate all` (add `--save` for annotated `output/sim_*.mp4`; scenes are labelled SIMULATED).
2. Put a legal/staged clip in `road_videos/`. Calibrate: `python tools/calibrate.py road_videos/clip.mp4`
   (click 4+ measured road points, type their metre coordinates, then click the conflict zone) -> `calibration.json`.
3. Process: `python main.py --video road_videos/clip.mp4 --show --save`  (`q` quits). Without calibration, detection/tracking run but speed, TTC and warnings are reported UNAVAILABLE.
4. Optional hardware: `python main.py --video ... --serial COM3`. Optional UI: `streamlit run app.py`.
5. Metrics: `python evaluate.py --run clip --conflicts ground_truth/clip_conflicts.csv --gt-boxes ground_truth/clip_boxes.csv`
   (formats in `evaluate.py`; without annotations only latency, alert counts and occlusion statistics are computed).
6. Memory calibration: `python -m modules.occlusion_memory durations.csv` (mean/median/p90, with survivorship-bias warning).

## How the decision works
- **Danger (red + buzzer):** pedestrian confidence >= 0.5 AND rider path intersects the zone AND TTC <= 4.2 s AND rider already within `D_required`. TTC alone never triggers it.
- **Caution (amber):** bus stationary + alighting indicator active + motorcycle approaching within 5 s. A stopped bus alone never triggers it.
- `D_stop = v*t_r + v^2/(2*mu*g)`, `D_required = D_stop + v*t_latency + margin`. Defaults: t_r 1.5 s, mu 0.4077 (a = 4 m/s^2), latency max(0.5 s, measured), margin 5 m. All in `config.py`; all are assumptions.
- **Memory:** a pedestrian is remembered only if first seen inside the zone and then lost next to a bus. Confidence decays linearly to 0 over `MEMORY_WINDOW_S` (8 s -> alert-eligible for 4 s at threshold 0.5). Seen leaving the zone -> cleared. Never-seen pedestrians cannot be recovered.

## Known limitations (also state these to judges)
- Never-observed pedestrians are invisible to the system. Bus-door state is inferred from track behaviour, not detected; waiting pedestrians or crowds can trigger the indicator.
- Monocular speed/distance depend on calibration and degrade with range; one motorcycle width is ~23 px at 57 m on 1080p.
- Constant-speed TTC; overtaking riders may accelerate. Late warnings cannot guarantee a stop.
- Night, rain, glare, crowds, camera placement affect detection. Memory windows are initial assumptions (see survivorship bias above).
- Scenario `test5b_late_rider` documents a known miss: a rider arriving after confidence falls below 0.5 gets no alert.
- Privacy: do not store identifiable video; log only event data. Real-road deployment/testing needs road-authority approval. Use dummies/soft targets or recorded footage; never stage a near miss with a real rider and pedestrian. The buzzer is a short, volume-limited pulse with a cooldown.
