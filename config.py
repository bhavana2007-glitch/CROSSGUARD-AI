"""
CROSSGUARD AI - configuration.
Every number here is an ASSUMPTION unless you have measured it. Change values here, not in modules.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
VIDEO_DIR = BASE_DIR / "road_videos"
CALIBRATION_FILE = BASE_DIR / "calibration.json"

# ---------------- Detection / tracking (YOLO11n + ByteTrack via Ultralytics) ----------------
MODEL_NAME = "yolo11n.pt"            # auto-downloaded by Ultralytics if not in models/
CONF_THRESHOLD = 0.30
IMAGE_SIZE = 960
TRACKER_CONFIG = "bytetrack.yaml"
CLASS_IDS = {0: "person", 3: "motorcycle", 5: "bus"}   # COCO ids
TRACK_HISTORY_S = 4.0
FALLBACK_MAX_GAP_S = 0.5             # re-use fallback IDs only across short gaps

# ---------------- Physics (all assumptions; validate before trusting) ----------------
REACTION_TIME_S = 1.5
FRICTION_MU = 0.4077                 # mu*g = 4.0 m/s^2, matches the proposal's tables
GRAVITY = 9.81
LATENCY_S = 0.5                      # assumed floor; measured latency is used if larger
MARGIN_M = 5.0

# ---------------- Speed estimation ----------------
SPEED_WINDOW_S = 0.8
SPEED_MIN_SAMPLES = 5
SPEED_MIN_SPAN_S = 0.35
SPEED_MAX_PLAUSIBLE_KMH = 90.0
SPEED_MAX_RESIDUAL_M = 1.0
APPROACH_MIN_KMH = 5.0

# ---------------- Collision prediction ----------------
PREDICTION_HORIZON_S = 5.0
TTC_TRIGGER_S = 4.2
LATERAL_BUFFER_M = 1.0               # rider path may miss the zone edge by this much and still count
PED_ENTER_LOOKAHEAD_S = 1.5          # visible pedestrian projected this far ahead to see if entering zone

# ---------------- Pedestrian occlusion memory ----------------
MEMORY_WINDOW_S = 8.0                # time for confidence to decay 1 -> 0 (alert-eligible for 4 s at 0.5)
PED_CONF_THRESHOLD = 0.5
ZONE_EXIT_MARGIN_PX = 25             # must be seen this far outside the zone to count as a visible exit
BUS_PROXIMITY_PX = 100               # occlusion only assumed if last seen this close to a bus box
REASSOC_RADIUS_PX = 90               # new ID this close to an occluded pedestrian = same person

# ---------------- Alighting activity indicator (inferred, NOT door detection) ----------------
BUS_STATIONARY_S = 2.0
BUS_STATIONARY_TOL = 0.10            # max centre movement as fraction of bus width
ALIGHT_BOUNDARY_MARGIN_PX = 40
ALIGHT_FOOT_BAND = 0.35              # foot point must be in lowest fraction of the bus box (or just below)
ALIGHT_NEW_TRACK_S = 1.0             # track must be this new when first seen at the bus edge
ALIGHT_AWAY_FRACTION = 0.15          # must move this fraction of its own height away from origin
ALIGHT_CONFIRM_S = 3.0
ALIGHT_ACTIVE_S = 6.0

# ---------------- Warning behaviour ----------------
CAUTION_HOLD_S = 2.0
DANGER_HOLD_S = 2.0
ALERT_COOLDOWN_S = 5.0               # min gap between buzzer pulses
BUZZER_PULSE_S = 0.8                 # keep firmware BUZZER_MS consistent with this
SERIAL_BAUD = 115200

# ---------------- Console ----------------
CONSOLE_EVERY_N_FRAMES = 15
