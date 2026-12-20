"""
Two-level warning logic, holds/cooldowns, software indicators and optional ESP32 serial link.

CAUTION (amber): bus stationary + alighting indicator active + a motorcycle with reliable speed
                 approaching within the prediction horizon. A stopped bus alone never gives amber.
DANGER  (red + buzzer): pedestrian confidence >= threshold AND rider path intersects the zone AND
                 TTC <= trigger AND rider already inside D_required (unsafe stopping margin).
Unreliable speed -> no caution/danger (the system says so instead of guessing).
"""
import config

LEVEL_NAMES = {0: "NORMAL", 1: "CAUTION", 2: "DANGER"}
LEVEL_COLORS_BGR = {0: (60, 180, 60), 1: (0, 165, 255), 2: (0, 0, 220)}


def evaluate_risk(bus_stationary, alighting_active, motos, ped_conf):
    """Returns (raw_level, reasons, trigger_moto_id)."""
    level, reasons, trig = 0, [], None
    ped_ok = ped_conf >= config.PED_CONF_THRESHOLD
    for m in motos:
        if not m["reliable"]:
            reasons.append(f"moto#{m['id']}: speed {m['reason']}")
            continue
        ttc = m["ttc_s"]
        approaching = m["closing_ms"] * 3.6 >= config.APPROACH_MIN_KMH and ttc is not None
        if not approaching:
            continue
        if (ped_ok and m["path_hits"] and ttc <= config.TTC_TRIGGER_S
                and m["distance_m"] <= m["d_required_m"]):
            if level < 2:
                level, trig = 2, m["id"]
            reasons.append(f"moto#{m['id']}: ped conf {ped_conf:.2f}, TTC {ttc:.1f}s, "
                           f"dist {m['distance_m']:.1f}m <= required {m['d_required_m']:.1f}m")
        elif bus_stationary and alighting_active and ttc <= config.PREDICTION_HORIZON_S:
            if level < 1:
                level, trig = 1, m["id"]
            reasons.append(f"moto#{m['id']}: alighting activity, TTC {ttc:.1f}s")
        elif ped_ok:
            reasons.append(f"moto#{m['id']}: ped threat present, rider not yet in warning range")
    return level, reasons, trig


class ESP32Link:
    """Optional. Sends '0','1','2' over serial. Fails soft if pyserial/port is unavailable."""
    def __init__(self, port):
        self.ser, self.ok = None, False
        try:
            import serial
            self.ser = serial.Serial(port, config.SERIAL_BAUD, timeout=0.1)
            self.ok = True
        except Exception as exc:
            print(f"[ESP32] disabled ({exc}). Continuing with software indicators only.")

    def send(self, code):
        if self.ok:
            try:
                self.ser.write(str(int(code)).encode())
            except Exception as exc:
                print(f"[ESP32] write failed: {exc}")
                self.ok = False

    def close(self):
        if self.ser:
            self.ser.close()


class WarningManager:
    def __init__(self, esp=None):
        self.level, self.hold_until, self.last_buzz = 0, -1e9, -1e9
        self.esp = esp

    def update(self, t, raw_level):
        prev = self.level
        if raw_level >= self.level:
            self.level = raw_level
            if raw_level > 0:
                hold = config.DANGER_HOLD_S if raw_level == 2 else config.CAUTION_HOLD_S
                self.hold_until = t + hold
        elif t >= self.hold_until:
            self.level = raw_level
        buzz = False
        if self.level == 2 and t - self.last_buzz >= config.ALERT_COOLDOWN_S:
            buzz, self.last_buzz = True, t
        if self.esp:
            if buzz or self.level != prev:
                self.esp.send(self.level)
        return self.level, buzz
