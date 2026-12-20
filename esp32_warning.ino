// CROSSGUARD AI - ESP32 warning beacon (optional). Python sends one ASCII char over serial:
//   '0' normal (green)   '1' caution (amber)   '2' danger (red + buzzer pulse)
// Wiring (change pins below if needed):  GPIO25->green LED, GPIO26->amber LED, GPIO27->red LED
// (each through a 220-330 ohm resistor to GND), GPIO14->ACTIVE buzzer module (+), GND common.
// Fail-safe: if no command arrives for FAILSAFE_MS the beacon returns to green and the buzzer is off.
const int PIN_GREEN = 25, PIN_AMBER = 26, PIN_RED = 27, PIN_BUZZER = 14;
const unsigned long BUZZER_MS = 800;       // keep equal to config.BUZZER_PULSE_S
const unsigned long FAILSAFE_MS = 15000;
int level = 0;
unsigned long buzzUntil = 0, lastCmd = 0;

void show(int lvl) {
  digitalWrite(PIN_GREEN, lvl == 0);
  digitalWrite(PIN_AMBER, lvl == 1);
  digitalWrite(PIN_RED, lvl == 2);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_AMBER, OUTPUT);
  pinMode(PIN_RED, OUTPUT);   pinMode(PIN_BUZZER, OUTPUT);
  show(0);
  lastCmd = millis();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c >= '0' && c <= '2') {
      level = c - '0';
      lastCmd = millis();
      show(level);
      if (level == 2) buzzUntil = millis() + BUZZER_MS;   // short pulse, re-triggered by Python after cooldown
    }
  }
  if (millis() - lastCmd > FAILSAFE_MS) { level = 0; show(0); buzzUntil = 0; }
  digitalWrite(PIN_BUZZER, millis() < buzzUntil ? HIGH : LOW);
}
