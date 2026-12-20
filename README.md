# 🚦 CROSSGUARD AI
### Warn Before the Bus Hides the Risk.

**An AI-powered roadside pedestrian risk assessment and advisory warning system for motorcycle safety.**

---

## 📌 Overview

CROSSGUARD AI is a computer-vision-based roadside advisory system designed to address pedestrian safety risks around stopped buses, particularly for approaching motorcycle riders.

In busy urban environments, stopped buses can obstruct a rider's visibility of pedestrians. Passengers may alight and move around the bus, creating potential conflicts with approaching two-wheelers.

CROSSGUARD AI combines real-time object detection, object tracking, pedestrian occlusion memory, bus-stop context and motorcycle approach assessment to provide additional warning opportunities when potential risks are identified.

---

## 🚨 Problem Statement

- Stopped buses create visual blind spots for approaching motorcycle riders.
- Pedestrians may emerge from behind buses after alighting.
- Riders may have limited reaction time when pedestrians become visible.
- Conventional forward-facing detection may not have visibility of pedestrians hidden by large vehicles.

There is a need for an intelligent roadside advisory system that considers both visible objects and previously observed pedestrian information.

---

## 💡 Our Solution

CROSSGUARD AI processes roadside camera footage and analyses interactions between buses, pedestrians and motorcycles.

The system follows a multi-stage pipeline:

1. **Object Detection:** Identifies buses, pedestrians and motorcycles using YOLO11 Nano.
2. **Object Tracking:** Uses ByteTrack to maintain object identities across video frames.
3. **Pedestrian Occlusion Memory:** Temporarily retains information about previously observed pedestrians when they become hidden.
4. **Alighting-Aware Risk Assessment:** Uses bus stationary duration and pedestrian emergence near the bus boundary as evidence of possible passenger alighting.
5. **Motorcycle Approach Assessment:** Evaluates estimated speed, distance, time-to-collision and stopping-distance requirements.
6. **Warning Generation:** Produces context-dependent caution and danger alerts.

---

## ⭐ Key Innovations

### 1. Data-Calibrated Occlusion Memory
Maintains information about previously detected pedestrians during temporary visual obstruction.

Memory confidence decays over time, and stale information is discarded. The initial memory duration can be calibrated using annotated pedestrian occlusion videos.

### 2. Alighting-Aware Risk Prior
Uses bus dwell duration and pedestrian emergence near the bus boundary to infer possible passenger alighting.

This provides additional contextual evidence when a motorcycle approaches a stopped bus.

### 3. Speed-Dependent Warning Threshold
Adapts warning thresholds according to estimated motorcycle speed and stopping requirements.

Factors include:
- Reaction distance.
- Braking distance.
- Processing latency.
- Safety margin.

---

## ⚙️ Warning Mechanism

| Warning | Colour | Trigger |
|---|---|---|
| NORMAL | Green | No qualifying pedestrian conflict detected |
| CAUTION | Amber | Stopped bus, possible alighting evidence and approaching motorcycle |
| DANGER | Red | Sufficient pedestrian threat evidence and potential trajectory conflict meeting configured risk thresholds |

Warnings are advisory and do not guarantee collision prevention.

---

## 🏗️ System Architecture

```text
       ROADSIDE CAMERA
              |
              v
       VIDEO PROCESSING
            OpenCV
              |
              v
       YOLO11 NANO
       Object Detection
              |
              v
          BYTETRACK
        Object Tracking
              |
              v
       CONTEXT ENGINE
              |
       +------+------+
       |      |      |
       v      v      v
   Pedestrian Bus   Motorcycle
    Memory   Context  Approach
       |      |      |
       +------+------+
              |
              v
       RISK ASSESSMENT
              |
       TTC + STOPPING
         DISTANCE
              |
              v
       WARNING SYSTEM
              |
       +------+------+
       |             |
       v             v
     AMBER           RED
    CAUTION        DANGER
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| YOLO11 Nano | Object detection |
| ByteTrack | Object tracking |
| OpenCV | Video processing |
| NumPy | Numerical computation |
| Streamlit | Prototype interface, if enabled |
| ESP32 | Optional physical warning hardware |

---

## 🧪 Demonstration Scenarios

The prototype is designed to be evaluated using the following scenarios:

1. Normal traffic without a pedestrian conflict.
2. Stopped bus with possible alighting evidence and approaching motorcycle.
3. Visible pedestrian entering a motorcycle's predicted path.
4. Expiration of stale pedestrian memory.
5. Temporary pedestrian occlusion with previously observed pedestrian evidence.

---

## 📊 Evaluation Metrics

The following metrics are considered for prototype validation:

- Pedestrian detection recall.
- Object tracking continuity.
- Time-to-collision estimation error.
- Processing latency.
- Warning lead time.
- Detection range.
- False danger alerts.
- Missed-conflict rate.
- Cautions per bus-stop event.

Experimental results will be reported after systematic testing. No unverified performance figures are claimed.

---

## 💻 Installation and Execution

### Prerequisites

- Python 3.10 or compatible version.
- Visual Studio Code.
- Windows / Linux environment.
- Webcam or traffic video.
- Internet connection for initial dependency installation.

### Step 1: Clone the repository

```bash
git clone https://github.com/bhavana2007-glitch/CROSSGUARD-AI.git
```

### Step 2: Navigate to the project

```bash
cd CROSSGUARD-AI
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

Upload a compatible traffic video through the application interface to begin processing.

---

## ⚠️ Limitations and Responsible Deployment

- The system cannot detect pedestrians that have never been observed while they are fully occluded.
- Occlusion memory is limited to previously observed pedestrians and a configurable time window.
- Passenger alighting is inferred from visual context, not guaranteed.
- Distance and speed estimation depend on camera calibration and video quality.
- The prototype has not undergone real-world field validation.
- No crash-reduction claims are made.
- Deployment requires appropriate road-authority approval and privacy safeguards.
- Audible warnings must be designed to avoid startling riders.

---

## 🚀 Future Enhancements

- Roadside camera integration.
- ESP32-based physical LED and buzzer warning unit.
- Improved camera calibration and distance estimation.
- Larger annotated datasets for occlusion-memory calibration.
- Real-world validation at controlled bus-stop environments.
- Edge-device deployment for low-latency processing.

---

## 🎯 Expected Impact

CROSSGUARD AI aims to provide an additional layer of roadside awareness by combining pedestrian evidence, bus-stop context and motorcycle approach assessment.

Its objective is to provide riders with additional warning opportunities in potentially hazardous situations around stopped buses.

---

## 👩‍💻 Project Information

**Project:** CROSSGUARD AI

**Domain:** Artificial Intelligence | Computer Vision | Road Safety

**Developer:** Bhavana S

**Institution:** Chennai Institute of Technology

**Project Status:** Prototype under development.

---

### CROSSGUARD AI
**Warn Before the Bus Hides the Risk.** 🚦
