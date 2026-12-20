"""YOLO11n detection + ByteTrack tracking through Ultralytics (model.track with bytetrack.yaml)."""
import time

import config


class Detector:
    def __init__(self):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install -r requirements.txt") from exc
        local = config.MODELS_DIR / config.MODEL_NAME
        self.model = YOLO(str(local) if local.exists() else config.MODEL_NAME)

    def detect(self, frame):
        """Returns (detections, seconds). Each detection: {cls, bbox, conf, id|None}."""
        t0 = time.perf_counter()
        res = self.model.track(frame, persist=True, tracker=config.TRACKER_CONFIG,
                               classes=list(config.CLASS_IDS), conf=config.CONF_THRESHOLD,
                               imgsz=config.IMAGE_SIZE, verbose=False)[0]
        dets = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
            for b, c, k, i in zip(xyxy, conf, cls, ids):
                if int(k) not in config.CLASS_IDS or float(b[2]) <= float(b[0]) or float(b[3]) <= float(b[1]):
                    continue   # ignore invalid detections
                dets.append({"cls": config.CLASS_IDS[int(k)], "bbox": tuple(float(v) for v in b),
                             "conf": float(c), "id": None if i is None else int(i)})
        return dets, time.perf_counter() - t0
