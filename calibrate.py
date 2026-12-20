"""
Interactive calibration. Usage: python tools/calibrate.py road_videos/clip.mp4
 1. Click 4+ road-surface points whose real-world positions you measured (tape/cones). Press Enter.
 2. Type each point's world X,Y in metres (X across road, Y along road) in the console.
 3. Click the conflict-zone polygon (>=3 points) on the road in front of the bus. Press Enter.
Saves calibration.json. Re-measure and validate speed on a known stretch before trusting results.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from modules.distance_estimation import Calibration


def collect(frame, title):
    pts = []
    img = frame.copy()

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img, str(len(pts)), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    while True:
        cv2.imshow(title, img)
        if cv2.waitKey(20) & 0xFF in (13, 10):
            break
    cv2.destroyWindow(title)
    return pts


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cap = cv2.VideoCapture(sys.argv[1])
    ok, frame = cap.read()
    if not ok:
        sys.exit("Cannot read video")
    img_pts = collect(frame, "1) click >=4 measured road points, Enter")
    if len(img_pts) < 4:
        sys.exit("Need at least 4 points")
    world = []
    for i, p in enumerate(img_pts, 1):
        X, Y = (float(v) for v in input(f"Point {i} at pixel {p}: world X,Y metres = ").split(","))
        world.append((X, Y))
    zone = collect(frame, "2) click conflict-zone polygon, Enter")
    if len(zone) < 3:
        sys.exit("Zone needs >=3 points")
    Calibration(img_pts, world, zone).save(config.CALIBRATION_FILE)
    print(f"Saved {config.CALIBRATION_FILE}")


if __name__ == "__main__":
    main()
