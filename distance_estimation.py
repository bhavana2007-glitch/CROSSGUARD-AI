"""
Ground-plane calibration and distance estimation.

Assumptions / limitations (document these in your submission):
  * Road is approximately planar. Homography is built from >=4 manually measured points.
  * A motorcycle's ground position is approximated by the bottom-centre of its box.
  * Accuracy degrades with distance from the camera; validate against measured distances.
  * With no calibration file, speed and distance are reported as UNAVAILABLE (never guessed).
World frame: metres, any consistent axes (e.g. X across the road, Y along it).
"""
import json
from pathlib import Path

import cv2
import numpy as np


def signed_distance(point, poly):
    """Positive inside polygon, negative outside (units of the polygon's coordinates)."""
    contour = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), True)


def nearest_point_on_polygon(p, poly):
    p = np.asarray(p, dtype=float)
    poly = np.asarray(poly, dtype=float)
    best, best_d = None, float("inf")
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        denom = float(ab @ ab)
        s = 0.0 if denom == 0 else max(0.0, min(1.0, float((p - a) @ ab) / denom))
        q = a + s * ab
        d = float(np.linalg.norm(p - q))
        if d < best_d:
            best, best_d = q, d
    return best


class Calibration:
    def __init__(self, image_pts, world_pts, zone_px):
        if len(image_pts) < 4 or len(image_pts) != len(world_pts):
            raise ValueError("Need >=4 matching image/world calibration points")
        src = np.float32(image_pts)
        dst = np.float32(world_pts)
        self.H, _ = cv2.findHomography(src, dst)
        if self.H is None:
            raise ValueError("Homography could not be computed from the supplied points")
        self.Hinv = np.linalg.inv(self.H)
        self.image_pts, self.world_pts = [list(map(float, p)) for p in image_pts], [list(map(float, p)) for p in world_pts]
        self.zone_px = np.float32(zone_px)
        self.zone_world = np.float32([self.to_world(p) for p in self.zone_px])

    def to_world(self, pt):
        out = cv2.perspectiveTransform(np.array([[[pt[0], pt[1]]]], dtype=np.float32), self.H)
        return (float(out[0, 0, 0]), float(out[0, 0, 1]))

    def to_image(self, pt):
        out = cv2.perspectiveTransform(np.array([[[pt[0], pt[1]]]], dtype=np.float32), self.Hinv)
        return (float(out[0, 0, 0]), float(out[0, 0, 1]))

    def save(self, path):
        Path(path).write_text(json.dumps({
            "image_pts": self.image_pts, "world_pts": self.world_pts,
            "zone_polygon_px": self.zone_px.tolist()}, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        return cls(d["image_pts"], d["world_pts"], d["zone_polygon_px"])


def distance_to_zone(world_pos, zone_world):
    """Metres from a ground position to the nearest point of the conflict zone (0 if inside)."""
    return max(0.0, -signed_distance(world_pos, zone_world))
