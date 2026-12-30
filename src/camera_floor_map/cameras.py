"""One page with a floor map and several cameras: a point moved in one of them moves in all."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from camera_floor_map.fit import fit_perspective, move, read_clicks


def as_link(path, kind):
    """Return a file as text that a page can hold."""
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def both_ways(on_camera, on_map):
    """Fit one camera, and return its numbers from the picture to the map and back.

    Both are given the sign that makes the divisor positive in front of the camera and negative past the horizon.
    """
    to_map = np.array(fit_perspective(on_camera, on_map)["numbers"])
    ways = []
    for numbers, points in ((to_map, on_camera), (np.linalg.inv(to_map), on_map)):
        divisor = numbers[2] @ [*np.mean(points, axis=0), 1]
        ways.append(numbers / divisor)
    return ways


def seen_area(to_camera, camera_size, map_size):
    """Return the outline, on the map, of the floor that lies inside the camera picture."""
    width, height = map_size
    y, x = np.mgrid[0:height, 0:width]
    spots = np.column_stack([x.ravel(), y.ravel()])
    places = move(spots, {"fit": "perspective", "numbers": to_camera})
    in_front = np.column_stack([spots, np.ones(len(spots))]) @ to_camera[2] > 0
    seen = in_front & (places >= 0).all(axis=1) & (places <= camera_size).all(axis=1)
    outlines, _ = cv2.findContours(
        seen.reshape(height, width).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    largest = max(outlines, key=cv2.contourArea)
    return cv2.approxPolyDP(largest, 1.5, True)[:, 0].tolist()


def size_of(picture):
    height, width = cv2.imread(str(picture)).shape[:2]
    return [width, height]


def make_page(folder):
    """Return the page for a folder with plan.jpg, the camera pictures and the pairs clicked on them."""
    plan = folder / "plan.jpg"
    map_size = size_of(plan)
    cameras = []
    for picture in sorted(folder.glob("camera-*.jpg")):
        clicks = read_clicks(folder / f"plan_{picture.stem}_matched_points.csv")
        to_map, to_camera = both_ways(clicks["camera"], clicks["map"])
        size = size_of(picture)
        cameras.append(
            {
                "name": picture.stem.replace("-", " "),
                "picture": as_link(picture, "image/jpeg"),
                "video": as_link(picture.with_suffix(".mp4"), "video/mp4"),
                "size": size,
                "to_map": to_map.tolist(),
                "to_camera": to_camera.tolist(),
                "sees": seen_area(to_camera, size, map_size),
            }
        )
    walk = json.loads((folder / "walk.json").read_text())
    shown = {
        "map": {"picture": as_link(plan, "image/jpeg"), "size": map_size},
        "cameras": cameras,
        "walk": walk,
    }
    page = Path(__file__).with_name("cameras.html").read_text()
    return page.replace("DATA_GOES_HERE", json.dumps(shown))
