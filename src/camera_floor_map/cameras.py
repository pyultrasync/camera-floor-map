"""One page with a floor map and several cameras: a point moved in one of them moves in all."""

import base64
import json
import mimetypes
from pathlib import Path

import cv2
import numpy as np

from camera_floor_map.fit import fit, fit_curved, move


def as_link(path):
    """Return a file as text that a page can hold."""
    kind = mimetypes.guess_type(path)[0]
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def both_ways(on_camera, on_map):
    """Fit one camera, and return its numbers from the picture to the map and back. None if the pairs settle no fit.

    The straight fit is turned round for the way back, and both get the sign that makes the divisor positive in front
    of the camera and negative past the horizon. A curved fit cannot be turned round: its way back is a second fit, which the page makes exact.
    """
    found = fit(on_camera, on_map)
    if not found:
        return None
    to_map = np.array(found[0]["numbers"])
    if found[0]["fit"] == "curved":
        return to_map, np.array(fit_curved(on_map, on_camera)["numbers"])
    ways = []
    for numbers, points in ((to_map, on_camera), (np.linalg.inv(to_map), on_map)):
        divisor = numbers[2] @ [*np.mean(points, axis=0), 1]
        ways.append(numbers / divisor)
    return ways


def seen_area(to_camera, camera_size, map_size):
    """Return the outline, on the map, of the floor that lies inside the picture of a camera with a straight fit."""
    width, height = map_size
    step = max(width, height) // 1000 + 1  # a large map is looked at in fewer places
    y, x = np.mgrid[0:height:step, 0:width:step]
    spots = np.column_stack([x.ravel(), y.ravel()])
    places = move(spots, {"fit": "perspective", "numbers": to_camera})
    in_front = np.column_stack([spots, np.ones(len(spots))]) @ to_camera[2] > 0
    seen = in_front & (places >= 0).all(axis=1) & (places <= camera_size).all(axis=1)
    outlines, _ = cv2.findContours(
        seen.reshape(x.shape).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    largest = max(outlines, key=cv2.contourArea)
    return (cv2.approxPolyDP(largest, 1.5, True)[:, 0] * step).tolist()


def size_of(picture):
    height, width = cv2.imread(str(picture)).shape[:2]
    return [width, height]


def make_page(screen):
    """Return the page for a screen's folder: the map called plan, and each camera whose pairs settle a fit.

    The folder may hold a walk through the scene, walk.json, with a video of it for each camera.
    """
    pictures = dict(screen.pictures)
    if "plan" not in pictures:
        raise ValueError(f"{screen.folder} needs its floor map as plan.png or plan.jpg")
    plan = pictures.pop("plan")
    map_size = size_of(plan)
    walk = screen.folder / "walk.json"
    cameras = []
    for name, picture in pictures.items():
        on_map, on_camera = screen.pairs("plan", name)
        ways = both_ways(on_camera, on_map)
        if not ways:
            print(f"Left out {name}: its pairs do not settle a fit yet")
            continue
        to_map, to_camera = ways
        size = size_of(picture)
        # The curved fit is only good among the spots it was clicked on.
        curved = len(to_camera) > 3
        sees = (
            cv2.convexHull(np.array(on_map, np.int32))[:, 0].tolist()
            if curved
            else seen_area(to_camera, size, map_size)
        )
        cameras.append(
            {
                "name": name,
                "picture": as_link(picture),
                "video": as_link(picture.with_suffix(".mp4")) if walk.exists() else None,
                "size": size,
                "to_map": to_map.tolist(),
                "to_camera": to_camera.tolist(),
                "sees": sees,
            }
        )
    if not cameras:
        raise ValueError(
            f"No camera is matched to the plan yet. Click its pairs first: floor open {screen.folder}"
        )
    shown = {
        "map": {"picture": as_link(plan), "size": map_size},
        "cameras": cameras,
        "walk": json.loads(walk.read_text()) if walk.exists() else None,
    }
    page = Path(__file__).with_name("cameras.html").read_text()
    return page.replace("DATA_GOES_HERE", json.dumps(shown))
