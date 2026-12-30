"""The clicks file, and the fits that turn a point of one picture into a point of the other."""

import csv
import json
from statistics import median

import cv2
import numpy as np

FEWEST_PAIRS = 8  # four settle the perspective fit; eight keep one inexact click from spoiling it
FEWEST_CURVED = 15  # the curved fit has 15 numbers per axis
# How wide a set of spots must be for its length. Clicks along one line measure 0.01, two rows of tiles 0.08.
THINNEST = 0.05
# Every x**i * y**j up to the fourth degree. The curved fit holds its numbers in this order.
POWERS = [(i, degree - i) for degree in (4, 3, 2, 1, 0) for i in range(degree, -1, -1)]


def terms(points):
    x, y = np.asarray(points, float).T
    return np.column_stack([x**i * y**j for i, j in POWERS])


def fit_perspective(points, targets):
    """The exact shape of a flat floor in a picture without lens curve. None if the points lie on one line."""
    numbers, _ = cv2.findHomography(np.array(points, float), np.array(targets, float), 0)
    return None if numbers is None else {"fit": "perspective", "numbers": numbers.tolist()}


def fit_curved(points, targets):
    """A bending surface that can follow lens curve, with 15 numbers per axis."""
    # The fourth powers of pixels are too large to solve exactly, so each column is first divided by its largest
    # number. The cut-off drops what the clicks cannot tell, such as the bend between only four rows of clicks.
    columns = terms(points)
    largest = columns.max(axis=0)
    solved = np.linalg.pinv(columns / largest, rcond=1e-5) @ np.asarray(targets, float)
    return {"fit": "curved", "numbers": (solved / largest[:, None]).tolist()}


def move(points, fitted):
    numbers = np.array(fitted["numbers"])
    if fitted["fit"] == "curved":
        return terms(points) @ numbers
    moved = np.column_stack([points, np.ones(len(points))]) @ numbers.T
    return moved[:, :2] / moved[:, 2:]


def footprints(boxes, anchor, fitted):
    """Move one point of each detection box to the map: the middle of its bottom edge, its centre, or of its top edge.

    A box is left, top, right, bottom in camera pixels. The fit must be clicked at the height of that point.
    """
    left, top, right, bottom = np.reshape(boxes, (-1, 4)).T
    heights = {"bottom": bottom, "centre": (top + bottom) / 2, "top": top}
    if anchor not in heights:
        raise ValueError(f"The anchor is bottom, centre or top, not {anchor}")
    return move(np.column_stack([(left + right) / 2, heights[anchor]]), fitted)


def left_out_errors(solve, points, targets):
    """How far each pair lands from its target when only the other pairs are used. None if they do not settle it."""
    points, targets = np.array(points), np.array(targets)
    errors = []
    for i in range(len(points)):
        others = np.arange(len(points)) != i
        fitted = solve(points[others], targets[others])
        if fitted is None:
            return None
        errors.append(float(np.linalg.norm(move(points[i : i + 1], fitted)[0] - targets[i])))
    return errors


def spread_out(points):
    """Say whether there are enough different spots, and not nearly all on one line."""
    spots = np.unique(points, axis=0)
    if len(spots) < FEWEST_PAIRS:
        return False
    length, width = np.linalg.svd(spots - spots.mean(axis=0), compute_uv=False)
    return width > THINNEST * length


def fit(points, targets):
    """Return the fit with the smaller typical left-out error, and that error for each pair.

    Typical is the median, which one wrong click does not change much. Returns None when the pairs cannot settle a fit:
    too few different spots, or nearly all of them on one line.
    """
    if not (spread_out(points) and spread_out(targets)):
        return None
    best, errors = fit_perspective, left_out_errors(fit_perspective, points, targets)
    if errors is None:
        return None
    if len(points) >= FEWEST_CURVED:
        curved = left_out_errors(fit_curved, points, targets)
        if median(curved) < median(errors):
            best, errors = fit_curved, curved
    return best(points, targets), errors


def load(path):
    """Read a saved fit, for move."""
    with open(path) as file:
        return json.load(file)


def read_clicks(path):
    """Return the clicks on the map and on the camera picture, each in click order."""
    clicks = {"map": [], "camera": []}
    if path.exists():
        with open(path, newline="") as file:
            for name, x, y in csv.reader(file):
                clicks["map" if name == "plan" else "camera"].append([int(x), int(y)])
    return clicks


def write_clicks(path, camera, clicks):
    """Write one line per click. Map clicks are always called plan, even when the map is a camera picture."""
    lines = []
    for i in range(max(len(clicks["map"]), len(clicks["camera"]))):
        lines += [["plan", *click] for click in clicks["map"][i : i + 1]]
        lines += [[camera, *click] for click in clicks["camera"][i : i + 1]]
    with open(path, "w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(lines)
