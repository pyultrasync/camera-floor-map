"""The clicks file, and the fit that turns a point of one picture into a point of the other."""

import csv

import numpy as np

FEWEST_PAIRS = 15  # the fit has 15 numbers per axis; with fewer pairs it is wrong by metres
# Every x**i * y**j up to the fourth degree. Saved fits hold their numbers in this order.
POWERS = [(i, degree - i) for degree in (4, 3, 2, 1, 0) for i in range(degree, -1, -1)]


def terms(points):
    x, y = np.asarray(points, float).T
    return np.column_stack([x**i * y**j for i, j in POWERS])


def fit(points, targets):
    """Return the 15 x 2 array that takes points to targets with the least squared error."""
    # The fourth powers of pixels are too large to solve exactly, so each column is first divided by its largest
    # number. The cut-off drops what the clicks cannot tell, such as the bend between only four rows of clicks.
    columns = terms(points)
    largest = columns.max(axis=0)
    solved = np.linalg.pinv(columns / largest, rcond=1e-5) @ np.asarray(targets, float)
    return solved / largest[:, None]


def move(points, fitted):
    return terms(points) @ fitted


def left_out_errors(points, targets):
    """How far each pair lands from its target when only the other pairs are used."""
    points, targets = np.array(points), np.array(targets)
    errors = []
    for i in range(len(points)):
        others = np.arange(len(points)) != i
        moved = move(points[i : i + 1], fit(points[others], targets[others]))
        errors.append(float(np.linalg.norm(moved[0] - targets[i])))
    return errors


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
