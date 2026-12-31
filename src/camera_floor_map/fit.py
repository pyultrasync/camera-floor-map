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
FOCAL_LENGTHS = (0.4, 2.5)  # shortest and longest, in widths of the picture: a view 100 to 23 degrees wide
MISSHAPEN = 0.1  # how uneven a fit may show a square of the floor and still be taken for that of a camera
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


def look_up(table, points):
    """Read a picture-sized table between its pixels. nan outside the picture and next to a pixel without a value."""
    points = np.asarray(points, float)
    size = np.array([table.shape[1], table.shape[0]])
    inside = ((points >= 0) & (points <= size)).all(axis=1)
    # A box cut off at the picture's border ends at its full width or height, one past the last pixel.
    points = np.minimum(points[inside], size - 1)
    corner = np.minimum(points.astype(int), size - 2)
    right, down = (points - corner).T[:, :, None]
    x, y = corner.T
    above = table[y, x] * (1 - right) + table[y, x + 1] * right
    below = table[y + 1, x] * (1 - right) + table[y + 1, x + 1] * right
    found = np.full((len(inside), table.shape[2]), np.nan)
    found[inside] = above * (1 - down) + below * down
    return found


def move(points, fitted):
    if isinstance(fitted, np.ndarray):
        return look_up(fitted, points)
    numbers = np.array(fitted["numbers"])
    if fitted["fit"] == "curved":
        return terms(points) @ numbers
    moved = np.column_stack([points, np.ones(len(points))]) @ numbers.T
    return moved[:, :2] / moved[:, 2:]


def meeting_point(edges):
    """Return the ceiling camera pixel where vertical edges meet, such as those of shelves and door frames.

    Each edge is two points clicked on it. With more than two edges it is the pixel closest to all their lines.
    """
    start, end = np.array(edges, float).transpose(1, 0, 2)
    along = (end - start) / np.linalg.norm(end - start, axis=1)[:, None]
    across = along[:, ::-1] * [-1, 1]
    # The smaller number is 0 for parallel lines. Clicked edges gave a ratio above 0.01 from the ceiling and below it on
    # a wall, where they are so close to parallel that a pixel of click error moves the point off by hundreds.
    settled = across.T @ across
    small, large = np.linalg.eigvalsh(settled)
    if small < 0.01 * large:
        raise ValueError(
            "These edges do not settle one point: click vertical edges on different sides of the picture"
        )
    return np.linalg.solve(settled, across.T @ (across * start).sum(axis=1))


def fit_meeting_point(to_camera, size):
    """Return the camera pixel where vertical lines meet, read from a perspective fit that goes from the map to the camera.

    The fit must be close to what a camera with square pixels and its lens in the middle of the picture gives: a square on
    the floor then has equal sides at right angles, for one focal length. Returns None when it is not, as with rough or
    badly spread clicks, and for a camera that looks level or up, whose vertical lines meet behind it.
    """
    middle = np.divide(size, 2)
    to_camera = np.array(to_camera, float)
    to_camera[:2] -= middle[:, None] * to_camera[2]
    one, other = to_camera[:, :2].T  # the two sides of a square on the floor, in the camera
    sides = np.array([one[:2] @ one[:2] - other[:2] @ other[:2], 2 * one[:2] @ other[:2]])
    depths = np.array([one[2] ** 2 - other[2] ** 2, 2 * one[2] * other[2]])
    # Straight down every focal length fits, and the clicks would settle on a wild one: hence the limits.
    focal_squared = np.clip(
        -(sides @ depths) / (depths @ depths), *np.multiply(FOCAL_LENGTHS, max(size)) ** 2
    )
    lengths = one[:2] @ one[:2] + other[:2] @ other[:2] + focal_squared * (one[2] ** 2 + other[2] ** 2)
    x, y, down = np.cross(one, other)
    if (
        np.linalg.norm(sides + focal_squared * depths) > MISSHAPEN * lengths
        or down * np.linalg.det(to_camera) <= 0
    ):
        return None
    return np.array([x, y]) * focal_squared / down + middle


def footprints(boxes, anchor, fitted, vanishing_point=None):
    """Move one point of each detection box to the map: the middle of its bottom edge, its centre, or of its top edge.

    A box is left, top, right, bottom in camera pixels. The fit must be clicked at the height of that point.

    Seen from straight above, people lean away from the vanishing point, the pixel where vertical lines meet. Given
    that pixel, "bottom" is the point where the line from the box's centre to it leaves the box. A box around the pixel
    itself is a person right under the camera, and its centre is used.
    """
    left, top, right, bottom = np.reshape(boxes, (-1, 4)).T
    heights = {"bottom": bottom, "centre": (top + bottom) / 2, "top": top}
    if anchor not in heights:
        raise ValueError(f"The anchor is bottom, centre or top, not {anchor}")
    points = np.column_stack([(left + right) / 2, heights[anchor]])
    if vanishing_point is not None:
        if anchor != "bottom":
            raise ValueError("A vanishing point finds the feet, so it goes with the anchor bottom")
        centres = np.column_stack([points[:, 0], heights["centre"]])
        way = vanishing_point - centres
        # How many times the way from the centre to the edge of the box fits in the way to the vanishing point.
        times = np.abs(way / np.column_stack([right - left, bottom - top]) * 2).max(axis=1, keepdims=True)
        points = np.where(times > 1, centres + way / np.maximum(times, 1), centres)
    return move(points, fitted)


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
    """Read a saved fit, or the .npy file of one_step, for move and footprints."""
    if str(path).endswith(".npy"):
        return np.load(path)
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
