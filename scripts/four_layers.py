"""Measure people on the plan in four layers, each on its own: detection, tracking, mapping and joining.

A gain in one layer can harm another: compare all four before and after a change. four_layers_baseline.txt has today's.

    uv run python scripts/four_layers.py <folder> --scale 0.036 [--rate 6] [--save figures.json]

The folder is one for `floor people`, with boxes.csv, and with truth.json: [seconds, figures] for each moment
that has boxes, where each figure is

    {"who": "person 17", "person": true, "place": [x, y] on the plan, "on_plan": true,
     "cameras": {"door": {"in_view": box, "body": box, "full_view": false, "feet": [x, y]}}}

in pixels of the videos. "in_view" is the box of the part that shows, "body" that of the whole person. Somebody of whom the
camera shows too little has no "body", and is neither found nor missed; nor is a figure that is no person, like a robot.
true_cameras.json holds {"door": matrix} for every matched camera: 3 rows of 4 numbers that take a place on the plan and a
height, all in pixels of the plan, to pixels of the video.
"""

import argparse
import contextlib
import csv
import io
import json
import tempfile
from collections import Counter, defaultdict
from itertools import chain, combinations
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.optimize import linear_sum_assignment

from camera_floor_map import people
from camera_floor_map.cameras import matched_cameras
from camera_floor_map.fit import footprints, move
from camera_floor_map.screen import Screen
from camera_floor_map.tracks import HALF_SECOND, closest_first

FOUND = 0.3  # least overlap of a box with a person it finds, also when it ends at the hips
SAME = 0.5  # least overlap of a track's box with a person
NEAR = 1  # metres between a dot and the person it shows
LONG = 1  # second that a track must last, or show a second person


def overlaps(boxes, others):
    """Return the shared part of the area of each two boxes."""
    if not len(boxes) or not len(others):
        return np.zeros((len(boxes), len(others)))
    one, other = np.array(boxes, float)[:, None], np.array(others, float)[None]
    size = np.minimum(one[..., 2:], other[..., 2:]) - np.maximum(one[..., :2], other[..., :2])
    both = size.clip(0).prod(2)
    return both / ((one[..., 2:] - one[..., :2]).prod(2) + (other[..., 2:] - other[..., :2]).prod(2) - both)


def one_to_one(alike, least):
    """Return {row: column}, the most alike first."""
    pairs = {}
    for i, j in closest_first(1 - alike, 1 - least + 1e-9):
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    return pairs


def likeness(boxes, camera, figures):
    """Return the figures in one picture, and how much each box overlaps each of them.

    The part in view or the whole body counts, whichever is more, so that a box that ends at the hips still finds the
    person.
    """
    here = [one for one in figures if camera in one["cameras"]]
    seen = [one["cameras"][camera] for one in here]
    in_view = overlaps(boxes, [one["in_view"] for one in seen])
    return here, np.maximum(in_view, overlaps(boxes, [one.get("body", one["in_view"]) for one in seen]))


def name_boxes(boxes, camera, figures):
    """Return the figure on each box of one picture, None for nobody. A figure has one box at most."""
    here, alike = likeness(boxes, camera, figures)
    pairs = one_to_one(alike, SAME)
    return [here[pairs[i]] if i in pairs else None for i in range(len(boxes))]


def match(boxes, camera, figures):
    """Give each box, the surest first, to the figure it overlaps most. A figure keeps one box.

    Returns {who: box}, and the number of boxes that find nobody new: on nobody, or a second one on a person.
    """
    here, alike = likeness([box[:4] for box in boxes], camera, figures)
    found, wrong = {}, 0
    for i in sorted(range(len(boxes)), key=lambda i: -boxes[i][4]):
        j = int(alike[i].argmax()) if here else None
        if j is None or alike[i, j] < FOUND or here[j]["who"] in found:
            wrong += 1
        elif here[j]["person"]:
            found[here[j]["who"]] = boxes[i][:4]
    return found, wrong


def feet_of(box, matrix, scale):
    """Return the point of a box that the product takes as the feet, in the picture and on the plan by the true camera.

    The place is None at or above the horizon.
    """
    matrix = np.array(matrix)
    down = matrix[:2, 2] / matrix[2, 2]  # where vertical lines meet
    [point] = footprints([box], "bottom", {"fit": "perspective", "numbers": np.eye(3)}, down)
    place = np.linalg.solve(matrix[:, [0, 1, 3]], [*point, 1])
    place = place[:2] / place[2]
    if (matrix @ [*place, 0, 1])[2] <= 0:
        return point, None
    under = camera_place(matrix)
    away, half = place - under, people.HALF_A_BODY / scale
    return point, place + away * half / max(np.linalg.norm(away), half)


def camera_place(matrix):
    return -np.linalg.solve(matrix[:, :3], matrix[:, 3])[:2]


def detection(lines, truth, matrices, scale):
    """Layer 1: each picture alone. Who has a box, and where the boxes of those people put their feet."""
    right, wrong, ones = 0, 0, defaultdict(list)
    for moment, figures in truth.items():
        for camera, matrix in matrices.items():
            found, others = match(lines.get((camera, moment), []), camera, figures)
            right, wrong = right + len(found), wrong + others
            for figure in figures:
                seen = figure["cameras"].get(camera, {})
                if "body" not in seen or not figure["on_plan"]:
                    continue
                view = "full view" if seen["full_view"] else "partly hidden"
                box, body = found.get(figure["who"]), seen["body"]
                ones[view].append(None)
                if box is None:
                    continue
                true, _ = feet_of(body, matrix, scale)
                point, place = feet_of(box, matrix, scale)
                far = np.inf
                if place is not None:
                    away = figure["place"] - camera_place(np.array(matrix))
                    far = (place - figure["place"]) @ away / np.linalg.norm(away) * scale
                off = (true[1] - point[1]) / (body[3] - body[1])
                ones[view][-1] = off, far, overlaps([box], [body])[0, 0]
    out = {"precision, robots left aside %": 100 * right / max(right + wrong, 1)}
    for view in ("full view", "partly hidden"):
        have = np.array([one for one in ones[view] if one]).reshape(-1, 3)
        out[f"{view}: recall %"] = 100 * len(have) / max(len(ones[view]), 1)
        for name, values in (("body heights", have[:, 0]), ("m on the floor", have[:, 1])):
            low, middle, high = (
                np.quantile(values, [0.25, 0.5, 0.75], method="nearest") if len(have) else [np.nan] * 3
            )
            out[f"{view}: feet off, {name}"] = float(middle)
            out[f"{view}: middle half, {name}"] = [float(low), float(high)]
        out[f"{view}: overlap with the whole body"] = float(have[:, 2].mean()) if len(have) else np.nan
    return out


def idf1(alike, true, given):
    """Return the standard score: the share of true and given places that agree when each person keeps one number.

    `alike` counts the moments that a person and a number were at one place, {(who, number): moments}.
    """
    who, numbers = sorted({one for one, _ in alike}), sorted({number for _, number in alike})
    table = np.zeros((len(who), len(numbers)))
    for (one, number), moments in alike.items():
        table[who.index(one), numbers.index(number)] = moments
    return 100 * 2 * table[linear_sum_assignment(-table)].sum() / max(true + given, 1)


def best_idf1(visible, rate):
    """Return the most that idf1() can give when somebody who comes back into view gets a new number, as here."""
    longest = [
        max(broken({who: dict.fromkeys(at, 0)}, visible, rate)[1]) * rate for who, at in visible.items()
    ]
    return 100 * sum(longest) / max(sum(map(len, visible.values())), 1)


def half_of_the_time(lengths):
    """Return the length that half of the time is in stretches of at least."""
    lengths = np.sort(lengths)[::-1]
    return float(lengths[np.searchsorted(np.cumsum(lengths), sum(lengths) / 2)]) if len(lengths) else 0.0


def broken(followed, visible, rate):
    """Return the moments at which people changed number, and how long each stretch with one number was, in seconds.

    `followed` is {who: {moment: number}} and `visible` {who: set of moments}. It is a change when somebody goes on with
    another number after half a second at most, or was in view all the time between.
    """
    changes, stretches = [], []
    for who, at in followed.items():
        last = start = None
        for moment in sorted(at):
            if last is not None:
                near = moment - last <= HALF_SECOND * rate or visible[who].issuperset(range(last, moment))
                if at[moment] == at[last] and near:
                    last = moment
                    continue
                if near:
                    changes.append((who, moment))
                stretches.append((last - start + 1) / rate)
            last = start = moment
        stretches.append((last - start + 1) / rate)
    return changes, stretches


def mixed(shown, rate):
    """Return the share of tracks of a second or more that hold two people, each for a second or more."""
    long = [n for n in shown.values() if sum(n.values()) >= LONG * rate]
    two = sum(sum(moments >= LONG * rate for moments in n.values()) > 1 for n in long)
    return 100 * two / max(len(long), 1)


def tracking(tracks, truth, rate):
    """Layer 2: the tracks of each camera, against the people it sees. `tracks` is {camera: [(moment, box, number)]}."""
    out = {}
    for camera, ones in tracks.items():
        pictures = defaultdict(list)
        for moment, box, number in ones:
            pictures[moment].append((box, number))
        visible, followed, shown, alike, given = (
            defaultdict(set),
            defaultdict(dict),
            defaultdict(Counter),
            Counter(),
            0,
        )
        for moment, figures in truth.items():
            for one in figures:
                if "body" in one["cameras"].get(camera, {}):
                    visible[one["who"]].add(moment)
            boxes = [box for box, _ in pictures[moment]]
            here, close = likeness(boxes, camera, figures)
            for i, (one, (_, number)) in enumerate(
                zip(name_boxes(boxes, camera, figures), pictures[moment], strict=True)
            ):
                if one and "body" not in one["cameras"][camera]:
                    continue  # a robot, or somebody barely in view
                given += 1
                for j in np.flatnonzero(close[i] >= SAME):
                    if "body" in here[j]["cameras"][camera]:
                        alike[here[j]["who"], number] += 1
                if one:
                    followed[one["who"]][moment] = number
                    shown[number][one["who"]] += 1
        if not visible:
            continue  # nobody came past this camera
        time = sum(map(len, visible.values()))
        with_track = sum(map(len, followed.values()))
        changes, stretches = broken(followed, visible, rate)
        out[camera] = {
            "visible time with a track %": 100 * with_track / max(time, 1),
            "breaks per person per minute": len(changes) / max(with_track / rate / 60, 1e-9),
            "followed without a break, s": half_of_the_time(stretches),
            "tracks holding two people %": mixed(shown, rate),
            "IDF1 %": idf1(alike, time, given),
            "IDF1 of faultless tracks %": best_idf1(visible, rate),
        }
    return out


def distances(errors):
    errors = np.array(errors) if len(errors) else np.array([np.nan])
    return {
        "typical, m": float(np.median(errors)),
        "19 in 20 within, m": float(np.quantile(errors, 0.95)),
        "more than 1 m off %": 100 * float((errors > 1).mean()),
    }


def mapping(cameras, truth, ratios, placed, scale, rate):
    """Layer 3: exact feet through each camera's fit, then the detected boxes as the product places them."""
    exact, boxed = defaultdict(list), defaultdict(list)
    for figures in truth.values():
        for one in figures:
            for name, seen in one["cameras"].items():
                if name in cameras and "body" in seen and one["on_plan"]:
                    numbers = cameras[name]["to_map"]
                    fitted = {"fit": "curved" if len(numbers) > 3 else "perspective", "numbers": numbers}
                    x, y = move([np.multiply(seen["feet"], ratios[name])], fitted)[0]
                    exact[name].append(np.hypot(x - one["place"][0], y - one["place"][1]) * scale)
    for one in placed:
        if one["figure"] and one["figure"]["person"]:
            off = np.subtract(one["place"], one["figure"]["place"]) * scale
            boxed[one["camera"]].append(np.linalg.norm(off))
    everything = {
        "exact feet": distances(list(chain(*exact.values()))),
        "boxes": distances(list(chain(*boxed.values()))),
    }
    each = {name: {"exact feet": distances(exact[name]), "boxes": distances(boxed[name])} for name in cameras}
    return everything, each


def joining(dots, placed, truth, scale, rate):
    """Layer 4: which sightings became one dot, and the trails of the dots."""
    by_box = {(one["camera"], one["moment"], tuple(one["box"])): one for one in placed}
    shown, followed, visible = defaultdict(Counter), defaultdict(dict), defaultdict(set)
    n, alike, at_moment = Counter(), Counter(), defaultdict(list)
    for dot in dots:
        dot["moment"] = people.nearest(dot["seconds"] * rate)
        dot["sightings"] = [by_box[name, dot["moment"], tuple(box)] for name, box in dot["boxes"].items()]
        at_moment[dot["moment"]].append(dot)
    for moment, figures in truth.items():
        here = at_moment[moment]
        real = {
            one["who"]
            for one in figures
            if one["on_plan"] and any("body" in seen for seen in one["cameras"].values())
        }
        for who in real:
            visible[who].add(moment)
        spots = np.array([one["place"] for one in figures], float).reshape(-1, 2)
        far = np.array([np.linalg.norm(spots - dot["place"], axis=1) * scale for dot in here])
        far = far.reshape(len(here), len(figures))
        times_shown, trails, same = Counter(), defaultdict(list), defaultdict(list)
        for i, dot in enumerate(here):
            votes = Counter(one["figure"]["who"] for one in dot["sightings"] if one["figure"])
            n["joined dots"] += len(dot["sightings"]) > 1
            n["wrongly joined"] += len(votes) > 1
            for one in dot["sightings"]:
                if one["figure"] and one["figure"]["who"] in real:
                    same[one["figure"]["who"]].append(i)
            who = [one["who"] for one in figures]
            best = max(votes, key=lambda one: (votes[one], -far[i, who.index(one)])) if votes else None
            if best in real:
                times_shown[best] += 1
                trails[best].append(dot["trail"])
                shown[dot["trail"]][best] += 1
            nearest = figures[int(far[i].argmin())] if len(figures) else None
            nobody = nearest is None or far[i].min() > NEAR
            n["dots"] += nobody or nearest["person"]
            n["dots with nobody"] += nobody
        for ones in same.values():
            n["pairs"] += len(ones) * (len(ones) - 1) // 2
            n["pairs in one dot"] += sum(a == b for a, b in combinations(ones, 2))
        n["shown"] += len(times_shown)
        n["shown twice"] += sum(times > 1 for times in times_shown.values())
        for who, numbers in trails.items():
            before = followed[who][max(followed[who])] if followed[who] else None
            followed[who][moment] = before if before in numbers else numbers[0]
        # Somebody is found by a dot in the right place that shows a box of that person, not by a dot of somebody near.
        for j, one in enumerate(figures):
            if one["who"] in real and any(seen.get("full_view") for seen in one["cameras"].values()):
                n["in full view"] += 1
                n["found"] += any(far[i, j] <= NEAR for i in same[one["who"]])
        pairs = one_to_one(1 - far / 1000, 1 - NEAR / 1000)
        for i, dot in enumerate(here):
            if i in pairs and figures[pairs[i]]["who"] not in real:
                continue  # a robot, or somebody whom no camera really sees
            n["dots counted"] += 1
            for j in np.flatnonzero(far[i] <= NEAR):
                if figures[j]["who"] in real:
                    alike[figures[j]["who"], dot["trail"]] += 1
    # A trail belongs to the one it shows the longest.
    time, own = (sum(how(n.values()) for n in shown.values()) for how in (sum, max))
    changes, _ = broken({who: at for who, at in followed.items() if at}, visible, rate)
    return {
        "same person joined %": 100 * n["pairs in one dot"] / max(n["pairs"], 1),
        "dots joining two people %": 100 * n["wrongly joined"] / max(n["joined dots"], 1),
        "people shown twice %": 100 * n["shown twice"] / max(n["shown"], 1),
        "people found %": 100 * n["found"] / max(n["in full view"], 1),
        "dots with nobody %": 100 * n["dots with nobody"] / max(n["dots"], 1),
        "changes per person per minute": len(changes) / max(n["shown"] / rate / 60, 1e-9),
        "trail time on somebody else %": 100 * (time - own) / max(time, 1),
        "IDF1 %": idf1(alike, sum(map(len, visible.values())), n["dots counted"]),
    }


def exact_boxes(truth, rate):
    """Return the lines of boxes.csv that a perfect detector writes: the whole body of everybody a camera sees."""
    return [
        [name, round(moment / rate, 3), *seen["body"], 1]
        for moment, figures in truth.items()
        for one in figures
        for name, seen in one["cameras"].items()
        if "body" in seen
    ]


def true_tracks(truth, ratios, rate):
    """Return what place_boxes() would if each camera followed everybody rightly and placed them exactly."""
    placed, numbers, last = [], Counter(), {}
    for moment, figures in truth.items():
        for one in figures:
            for name, seen in one["cameras"].items():
                if "body" not in seen or not one["on_plan"] or name not in ratios:
                    continue
                key = name, one["who"]
                if moment - last.get(key, -np.inf) > HALF_SECOND * rate:
                    numbers[key] += 1  # somebody who was out of view has a new track
                last[key] = moment
                box = (np.array(seen["body"]) * np.tile(ratios[name], 2)).tolist()
                track = name, f"{one['who']} {numbers[key]}"
                placed.append(
                    {
                        "camera": name,
                        "seconds": moment / rate,
                        "track": track,
                        "box": box,
                        "place": one["place"],
                        "figure": one,
                    }
                )
    return placed


def run(folder, truth, scale, rate):
    """Run the product on a folder. Return its cameras, tracks, placed boxes and dots, with the figure on each."""
    screen = Screen(folder)
    cameras = matched_cameras(screen)
    ratios, tracks, placed = {}, {}, []
    follow = people.follow
    for name, camera in cameras.items():
        video = people.video_of(screen, name)
        ratios[name] = np.divide(camera["size"], people.video_size(video)) if video else np.ones(2)
        calls = []

        def followed(seconds, boxes, colours=None, calls=calls):
            calls.append((seconds, boxes, follow(seconds, boxes, colours)))
            return calls[-1][2]

        judge = mock.patch.object(people, "often_seen", wraps=people.often_seen)
        with mock.patch.object(people, "follow", followed), judge as judged:
            ones = people.place_boxes(screen, {name: camera}, scale)
        # The first call makes the tracks. The second is for boxes cut short.
        seconds, boxes, numbers = calls[0] if calls else ([], [], [])
        if calls:
            kept = people.often_seen(*judged.call_args.args)
            seconds, boxes, numbers = seconds[kept], boxes[kept], numbers[kept]
        tracks[name] = []
        figure_of = {}
        for now in np.unique(seconds):
            here = np.flatnonzero(seconds == now)
            moment = people.nearest(now * rate)
            large = boxes[here] / np.tile(ratios[name], 2)
            for i, box, one in zip(here, large, name_boxes(large, name, truth[moment]), strict=True):
                tracks[name].append((moment, box, int(numbers[i])))
                figure_of[now, tuple(boxes[i])] = one
        for one in ones:
            one["moment"] = people.nearest(one["seconds"] * rate)
            one["figure"] = figure_of[one["seconds"], tuple(one["box"])]
        placed += ones
    placed.sort(key=lambda one: one["seconds"])
    with mock.patch.object(people, "place_boxes", return_value=placed):
        dots = people.find_people(screen, cameras, scale, rate)
    return screen, cameras, ratios, tracks, placed, dots


def measure(folder, scale, rate, truth, matrices):
    """Return the figures of the four layers for the boxes in a folder."""
    lines, time_of = defaultdict(list), {}
    for line in people.read_lines(folder / "boxes.csv"):
        camera, seconds = line["camera"], float(line["seconds"])
        moment = people.nearest(seconds * rate)
        first = time_of.setdefault((camera, moment), seconds)
        if seconds != first:
            raise SystemExit(
                f"{camera} has pictures at {first} and {seconds} seconds, which are one moment at --rate {rate}: "
                "give the rate of the boxes, or a boxes.csv with fewer pictures."
            )
        if line["left"]:  # else a picture with nobody
            lines[camera, moment].append([float(line[side]) for side in (*people.SIDES, "score")])
    if missing := sorted(set(matched_cameras(Screen(folder))) - set(matrices)):
        raise SystemExit(f"true_cameras.json has no {', '.join(missing)}: no camera may be left out.")
    screen, cameras, ratios, tracks, placed, dots = run(folder, truth, scale, rate)
    everywhere, per_camera = mapping(cameras, truth, ratios, placed, scale, rate)
    found = {
        "detection": detection(lines, truth, matrices, scale),
        "tracking": tracking(tracks, truth, rate),
        "mapping": everywhere,
        "mapping per camera": per_camera,
        "joining": joining(dots, placed, truth, scale, rate),
    }
    return found, (screen, cameras, ratios)


def join_true_tracks(setting, truth, scale, rate):
    screen, cameras, ratios = setting
    placed = true_tracks(truth, ratios, rate)
    for one in placed:
        one["moment"] = people.nearest(one["seconds"] * rate)
    with mock.patch.object(people, "place_boxes", return_value=placed):
        dots = people.find_people(screen, cameras, scale, rate)
    return joining(dots, placed, truth, scale, rate)


def four_layers(folder, scale, rate=6, exact=True):
    """Return the figures for the folder's own boxes, and for exact boxes and true tracks."""
    folder = Path(folder).resolve()
    every = json.loads((folder / "truth.json").read_text())
    matrices = json.loads((folder / "true_cameras.json").read_text())
    for figure in chain(*(figures for _, figures in every)):
        for seen in figure["cameras"].values():
            if not figure["person"]:
                seen.pop("body", None)
    truth = {
        people.nearest(seconds * rate): figures
        for seconds, figures in every
        if abs(seconds * rate - people.nearest(seconds * rate)) < 0.02
    }
    with contextlib.redirect_stdout(io.StringIO()):
        found, setting = measure(folder, scale, rate, truth, matrices)
        figures = {"your boxes": found}
        if exact:
            with tempfile.TemporaryDirectory() as copy:
                for path in folder.iterdir():
                    if path.name != "boxes.csv":
                        (Path(copy) / path.name).symlink_to(path)
                with open(Path(copy) / "boxes.csv", "w", newline="") as file:
                    head = ["camera", "seconds", *people.SIDES, "score"]
                    csv.writer(file).writerows([head, *exact_boxes(truth, rate)])
                figures["exact boxes"] = measure(Path(copy), scale, rate, truth, matrices)[0]
            figures["true tracks"] = {"joining": join_true_tracks(setting, truth, scale, rate)}
    return figures


def middle_and_worst(cameras):
    """Return the median camera and the worst one for each figure of a layer that is measured per camera."""
    good = (
        "visible time with a track %",
        "IDF1 %",
        "IDF1 of faultless tracks %",
        "followed without a break, s",
    )
    rows = {}
    for name in next(iter(cameras.values())):
        values = [one[name] for one in cameras.values()]
        worst = min(values) if name in good else max(values)
        rows[name] = f"{np.median(values):.1f} ({worst:.1f})"
    return rows


def table(figures):
    """Return the lines of the table, a column for each kind of boxes."""
    lines = []
    for layer in ("detection", "tracking", "mapping", "joining"):
        columns = []
        for kind in figures.values():
            rows = kind.get(layer, {})
            if layer == "tracking" and rows:
                rows = middle_and_worst(rows)
            if layer == "mapping" and rows:
                rows = {
                    f"{name}: {key}" if isinstance(value, dict) else name: number
                    for name, value in rows.items()
                    for key, number in (value.items() if isinstance(value, dict) else [("", value)])
                }
            columns.append(rows)
        lines.append(f"\n{layer}{', median camera (worst)' if layer == 'tracking' else ''}")
        for name in next(filter(None, columns)):
            cells = [rows.get(name, "") for rows in columns]
            shown = [
                f"{one:.2f}"
                if isinstance(one, float)
                else " to ".join(f"{end:.2f}" for end in one)
                if isinstance(one, list)
                else str(one)
                for one in cells
            ]
            lines.append(f"  {name:44}" + "".join(f"{one:>16}" for one in shown))
    return [" " * 46 + "".join(f"{kind:>16}" for kind in figures), *lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scale", type=float, required=True, help="metres per pixel of the plan")
    parser.add_argument("--rate", type=int, default=6, help="moments per second")
    parser.add_argument("--save", type=Path, help="write all figures here, per camera too")
    given = parser.parse_args()
    figures = four_layers(given.folder, given.scale, given.rate)
    print("\n".join(table(figures)))
    if given.save:
        given.save.write_text(json.dumps(figures, indent=1))


if __name__ == "__main__":
    main()
