"""People found in the videos of several cameras, as places on one floor map."""

import csv
import math
from collections import Counter
from itertools import combinations, count, groupby, pairwise, permutations, product

import cv2
import numpy as np

from camera_floor_map.fit import fit_meeting_point, footprints, move
from camera_floor_map.tracks import closest_first, cut_short, follow, often_seen, shared

SIDES = ("left", "top", "right", "bottom")
SAME_PERSON = 0.5  # part of the area of two boxes that they share
STANDING = 0.8  # a box shorter than this part of a standing person has hidden feet
FEWEST_SPOTS = 20  # different spots of a picture where people were found, to learn how tall they look
WALK = 1.4  # metres per second
FLOOR_ERROR = 0.3  # metres, for one dot
NEAR = 0.75  # metres between the places that two cameras give one person
STILL_NEAR = 1.5  # metres, for two tracks that were one person the moment before
AROUND = 1  # second before and after a moment, over which two tracks are compared
HALF_A_BODY = 0.12  # metres from the nearest toe, where a box ends, to the middle of a person
LONGEST_GAP = 0.5  # seconds a trail waits for a person whom no camera shows


def read_lines(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def read_starts(folder):
    """Return the time of one shared moment in each camera's video, from starts.csv. Empty without the file."""
    path = folder / "starts.csv"
    return {line["camera"]: float(line["seconds"]) for line in read_lines(path)} if path.exists() else {}


def later_start(starts, name):
    """Return how many seconds after the first video this camera's video began."""
    if starts and name not in starts:
        raise ValueError(f"starts.csv has no line for {name}")
    return max(starts.values()) - starts[name] if starts else 0


def video_size(path):
    video = cv2.VideoCapture(str(path))
    return [video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)]


def video_of(screen, name):
    """Return the video of a camera, <camera>.mp4 next to its picture, or None without one."""
    picture = screen.pictures[name]
    video = picture.with_name(f"{name}.mp4")
    if not video.exists():
        return None
    if picture.stem != name:
        raise ValueError(f"{name} is matched on its corrected picture, and {video} is not corrected")
    return video


def count_colours(picture, box):
    """Return how much of each colour the upper and the lower body in a box have: 48 colours and 4 greys for each.

    The picture is in hue, strength and light. The edges of the box are left out, as they show what is behind the
    person. All parts together add up to 1.
    """
    left, top, right, bottom = box
    first, last = (int(max(left + part * (right - left), 0)) for part in (0.2, 0.8))
    rows = [int(max(top + part * (bottom - top), 0)) for part in (0.15, 0.5, 0.9)]
    halves = []
    for start, stop in pairwise(rows):
        hue, strength, light = picture[start:stop, first:last].reshape(-1, 3).T
        shades = np.where((strength > 40) & (light > 40), hue // 15 * 4 + strength // 64, 48 + light // 64)
        halves.append(np.bincount(shades, minlength=52) / max(len(shades), 1) / 2)
    return np.concatenate(halves)


def read_colours(video, seconds, boxes):
    """Return the colours of each box, from the picture of the video closest to its time. They are never saved.

    A box from after the end of the video has them from the last picture looked at. None if there is no such picture.
    """
    film = cv2.VideoCapture(str(video))
    more = film.grab()
    if not more:
        raise ValueError(f"{video} cannot be read as a video")
    half = 0.5 / film.get(cv2.CAP_PROP_FPS)  # between two pictures
    colours, picture = np.empty((len(boxes), 104)), None
    for now in np.unique(seconds):
        while more and film.get(cv2.CAP_PROP_POS_MSEC) / 1000 < now - half:
            more = film.grab()
        if more:
            picture = cv2.cvtColor(film.retrieve()[1], cv2.COLOR_BGR2HSV)
        if picture is None:
            return None
        for i in np.flatnonzero(seconds == now):
            colours[i] = count_colours(picture, boxes[i])
    film.release()
    return colours


def without_doubles(lines):
    """Leave out a box that shares more than SAME_PERSON with a surer box of the same picture."""
    kept = {}
    for line in sorted(lines, key=lambda line: -float(line["score"])):
        box = np.array([float(line[side]) for side in SIDES])
        others = kept.setdefault(line["seconds"], [])
        if all(shared(box, other) <= SAME_PERSON for other, _ in others):
            others.append((box, line))
    return [line for ones in kept.values() for _, line in ones]


def hidden_feet(boxes, places, camera):
    """Say which boxes are too short for a standing person at their place, as when a shelf hides the feet.

    How tall a person looks at each place is learned from the camera's own boxes. People who sit or crouch, and small
    children, may be too short as well. No box is too short when there are too few spots with boxes to learn from, or
    when the camera's fit is curved. A camera no higher than people's heads finds next to no hidden feet: there the box
    of somebody with hidden feet is as tall as that of a whole person farther away.
    """
    boxes = np.asarray(boxes)
    top, bottom, tall = boxes[:, 1], boxes[:, 3], boxes[:, 3] - boxes[:, 1]
    width, height = camera["size"]
    whole = top > height * 0.01  # a head above the picture says nothing
    spots = {}
    for i in np.flatnonzero(whole):
        middle = (boxes[i, 0] + boxes[i, 2]) / 2
        spots.setdefault((middle * 20 // width, bottom[i] * 20 // width), []).append(i)
    if len(camera["to_camera"]) > 3 or len(spots) < FEWEST_SPOTS:
        return np.zeros(len(boxes), bool)
    # One box per spot, of middle height, so that somebody who stays in one place does not outweigh the others.
    learn = [sorted(ones, key=lambda i: tall[i])[len(ones) // 2] for ones in spots.values()]

    # The floor under the feet is at row y / depth of the picture. The head of a standing person is at row
    # (y + a) / (depth + b), with the same a and b everywhere: a - top * b = top * depth - y.
    _, y, depth = np.array(camera["to_camera"]) @ np.column_stack([places, np.ones(len(places))]).T
    sides = np.column_stack([np.ones(len(top)), -top])[learn]
    known = (top * depth - y)[learn]
    size = (tall * depth)[learn]
    weight = 1 / size
    # A light pull of b towards 0, its value for a level camera, keeps it sensible where little floor is in view.
    pull = [0, 0.3 * np.sqrt(len(learn)) / np.median(depth)]
    for _ in range(50):  # ever less weight for a box that is far off, so that hidden feet do not count
        rows = np.vstack([sides * weight[:, None], pull])
        a_b = np.linalg.lstsq(rows, np.append(known * weight, 0), rcond=None)[0]
        weight = 1 / size / np.sqrt(np.abs(sides @ a_b - known) / size + 1e-3)
    head = (y + a_b[0]) / (depth + a_b[1])
    return whole & (tall < STANDING * (bottom - head))


def place_boxes(screen, cameras, scale):
    """Return the place on the map of each person in boxes.csv: camera, seconds, track, box and place, in time order.

    The cameras are what matched_cameras() returns. The boxes are in pixels of the camera's video, <camera>.mp4, and are
    returned in pixels of its picture. Without a video they are in pixels of the picture already. All seconds are given in the time of the video that started first.
    A track with too few boxes is no person, as often_seen() says.
    A box is left out when its feet are not on floor that the camera sees, or when the picture's lower edge cuts it off.
    So is a box too short for a standing person, or much shorter than the others of its track: its feet are likely
    hidden, and its place would be too far away. This can also leave out people who sit or crouch, and small children.
    How many are left out for it is printed per camera.
    The scale is metres per map pixel. The place is under the middle of the person, if the camera has a perspective fit
    that tells how people lean, and else under the middle of the box.
    """
    lines = read_lines(screen.folder / "boxes.csv")
    starts = read_starts(screen.folder)
    strangers = {line["camera"] for line in lines} - screen.pictures.keys()
    if strangers:
        raise ValueError(f"boxes.csv names a camera without a picture: {', '.join(sorted(strangers))}")
    placed = []
    for name, camera in cameras.items():
        own = [line for line in lines if line["camera"] == name]
        found = without_doubles([line for line in own if line["left"]])  # the others are pictures with nobody
        if not found:
            continue
        later = later_start(starts, name)
        boxes = np.array([[float(line[side]) for side in SIDES] for line in found])
        seconds = np.array([float(line["seconds"]) for line in found])
        video, colours = video_of(screen, name), None
        if video:
            colours = read_colours(video, seconds, boxes)
            boxes *= np.tile(np.divide(camera["size"], video_size(video)), 2)
        seconds += later
        pictures = np.unique([float(line["seconds"]) for line in own]) + later
        tracks = follow(seconds, boxes, colours)
        kind = "curved" if len(camera["to_map"]) > 3 else "perspective"
        fitted = {"fit": kind, "numbers": camera["to_map"]}
        places = footprints(boxes, "bottom", fitted)
        outline = np.array(camera["sees"], np.float32)
        on_floor = np.array(
            [
                box[3] < camera["size"][1] * 0.99 and cv2.pointPolygonTest(outline, place, False) >= 0
                for box, place in zip(boxes, places, strict=True)
            ]
        )
        # A person who walks under a camera with a curved fit gets shorter fast, with the feet in view.
        # Tracks without colours, as somebody who is partly hidden shows other colours and may start a new track.
        short = cut_short(seconds, boxes, follow(seconds, boxes)) & (kind == "perspective")
        hidden = short[on_floor]
        hidden[~hidden] = hidden_feet(boxes[on_floor & ~short], places[on_floor & ~short], camera)
        if hidden.any():
            print(f"{name}: left out {hidden.sum()} of {len(hidden)} boxes, too short to show the feet")
        if kind == "perspective":
            meeting = fit_meeting_point(camera["to_camera"], camera["size"])
            if meeting is None:
                print(
                    f"{name}: its fit does not tell how people lean, more pairs all over the floor may help"
                )
            else:
                places = under_the_person(boxes, fitted, meeting, HALF_A_BODY / scale)
        # Only now, as the boxes left out here helped to learn how tall people look.
        on_floor[on_floor] = ~hidden
        for i in np.flatnonzero(on_floor & often_seen(seconds, tracks, pictures)):
            one = {"camera": name, "seconds": float(seconds[i]), "track": (name, int(tracks[i]))}
            placed.append(one | {"box": boxes[i].tolist(), "place": places[i].tolist()})
    return sorted(placed, key=lambda one: one["seconds"])


def under_the_person(boxes, fitted, meeting_point, half_a_body):
    """Return the places of people: their feet as they lean in the picture, then half a body away from the camera."""
    places = footprints(boxes, "bottom", fitted, meeting_point)
    away = places - move([meeting_point], fitted)  # from the floor right under the camera
    far = np.linalg.norm(away, axis=1, keepdims=True)
    return places + away * half_a_body / np.maximum(far, half_a_body)


def join(distances, cameras):
    """Return lists of indexes, one list per person: the closest are joined first, never two of one camera."""
    people = [[i] for i in range(len(cameras))]
    for i, j in closest_first(distances, NEAR):
        one, other = people[i], people[j]
        if not {cameras[k] for k in one} & {cameras[k] for k in other}:
            one += other
            for k in other:
                people[k] = one
    return [one for i, one in enumerate(people) if one[0] == i]


def between(paths, around):
    """Return how far each two paths are from each other: the middle one of their distances at these moments.

    A path is the place of a track at each moment, {moment: place}. Only the moments of both tracks count.
    """
    nowhere = (np.nan, np.nan)
    places = np.array([[path.get(moment, nowhere) for moment in around] for path in paths])
    return np.nanmedian(np.linalg.norm(places[:, None] - places, axis=3), axis=2)


def nearest(number):
    # a half always goes up, also when it is a little short, as times in whole milliseconds are; round() would leave
    # moments empty
    return math.floor(number + 0.5 + 0.01)


def in_step(placed, rate):
    """Return what the cameras show at each moment, moments being 1 / rate seconds apart: {moment: [sighting]}.

    A camera with several pictures around one moment gives the picture closest to it.
    """

    pictures = {}
    for one in placed:
        pictures.setdefault((one["camera"], one["seconds"]), []).append(one)
    closest = {}
    for camera, seconds in sorted(pictures, key=lambda key: -abs(key[1] * rate - nearest(key[1] * rate))):
        closest[nearest(seconds * rate), camera] = pictures[camera, seconds]
    moments = {}
    for moment, camera in sorted(closest):
        moments.setdefault(moment, []).extend(closest[moment, camera])
    return moments


def find_people(screen, cameras, scale, rate=6):
    """Return one dot per person per moment: seconds, place on the map, trail number and its box in each camera.

    The scale is metres per map pixel. Tracks of different cameras are one person while they stay close to each other for
    a second before and after. A trail goes on with the tracks that had it, or else to the closest dot that a person can
    have walked to since it was last seen. It is not recognition: after a longer gap, or when two people pass each other
    closely, the number may go to somebody else.
    """
    wait = max(LONGEST_GAP, 1 / rate)
    around = round(AROUND * rate)
    seen = in_step(place_boxes(screen, cameras, scale), rate)
    paths = {}
    for moment, ones in seen.items():
        for one in ones:
            paths.setdefault(one["track"], {})[moment] = np.multiply(one["place"], scale)
    people = []
    numbers = count(1)
    ends = {}  # the last dot of each trail
    had = {}  # the last trail of each track
    joined = set()  # the pairs of tracks that were one person when both were seen last
    for moment, ones in seen.items():
        seconds = moment / rate
        dots = []
        places = np.array([one["place"] for one in ones])
        tracks = [one["track"] for one in ones]
        distances = between([paths[track] for track in tracks], range(moment - around, moment + around + 1))
        before = np.array([[(one, other) in joined for other in tracks] for one in tracks])
        groups = join(
            np.where(before, distances * NEAR / STILL_NEAR, distances), [one["camera"] for one in ones]
        )
        joined -= set(product(tracks, tracks))
        for members in groups:
            joined |= set(permutations([tracks[i] for i in members], 2))
            boxes = {ones[i]["camera"]: ones[i]["box"] for i in sorted(members)}
            place = places[members].mean(axis=0).tolist()
            dots.append({"seconds": seconds, "place": place, "trail": None, "boxes": boxes})
        taken = set()
        votes = Counter(
            (n, had[tracks[i]]) for n, group in enumerate(groups) for i in group if tracks[i] in had
        )
        # The most votes first, and with as many the dot that is closest to the trail's last place.
        for n, trail in sorted(
            votes, key=lambda vote: (-votes[vote], math.dist(dots[vote[0]]["place"], ends[vote[1]]["place"]))
        ):
            if dots[n]["trail"] is None and trail not in taken:
                dots[n]["trail"] = trail
                taken.add(trail)
        waiting = {trail: dot for trail, dot in ends.items() if seconds - dot["seconds"] < wait + 1e-6}
        if waiting:
            last = np.array([dot["place"] for dot in waiting.values()])
            waited = seconds - np.array([dot["seconds"] for dot in waiting.values()])
            now = np.array([dot["place"] for dot in dots])
            distances = np.linalg.norm(now[:, None] - last, axis=2)
            trails = list(waiting)
            for i, j in closest_first(distances * scale, WALK * waited + 2 * FLOOR_ERROR):
                if dots[i]["trail"] is None and trails[j] not in taken:
                    dots[i]["trail"] = trails[j]
                    taken.add(trails[j])
        for dot, group in zip(dots, groups, strict=True):
            if dot["trail"] is None:
                dot["trail"] = next(numbers)
            ends[dot["trail"]] = dot
            had |= {tracks[i]: dot["trail"] for i in group}
            people.append(dot)
    return people


def beside_themselves(people, scale):
    """Return how many dots have another dot 0.75 to 2 m away without a camera that has a box for both.

    Two people who walk together are mostly boxed by one camera. One person shown twice, because a video is out of
    step, never is.
    """
    twice = set()
    for _, dots in groupby(people, key=lambda dot: dot["seconds"]):
        for one, other in combinations(dots, 2):
            apart = math.dist(one["place"], other["place"]) * scale
            if 0.75 < apart < 2 and not one["boxes"].keys() & other["boxes"].keys():
                twice |= {id(one), id(other)}
    return len(twice)


def moments(people, cameras, rate):
    """Return the people the way the page takes them: a list per moment, with boxes by the number of the camera."""
    numbers = {name: i for i, name in enumerate(cameras)}
    shown = [[] for _ in range(round(people[-1]["seconds"] * rate) + 1)] if people else [[]]
    for dot in people:
        boxes = {numbers[name]: [round(edge) for edge in box] for name, box in dot["boxes"].items()}
        place = [round(v, 1) for v in dot["place"]]
        shown[round(dot["seconds"] * rate)].append({"place": place, "trail": dot["trail"], "boxes": boxes})
    return {"rate": rate, "moments": shown}


def write_people(path, people, scale):
    """Write one line per dot per moment, with its place in map pixels and in metres."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seconds", "x_plan", "y_plan", "x_m", "y_m", "trail", "cameras"])
        for dot in people:
            x, y = dot["place"]
            numbers = [round(dot["seconds"], 3), *(round(v, 1) for v in (x, y))]
            metres = [round(v * scale, 2) for v in (x, y)]
            writer.writerow([*numbers, *metres, dot["trail"], ";".join(dot["boxes"])])
