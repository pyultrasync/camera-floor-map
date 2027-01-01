"""From boxes in the pictures to places on the plan."""

import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest
from invented import (
    CAMERAS,
    HEIGHT,
    METRE,
    PEOPLE,
    WIDTH,
    box_around,
    camera_matrix,
    person,
    seen,
    write_matched_shop,
)

from camera_floor_map import screen
from camera_floor_map.cameras import matched_cameras
from camera_floor_map.fit import fit_perspective, footprints, read_clicks
from camera_floor_map.people import (
    beside_themselves,
    between,
    count_colours,
    find_people,
    hidden_feet,
    in_step,
    join,
    place_boxes,
    under_the_person,
    write_people,
)
from camera_floor_map.screen import Screen

EXAMPLE = Path(screen.__file__).with_name("example_cameras")
PLAN_METRE = 27.8  # pixels of the example's plan
SCALE = 1 / METRE  # of the invented shop
RED, BLUE = (0, 0, 255), (255, 0, 0)
# true_places.csv holds where the scene's people and human-shaped robots stand. SOURCES.txt credits the scene.


def write_boxes(folder, lines):
    head = ["camera", "seconds", "left", "top", "right", "bottom", "score"]
    with open(folder / "boxes.csv", "w", newline="") as file:
        csv.writer(file).writerows([head, *lines])


def matched(folder):
    return Screen(folder), matched_cameras(Screen(folder))


def drawn_boxes():
    return [box_around(np.vstack(person("door", *one))) for one in PEOPLE]


@pytest.fixture
def shop(tmp_path):
    write_matched_shop(tmp_path / "shop")
    return tmp_path / "shop"


def test_what_a_real_detector_found_lands_near_the_true_places():
    true = defaultdict(list)
    for line in csv.DictReader(Path(__file__).with_name("true_places.csv").read_text().splitlines()):
        true[float(line["seconds"])].append((float(line["x"]), float(line["y"])))
    placed = place_boxes(*matched(EXAMPLE), 1 / PLAN_METRE)
    away = [np.linalg.norm(np.subtract(true[one["seconds"]], one["place"]), axis=1).min() for one in placed]
    assert len(placed) > 2500 and {one["camera"] for one in placed} == {f"camera-{i}" for i in range(1, 7)}
    assert np.median(away) < 0.2 * PLAN_METRE
    assert np.percentile(away, 95) < PLAN_METRE


def test_boxes_are_in_pixels_of_the_video_and_come_back_in_pixels_of_the_picture(shop):
    write_boxes(shop, [["door", 0, *box, 1] for box in drawn_boxes()])
    placed = place_boxes(*matched(shop), SCALE)
    for one, (x, y, _) in zip(placed, PEOPLE, strict=True):
        assert np.linalg.norm(np.array(one["place"]) / METRE - (x, y)) < 0.2

    small = WIDTH // 2, HEIGHT // 4
    video = cv2.VideoWriter(str(shop / "door.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, small)
    video.write(np.zeros((small[1], small[0], 3), np.uint8))
    video.release()
    write_boxes(shop, [["door", 0, *np.divide(box, (2, 4, 2, 4)), 1] for box in drawn_boxes()])
    for one, same in zip(place_boxes(*matched(shop), SCALE), placed, strict=True):
        assert np.allclose(one["box"], same["box"]) and np.allclose(one["place"], same["place"])


def test_a_shared_moment_puts_the_videos_in_step(shop):
    box = drawn_boxes()[1]
    write_boxes(shop, [["door", 12, *box, 1], ["till", 5, *box, 1], ["till", 4, *box, 1]])

    def order():
        return [(one["camera"], one["seconds"]) for one in place_boxes(*matched(shop), SCALE)]

    assert order() == [("till", 4), ("till", 5), ("door", 12)]
    (shop / "starts.csv").write_text("camera,seconds\ndoor,10\ntill,2.5\n")  # the till's video began later
    assert order() == [("till", 11.5), ("door", 12), ("till", 12.5)]
    (shop / "starts.csv").write_text("camera,seconds\ndoor,10\n")
    with pytest.raises(ValueError, match="till"):
        order()


def test_only_feet_on_floor_the_camera_sees_have_a_place(shop):
    # The spots clicked for the ceiling camera, which has a curved fit, start a metre from the walls.
    clicks = read_clicks(shop / "plan_ceiling_matched_points.csv")
    x, y = clicks["camera"][clicks["map"].index([150, 350])]
    beside = clicks["camera"][clicks["map"].index([50, 350])][0] - 6
    feet = [("ceiling", x, y), ("ceiling", beside, y), ("door", 640, 4), ("till", 640, HEIGHT - 1)]
    write_boxes(shop, [[name, 0, x - 20, y - 60, x + 20, y, 1] for name, x, y in feet])
    (one,) = place_boxes(*matched(shop), SCALE)
    assert one["camera"] == "ceiling" and np.linalg.norm(np.subtract(one["place"], (150, 350))) < 0.4 * METRE


def place_a_crowd(shop, to_camera=None):
    """Place people all over the floor of the door camera. Return their true places, those found and the bottoms of their boxes.

    The camera's fit is exact, or the one given.
    """
    exact = camera_matrix("door")[:, [0, 1, 3]]
    to_camera = exact if to_camera is None else to_camera
    camera = {
        "size": [WIDTH, HEIGHT],
        "to_camera": to_camera.tolist(),
        "to_map": np.linalg.inv(to_camera).tolist(),
    }
    camera["sees"] = [[0, 0], [20 * METRE, 0], [20 * METRE, 14 * METRE], [0, 14 * METRE]]
    spots = [(x, y) for x in np.arange(1, 20, 1.1) for y in np.arange(1, 14, 1.1)]
    in_view = {}
    for spot in spots:
        box = np.array(box_around(np.vstack(person("door", *spot, 1.7))))
        depth = exact[2] @ [*np.multiply(spot, METRE), 1]
        if depth > 0 and (box[:2] > 0).all() and box[2] < WIDTH and box[3] < HEIGHT * 0.98:
            in_view[10 * len(in_view)] = spot, box  # one picture each, so that nobody hides behind another
    write_boxes(shop, [["door", seconds, *box, 1] for seconds, (_, box) in in_view.items()])
    placed = place_boxes(Screen(shop), {"door": camera}, SCALE)
    true = np.array([in_view[one["seconds"]][0] for one in placed])
    fitted = {"fit": "perspective", "numbers": camera["to_map"]}
    bottoms = footprints([one["box"] for one in placed], "bottom", fitted) * SCALE
    return true, np.array([one["place"] for one in placed]) * SCALE, bottoms


# Where the camera hangs, 6 m up, the floor spot it looks at, and its focal length
VIEWS = {
    "people lean left and right": ((0, 14), (8, 8), 620),
    "almost level": ((0, 14), (85, -45), 620),
    "straight down": ((10, 7), (10, 6.999), 400),
}


@pytest.mark.parametrize("view", VIEWS)
def test_people_are_placed_under_themselves_and_not_under_their_box(shop, monkeypatch, view):
    monkeypatch.setitem(CAMERAS, "door", VIEWS[view])
    true, places, bottoms = place_a_crowd(shop)
    away = np.linalg.norm(places - true, axis=1)
    assert len(true) > 40
    assert np.median(away) < 0.15 and away.max() < 0.25
    assert np.median(away) < 0.6 * np.median(np.linalg.norm(bottoms - true, axis=1))


def test_somebody_right_under_the_camera_stays_there():
    places = under_the_person(
        [[90, 90, 110, 110]], {"fit": "perspective", "numbers": np.eye(3)}, [100, 100], 5
    )
    assert places.tolist() == [[100, 100]]


def test_a_rough_fit_leaves_people_under_their_box(shop, capsys):
    # Eight clicks in one corner of the picture, each a few pixels off
    spots = np.array([(5, 9), (6, 9), (5, 10), (6, 10), (7, 9), (7, 10), (5, 8), (6, 8)]) * METRE
    pixels = seen("door", np.column_stack([spots, np.zeros(8)])) + np.random.default_rng(1).normal(
        0, 5, (8, 2)
    )
    to_camera = np.array(fit_perspective(spots, pixels)["numbers"])
    _, places, bottoms = place_a_crowd(shop, to_camera)
    assert len(places) and np.allclose(places, bottoms)
    assert "door: its fit does not tell how people lean" in capsys.readouterr().out


def test_a_curved_fit_leaves_people_under_their_box(shop, capsys):
    camera = matched_cameras(Screen(shop))["ceiling"]
    box = [300, 200, 340, 290]
    write_boxes(shop, [["ceiling", 0, *box, 1]])
    (one,) = place_boxes(*matched(shop), SCALE)
    assert np.allclose(
        one["place"], footprints(box, "bottom", {"fit": "curved", "numbers": camera["to_map"]})
    )
    assert "lean" not in capsys.readouterr().out


def crowd(shop):
    """Return boxes of standing people all over the door camera's floor, and which have feet behind a counter."""
    rng = np.random.default_rng(3)
    spots = [(x, y) for x in np.arange(3, 17, 1.3) for y in np.arange(1, 10, 1.3)]
    boxes = np.array([box_around(np.vstack(person("door", *spot, rng.uniform(1.55, 1.9)))) for spot in spots])
    behind = rng.random(len(boxes)) < 0.4
    boxes[behind, 3] -= 0.45 * (boxes[behind, 3] - boxes[behind, 1])
    camera = matched_cameras(Screen(shop))["door"]
    places = footprints(boxes, "bottom", {"fit": "perspective", "numbers": camera["to_map"]})
    outline = np.array(camera["sees"], np.float32)
    seen = [cv2.pointPolygonTest(outline, place, False) > 0 for place in places] & (
        boxes[:, 1] > 0.02 * HEIGHT
    )
    return boxes[seen], places[seen], behind[seen], camera


def test_a_box_too_short_for_a_standing_person_is_left_out_and_counted(shop, capsys):
    boxes, _, behind, _ = crowd(shop)
    assert len(boxes) > 40 and behind.sum() > 10
    write_boxes(shop, [["door", i, *box, 1] for i, box in enumerate(boxes)])
    placed = place_boxes(*matched(shop), SCALE)
    assert {one["seconds"] for one in placed} == set(np.flatnonzero(~behind))
    assert capsys.readouterr().out.endswith(
        f"door: left out {behind.sum()} of {len(boxes)} boxes, too short to show the feet\n"
    )


def test_no_box_is_left_out_as_too_short_when_there_is_little_to_learn_from(shop, capsys):
    boxes, _, behind, _ = crowd(shop)
    few = np.r_[np.flatnonzero(behind)[:5], np.flatnonzero(~behind)[:10]]
    # People who stay where they are, seen in twenty pictures.
    many = [["door", 20 * i + j, *boxes[i], 1] for i in few for j in range(20)]
    write_boxes(shop, many)
    assert len(place_boxes(*matched(shop), SCALE)) == len(many)
    assert "too short" not in capsys.readouterr().out


def test_whole_people_are_kept_by_a_low_camera_that_sees_little_floor():
    # 2.5 m high, tilted down by 10 degrees, with people up to 5 m away. The plan is in metres.
    down, ahead = np.sin(np.radians(10)), np.cos(np.radians(10))
    lens = np.array([[800, 0, WIDTH / 2], [0, 800, HEIGHT / 2], [0, 0, 1]])
    whole_camera = lens @ [[1, 0, 0, 0], [0, -down, -ahead, 2.5 * ahead], [0, ahead, -down, 2.5 * down]]
    floor = whole_camera[:, [0, 1, 3]]
    camera = {"size": [WIDTH, HEIGHT], "to_camera": floor.tolist()}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x, y, tall = rng.uniform(-3, 3, 150), rng.uniform(2, 5, 150), rng.uniform(1.5, 1.95, 150)
        feet = whole_camera @ [x, y - 0.2, np.zeros(150), np.ones(150)]  # the near side of the shoes
        head = whole_camera @ [x, y, tall, np.ones(150)]
        feet, head = feet / feet[2], head / head[2]
        behind = rng.random(150) < 0.45
        bottom = np.where(
            behind, feet[1] - rng.uniform(0.25, 0.65, 150) * (feet[1] - head[1]), feet[1]
        ) + rng.normal(0, 1, 150)
        boxes = np.column_stack([feet[0] - 30, head[1], feet[0] + 30, bottom])
        place = np.linalg.inv(floor) @ [feet[0], bottom, np.ones(150)]
        seen = bottom < 0.99 * HEIGHT
        hidden = hidden_feet(boxes[seen], (place[:2] / place[2]).T[seen], camera)
        assert not hidden[~behind[seen]].any()


def test_feet_are_called_hidden_only_with_a_straight_fit_and_a_head_inside_the_picture(shop):
    boxes, places, behind, camera = crowd(shop)
    assert hidden_feet(boxes, places, camera).tolist() == behind.tolist()
    assert not hidden_feet(boxes, places, camera | {"to_camera": np.zeros((15, 2)).tolist()}).any()

    cut = 200  # rows taken off the top of the picture, so that some people have their feet in it and not their head
    lower = camera | {
        "to_camera": (np.array([[1, 0, 0], [0, 1, -cut], [0, 0, 1]]) @ camera["to_camera"]).tolist()
    }
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - cut, 0, None)
    headless = (boxes[:, 1] == 0) & (boxes[:, 3] > 0)
    assert headless.sum() > 3 and not hidden_feet(boxes, places, lower)[headless].any()


def test_a_box_that_suddenly_ends_above_the_feet_has_no_place(shop, capsys):
    for name, spot, missing in (("door", (7, 9.5), {3}), ("ceiling", (7, 5), set())):
        left, top, right, bottom = box_around(np.vstack(person(name, *spot, 1.7)))
        ends = [bottom - 0.3 * (bottom - top) * (step == 3) for step in range(7)]
        write_boxes(shop, [[name, step / 6, left, top, right, end, 1] for step, end in enumerate(ends)])
        placed = {round(one["seconds"] * 6) for one in place_boxes(*matched(shop), SCALE)}
        assert set(range(7)) - placed == missing  # a curved fit says nothing about height
        assert ("left out 1 of 7 boxes" in capsys.readouterr().out) == bool(missing)


def film(shop, boxes, seconds=9):
    """Write the video of the door, 6 pictures a second: people with a red upper and a blue lower body, or the reverse."""
    video = cv2.VideoWriter(str(shop / "door.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (WIDTH, HEIGHT))
    for step in range(min(len(boxes), int(seconds * 6))):
        picture = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
        for box, colours in zip(boxes[step], ([RED, BLUE], [BLUE, RED]), strict=False):
            left, top, right, bottom = np.round(box).astype(int)
            picture[top : (top + bottom) // 2, left:right] = colours[0]
            picture[(top + bottom) // 2 : bottom, left:right] = colours[1]
        video.write(picture)
    video.release()


@pytest.mark.parametrize("length", [9, 3])  # seconds of video: all of it, or one picture less than the boxes
def test_people_who_meet_and_turn_back_keep_their_tracks_by_the_colours_in_the_video(shop, length):
    apart = np.abs(np.arange(-9, 10)) * 0.2 + 0.2  # metres from the middle, on either side
    boxes = [
        [box_around(np.vstack(person("door", 7 + side * one, 9.5, 1.7))) for side in (-1, 1)] for one in apart
    ]
    write_boxes(shop, [["door", step / 6, *box, 1] for step, two in enumerate(boxes) for box in two])

    def first_and_last():
        """Return the tracks from left to right, in the first picture and in the last."""
        placed = place_boxes(*matched(shop), SCALE)
        return [
            [one["track"][1] for one in sorted(two, key=lambda one: one["place"])]
            for two in (placed[:2], placed[-2:])
        ]

    first, last = first_and_last()
    assert last == first[::-1]  # by motion alone they seem to walk on
    film(shop, boxes, length)
    before = {path: path.read_bytes() for path in shop.rglob("*") if path.is_file()}
    first, last = first_and_last()
    assert last == first
    assert {path: path.read_bytes() for path in shop.rglob("*") if path.is_file()} == before


def test_a_box_that_ends_above_the_feet_has_no_place_when_its_colours_differ_too(shop):
    left, top, right, bottom = box_around(np.vstack(person("door", 7, 9.5, 1.7)))
    ends = [bottom - 0.45 * (bottom - top) * (step in (6, 7)) for step in range(14)]
    write_boxes(shop, [["door", step / 6, left, top, right, end, 1] for step, end in enumerate(ends)])
    # Something grey is in front of the person at that time.
    film(shop, [[] if step in (6, 7) else [(left, top, right, bottom)] for step in range(14)])
    placed = {round(one["seconds"] * 6) for one in place_boxes(*matched(shop), SCALE)}
    assert set(range(14)) - placed == {6, 7}


@pytest.mark.parametrize("hidden", [0.4, 0.6])  # part of the box
def test_a_trail_goes_on_while_the_trousers_are_hidden(shop, hidden):
    left, top, right, bottom = box_around(np.vstack(person("door", 7, 9.5, 1.7)))
    ends = [bottom - hidden * (bottom - top) * (12 < step < 24) for step in range(36)]
    write_boxes(shop, [["door", step / 6, left, top, right, end, 1] for step, end in enumerate(ends)])
    film(shop, [[(left, top, right, bottom)]] * 36)
    assert {one["trail"] for one in find_people(*matched(shop), SCALE)} == {1}


def test_boxes_from_after_the_end_of_the_video_go_on_by_motion_alone(shop):
    box = drawn_boxes()[0]
    film(shop, [[box]] * 6)
    write_boxes(shop, [["door", 5 + step / 6, *box, 1] for step in range(6)])
    assert [one["track"] for one in place_boxes(*matched(shop), SCALE)] == [("door", 1)] * 6


def test_colours_are_counted_for_the_upper_and_the_lower_body_without_the_edges():
    def colours(upper, lower, behind):
        picture = np.full((200, 100, 3), behind, np.uint8)
        picture[:100, 15:85], picture[100:, 15:85] = upper, lower
        return count_colours(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV), (0, 0, 100, 200))

    one = colours(RED, BLUE, 0)
    assert one.sum() == pytest.approx(1)
    assert np.array_equal(one, colours(RED, BLUE, 255))
    assert np.minimum(one, colours(BLUE, RED, 0)).sum() == 0
    assert np.minimum(one, colours(RED, (0, 255, 0), 0)).sum() == pytest.approx(0.5)
    assert np.minimum(colours(RED, 0, 0), colours(RED, 255, 0)).sum() == pytest.approx(0.5)


def test_boxes_that_cannot_be_placed_rightly_are_an_error(shop):
    write_boxes(shop, [["Door", 0, *drawn_boxes()[0], 1]])
    with pytest.raises(ValueError, match="without a picture: Door"):
        place_boxes(*matched(shop), SCALE)
    write_boxes(shop, [["door", 0, *drawn_boxes()[0], 1]])
    (shop / "door.mp4").write_bytes(b"no video")
    with pytest.raises(ValueError, match="door.mp4 cannot be read"):
        place_boxes(*matched(shop), SCALE)
    (shop / "door.mp4").unlink()
    (shop / "door").mkdir()
    (shop / "door.jpg").rename(shop / "door" / "door_corrected.jpg")
    assert (
        len(place_boxes(*matched(shop), SCALE)) == 1
    )  # without a video the boxes belong to the corrected picture
    (shop / "door" / "door.mp4").touch()
    with pytest.raises(ValueError, match="corrected"):
        place_boxes(*matched(shop), SCALE)


def test_join_makes_one_person_of_places_from_different_cameras():
    def joined(places, cameras):
        places = np.array(places, float)
        return join(np.linalg.norm(places[:, None] - places, axis=2), cameras)

    people = joined([(0, 0), (2, 0), (0.3, 0), (2.5, 0), (2.2, 0.3), (9, 9)], ["a", "a", "b", "b", "c", "a"])
    assert sorted(map(sorted, people)) == [[0, 2], [1, 3, 4], [5]]
    assert joined([(0, 0), (0.8, 0)], ["a", "b"]) == [[0], [1]]
    # Two people that one camera sees stay two, however close they are, also when a second camera's place is between them.
    assert joined([(0, 0), (0.2, 0)], ["a", "a"]) == [[0], [1]]
    assert joined([(0, 0), (0.2, 0), (0.4, 0), (0.1, 0)], ["a", "b", "a", "c"]) == [[1, 0, 3], [2]]


def test_two_tracks_are_as_far_apart_as_at_most_of_their_shared_moments():
    one = {moment: (moment, 0) for moment in range(10)}
    ahead = {moment: (moment + 1, 0) for moment in range(4, 20)}
    back = {moment: (10 - moment, 0) for moment in range(10)}  # they meet at moment 5
    distances = between([one, ahead, back], range(3, 8))
    assert np.allclose(distances, [[0, 1, 2], [1, 0, 2], [2, 2, 0]])


def test_each_moment_takes_the_closest_picture_of_each_camera():
    placed = [{"camera": "door", "seconds": tenth / 10} for tenth in range(11) for _ in range(3)]
    placed.append({"camera": "till", "seconds": 0.55})
    moments = in_step(placed, 2)
    assert [(moment, [one["seconds"] for one in ones]) for moment, ones in moments.items()] == [
        (0, [0, 0, 0]),
        (1, [0.5, 0.5, 0.5, 0.55]),
        (2, [1, 1, 1]),
    ]


# Where somebody is after some seconds, and how tall, in metres. The second walks 2 m ahead.
WALKERS = [lambda t: (5 + 1.2 * t, 9.5, 1.7), lambda t: (7 + 1.2 * t, 9.5, 1.7)]


def write_walk(shop, rate, hidden=(9, 9), walkers=WALKERS, later=0):
    """People walk past both cameras for 5 seconds. Nobody sees them between the two hidden seconds.

    The till's video began this much later than the door's.
    """
    lines = []
    for step in range(5 * rate + 1):
        seconds = step / rate
        if hidden[0] < seconds < hidden[1]:
            continue
        for name in ("door", "till"):
            for walker in walkers:
                body = np.vstack(person(name, *walker(seconds + (name == "till") * later)))
                lines.append([name, seconds, *box_around(body), 1])
    write_boxes(shop, lines)
    if later:
        (shop / "starts.csv").write_text(f"camera,seconds\ndoor,{later}\ntill,0\n")


def standing(x, y):
    return lambda t: (x, y, 1.7)


SCENES = {
    "cross": [lambda t: (5 + 1.2 * t, 10, 1.7), lambda t: (12 - 1.2 * t, 8.5, 1.7)],
    "side by side": [standing(7, 9.5), standing(7, 8.9)],
    "walk away": [lambda t: (4 + 1.4 * t, 9.5, 1.7)],
    "sit down": [lambda t: (7, 9.5, 1.75 if t < 2 else 1.2)],
    "stand up": [lambda t: (7, 9.5, 1.2 if t < 2 else 1.75)],
}


@pytest.mark.parametrize("later", [0, 1.5])
@pytest.mark.parametrize("rate", [2, 3, 6])
@pytest.mark.parametrize("scene", SCENES)
def test_everybody_has_one_dot_and_one_trail(shop, scene, rate, later):
    walkers = SCENES[scene]
    write_walk(shop, rate, walkers=walkers, later=later)
    people = find_people(*matched(shop), SCALE, rate)
    shown = defaultdict(set)
    for dot in people:
        where = np.multiply(dot["place"], SCALE)
        away = [np.linalg.norm(where - walker(dot["seconds"])[:2]) for walker in walkers]
        assert min(away) < 0.5
        shown[dot["trail"]].add(int(np.argmin(away)))
    assert list(shown.values()) == [{who} for who in range(len(walkers))]
    # Somebody who sits down or stands up has no dot for the third of a second in which the box changes.
    changes = rate // 3 + 1 if scene in ("sit down", "stand up") else 0
    assert len(people) >= len(walkers) * (5 * rate + 1) - changes


@pytest.mark.parametrize("rate", [2, 3, 6])
def test_walkers_two_metres_apart_keep_their_trails(shop, rate):
    write_walk(shop, rate)
    people = find_people(*matched(shop), SCALE, rate)
    assert len(people) == 2 * (5 * rate + 1)  # one dot each, though two cameras see them
    for dot in people:
        assert list(dot["boxes"]) == ["door", "till"]
        true = WALKERS[dot["trail"] - 1](dot["seconds"])[:2]
        assert np.linalg.norm(np.multiply(dot["place"], SCALE) - true) < 0.3


@pytest.mark.parametrize(("until", "trails"), [(2.4, {1, 2}), (2.8, {1, 2, 3, 4})])
def test_a_trail_goes_on_after_half_a_second_and_not_later(shop, until, trails):
    write_walk(shop, 6, hidden=(2, until))
    assert {dot["trail"] for dot in find_people(*matched(shop), SCALE)} == trails


def test_people_csv_gives_every_dot_in_pixels_and_metres(shop):
    write_walk(shop, 6)
    people = find_people(*matched(shop), SCALE)
    write_people(shop / "people.csv", people, SCALE)
    lines = list(csv.DictReader((shop / "people.csv").read_text().splitlines()))
    assert list(lines[0]) == ["seconds", "x_plan", "y_plan", "x_m", "y_m", "trail", "cameras"]
    assert len(lines) == len(people) and lines[0]["cameras"] == "door;till"
    last, dot = lines[-1], people[-1]
    assert np.allclose([float(last["x_plan"]), float(last["y_plan"])], dot["place"], atol=0.06)
    assert np.allclose(float(last["x_m"]) * METRE, dot["place"][0], atol=0.3)
    assert float(last["seconds"]) == 5 and int(last["trail"]) == dot["trail"]


def test_a_person_boxed_twice_in_one_picture_is_one_dot_with_the_surer_box(shop):
    left, top, right, bottom = drawn_boxes()[1]
    beside = [left + (right - left) * 0.6, top, right + (right - left) * 0.6, bottom]
    cut = [left, top, right, bottom - 0.2 * (bottom - top)]
    write_boxes(
        shop, [["door", 0, *cut, 0.6], ["door", 0, left, top, right, bottom, 0.9], ["door", 0, *beside, 0.5]]
    )
    kept = [(one["box"][0], one["box"][3]) for one in place_boxes(*matched(shop), SCALE)]
    assert np.allclose(kept, [(left, bottom), (beside[0], bottom)])


@pytest.mark.parametrize(("rate", "trails"), [(6, 2), (3, 2), (2, 1), (1, 1)])
def test_a_trail_reaches_as_far_as_a_person_walks_between_two_pictures(shop, rate, trails):
    lines = []
    for step, x in enumerate([5] * 4 + [6.2] * 4):
        lines.append(["door", step / rate, *box_around(np.vstack(person("door", x, 9.5, 1.7))), 1])
    write_boxes(shop, lines)
    assert len({dot["trail"] for dot in find_people(*matched(shop), SCALE, rate)}) == trails


@pytest.mark.parametrize(("rate", "later"), [(2, 0.25), (6, 0.75)])
def test_a_video_that_began_between_two_moments_keep_every_dot(shop, rate, later):
    write_walk(shop, rate)
    (shop / "starts.csv").write_text(f"camera,seconds\ndoor,{later}\ntill,{later}\nceiling,{2 * later}\n")
    people = find_people(*matched(shop), SCALE, rate)
    assert len(people) == 2 * (5 * rate + 1) and {dot["trail"] for dot in people} == {1, 2}


def test_two_people_never_share_a_trail(shop):
    boxes = [box_around(np.vstack(person("door", x, 9.5, 1.7))) for x in (5, 5.7)]
    write_boxes(shop, [["door", 0, *boxes[0], 1], ["door", 0.25, *boxes[0], 1], ["door", 0.25, *boxes[1], 1]])
    assert [dot["trail"] for dot in find_people(*matched(shop), SCALE)] == [1, 1, 2]


def test_three_stray_boxes_are_no_person_and_a_short_walk_is_one(shop):
    def boxes(start, steps):
        places = [(start / 6 + step / 6, 7 + step / 6) for step in range(steps)]
        return [["door", now, *box_around(np.vstack(person("door", x, 9.5, 1.7))), 1] for now, x in places]

    write_boxes(shop, boxes(0, 6) + boxes(12, 3))
    people = find_people(*matched(shop), SCALE)
    assert [round(dot["seconds"] * 6) for dot in people] == list(range(6))


@pytest.mark.parametrize("spots", [[(7, 9.5), (9, 9.5), (11, 9.5)], [(7, 9.5)] * 3])
def test_a_camera_with_nothing_but_stray_boxes_shows_nobody(shop, spots):
    lines = [
        ["door", i / 6, *box_around(np.vstack(person("door", *at, 1.7))), 1] for i, at in enumerate(spots)
    ]
    write_boxes(shop, lines)
    assert find_people(*matched(shop), SCALE) == []


@pytest.mark.parametrize(
    "stray", [[60 + 12 * i for i in range(30)], [60 + 30 * i + j for i in range(12) for j in (0, 1)]]
)
def test_a_quiet_view_shows_nobody_when_boxes_csv_has_its_empty_pictures(shop, stray):
    def line(step, x):
        return ["door", step / 6, *box_around(np.vstack(person("door", x, 9.5, 1.7))), 1]

    lines = [line(step, 5 + step / 6) for step in range(30)] + [line(step, 7) for step in stray]
    write_boxes(shop, lines)
    assert len(find_people(*matched(shop), SCALE)) > 30  # an empty view looks like a slow camera
    empty = [["door", step / 6, "", "", "", "", ""] for step in {*range(440)} - {*range(30), *stray}]
    write_boxes(shop, lines + empty)
    people = find_people(*matched(shop), SCALE)
    assert [round(dot["seconds"] * 6) for dot in people] == list(range(30))


def test_boxes_of_tracks_left_out_still_teach_how_tall_people_look(shop):
    boxes, _, behind, _ = crowd(shop)
    hidden = [["door", 100 + step / 6, *boxes[behind][0], 1] for step in range(6)]
    write_boxes(shop, hidden)
    assert len(place_boxes(*matched(shop), SCALE)) == 6  # nothing to learn from
    whole = np.random.default_rng(0).permutation(boxes[~behind])
    write_boxes(shop, [["door", step / 6, *box, 1] for step, box in enumerate(whole)] + hidden)
    assert place_boxes(*matched(shop), SCALE) == []


def test_one_fast_moment_does_not_cost_people_their_dots_later(shop):
    fast, slow = np.arange(13) / 6, np.arange(5, 35, 0.5)
    lines = [
        ["door", now, *box_around(np.vstack(person("door", x, 9.5, 1.7))), 1]
        for x, times in ((5, fast), (9, slow))
        for now in times
    ]
    write_boxes(shop, lines)
    assert len(find_people(*matched(shop), SCALE)) == len(fast) + len(slow)


def test_a_fast_walker_has_every_dot_when_pictures_are_few_and_not_exactly_on_time(shop):
    times = np.arange(120) / 2 + np.random.default_rng(0).uniform(-0.05, 0.05, 120) + 0.05
    lines = []
    for now in times:
        x = 4 + abs(now * 2.5 % 16 - 8)  # to and fro
        lines.append(["door", now, *box_around(np.vstack(person("door", x, 9.5, 1.7))), 1])
    write_boxes(shop, lines)
    assert len(place_boxes(*matched(shop), SCALE)) == 120


def test_a_video_out_of_step_gives_dots_beside_themselves(shop):
    write_walk(shop, 6)
    assert beside_themselves(find_people(*matched(shop), SCALE), SCALE) == 0
    (shop / "starts.csv").write_text("camera,seconds\ndoor,1\ntill,0\n")
    people = find_people(*matched(shop), SCALE)
    assert beside_themselves(people, SCALE) > 0.7 * len(people)


def test_the_docs_give_the_share_of_dots_beside_themselves_in_the_demo():
    docs = " ".join((Path(__file__).parents[1] / "docs/people.md").read_text().split())
    [stated] = re.findall(r"In the demo that is (\d+) in 100", docs)
    people = find_people(*matched(EXAMPLE), 1 / PLAN_METRE)
    assert round(100 * beside_themselves(people, 1 / PLAN_METRE) / len(people)) == int(stated)


def write_seen(shop, sightings):
    """Write 5 seconds of boxes, 6 pictures a second. Each sighting is a camera and where it puts somebody at a second."""
    lines = []
    for step in range(31):
        for name, place in sightings:
            lines.append([name, step / 6, *box_around(np.vstack(person(name, *place(step / 6), 1.7))), 1])
    write_boxes(shop, lines)


def test_two_people_who_pass_are_not_one_when_each_is_seen_by_another_camera(shop):
    write_seen(shop, [("door", lambda t: (5 + 1.2 * t, 9.3)), ("till", lambda t: (11 - 1.2 * t, 9.5))])
    assert len(find_people(*matched(shop), SCALE)) == 2 * 31


@pytest.mark.parametrize(("start", "dots"), [(0, 31), (1.1, 62)])
def test_one_person_stays_one_until_the_cameras_clearly_disagree(shop, start, dots):
    off = 1.1  # metres between the places that the two cameras give, more than joins them
    place = {"door": lambda t: (7, 9.5), "till": lambda t: (7, 9.5 - max(start, off * min(1, t / 2)))}
    write_seen(shop, list(place.items()))
    assert len(find_people(*matched(shop), SCALE)) == dots


def test_two_tracks_that_part_are_two_people_until_they_are_close_again(shop):
    def beside(t):
        return (7, 9.5 - np.interp(t, [1, 2, 3, 4], [0, 2.2, 2.2, 1.1]))

    write_seen(shop, [("door", lambda t: (7, 9.5)), ("till", beside)])
    trails = defaultdict(list)
    for dot in find_people(*matched(shop), SCALE):
        trails[dot["seconds"]].append(dot["trail"])
    assert trails[0] == [1] and sorted(trails[2.5]) == sorted(trails[5]) == [1, 2]


def test_a_trail_stays_when_the_box_of_one_camera_moves_to_somebody_else(shop):
    def moves(t):
        return (np.interp(t, [1, 4], [6, 9]), 9.5)

    write_seen(shop, [("door", moves), ("till", lambda t: (6, 9.5))])
    dots = find_people(*matched(shop), SCALE)
    assert {dot["trail"] for dot in dots if "till" in dot["boxes"]} == {1}
    assert {dot["trail"] for dot in dots if dot["seconds"] == 5} == {1, 2}


def test_a_trail_goes_on_while_the_camera_sees_the_person_without_the_feet(shop):
    left, top, right, bottom = box_around(np.vstack(person("door", 7, 13.5, 1.7)))
    lines = []
    for step in range(31):
        cut = 1 < step / 6 < 3
        end = HEIGHT if cut else bottom
        lines.append(["door", step / 6, left, top, right, end, 1])
    write_boxes(shop, lines)
    people = find_people(*matched(shop), SCALE)
    assert len(people) < 25 and {dot["trail"] for dot in people} == {1}
