"""The figures of scripts/four_layers.py, on people whose places, boxes and tracks are known."""

import json

import cv2
import numpy as np
import pytest
from four_layers import (
    detection,
    four_layers,
    idf1,
    joining,
    main,
    mapping,
    middle_and_worst,
    tracking,
    true_tracks,
)
from invented import CAMERAS, METRE, box_around, camera_matrix, person, seen, write_matched_shop

from camera_floor_map.people import SIDES

SCALE = 1 / METRE
SECONDS = 3


def one_figure(who, x, y, cameras=("door", "till")):
    views = {}
    for name in cameras:
        box = [float(edge) for edge in box_around(np.vstack(person(name, x, y, 1.7)))]
        feet = seen(name, [(x * METRE, y * METRE, 0)])[0].tolist()
        views[name] = {"in_view": box, "body": box, "full_view": True, "feet": feet}
    place = [x * METRE, y * METRE]
    return {"who": who, "person": True, "place": place, "on_plan": True, "cameras": views}


@pytest.fixture
def shop(tmp_path):
    """Two people walk side by side for 3 seconds, 2 m apart, in view of two cameras."""
    folder = tmp_path / "shop"
    write_matched_shop(folder)
    truth = []
    for step in range(SECONDS * 6 + 1):
        x = 6 + step / 6
        truth.append([step / 6, [one_figure("ann", x, 10.5), one_figure("bob", x, 8.5)]])
    (folder / "truth.json").write_text(json.dumps(truth))
    matrices = {name: camera_matrix(name).tolist() for name in ("door", "till", "ceiling")}
    (folder / "true_cameras.json").write_text(json.dumps(matrices))
    return folder


def write_boxes(folder, change=lambda seconds, camera, who, box: box, more=()):
    """Write the exact boxes to boxes.csv. `change` returns another box, or None for no box."""
    lines = [",".join(["camera", "seconds", *SIDES, "score"])]
    for seconds, figures in json.loads((folder / "truth.json").read_text()):
        for figure in figures:
            for camera, view in figure["cameras"].items():
                box = change(seconds, camera, figure["who"], view["body"])
                if box:
                    lines.append(",".join(map(str, [camera, seconds, *box, 1])))
    lines += [",".join(map(str, line)) for line in more]
    (folder / "boxes.csv").write_text("\n".join(lines) + "\n")


def test_exact_boxes_of_people_apart_have_no_fault_in_any_layer(shop):
    write_boxes(shop)
    figures = four_layers(shop, SCALE)
    assert json.dumps(figures["your boxes"]) == json.dumps(figures["exact boxes"])
    exact = figures["exact boxes"]
    assert (
        exact["detection"]["precision, robots left aside %"]
        == exact["detection"]["full view: recall %"]
        == 100
    )
    assert list(exact["tracking"]) == ["door", "till"]  # nobody is told to be in the ceiling camera
    for camera in exact["tracking"].values():
        assert camera["IDF1 %"] == camera["IDF1 of faultless tracks %"] == 100
        assert camera["breaks per person per minute"] == camera["tracks holding two people %"] == 0
    assert exact["mapping"]["exact feet"]["19 in 20 within, m"] < 0.05
    for joined in (exact["joining"], figures["true tracks"]["joining"]):
        assert joined["same person joined %"] == joined["people found %"] == joined["IDF1 %"] == 100
        assert (
            joined["changes per person per minute"]
            == joined["dots with nobody %"]
            == joined["people shown twice %"]
            == 0
        )
        assert joined["dots joining two people %"] == joined["trail time on somebody else %"] == 0


def test_misses_and_boxes_on_nobody_or_twice_on_somebody_are_counted(shop):
    def missed(seconds, camera, who, box):
        return None if (camera, who) == ("door", "ann") and seconds < 1 else box

    first = json.loads((shop / "truth.json").read_text())[0][1][1]["cameras"]["door"]["body"]
    ghosts = [("door", step / 6, 5, 5, 40, 90, 1) for step in range(3)]
    write_boxes(shop, missed, more=[*ghosts, ("door", 0, *first, 0.5)])
    found = four_layers(shop, SCALE, exact=False)["your boxes"]["detection"]
    people = 4 * (SECONDS * 6 + 1)
    assert found["full view: recall %"] == pytest.approx(100 * (people - 6) / people)
    assert found["precision, robots left aside %"] == pytest.approx(100 * (people - 6) / (people - 6 + 4))


def test_lines_of_pictures_with_nobody_are_not_boxes(shop):
    def away(seconds, camera, who, box):
        return None if camera == "door" and 1 <= seconds < 2 else box

    write_boxes(shop, away)
    without = four_layers(shop, SCALE, exact=False)
    write_boxes(shop, away, more=[("door", step / 6, "", "", "", "", "") for step in range(6, 12)])
    assert json.dumps(four_layers(shop, SCALE, exact=False)) == json.dumps(without)


def test_a_box_that_ends_too_high_finds_the_person_but_puts_the_feet_too_far_away(shop):
    write_boxes(shop)
    exact = four_layers(shop, SCALE, exact=False)["your boxes"]["detection"]
    assert exact["full view: feet off, body heights"] == 0
    assert abs(exact["full view: feet off, m on the floor"]) < 0.15  # the body is wider than 0.24 m
    write_boxes(shop, lambda s, c, who, box: (*box[:3], box[3] - 0.4 * (box[3] - box[1])))
    short = four_layers(shop, SCALE, exact=False)["your boxes"]["detection"]
    assert short["full view: recall %"] == 100
    assert 0.35 < short["full view: feet off, body heights"] < 0.401
    assert short["full view: feet off, m on the floor"] > 0.5
    assert short["full view: overlap with the whole body"] == pytest.approx(0.6)


def test_the_feet_are_given_as_the_middle_and_the_middle_half():
    people = [one_figure(str(i), 5 + 2 * i, 9.5, ["door"]) for i in range(5)]
    hidden = [one_figure(who, x, 8, ["door"]) for who, x in (("found", 5), ("missed", 8))]
    for one in hidden:
        one["cameras"]["door"]["full_view"] = False
    outside = one_figure("outside", 11, 8, ["door"]) | {"on_plan": False}
    lines = []
    for i, one in enumerate([*people, hidden[0]]):
        left, top, right, bottom = one["cameras"]["door"]["body"]
        lines.append([left, top, right, bottom - 0.1 * (i % 5) * (bottom - top), 1])
    matrices = {"door": camera_matrix("door")}
    found = detection({("door", 0): lines}, {0: [*people, *hidden, outside]}, matrices, SCALE)
    assert (found["full view: recall %"], found["partly hidden: recall %"]) == (100, 50)
    assert found["full view: feet off, body heights"] == pytest.approx(0.2, abs=0.02)
    assert found["full view: middle half, body heights"] == pytest.approx([0.1, 0.3], abs=0.02)
    assert found["full view: overlap with the whole body"] == pytest.approx(0.8)


def test_robots_are_neither_found_nor_missed(shop):
    every = json.loads((shop / "truth.json").read_text())
    for _, figures in every:
        figures[0]["person"] = False
    (shop / "truth.json").write_text(json.dumps(every))
    write_boxes(shop)
    for found in four_layers(shop, SCALE).values():
        if "detection" in found:
            assert found["detection"]["precision, robots left aside %"] == 100
            assert found["detection"]["full view: recall %"] == 100
        assert found["joining"]["dots with nobody %"] == 0
        assert found["joining"]["IDF1 %"] == 100


def test_tracks_of_one_camera_have_the_figures_counted_by_hand():
    """Ten seconds. Each line of `parts` is who, the first and the last moment, and the number of the track.

    ann changes number after a second without a box, in view all the time. bob does after a third of a second out of view,
    and has a new number after more than a second, which is no break. cat has the numbers of bob and of ann.
    """
    parts = [
        ("ann", 0, 29, 1),
        ("ann", 30, 35, None),
        ("ann", 36, 59, 2),
        ("bob", 0, 23, 3),
        ("bob", 26, 40, 4),
        ("bob", 50, 59, 5),
        ("cat", 48, 56, 3),
        ("cat", 57, 59, 1),
        ("barely in view", 0, 59, 9),
    ]
    figures = {who: one_figure(who, 6 + 3 * i, 9.5) for i, who in enumerate(["ann", "bob", "cat"])}
    figures["barely in view"] = one_figure("barely in view", 6, 6)
    del figures["barely in view"]["cameras"]["door"]["body"]
    truth, tracks = {moment: [] for moment in range(60)}, []
    for who, first, last, number in parts:
        for moment in range(first, last + 1):
            truth[moment].append(figures[who])
            if number:
                tracks.append((moment, figures[who]["cameras"]["door"]["in_view"], number))
    seen, followed = 60 + 49 + 12, 54 + 49 + 12
    assert tracking({"door": tracks}, truth, 6)["door"] == pytest.approx(
        {
            "visible time with a track %": 100 * followed / seen,
            "breaks per person per minute": 3 / (followed / 360),
            "followed without a break, s": 4,  # of 5, 4, 4, 2.5, 1.7, 1.5 and 0.5
            "tracks holding two people %": 20,  # number 3 of five; number 1 shows cat for half a second only
            "IDF1 %": 200 * (30 + 24) / (seen + followed),
            "IDF1 of faultless tracks %": 100 * (60 + 41 + 12) / seen,
        }
    )


def test_places_are_compared_in_metres_and_in_pixels_of_the_picture():
    figure = {"who": "ann", "person": True, "place": [10, 13], "on_plan": True}
    figure["cameras"] = {"door": {"feet": [5, 5], "body": []}}
    placed = [{"camera": "door", "figure": figure, "place": [10, 13 + off]} for off in (2, 3, 15)]
    placed.append({"camera": "door", "figure": figure | {"person": False}, "place": [90, 90]})
    cameras, video_is_half = {"door": {"to_map": np.eye(3)}}, {"door": np.array([2, 2])}
    found, _ = mapping(cameras, {0: [figure]}, video_is_half, placed, 0.1, 6)
    assert found["exact feet"]["typical, m"] == pytest.approx(0.3)
    assert found["boxes"]["typical, m"] == pytest.approx(0.3)
    assert found["boxes"]["more than 1 m off %"] == pytest.approx(100 / 3)


def test_dots_have_the_figures_counted_by_hand():
    """Ten seconds, on a plan with a pixel a metre. bob stands 0.8 m from ann, has no dot of his own for 5
    seconds, and then one in a wrong place for 2.5."""

    def figure(who, x, person=True, body=True, full_view=True):
        view = {"in_view": [0, 0, 1, 1], "full_view": full_view} | ({"body": [0, 0, 1, 1]} if body else {})
        return {"who": who, "person": person, "place": [x, 0], "on_plan": True, "cameras": {"door": view}}

    ann, bob, cat = figure("ann", 0), figure("bob", 0.8), figure("cat", 1.6, full_view=False)
    robot, barely = figure("robot", 10, person=False, body=False), figure("barely in view", 20, body=False)
    placed, dots = [], []

    def dot(moments, trail, x, **shown):
        for moment in moments:
            box = [x, trail, 0, 0]
            for camera, one in shown.items():
                placed.append(
                    {"camera": camera, "moment": moment, "box": box, "place": [x, 0], "figure": one}
                )
            boxes = dict.fromkeys(shown, box)
            dots.append({"seconds": moment / 6, "place": [x, 0], "trail": trail, "boxes": boxes})

    dot(range(30), 1, 0, door=ann, till=ann)
    dot(range(30, 45), 2, 0, door=ann)  # from here on ann has two dots, and keeps trail 1
    dot(range(45, 60), 3, 0, door=ann)
    dot(range(30, 60), 1, 0, till=ann)
    dot(range(30, 45), 3, -0.5, door=bob)  # 1.3 m from bob
    dot(range(45, 50), 4, 0.8, door=bob)
    dot(range(50, 57), 4, 0.8, door=bob, till=cat)
    dot(range(57, 60), 2, 0.8, door=bob, till=cat)
    dot(range(60), 5, 10, door=robot)
    dot(range(60), 6, 20, door=barely)
    dot(range(12), 7, 30, door=None)
    truth = {m: [ann, bob, robot, barely] + [cat] * (m >= 50) for m in range(60)}
    assert joining(dots, placed, truth, 1, 6) == pytest.approx(
        {
            "same person joined %": 50,
            "dots joining two people %": 100 * 10 / 40,
            "people shown twice %": 100 * 30 / 90,
            "people found %": 100 * (60 + 15) / (60 + 60),  # ann always, bob for the last 2.5 seconds
            "dots with nobody %": 100 * 12 / (90 + 30 + 60 + 12),  # the robot's dots are left aside
            "changes per person per minute": 2 / (90 / 360),  # both by bob
            "trail time on somebody else %": 100 * (3 + 15) / (60 + 18 + 30 + 12),  # numbers 2 and 3, on bob
            # By place alone, so a dot within 1 m of two people counts for both: ann 3, bob 1, cat 4.
            "IDF1 %": 200 * (30 + 60 + 7) / (60 + 60 + 10 + 90 + 30 + 12),
        }
    )


def test_a_true_track_ends_after_more_than_half_a_second_out_of_view():
    truth = {moment: [one_figure("ann", 6, 9.5, ["door"])] for moment in (0, 1, 4, 8, 9)}
    tracks = [one["track"] for one in true_tracks(truth, {"door": np.ones(2)}, 6)]
    assert [track == tracks[0] for track in tracks] == [True, True, True, False, False]


def test_the_worst_camera_is_the_lowest_or_the_highest():
    cameras = {
        name: {"IDF1 %": n, "breaks per person per minute": n} for name, n in (("a", 1), ("b", 2), ("c", 4))
    }
    assert middle_and_worst(cameras) == {"IDF1 %": "2.0 (1.0)", "breaks per person per minute": "2.0 (4.0)"}


def test_a_video_may_be_smaller_than_the_picture(shop):
    every = json.loads((shop / "truth.json").read_text())
    for view in (view for _, figures in every for one in figures for view in one["cameras"].values()):
        view.update({key: [edge / 2 for edge in view[key]] for key in ("in_view", "body", "feet")})
    (shop / "truth.json").write_text(json.dumps(every))
    half = {name: (np.diag([0.5, 0.5, 1]) @ camera_matrix(name)).tolist() for name in CAMERAS}
    (shop / "true_cameras.json").write_text(json.dumps(half))
    for name in ("door", "till"):
        video = cv2.VideoWriter(str(shop / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (640, 360))
        for _ in every:
            video.write(np.full((360, 640, 3), 120, np.uint8))
        video.release()
    write_boxes(shop)
    found = four_layers(shop, SCALE, exact=False)["your boxes"]
    assert found["mapping"]["exact feet"]["19 in 20 within, m"] < 0.05
    assert found["joining"]["IDF1 %"] == 100


def test_a_rate_below_that_of_the_boxes_stops_the_script(shop):
    write_boxes(shop)
    with pytest.raises(SystemExit, match="door has pictures at 0.1.* and 0.3.* one moment at --rate 3"):
        four_layers(shop, SCALE, rate=3)


def test_a_matched_camera_without_its_true_numbers_stops_the_script(shop):
    write_boxes(shop)
    matrices = json.loads((shop / "true_cameras.json").read_text())
    del matrices["till"]
    (shop / "true_cameras.json").write_text(json.dumps(matrices))
    with pytest.raises(SystemExit, match="true_cameras.json has no till"):
        four_layers(shop, SCALE)


def test_faults_of_the_joining_are_counted(shop):
    # The till's boxes of one person end 40% too high for all of the time: that camera puts the person far away.
    def too_short(seconds, camera, who, box):
        left, top, right, bottom = box
        return (left, top, right, bottom - 0.4 * (bottom - top)) if (camera, who) == ("till", "ann") else box

    write_boxes(shop, too_short)
    joined = four_layers(shop, SCALE, exact=False)["your boxes"]["joining"]
    assert joined["same person joined %"] == pytest.approx(50)
    assert joined["people shown twice %"] == pytest.approx(50)


def test_idf1_pairs_each_person_with_one_number():
    assert idf1({("ann", 1): 6, ("ann", 2): 4, ("bob", 2): 10}, 20, 20) == 80


def test_the_table_has_the_four_layers(shop, capsys, monkeypatch):
    write_boxes(shop)
    saved = shop / "figures.json"
    monkeypatch.setattr("sys.argv", ["four_layers", str(shop), "--scale", str(SCALE), "--save", str(saved)])
    main()
    shown = capsys.readouterr().out
    assert [line.split(",")[0] for line in shown.splitlines() if line and line[0] != " "] == [
        "detection",
        "tracking",
        "mapping",
        "joining",
    ]
    assert (
        json.loads(saved.read_text())["your boxes"]["mapping per camera"]["door"]["boxes"]["typical, m"] < 0.2
    )
