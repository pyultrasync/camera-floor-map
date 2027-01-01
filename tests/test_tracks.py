"""The boxes of one camera, followed from picture to picture."""

import subprocess
import sys

import numpy as np
import pytest

from camera_floor_map.tracks import cut_short, follow, often_seen

TALL, CHILD = (100, 50, 180, 250), (140, 110, 200, 240)


def alone(boxes, rate=6):
    """Follow boxes that are one per picture, and say which are cut short."""
    seconds, boxes = np.arange(len(boxes)) / rate, np.array(boxes, float)
    tracks = follow(seconds, boxes)
    assert len(set(tracks)) == 1
    return np.flatnonzero(cut_short(seconds, boxes, tracks)).tolist()


def test_following_needs_nothing_of_the_map():
    code = "import sys, camera_floor_map.tracks; print([name for name in sys.modules if 'cv2' in name or 'map.' in name])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "['camera_floor_map.tracks']"


def test_people_who_pass_each_other_keep_their_tracks():
    steps = np.arange(25)
    right = [(100 + 10 * step, 100, 160 + 10 * step, 300) for step in steps]
    left = [(340 - 10 * step, 130, 400 - 10 * step, 330) for step in steps]
    # In every other picture the detector gives them the other way round.
    boxes = [box for step in steps for box in (right[step], left[step])[:: 1 if step % 2 else -1]]
    tracks = follow(np.repeat(steps, 2) / 6, np.array(boxes, float)).reshape(-1, 2)
    whose = [pair[:: 1 if step % 2 else -1].tolist() for step, pair in enumerate(tracks)]
    assert whose == [[2, 1]] * len(steps)


def test_a_track_goes_on_at_its_speed():
    left = np.cumsum(10 * np.arange(8))  # faster and faster: the last boxes do not overlap at all
    boxes = np.column_stack([left, left * 0, left + 60, left * 0 + 200]).astype(float)
    assert set(follow(np.arange(8) / 6, boxes)) == {1}


RED, BLUE = (1, 0), (0, 1)


@pytest.mark.parametrize("part", [1, 0.65])  # of the body in one colour, the rest in the other
def test_people_who_meet_and_turn_back_keep_their_tracks_by_their_colours(part):
    away = [65, 45, 25, 5, 5, 25, 45, 65]
    boxes = np.array(
        [(300 + side * one, 100, 360 + side * one, 300) for one in away for side in (-1, 1)], float
    )
    seconds, colours = np.repeat(np.arange(8), 2) / 6, np.array([(part, 1 - part), (1 - part, part)] * 8)
    assert follow(seconds, boxes, colours).tolist() == [1, 2] * 8
    assert follow(seconds, boxes).tolist() != [1, 2] * 8


def test_somebody_in_other_colours_at_the_same_place_has_a_new_track():
    colours = np.array([RED, RED, BLUE, BLUE], float)
    assert follow(np.arange(4) / 6, np.array([TALL] * 4, float), colours).tolist() == [1, 1, 2, 2]


def test_a_track_goes_on_when_the_light_changes_slowly():
    blue = np.linspace(0, 1, 31)
    assert set(
        follow(np.arange(31) / 6, np.array([TALL] * 31, float), np.column_stack([1 - blue, blue]))
    ) == {1}


def test_a_track_ends_after_half_a_second_and_never_takes_a_box_far_away():
    boxes = np.array([TALL] * 5, float)
    assert follow(np.array([0, 0.167, 0.667, 1.333, 1.5]), boxes).tolist() == [1, 1, 1, 2, 2]
    far = np.array([TALL, TALL, (500, 50, 580, 250)], float)
    assert follow(np.array([0, 1, 1]) / 6, far).tolist() == [1, 1, 2]


def test_a_box_that_suddenly_ends_above_the_feet_is_cut_short():
    assert alone([TALL] * 6 + [(100, 50, 180, 200)] * 2 + [TALL] * 6) == [6, 7]
    assert alone([TALL] * 6 + [(100, 50, 180, 230)] * 2 + [TALL] * 6) == []


@pytest.mark.parametrize("rate", [3, 6])
def test_somebody_who_walks_away_from_the_camera_is_not_cut_short(rate):
    # The camera hangs 3 m high and looks down by 25 degrees. The person walks 2 m a second, from 3 to 15 m away.
    away = 3 + 2 * np.arange(0, 6, 1 / rate)
    down = np.radians(25)

    def row(high):
        ahead = away * np.cos(down) + (3 - high) * np.sin(down)
        return 360 + 800 * ((3 - high) * np.cos(down) - away * np.sin(down)) / ahead

    top, bottom = row(1.75), row(0)
    half = (bottom - top) / 6
    assert alone(np.column_stack([640 - half, top, 640 + half, bottom]), rate) == []


@pytest.mark.parametrize("rate", [3, 6])
@pytest.mark.parametrize("second", [0, 2])
def test_one_box_that_is_too_tall_does_not_cut_the_others_short(rate, second):
    boxes = [TALL] * (6 * rate)
    boxes[second * rate] = (100, 50, 180, 310)
    assert alone(boxes, rate) == []


def test_somebody_who_sits_down_or_stands_up_is_back_within_half_a_second():
    sitting = (100, 120, 180, 250)
    assert alone([TALL] * 12 + [sitting] * 12) == [12, 13]
    assert alone([sitting] * 12 + [TALL] * 12) == [10, 11]


def test_a_small_person_beside_a_tall_one_is_not_cut_short():
    seconds, boxes = np.array([0, 1, 1, 2, 2]) / 6, np.array([TALL, TALL, CHILD, CHILD, TALL], float)
    tracks = follow(seconds, boxes)
    assert tracks.tolist() == [1, 1, 2, 2, 1] and not cut_short(seconds, boxes, tracks).any()


FAR = (500, 50, 580, 250)


@pytest.mark.parametrize(("rate", "few"), [(30, 19), (10, 5), (6, 3), (3, 1)])
def test_a_track_of_a_few_boxes_is_no_person_and_one_more_makes_it_one(rate, few):
    for boxes in (few, few + 1):
        times = np.round(np.arange(4 * rate) / rate, 3)  # somebody is in view all the time
        seconds = np.concatenate([times, times[rate : rate + boxes]])
        tracks = follow(seconds, np.array([TALL] * len(times) + [FAR] * boxes, float))
        counts = often_seen(seconds, tracks, np.unique(seconds))
        assert counts[: len(times)].all()
        assert set(counts[len(times) :]) == {boxes > few}


def test_a_person_keeps_all_boxes_also_those_from_before_there_were_enough():
    # Seen in every third picture at first, which is too few boxes in a second.
    steps = np.array([0, 3, 6, 9, 12, 13, 14, 15])
    seconds = np.concatenate([np.arange(24), steps]) / 6
    tracks = np.repeat([1, 2], [24, 8])
    assert often_seen(seconds, tracks, np.unique(seconds)).all()
    assert not often_seen(seconds[:-3], tracks[:-3], np.arange(24) / 6)[24:].any()


@pytest.mark.parametrize("rate", [2.5, 2.2, 2, 1, 0.2])
def test_everybody_counts_when_pictures_are_too_rare_to_follow_people(rate):
    seconds = np.arange(5) / rate
    tracks = follow(seconds, np.array([TALL, FAR] * 2 + [TALL], float))
    assert len(set(tracks)) == 5 and often_seen(seconds, tracks, np.unique(seconds)).all()


@pytest.mark.parametrize("pictures", [1, 2])
def test_one_or_two_pictures_alone_are_too_few_to_call_anybody_stray(pictures):
    seconds = np.arange(pictures) / 6
    assert often_seen(seconds, np.ones(pictures, int), seconds).all()


def test_a_box_long_after_the_others_is_no_person():
    seconds = np.append(np.arange(24) / 6, 10)
    assert often_seen(seconds, np.repeat([1, 2], [24, 1]), seconds).tolist() == [True] * 24 + [False]
