"""Finding people in videos, with a stand-in for the network: it boxes what is red in the picture."""

import csv
import hashlib
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from invented import HEIGHT, WIDTH, write_matched_shop

from camera_floor_map import detector
from camera_floor_map.cameras import matched_cameras
from camera_floor_map.screen import Screen, main

SIZE = WIDTH // 2, HEIGHT // 2


class RedFinder:
    def __init__(self, content, providers):
        assert content == b"weights"

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, _, given):
        picture = given["pixel_values"][0]
        assert picture.shape == (3, 640, 640) and picture.dtype == np.float32 and picture.max() <= 1
        rows, columns = np.nonzero(picture[0] > 0.5)
        if not len(rows):
            return np.full((1, 3, 80), -9.0), np.zeros((1, 3, 4))
        left, top, right, bottom = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
        place = np.array([(left + right) / 2, (top + bottom) / 2, right - left, bottom - top]) / 640
        scores = np.full((1, 3, 80), -9.0)
        scores[0, 0, 0] = 3  # a sure person
        scores[0, 1, 0] = -0.1  # hardly a person
        scores[0, 2, :2] = 3, 4  # rather a bicycle
        return scores, np.array([[place] * 3])


def write_video(path, per_second, seconds):
    """A red block moves 100 pixels a second to the right."""
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), per_second, SIZE)
    for step in range(per_second * seconds):
        picture = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        left = 100 + 100 * step // per_second
        picture[150:250, left : left + 40] = 0, 0, 255
        video.write(picture)
    video.release()


@pytest.fixture
def shop(tmp_path, monkeypatch):
    write_matched_shop(tmp_path / "shop")
    (tmp_path / "weights").write_bytes(b"weights")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=RedFinder))
    return tmp_path / "shop"


def boxes_found(shop, rate):
    found = Screen(shop)
    detector.write_boxes(found, matched_cameras(found), rate, shop.parent / "weights")
    with open(shop / "boxes.csv", newline="") as file:
        return [[line["camera"], *map(float, list(line.values())[1:])] for line in csv.DictReader(file)]


def test_boxes_are_in_pixels_of_the_video_at_the_time_of_their_picture(shop, monkeypatch, capsys):
    monkeypatch.setattr(detector.time, "perf_counter", iter([10, 10.5]).__next__)  # half a second a picture
    write_video(shop / "door.mp4", 10, 2)
    lines = boxes_found(shop, 2)
    assert [line[:2] for line in lines] == [["door", 0], ["door", 0.5], ["door", 1], ["door", 1.5]]
    for _, seconds, *box, score in lines:
        left = 100 + 100 * seconds
        assert np.allclose(box, (left, 150, left + 40, 250), atol=2) and score == 0.95
    printed = capsys.readouterr().out
    assert "in 2 seconds of video. This takes about 3 seconds at --rate 3, 2 seconds at --rate 2\n" in printed
    assert "Left out till" in printed


@pytest.mark.parametrize(
    ("per_second", "rate", "times"),
    [(10, 6, [0, 0.2, 0.3, 0.5, 0.7, 0.8]), (4, 6, [0, 0.25, 0.5, 0.75])],
)
def test_the_picture_closest_to_each_moment_is_looked_at(shop, per_second, rate, times):
    write_video(shop / "door.mp4", per_second, 1)
    assert [line[1] for line in boxes_found(shop, rate)] == times


def test_a_picture_with_nobody_has_a_line_without_a_box(shop, monkeypatch, capsys):
    video = cv2.VideoWriter(str(shop / "door.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, SIZE)
    for step in range(12):
        picture = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        picture[150:250, 100:140] = 0, 0, 255 * (step < 6)
        video.write(picture)
    video.release()
    people(monkeypatch, shop, "--scale", 0.02, "--weights", shop.parent / "weights")
    lines = (shop / "boxes.csv").read_text().splitlines()[1:]
    assert [line.endswith(",,,,,") for line in lines] == [False] * 6 + [True] * 6
    assert lines[6] == "door,1.0,,,,,"
    assert "door: 6 boxes" in capsys.readouterr().out
    assert len((shop / "people.csv").read_text().splitlines()) == 7


def people(monkeypatch, *words):
    monkeypatch.setattr("sys.argv", ["floor", "people", *map(str, words)])
    monkeypatch.setattr("webbrowser.open", lambda link: None)
    main()


@pytest.mark.parametrize(
    ("per_second", "later"), [(8, 0), (6, 0.25), (9, 3.2), (10, 3.2), (30, 0.25), (12, 0.21)]
)
def test_every_moment_of_a_video_has_a_dot(shop, monkeypatch, per_second, later):
    write_video(shop / "door.mp4", per_second, 1)
    (shop / "starts.csv").write_text(f"camera,seconds\ndoor,0\ntill,{later}\n")
    people(monkeypatch, shop, "--scale", 0.02, "--weights", shop.parent / "weights")
    with open(shop / "people.csv", newline="") as file:
        moments = [round(float(line["seconds"]) * 6) for line in csv.DictReader(file)]
    assert moments == list(range(moments[0], moments[0] + len(moments))) and len(moments) >= 6


def test_the_command_goes_from_videos_to_dots_and_keeps_boxes_that_are_there(shop, monkeypatch, capsys):
    write_video(shop / "door.mp4", 10, 1)
    words = shop, "--scale", 0.02, "--weights", shop.parent / "weights"
    people(monkeypatch, *words)
    assert len((shop / "people.csv").read_text().splitlines()) == 7
    capsys.readouterr()
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    people(monkeypatch, *words)
    assert "Finding people" not in capsys.readouterr().out


def test_what_is_missing_is_said_before_the_work_starts(shop, monkeypatch, capsys):
    def problem():
        with pytest.raises(SystemExit):
            people(monkeypatch, shop, "--scale", 0.02)
        assert not (shop / "boxes.csv").exists()
        return capsys.readouterr().err

    (shop / "door.mp4").write_bytes(b"no video")
    assert "door.mp4 cannot be read" in problem()
    write_video(shop / "door.mp4", 10, 1)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    said = problem()
    assert "--extra detector" in said and "boxes.csv" in said


def test_the_detector_is_downloaded_once_and_another_file_is_refused(tmp_path, monkeypatch):
    source, kept = tmp_path / "source", tmp_path / "new" / "kept.onnx"
    source.write_bytes(b"weights")
    monkeypatch.setattr(detector, "WEIGHTS", source.as_uri())
    monkeypatch.setattr(detector, "KEPT", kept)
    with pytest.raises(ValueError, match="Refused"):
        detector.fetch_weights()
    assert not kept.exists()
    monkeypatch.setattr(detector, "SHA256", hashlib.sha256(b"weights").hexdigest())
    assert detector.fetch_weights().read_bytes() == b"weights"
    source.unlink()
    assert detector.fetch_weights() == kept
