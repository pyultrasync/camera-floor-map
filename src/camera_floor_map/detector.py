"""Find people in videos and write their boxes, with a ready-made detector on this computer."""

import csv
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from camera_floor_map.people import SIDES, later_start, nearest, read_starts, video_of

# D-FINE small, converted from ustc-community/dfine_s_coco (Apache-2.0)
WEIGHTS = "https://huggingface.co/onnx-community/dfine_s_coco-ONNX/resolve/a3cf031/onnx/model.onnx"
SHA256 = "cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238"
KEPT = Path.home() / ".cache" / "camera-floor-map" / "dfine_s_coco.onnx"
PICTURE = 640  # pixels, the side of the square picture the detector looks at
PERSON = 0  # its number for people
SUREST = 0.5  # the least score of a box


def fetch_weights():
    """Return the detector's file, downloaded the first time. Any other file than the one tested is refused."""
    if KEPT.exists():
        return KEPT
    print("Downloading the detector, 42 MB, this one time")
    with urlopen(WEIGHTS, timeout=60) as answer:
        content = answer.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Refused the detector from {WEIGHTS}: it is not the file this tool was tested with")
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    part = KEPT.with_suffix(".part")
    part.write_bytes(content)
    part.replace(KEPT)
    return KEPT


def load_detector(weights=None):
    """Return a function that takes a picture and gives [left, top, right, bottom, score] for each person in it."""
    try:
        import onnxruntime
    except ImportError:
        raise ValueError(
            "To find the people in your videos, start the command with: uv run --extra detector -p 3.12 floor people\n"
            "Or put the boxes of your own detector in the folder as boxes.csv: see docs/people.md"
        ) from None
    network = onnxruntime.InferenceSession(
        Path(weights or fetch_weights()).read_bytes(), providers=["CPUExecutionProvider"]
    )
    entry = network.get_inputs()[0].name

    def find(picture):
        square = cv2.cvtColor(cv2.resize(picture, (PICTURE, PICTURE)), cv2.COLOR_BGR2RGB)
        scores, places = network.run(None, {entry: square.transpose(2, 0, 1)[None].astype(np.float32) / 255})[
            :2
        ]
        people = scores[0].argmax(axis=1) == PERSON
        sure = 1 / (1 + np.exp(-scores[0][people, PERSON]))
        x, y, wide, high = places[0][people].T
        height, width = picture.shape[:2]
        boxes = np.column_stack([x - wide / 2, y - high / 2, x + wide / 2, y + high / 2])
        return np.column_stack([boxes * [width, height, width, height], sure])[sure >= SUREST]

    return find


def pictures(path, rate, later=0):
    """Yield the time and the picture closest to each moment, or every picture of a video that has fewer.

    The moments are those of in_step(), for a video that began this many seconds later than the first one.
    """
    video = cv2.VideoCapture(str(path))
    half = (
        rate / video.get(cv2.CAP_PROP_FPS) / 2 if video.isOpened() else 0
    )  # between two pictures, in moments
    moment = 0
    while video.grab():
        seconds = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        now = (seconds + later) * rate
        if now >= moment - half - 0.01:
            moment = nearest(now) + 1
            yield seconds, video.retrieve()[1]
    video.release()


def write_boxes(screen, cameras, rate, weights=None):
    """Find the people in the video of each camera and write boxes.csv in the folder. How long it takes is said first."""
    videos = {name: video for name in cameras if (video := video_of(screen, name))}
    if not videos:
        raise ValueError(
            f"{screen.folder} needs a video for each camera, named like its picture, such as {next(iter(cameras))}.mp4, "
            "or boxes.csv with the boxes of your own detector: see docs/people.md"
        )
    for name in cameras.keys() - videos.keys():
        print(f"Left out {name}: it has no video {name}.mp4")
    starts = read_starts(screen.folder)
    later = {name: later_start(starts, name) for name in videos}
    first = {name: next(pictures(video, rate), None) for name, video in videos.items()}
    for name, one in first.items():
        if one is None:
            raise ValueError(f"{videos[name]} cannot be read as a video")
    find = load_detector(weights)
    picture = next(iter(first.values()))[1]
    find(picture)  # the first time is slower
    start = time.perf_counter()
    find(picture)
    each = time.perf_counter() - start
    length = sum(map(video_seconds, videos.values()))
    times = [f"{spoken(length * one * each)} at --rate {one:g}" for one in sorted({rate, 3, 2}, reverse=True)]
    print(f"Finding people in {spoken(length)} of video. This takes about {', '.join(times)}")

    lines = []
    for name, video in videos.items():
        found = []
        for seconds, picture in pictures(video, rate, later[name]):
            at = name, round(seconds, 3)
            boxes = [[*at, *box[:4].round(1), round(box[4], 2)] for box in find(picture)]
            found += boxes or [[*at, *[""] * 5]]  # nobody, but there was a picture
        print(f"{name}: {sum(line[-1] != '' for line in found)} boxes")
        lines += found
    with open(screen.folder / "boxes.csv", "w", newline="") as file:
        csv.writer(file).writerows([["camera", "seconds", *SIDES, "score"], *lines])
    print("Wrote boxes.csv. It is used the next time too: delete it to look for people again")


def spoken(seconds):
    for unit, size in (("hours", 3600), ("minutes", 60)):
        if seconds >= 2 * size:
            return f"{seconds / size:.1f} {unit}"
    return f"{seconds:.0f} seconds"


def video_seconds(path):
    video = cv2.VideoCapture(str(path))
    return video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
