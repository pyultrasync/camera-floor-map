"""The clicks file and the curved fit do what an earlier version of this tool did, recorded on invented clicks."""

from pathlib import Path

import invented
import numpy as np
import pytest

from camera_floor_map.fit import (
    fit,
    fit_curved,
    fit_meeting_point,
    fit_perspective,
    footprints,
    left_out_errors,
    meeting_point,
    move,
    read_clicks,
    write_clicks,
)

RECORDED = np.load(Path(__file__).with_name("recorded_clicks.npz"))
CASES = ["forty", "twenty", "fifteen", "views", "camera_as_map", "zone"]


def recorded(case):
    return RECORDED[f"{case}/camera"], RECORDED[f"{case}/map"]


@pytest.mark.parametrize("case", CASES)
def test_fit_moves_points_as_recorded(case):
    fitted = fit_curved(*recorded(case))
    probe, expected = RECORDED[f"{case}/probe"], RECORDED[f"{case}/moved"]
    assert np.abs(move(probe, fitted) - expected).max() < 1


@pytest.mark.parametrize("case", CASES)
def test_clicks_file_is_the_recorded_one(case, tmp_path):
    camera, on_map = recorded(case)
    _, _, view = str(RECORDED[f"{case}/clicks_name"]).removesuffix("_matched_points.csv").partition("_")
    text = str(RECORDED[f"{case}/clicks_text"])
    path = tmp_path / "clicks.csv"
    write_clicks(path, view, {"map": on_map.tolist(), "camera": camera.tolist()})
    assert path.read_bytes().decode() == text
    assert read_clicks(path) == {"map": on_map.tolist(), "camera": camera.tolist()}


def test_clicks_without_a_partner_are_kept(tmp_path):
    clicks = {"map": [[1, 2], [3, 4], [5, 6]], "camera": [[7, 8]]}
    write_clicks(tmp_path / "clicks.csv", "door", clicks)
    assert read_clicks(tmp_path / "clicks.csv") == clicks
    assert read_clicks(tmp_path / "none.csv") == {"map": [], "camera": []}


@pytest.mark.parametrize("width", [1280, 1920, 3840])
def test_a_wide_camera_picture_is_fitted_as_well_as_a_small_one(width):
    on_map, _ = invented.visible_spots("door")
    pixels = invented.seen("door", np.column_stack([on_map, np.zeros(len(on_map))]))
    camera = np.rint(pixels * width / 1280)
    moved = move(camera, fit_curved(camera[::2], on_map[::2]))
    assert np.linalg.norm(moved - on_map, axis=1).max() < 10


@pytest.mark.parametrize("camera", ["door", "till"])
@pytest.mark.parametrize("rows", [(4, 6, 8, 10), (6, 8, 10)])
def test_clicks_along_a_few_rows_fit_the_floor_between_them(camera, rows):
    on_map, on_camera = invented.visible_spots(camera)
    row = on_map[:, 1] / invented.METRE
    clicked, between = np.isin(row, rows), (row >= rows[0]) & (row <= rows[-1])
    moved = move(on_camera[between], fit_curved(on_camera[clicked], on_map[clicked]))
    assert np.linalg.norm(moved - on_map[between], axis=1).max() < 20


def shop_through_a_lens(curve):
    """The door camera's floor spots, with this much lens curve left in the picture."""
    on_map, _ = invented.visible_spots("door")
    middle = np.array([invented.WIDTH, invented.HEIGHT]) / 2
    ray = (invented.seen("door", np.column_stack([on_map, np.zeros(len(on_map))])) - middle) / middle[0]
    return np.rint(ray * (1 + curve * (ray**2).sum(axis=1, keepdims=True)) * middle[0] + middle), on_map


@pytest.mark.parametrize(("curve", "kept", "largest"), [(0, "perspective", 3), (-0.3, "curved", 15)])
def test_the_fit_that_suits_the_picture_is_kept(curve, kept, largest):
    camera, on_map = shop_through_a_lens(curve)
    fitted, errors = fit(camera[::2], on_map[::2])
    assert fitted["fit"] == kept
    assert len(errors) == len(camera[::2])
    assert np.linalg.norm(move(camera, fitted) - on_map, axis=1).max() < largest


def test_eight_pairs_fit_the_whole_floor():
    camera, on_map = shop_through_a_lens(0)
    few = np.linspace(0, len(camera) - 1, 8).astype(int)
    fitted, _ = fit(camera[few], on_map[few])
    assert np.linalg.norm(move(camera, fitted) - on_map, axis=1).max() < 10
    assert fit(camera[few[:7]], on_map[few[:7]]) is None


@pytest.mark.parametrize("beside", [0, 1])
def test_pairs_along_one_line_give_no_fit(beside):
    camera, on_map = shop_through_a_lens(0)
    row = np.flatnonzero(on_map[:, 1] == 8 * invented.METRE)
    chosen = np.append(row, np.flatnonzero(on_map[:, 1] != 8 * invented.METRE)[:beside])
    assert len(chosen) >= 8
    assert fit(camera[chosen], on_map[chosen]) is None


def nearly_one_line(spots):
    """The row of tiles 8 metres down, each click up to a pixel beside its spot."""
    _, on_map = shop_through_a_lens(0)
    row = spots[on_map[:, 1] == 8 * invented.METRE]
    return row + np.random.default_rng(1).integers(-1, 2, row.shape)


@pytest.mark.parametrize("sides", [("camera", "map"), ("camera",), ("map",)])
def test_pairs_nearly_along_one_line_in_either_picture_give_no_fit(sides):
    camera, on_map = shop_through_a_lens(0)
    count = len(nearly_one_line(on_map))
    assert count >= 8
    spread = np.linspace(0, len(camera) - 1, count).astype(int)
    points = nearly_one_line(camera) if "camera" in sides else camera[spread]
    targets = nearly_one_line(on_map) if "map" in sides else on_map[spread]
    assert fit(points, targets) is None


@pytest.mark.parametrize("different", [3, 4, 5])
def test_a_few_spots_clicked_again_and_again_give_no_fit(different):
    camera, on_map = shop_through_a_lens(0)
    again = np.tile([0, 20, 60, 100, 30][:different], 5)
    assert fit(camera[again], on_map[again]) is None


def test_two_rows_of_tiles_are_wide_enough():
    camera, on_map = shop_through_a_lens(0)
    rows = np.isin(on_map[:, 1] / invented.METRE, (8, 9))
    fitted, _ = fit(camera[rows], on_map[rows])
    assert np.linalg.norm(move(camera, fitted) - on_map, axis=1).max() < 20


@pytest.mark.parametrize("case", CASES)
def test_no_recorded_set_is_refused(case):
    assert fit(*recorded(case))


def test_left_out_errors_show_a_wrong_pair():
    camera, on_map = recorded("forty")
    wrong = on_map.copy()
    wrong[17] += 60
    for solve in (fit_perspective, fit_curved):
        assert np.median(left_out_errors(solve, camera, on_map)) < 3
        assert left_out_errors(solve, camera, wrong)[17] > 50


@pytest.mark.parametrize("anchor, y", [("bottom", 60), ("centre", 40), ("top", 20)])
def test_footprints_moves_the_anchor_of_each_box(anchor, y):
    twice = {"fit": "perspective", "numbers": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}
    boxes = [(10, 20, 30, 60), (110, 20, 130, 60)]
    assert footprints(boxes, anchor, twice).tolist() == [[40, 2 * y], [240, 2 * y]]
    assert len(footprints([], anchor, twice)) == 0  # a picture with nobody in it


def test_an_unknown_anchor_is_an_error():
    with pytest.raises(ValueError, match="bottom, centre or top, not middle"):
        footprints([(0, 0, 1, 1)], "middle", {})


def test_the_bottom_of_a_persons_box_lands_at_their_feet():
    on_map, on_camera = invented.visible_spots("door")
    fitted, _ = fit(on_camera, on_map)
    boxes = [invented.box_around(np.vstack(invented.person("door", *person))) for person in invented.PEOPLE]
    feet = np.array(invented.PEOPLE)[:, :2]
    off = np.linalg.norm(footprints(boxes, "bottom", fitted) / invented.METRE - feet, axis=1)
    # The box ends at the near side of the body. Of 821 drawn people, 19 of 20 were within 0.11 m more.
    assert off.max() < invented.BODY_WIDTH / 2 + 0.11


def test_seen_from_above_the_line_to_the_vanishing_point_finds_the_feet():
    on_map, on_camera = invented.visible_spots("ceiling")
    fitted, _ = fit(on_camera, on_map)
    boxes = [
        invented.box_around(np.vstack(invented.person("ceiling", *each))) for each in invented.PEOPLE_BELOW
    ]
    feet = np.array(invented.PEOPLE_BELOW)[:, :2]
    straight_down = (invented.WIDTH / 2, invented.HEIGHT / 2)

    def off(vanishing_point=None):
        return np.linalg.norm(
            footprints(boxes, "bottom", fitted, vanishing_point) / invented.METRE - feet, axis=1
        )

    assert np.median(off()) > 1
    assert off(straight_down).max() < invented.BODY_WIDTH / 2 + 0.11
    # Found by eye, the point is easily this far off.
    assert off(np.add(straight_down, (20, -20))).max() < invented.BODY_WIDTH / 2 + 0.2


@pytest.mark.parametrize(
    "vanishing_point, expected",
    [
        ((20, 200), (20, 60)),
        ((20, -200), (20, 20)),
        ((220, 40), (30, 40)),
        ((25, 45), (20, 40)),
        ((60, 80), (30, 50)),
    ],
)
def test_the_feet_are_where_the_line_to_the_vanishing_point_leaves_the_box(vanishing_point, expected):
    same = {"fit": "perspective", "numbers": np.eye(3)}
    assert footprints([(10, 20, 30, 60)], "bottom", same, vanishing_point)[0] == pytest.approx(expected)


def test_a_vanishing_point_is_only_for_the_feet():
    with pytest.raises(ValueError, match="goes with the anchor bottom"):
        footprints([(0, 0, 1, 1)], "top", {}, (5, 5))


def vertical_edges(camera):
    corners = [(5, 8), (8, 3), (12, 8)]
    return [invented.seen(camera, np.array([(x, y, 0), (x, y, 1.4)]) * invented.METRE) for x, y in corners]


def test_vertical_edges_meet_right_below_a_ceiling_camera():
    edges = vertical_edges("ceiling")
    below = (invented.WIDTH / 2, invented.HEIGHT / 2)
    assert meeting_point(edges[:2]) == pytest.approx(below, abs=0.2)
    assert meeting_point(edges) == pytest.approx(below, abs=0.2)


@pytest.mark.parametrize(
    "edges",
    [
        [[(100, 0), (100, 50)], [(300, 0), (300, 50)]],
        [[(20, 10), (40, 50)], [(20, 10), (40, 50)]],
        [[(20, 10), (40, 50)]],
        [[(100, 0), (101, 200)], [(900, 0), (898, 200)], [(500, 0), (501, 200)]],
    ],
    ids=["parallel", "the same edge twice", "one edge", "a level wall camera"],
)
def test_edges_that_do_not_settle_a_point_are_an_error(edges):
    with pytest.raises(ValueError, match="do not settle one point"):
        meeting_point(edges)


def drawn_fit(monkeypatch, look_at, focal=620):
    """Return the exact fit from the map to the camera, for a camera 6 m up, and the pixel where its vertical lines meet."""
    monkeypatch.setitem(invented.CAMERAS, "drawn", ((0, 14), look_at, focal))
    matrix = invented.camera_matrix("drawn")
    return matrix[:, [0, 1, 3]], matrix[:2, 2] / matrix[2, 2]


SIZE = invented.WIDTH, invented.HEIGHT


@pytest.mark.parametrize("focal", [560, 2000])
@pytest.mark.parametrize("look_at", [(8, 8), (85, -45), (0.5, 13.5), (0, 13.999)])
def test_a_fit_tells_where_vertical_lines_meet(monkeypatch, look_at, focal):
    to_camera, below = drawn_fit(monkeypatch, look_at, focal)
    assert fit_meeting_point(to_camera, SIZE) == pytest.approx(below, rel=0.01)


def test_a_view_straight_down_needs_no_exact_clicks(monkeypatch):
    monkeypatch.setitem(invented.CAMERAS, "drawn", ((10, 7), (10, 6.999), 620))
    spots = [(5, 4), (15, 4), (10, 5), (6, 7), (14, 7), (10, 9), (5, 10), (15, 10)]
    on_map = np.multiply(spots, invented.METRE)
    clicks = invented.seen("drawn", np.column_stack([on_map, np.zeros(8)]))
    for seed in range(20):
        off = np.random.default_rng(seed).normal(0, 2, clicks.shape)
        to_camera = fit_perspective(on_map, clicks + off)["numbers"]
        assert np.linalg.norm(fit_meeting_point(to_camera, SIZE) - np.divide(SIZE, 2)) < 200


def test_a_fit_that_is_not_that_of_a_camera_has_no_meeting_point(monkeypatch):
    to_camera, _ = drawn_fit(monkeypatch, (8, 8))
    assert fit_meeting_point(to_camera * [1.05, 1, 1], SIZE) is not None
    assert fit_meeting_point(to_camera * [1.4, 1, 1], SIZE) is None


def test_a_camera_that_looks_up_a_little_has_no_meeting_point_in_front(monkeypatch):
    to_camera, _ = drawn_fit(monkeypatch, (8, 8))
    middle = invented.HEIGHT / 2
    turn = np.radians(40)  # up from a view of 31 degrees down, about the picture's middle row
    lens = np.array([[620, 0, invented.WIDTH / 2], [0, 620, middle], [0, 0, 1.0]])
    up = np.array([[1, 0, 0], [0, np.cos(turn), np.sin(turn)], [0, -np.sin(turn), np.cos(turn)]])
    looking_up = lens @ up @ np.linalg.inv(lens) @ to_camera
    assert fit_meeting_point(looking_up, SIZE) is None
    assert fit_meeting_point(lens @ up.T @ np.linalg.inv(lens) @ to_camera, SIZE) is not None
