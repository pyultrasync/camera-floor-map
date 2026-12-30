"""The clicks file and the curved fit do what an earlier version of this tool did, recorded on invented clicks."""

from pathlib import Path

import invented
import numpy as np
import pytest

from camera_floor_map.fit import (
    fit,
    fit_curved,
    fit_perspective,
    footprints,
    left_out_errors,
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
