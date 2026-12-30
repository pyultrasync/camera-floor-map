"""The clicks file and the fit do what an earlier version of this tool did, recorded on invented clicks."""

from pathlib import Path

import numpy as np
import pytest

from camera_floor_map import invented
from camera_floor_map.fit import fit, left_out_errors, move, read_clicks, write_clicks

RECORDED = np.load(Path(__file__).with_name("recorded_clicks.npz"))
CASES = ["forty", "twenty", "fifteen", "views", "camera_as_map", "zone"]


def recorded(case):
    return RECORDED[f"{case}/camera"], RECORDED[f"{case}/map"]


@pytest.mark.parametrize("case", CASES)
def test_fit_moves_points_as_recorded(case):
    fitted = fit(*recorded(case))
    probe, expected = RECORDED[f"{case}/probe"], RECORDED[f"{case}/moved"]
    assert fitted.shape == RECORDED[f"{case}/fit"].shape == (15, 2)
    assert np.abs(move(probe, fitted) - expected).max() < 1
    # A saved fit holds its numbers in the recorded order: the recorded one works here too.
    assert np.abs(move(probe, RECORDED[f"{case}/fit"]) - expected).max() < 1e-6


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
    moved = move(camera, fit(camera[::2], on_map[::2]))
    assert np.linalg.norm(moved - on_map, axis=1).max() < 10


@pytest.mark.parametrize("camera", ["door", "till"])
@pytest.mark.parametrize("rows", [(4, 6, 8, 10), (6, 8, 10)])
def test_clicks_along_a_few_rows_fit_the_floor_between_them(camera, rows):
    on_map, on_camera = invented.visible_spots(camera)
    row = on_map[:, 1] / invented.METRE
    clicked, between = np.isin(row, rows), (row >= rows[0]) & (row <= rows[-1])
    moved = move(on_camera[between], fit(on_camera[clicked], on_map[clicked]))
    assert np.linalg.norm(moved - on_map[between], axis=1).max() < 20


def test_left_out_errors_are_small_for_good_pairs_and_show_a_wrong_one():
    camera, on_map = recorded("forty")
    assert np.median(left_out_errors(camera, on_map)) < 3
    wrong = on_map.copy()
    wrong[17] += 60
    assert left_out_errors(camera, wrong)[17] > 50
