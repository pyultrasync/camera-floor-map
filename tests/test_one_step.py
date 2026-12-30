"""A fit on a straightened picture and its lens map, joined, do the same as straightening each point first."""

import invented
import numpy as np
import pytest

from camera_floor_map.fit import fit, footprints, load, move
from camera_floor_map.one_step import one_step

WIDTH, HEIGHT = 1200, 900  # the camera's own picture; the straightened one is 1280 x 720
MIDDLE = np.array([WIDTH / 2, HEIGHT / 2])


def through_the_lens(straightened):
    """Return where a wide ceiling lens puts pixels of the straightened picture."""
    away = np.asarray(straightened, float) - [invented.WIDTH / 2, invented.HEIGHT / 2]
    distance = np.maximum(np.linalg.norm(away, axis=-1, keepdims=True), 1e-9)
    return MIDDLE + away / distance * 480 * np.arctan(distance / 300)


@pytest.fixture(scope="module")
def ceiling():
    """The lens map, the fit on the straightened picture, and the two joined."""
    x, y = np.meshgrid(np.arange(invented.WIDTH), np.arange(invented.HEIGHT))
    lens_map = through_the_lens(np.dstack([x, y])).astype(np.float32)
    on_map, on_camera = invented.visible_spots("ceiling")
    fitted = fit(on_camera, on_map)[0] | {"picture_size": [invented.WIDTH, invented.HEIGHT]}
    return lens_map, fitted, one_step(lens_map, fitted, WIDTH, HEIGHT)


def test_one_step_is_the_same_as_two(ceiling):
    _, fitted, joined = ceiling
    straightened = np.random.default_rng(0).uniform([10, 10], [1269, 709], (2000, 2))
    points = through_the_lens(straightened)
    assert np.abs(move(points, joined) - move(straightened, fitted)).max() < 0.05


def test_a_cropped_lens_map_is_joined_too(ceiling):
    lens_map, fitted, joined = ceiling
    left, top = 200, 100
    cut = lens_map[top:-top, left:-left]
    numbers = np.array(fitted["numbers"]) @ [[1, 0, left], [0, 1, top], [0, 0, 1]]
    joined_cut = one_step(cut, fitted | {"numbers": numbers, "picture_size": [880, 520]}, WIDTH, HEIGHT)
    kept = ~np.isnan(joined_cut)
    assert np.abs(joined_cut[kept] - joined[kept]).max() < 0.05
    x, y = through_the_lens([left - 5, 360]).astype(int)
    assert np.isnan(joined_cut[y, x]).all() and not np.isnan(joined[y, x]).any()


def test_a_saved_one_reads_the_feet_from_boxes_in_the_cameras_own_picture(ceiling, tmp_path):
    np.save(tmp_path / "ceiling_floor.npy", ceiling[2])
    joined = load(tmp_path / "ceiling_floor.npy")
    people = [np.vstack(invented.person("ceiling", *each)) for each in invented.PEOPLE_BELOW]
    boxes = [invented.box_around(through_the_lens(each)) for each in people]
    feet = np.array(invented.PEOPLE_BELOW)[:, :2]
    off = np.linalg.norm(footprints(boxes, "bottom", joined, MIDDLE) / invented.METRE - feet, axis=1)
    assert off.max() < invented.BODY_WIDTH / 2 + 0.15


def test_there_is_no_value_where_the_straightened_picture_does_not_reach(ceiling):
    outside = [(2, 2), (600, 5), (-1, 450), (1201, 450)]
    assert np.isnan(move(outside, ceiling[2])).all()


def test_a_box_that_ends_at_the_border_reads_the_last_pixel():
    x, y = np.meshgrid(np.arange(6.0), np.arange(4.0))
    table = np.dstack([x, y])
    assert footprints([(1, 1, 3, 4)], "bottom", table).tolist() == [[2, 3]]
    assert move([(6, 1), (6, 4)], table).tolist() == [[5, 1], [5, 3]]
    assert np.isnan(move([(6.1, 1), (2, 4.1), (-0.1, 1)], table)).all()


def test_there_is_no_value_above_the_horizon(monkeypatch):
    monkeypatch.setitem(invented.CAMERAS, "low", ((0, 14), (40, -20), 620))
    to_floor = np.linalg.inv(invented.camera_matrix("low")[:, [0, 1, 3]])
    x, y = np.meshgrid(np.arange(1280.0), np.arange(720.0))
    plain = np.dstack([x, y])
    half_turn = [[-1, 0, 1279], [0, -1, 719], [0, 0, 1]]
    # A fit is as good with all its numbers turned negative, and the lens map may turn the picture upside down.
    for lens_map, numbers in (
        (plain, to_floor),
        (plain, -to_floor),
        (plain[::-1, ::-1], to_floor @ half_turn),
    ):
        fitted = {"fit": "perspective", "numbers": numbers, "picture_size": [1280, 720]}
        joined = one_step(lens_map, fitted, 1280, 720)
        assert np.isnan(joined[:280]).all()
        assert not np.isnan(joined[300:]).any()


def test_a_fit_made_on_another_picture_is_an_error(ceiling):
    lens_map, fitted, _ = ceiling
    with pytest.raises(ValueError, match="1200, 900.*1280, 720"):
        one_step(lens_map, fitted | {"picture_size": [WIDTH, HEIGHT]}, WIDTH, HEIGHT)
