"""Use the page the way a person does, in a headless Chrome."""

import threading

import invented
import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright

from camera_floor_map.fit import read_clicks
from camera_floor_map.screen import Screen, make_server


@pytest.fixture
def shop(tmp_path):
    invented.write_shop(tmp_path / "shop")
    return tmp_path / "shop"


@pytest.fixture
def page(shop):
    with make_server(Screen(shop)) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever).start()
        try:
            page = playwright.chromium.launch(channel="chrome").new_page(
                viewport={"width": 1400, "height": 800}
            )
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            expect(page.locator("#next")).to_contain_text("58 pairs")
            yield page
        finally:
            server.shutdown()


def spot(page, side, point):
    """Return where a picture point is on the screen."""
    box = page.locator(f"#{side}").bounding_box()
    scale, left, top = page.evaluate(f"[sides.{side}.scale, sides.{side}.left, sides.{side}.top]")
    return box["x"] + left + (point[0] + 0.5) * scale, box["y"] + top + (point[1] + 0.5) * scale


def click(page, side, point):
    page.mouse.click(*spot(page, side, point))


def saved(page, shop, view="door"):
    page.evaluate("saved")
    return read_clicks(shop / f"plan_{view}_matched_points.csv")


def test_click_pairs_until_there_is_a_fit_and_save_it(page, shop):
    page.locator("#view-name").select_option("till")
    expect(page.locator("#next")).to_contain_text("0 pairs")
    page.evaluate("saved")  # the new picture is there
    on_map, on_camera = invented.visible_spots("till")
    on_map, on_camera = on_map[::7], on_camera[::7]
    assert len(on_map) == 17
    for i in range(17):
        click(page, "map", on_map[i])
        expect(page.locator("#next")).to_have_text(f"Now click point {i + 1} on the camera picture.")
        click(page, "camera", on_camera[i])
        text = f"so {7 - i} more" if i < 7 else "Typical error"
        expect(page.locator("#error")).to_contain_text(text)
    clicks = saved(page, shop, "till")
    # A screen pixel covers more than one picture pixel here, so a click can be a pixel or two beside the spot.
    assert np.abs(np.subtract(clicks["map"], on_map)).max() <= 2
    assert np.abs(np.subtract(clicks["camera"], on_camera)).max() <= 2
    page.locator("#save").click()
    expect(page.locator("#message")).to_contain_text("Saved till_fit.json")
    assert (shop / "till_fit.json").exists()


def test_undo_drag_and_clear(page, shop):
    before = saved(page, shop)
    error = page.locator("#error").inner_text()
    x, y = before["map"][5]
    page.mouse.move(*spot(page, "map", (x, y)))
    page.mouse.down()
    page.mouse.move(*spot(page, "map", (x + 30, y + 40)), steps=5)
    page.mouse.up()
    after = saved(page, shop)
    assert np.abs(np.subtract(after["map"][5], (x + 30, y + 40))).max() <= 2
    assert after["map"][:5] + after["map"][6:] == before["map"][:5] + before["map"][6:]
    expect(page.locator("#error")).not_to_have_text(error)
    click(page, "camera", (700, 100))
    assert len(saved(page, shop)["camera"]) == len(before["camera"]) + 1
    page.locator("#clear").click()
    assert saved(page, shop) == {"map": [], "camera": []}
    page.keyboard.press("ControlOrMeta+z")
    page.locator("#undo").click()
    assert saved(page, shop) == after
    page.locator("#undo").click()
    assert saved(page, shop) == before
    expect(page.locator("#undo")).to_be_disabled()


@pytest.mark.parametrize("side", ["map", "camera"])
def test_pointing_in_one_picture_marks_the_same_place_in_the_other(page, side):
    on_map, on_camera = invented.visible_spots("door")
    middle = 40
    here, there = (on_map, on_camera) if side == "map" else (on_camera, on_map)
    other = "camera" if side == "map" else "map"
    page.mouse.move(*spot(page, side, here[middle]))
    found = page.wait_for_function(f"!asking && sides.{other}.found").json_value()
    assert np.abs(np.subtract(found, there[middle])).max() < 8
    page.mouse.move(5, 5)
    page.wait_for_function(f"!asking && !sides.{other}.found")


def test_a_pair_that_is_far_off_turns_yellow(page, shop):
    clicks = saved(page, shop)
    colour = """([side, i]) => { const {scale, left, top} = sides[side], [x, y] = clicks[side][i];
        const at = [left + (x + 0.5) * scale, top + (y + 0.5) * scale - 7].map(n => Math.round(n * devicePixelRatio));
        return [...byId(side).getContext('2d').getImageData(...at, 1, 1).data].slice(0, 3); }"""
    dark, yellow = [32, 36, 44], [255, 210, 31]
    assert page.evaluate(colour, ["map", 20]) == dark
    x, y = clicks["map"][20]
    page.mouse.move(*spot(page, "map", (x, y)))
    page.mouse.down()
    page.mouse.move(*spot(page, "map", (x + 60, y)), steps=5)
    page.mouse.up()
    expect(page.locator("#error")).to_contain_text("Yellow pairs are far off")
    assert page.evaluate(colour, ["map", 20]) == page.evaluate(colour, ["camera", 20]) == yellow
    assert page.evaluate(colour, ["map", 40]) == dark


def test_spots_nearly_on_one_line_are_not_fitted(page, shop):
    page.locator("#view-name").select_option("till")
    expect(page.locator("#next")).to_contain_text("0 pairs")
    on_map, on_camera = invented.visible_spots("till")
    row = np.flatnonzero(on_map[:, 1] == 10 * invented.METRE)[::2]
    assert len(row) >= 8
    for on_the_map, on_the_camera in zip(on_map[row], on_camera[row], strict=True):
        click(page, "map", on_the_map)
        click(page, "camera", on_the_camera)
    expect(page.locator("#error")).to_contain_text("nearly on one line")
    page.locator("#save").click()
    expect(page.locator("#message")).to_contain_text("Not saved")
    assert not (shop / "till_fit.json").exists()


def test_zoom_and_move_keep_clicks_on_the_right_spot(page, shop):
    page.mouse.move(*spot(page, "camera", (500, 400)))
    page.mouse.wheel(0, -800)
    page.wait_for_function("sides.camera.scale > 3")
    x, y = spot(page, "camera", (500, 400))
    page.mouse.move(x + 60, y + 30)
    page.mouse.down()
    page.mouse.move(x + 160, y + 80, steps=5)
    page.mouse.up()
    moved = spot(page, "camera", (500, 400))
    assert np.allclose(moved, (x + 100, y + 50), atol=1)
    assert len(saved(page, shop)["camera"]) == 58  # moving the picture adds no point
    click(page, "camera", (510, 410))
    assert saved(page, shop)["camera"][-1] == [510, 410]
    page.locator("[data-whole=camera]").click()
    assert page.evaluate("sides.camera.scale") < 1


def test_a_click_on_a_point_says_why_nothing_was_added(page, shop):
    before = saved(page, shop)
    click(page, "map", before["map"][20])
    expect(page.locator("#message")).to_contain_text("Point 21 is already here")
    assert saved(page, shop) == before


def test_pictures_are_refitted_when_their_room_changes(page):
    height = page.evaluate("byId('map').clientHeight")
    page.locator("#sharing summary").click()
    page.wait_for_function(f"byId('map').clientHeight < {height}")
    page.wait_for_function("byId('map').height === byId('map').clientHeight * devicePixelRatio")
    page.locator("[data-zoom=camera]").first.click()
    zoomed = page.evaluate("sides.camera.scale")
    page.locator("#sharing summary").click()
    page.wait_for_function(f"byId('map').height === {height} * devicePixelRatio")
    assert page.evaluate("[sides.camera.scale, sides.map.whole]") == [zoomed, True]


def test_magnifier_shows_the_picture_under_the_pointer(page):
    # The middle of the orange mat is one colour, so the magnifier is too, except for the tile lines.
    x, y = spot(page, "map", (75, 575))
    page.mouse.move(x, y)
    page.wait_for_function("sides.map.pointer")
    beside = """([x, y]) => { const box = byId('map').getBoundingClientRect(), sharp = devicePixelRatio;
        return [...byId('map').getContext('2d').getImageData(
          (x - box.x + 94 + 20) * sharp, (y - box.y + 20) * sharp, 1, 1).data].slice(0, 3); }"""
    assert np.abs(np.subtract(page.evaluate(beside, [x, y]), (232, 142, 92))).max() < 12


def test_one_set_of_clicks_for_several_views(page, shop):
    page.locator("#sharing summary").click()
    page.locator("#others input[value=till]").check()
    page.locator("#save").click()
    expect(page.locator("#message")).to_contain_text("door_fit.json, till_fit.json")
    assert saved(page, shop, "till") == saved(page, shop, "door")


def test_a_camera_picture_in_place_of_the_map(page, shop):
    page.locator("#map-name").select_option("till")
    expect(page.locator("#next")).to_contain_text("0 pairs")
    assert page.locator("#view-name option").all_inner_texts() == ["door (door.jpg)"]
    click(page, "map", (600, 400))
    page.evaluate("saved")
    assert (shop / "till_door_matched_points.csv").read_text().startswith("plan,")


def test_a_clicks_file_that_cannot_be_read_is_left_alone(page, shop):
    broken = shop / "plan_till_matched_points.csv"
    broken.write_text("plan,not a number,5\n")
    page.locator("#view-name").select_option("till")
    expect(page.locator("#message")).to_contain_text("not a number")
    click(page, "map", (300, 300))
    page.evaluate("saved")
    expect(page.locator("#undo")).to_be_disabled()
    assert broken.read_text() == "plan,not a number,5\n"
    page.locator("#view-name").select_option("door")
    expect(page.locator("#next")).to_contain_text("58 pairs")
