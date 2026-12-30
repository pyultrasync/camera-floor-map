import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import cv2
import invented
import numpy as np
import pytest

from camera_floor_map import screen as screen_module
from camera_floor_map.fit import fit, load, move, read_clicks, write_clicks
from camera_floor_map.screen import Screen, make_server

RECORDED = np.load(Path(__file__).with_name("recorded_clicks.npz"))


@pytest.fixture
def shop(tmp_path):
    invented.write_shop(tmp_path / "shop")
    return tmp_path / "shop"


def blank_picture(path):
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), np.zeros((720, 1280, 3), np.uint8))


def recorded_clicks(case):
    return {side: RECORDED[f"{case}/{side}"].tolist() for side in ("map", "camera")}


@pytest.mark.parametrize("side", ["camera", "map"])
def test_a_point_is_followed_to_the_right_place_in_both_directions(shop, side):
    on_map, on_camera = invented.visible_spots("door")
    here, there = (on_camera, on_map) if side == "camera" else (on_map, on_camera)
    found = [Screen(shop).follow("plan", "door", side, spot.tolist()) for spot in here]
    assert np.median(np.linalg.norm(found - there, axis=1)) < 3


def test_a_large_map_is_followed_as_well_as_a_small_one(shop):
    on_map, on_camera = invented.visible_spots("door")
    pairs = {"map": (on_map[::2] * 5).tolist(), "camera": on_camera[::2].tolist()}
    screen = Screen(shop)
    screen.change_clicks("plan", "door", pairs)
    found = [screen.follow("plan", "door", "map", (spot * 5).tolist()) for spot in on_map]
    assert np.median(np.linalg.norm(found - on_camera, axis=1)) < 3


def test_save_writes_one_fit_for_every_view(tmp_path):
    names = ["cam1", "cam2", "cam3"]
    for name in ["plan", *names]:
        blank_picture(tmp_path / f"{name}.png")
    screen = Screen(tmp_path)
    clicks = recorded_clicks("views")
    screen.change_clicks("plan", "cam1", clicks | {"map": [*clicks["map"], [5, 5]]})
    screen.save("plan", "cam1", names[1:])
    assert (tmp_path / "plan_cam1_matched_points.csv").read_text().endswith("plan,5,5\n")
    assert read_clicks(tmp_path / "plan_cam3_matched_points.csv") == clicks
    assert sorted(path.name for path in tmp_path.glob("*.json")) == [f"{name}_fit.json" for name in names]
    for path in tmp_path.glob("*.json"):
        saved = load(path)
        assert saved["picture_size"] == [1280, 720]
        moved = move(RECORDED["views/probe"], saved)
        assert np.abs(moved - RECORDED["views/moved"]).max() < 5
        assert screen.follow("plan", "cam1", "camera", [640, 400]) == move([[640, 400]], saved)[0].tolist()


def test_each_zone_uses_its_own_fit(tmp_path):
    for name in ("plan", "cam1"):
        blank_picture(tmp_path / f"{name}.png")
    zone = [[700, 100], [1100, 100], [1100, 400], [700, 400]]
    (tmp_path / "cam1_sub_areas.json").write_text(json.dumps([zone]))
    screen = Screen(tmp_path)
    assert screen.state()["zones"] == {"plan": {}, "cam1": {"cam1area1": zone}}
    screen.change_clicks("plan", "cam1", recorded_clicks("forty"))
    assert screen.follow("plan", "cam1", "camera", [900, 220]) is None  # the zone has no pairs yet
    screen.change_clicks("plan", "cam1area1", recorded_clicks("zone"))
    probe = RECORDED["zone/probe"].tolist()
    found = [screen.follow("plan", "cam1", "camera", point) for point in probe]
    assert np.abs(found - RECORDED["zones/moved"]).max() < 5
    back = [
        screen.follow("plan", "cam1", "map", point) for point in ([700, 480], found[probe.index([900, 220])])
    ]
    assert np.abs(np.subtract(back[1], [900, 220])).max() < 5


def test_a_camera_can_take_the_place_of_the_map(shop):
    (from_map, door), (also_map, till) = (invented.visible_spots(name) for name in ("door", "till"))
    both = [
        (door[i].tolist(), till[j].tolist())
        for i, spot in enumerate(from_map)
        for j, other in enumerate(also_map)
        if (spot == other).all()
    ]
    write_clicks(
        shop / "till_door_matched_points.csv",
        "door",
        {"map": [b for _, b in both], "camera": [a for a, _ in both]},
    )
    screen = Screen(shop)
    found = [screen.follow("till", "door", "camera", a) for a, _ in both]
    assert np.median(np.linalg.norm(np.subtract(found, [b for _, b in both]), axis=1)) < 15


def test_no_fit_from_fewer_than_8_pairs(shop):
    screen = Screen(shop)
    clicks = read_clicks(shop / "plan_door_matched_points.csv")
    few = {side: points[::8][:7] for side, points in clicks.items()}
    assert screen.change_clicks("plan", "door", few) == {"error": None, "errors": []}
    assert screen.follow("plan", "door", "camera", [600, 400]) is None
    with pytest.raises(ValueError, match="needs 8 pairs"):
        screen.save("plan", "door", [])
    assert not list(shop.glob("*.json"))
    enough = {side: points[::8][:8] for side, points in clicks.items()}
    assert screen.change_clicks("plan", "door", enough)["error"] > 0
    screen.save("plan", "door", [])
    assert [path.name for path in shop.glob("*.json")] == ["door_fit.json"]


def test_a_folder_saved_by_the_lens_tool_offers_its_corrected_picture(tmp_path):
    for name in ("plan.png", "door/door.jpg", "door/door_corrected.png", "till/till.jpg"):
        blank_picture(tmp_path / name)
    assert Screen(tmp_path).state()["pictures"] == {
        "door": "door_corrected.png",
        "plan": "plan.png",
        "till": "till.jpg",
    }


def test_a_folder_without_two_pictures_is_refused(tmp_path):
    blank_picture(tmp_path / "plan.png")
    with pytest.raises(ValueError, match="needs a floor map and a camera picture"):
        Screen(tmp_path)


@pytest.mark.parametrize("headers", [{"Host": "example.com"}, {"Origin": "http://example.com"}])
def test_other_web_sites_are_refused(shop, headers):
    with make_server(Screen(shop)) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}).start()
        try:
            for method, path in (("GET", "/state"), ("POST", "/save")):
                connection = HTTPConnection(*server.server_address)
                body = json.dumps({"map_name": "plan", "view": "door", "also": []})
                connection.request(method, path, body, headers)
                assert connection.getresponse().status == 403
                connection.close()
        finally:
            server.shutdown()
    assert not list(shop.glob("*.json"))


def test_commands_open_the_screen(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    shown = []
    monkeypatch.setattr(screen_module, "show", shown.append)
    monkeypatch.setattr("sys.argv", ["floor", "demo"])
    screen_module.main()
    shown[0].change_clicks("plan", "reading-room", {"map": [[1, 2]], "camera": []})
    screen_module.main()  # the second time keeps the pairs of the first
    monkeypatch.setattr("sys.argv", ["floor", "open", "reading-room"])
    screen_module.main()
    for screen in shown:
        assert screen.open_clicks("plan", "reading-room")["clicks"] == {"map": [[1, 2]], "camera": []}
    monkeypatch.setattr("sys.argv", ["floor", "open", "nowhere"])
    with pytest.raises(SystemExit):
        screen_module.main()
    assert "needs a floor map" in capsys.readouterr().err


def test_the_real_example_is_as_accurate_as_the_readme_says():
    example = Path(screen_module.__file__).with_name("example")
    clicks = read_clicks(example / "plan_reading-room_matched_points.csv")
    fitted, errors = fit(clicks["camera"], clicks["map"])
    feet = np.array(errors) * 50 / 476  # the drawn scale: 50 feet are 476 pixels
    assert fitted["fit"] == "perspective"
    assert round(np.median(feet), 1) == 0.4
    assert round(feet.max(), 1) == 0.7
