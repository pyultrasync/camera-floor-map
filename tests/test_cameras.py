"""The page with a plan and six cameras, used the way a person does, in a headless Chrome."""

import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from invented import FLOOR_HEIGHT, FLOOR_WIDTH, HEIGHT, WIDTH, write_matched_shop, write_shop
from playwright.sync_api import expect, sync_playwright

from camera_floor_map import screen
from camera_floor_map.cameras import both_ways, seen_area
from camera_floor_map.fit import fit_perspective, move, read_clicks

EXAMPLE = Path(screen.__file__).with_name("example_cameras")
PLAN, CAMERA = (836, 544), (960, 540)
CLICKS = [read_clicks(EXAMPLE / f"plan_camera-{i}_matched_points.csv") for i in range(1, 7)]
ON_PLAN = 6  # plan pixels, 0.2 m
ON_CAMERA = 6  # camera pixels, of a picture 960 wide


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """The page as the command writes it."""
    opened = []
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("cameras"))
        patch.setattr("sys.argv", ["floor", "cameras"])
        patch.setattr("webbrowser.open", opened.append)
        screen.main()
        assert opened == [Path("linked-cameras.html").resolve().as_uri()]
    return opened[0]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        yield playwright.chromium.launch(channel="chrome")


@pytest.fixture
def page(browser, saved):
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    errors, loaded = [], []
    page.on("pageerror", errors.append)
    page.on("request", lambda request: loaded.append(request.url.split(":")[0]))
    page.goto(saved)
    yield page
    page.close()
    assert errors == []
    assert set(loaded) <= {"file", "data", "blob"}  # nothing from the internet


def drag(page, view, size, start, end):
    box = page.locator(view).bounding_box()
    edge = page.locator(view).evaluate("view => view.clientLeft")
    for place, act in ((start, page.mouse.down), (end, page.mouse.up)):
        across, down = (place[i] / size[i] for i in (0, 1))
        page.mouse.move(
            box["x"] + edge + across * (box["width"] - 2 * edge),
            box["y"] + edge + down * (box["height"] - 2 * edge),
        )
        act()


def marked(page, view, size):
    """Return where the point is drawn, in pixels of the picture, or None where there is none."""
    mark = page.locator(view).locator(".point")
    if mark.is_visible():
        parts = mark.evaluate("mark => [parseFloat(mark.style.left), parseFloat(mark.style.top)]")
        return np.array(parts) * size / 100


def camera(i):
    return f".camera >> nth={i}"


@pytest.mark.parametrize("dragged", range(6))
def test_a_drag_in_one_camera_moves_the_point_on_the_plan_and_in_the_others(page, dragged):
    clicks = CLICKS[dragged]
    others = [fit_perspective(clicks["map"], clicks["camera"]) for clicks in CLICKS]
    for pair in range(0, 24, 4):
        drag(page, camera(dragged), CAMERA, clicks["camera"][pair - 1], clicks["camera"][pair])
        on_plan = marked(page, "#map", PLAN)
        assert np.linalg.norm(on_plan - clicks["map"][pair]) < ON_PLAN
        seen = 0
        for i, other in enumerate(others):
            spot = move([on_plan], other)[0]
            drawn = marked(page, camera(i), CAMERA)
            if drawn is not None:
                seen += 1
                assert np.linalg.norm(drawn - spot) < ON_CAMERA
        expect(page.locator("#count")).to_have_text(re.compile(f"^{seen} of 6 cameras "))


def test_only_the_cameras_that_see_the_spot_light_up(page):
    outlines = page.evaluate("cameras.map(camera => camera.sees)")
    counts = set()
    for spot in np.random.default_rng(5).uniform((5, 5), (831, 539), (60, 2)):
        drag(page, "#map", PLAN, (400, 270), spot)
        depth = [cv2.pointPolygonTest(np.array(line, np.float32), spot, True) for line in outlines]
        if min(map(abs, depth)) < 4:
            continue  # on the line itself
        sees = [d > 0 for d in depth]
        assert [marked(page, camera(i), CAMERA) is not None for i in range(6)] == sees
        dim = page.locator(".camera").evaluate_all("all => all.map(view => view.matches('.blind'))")
        assert dim == [not s for s in sees]
        strong = page.locator("polygon").evaluate_all("all => all.map(line => line.matches('.sees'))")
        assert strong == sees
        counts.add(sum(sees))
    assert {1, 2, 3, 4} <= counts
    for clicks, line in zip(CLICKS, outlines, strict=True):
        for spot in clicks["map"]:
            assert cv2.pointPolygonTest(np.array(line, np.float32), tuple(map(float, spot)), True) > -4


def test_the_floor_behind_a_camera_is_not_seen(page):
    # A level camera at (100, 200) on the map looks towards the top; its horizon is row 50 of a 200 x 200 picture.
    to_picture = {"fit": "perspective", "numbers": [[100, -100, 10000], [0, -50, 15000], [0, -1, 200]]}
    on_map = [(60, 40), (100, 40), (140, 40), (70, 80), (100, 80), (130, 80), (80, 120), (120, 120)]
    to_map, to_camera = both_ways(move(on_map, to_picture), on_map)
    assert (move([(100, 400)], to_picture)[0] == (100, 25)).all()  # a spot behind it falls inside the picture
    outline = np.array(seen_area(to_camera, (200, 200), (200, 500)))
    assert outline[:, 1].min() == 0 and outline[:, 1].max() < 200
    through = "([numbers, place]) => through(numbers, place)"
    assert page.evaluate(through, [to_camera.tolist(), [100, 400]]) is False
    assert page.evaluate(through, [to_map.tolist(), [100, 25]]) is False  # a pixel above the horizon
    assert np.allclose(page.evaluate(through, [to_camera.tolist(), [100, 100]]), (100, 100))


def test_arrow_keys_move_the_point_in_the_view_that_has_the_focus(page):
    for view, size in (("#map", PLAN), (camera(4), CAMERA)):
        before = marked(page, view, size)
        page.locator(view).press("ArrowRight")
        assert np.allclose(marked(page, view, size) - before, (size[0] / 100, 0), atol=0.1)
        page.locator(view).press("ArrowUp")
        assert np.allclose(marked(page, view, size) - before, (size[0] / 100, -size[0] / 100), atol=0.1)


def test_arrow_keys_stop_at_the_edge_and_enter_a_camera_in_the_middle(page):
    drag(page, "#map", PLAN, (400, 270), CLICKS[3]["map"][0])
    for _ in range(100):
        page.locator(camera(3)).press("ArrowRight")
    assert CAMERA[0] - 10 < marked(page, camera(3), CAMERA)[0] <= CAMERA[0]
    assert marked(page, camera(0), CAMERA) is None
    expect(page.locator(camera(0)).locator("video")).to_have_css("opacity", "0.3")
    page.locator(camera(0)).press("ArrowRight")
    assert np.allclose(marked(page, camera(0), CAMERA), (480, 270), atol=0.1)


def test_the_first_key_stops_the_opening(browser, saved):
    page = browser.new_page()
    page.goto(saved)
    page.locator("#map").press("ArrowRight")
    before = marked(page, "#map", PLAN)
    page.wait_for_timeout(300)
    assert np.array_equal(marked(page, "#map", PLAN), before)
    page.close()


def test_the_opening_moves_until_the_first_touch_and_four_cameras_see_it(browser, saved):
    phone = browser.new_context(viewport={"width": 375, "height": 812}, has_touch=True, is_mobile=True)
    page = phone.new_page()
    page.goto(saved)
    expect(page.locator("#count")).to_have_text("4 of 6 cameras see this spot")
    before = marked(page, "#map", PLAN)
    page.wait_for_timeout(500)
    assert 1 < np.linalg.norm(marked(page, "#map", PLAN) - before) < 30
    page.locator(camera(4)).tap()
    after = marked(page, "#map", PLAN)
    assert np.allclose(marked(page, camera(4), CAMERA), (480, 270), atol=3)
    page.wait_for_timeout(300)
    assert np.array_equal(marked(page, "#map", PLAN), after)
    assert page.evaluate("document.documentElement.scrollWidth") == 375
    # a finger that slides up the plan moves the point, and does not scroll the page
    box, finger = page.locator("#map").bounding_box(), phone.new_cdp_session(page)
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"]
    finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y - 10}]})
    for up in range(20, 121, 10):
        finger.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y - up}]})
    finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    assert np.allclose(marked(page, "#map", PLAN), (418, 544 - 120 / box["height"] * 544), atol=3)
    assert page.evaluate("scrollY") == 0
    phone.close()


def test_reduced_motion_opens_with_the_point_at_rest(page):
    before = marked(page, "#map", PLAN)
    page.wait_for_timeout(300)
    assert np.array_equal(marked(page, "#map", PLAN), before)


def test_follow_a_person_boxes_them_in_the_cameras_that_have_them(page):
    walk = json.loads((EXAMPLE / "walk.json").read_text())
    assert len(walk["boxes"]) == 6 and {len(row) for row in walk["boxes"]} == {len(walk["places"])}
    page.evaluate("follow.click(); follow.click()")  # stopped before it began
    page.locator("#follow").click()
    page.wait_for_function("cameras.every(({video}) => video.currentTime > 0)")
    stills = [cv2.imread(str(EXAMPLE / f"camera-{i}.jpg")) for i in range(1, 7)]
    stills = [cv2.resize(still, (560, 316)).astype(int) for still in stills]
    for i in range(6):  # each camera plays its own video
        link = (
            page.locator(camera(i))
            .locator("video")
            .evaluate("""video => {
          const canvas = Object.assign(document.createElement("canvas"), {width: 560, height: 316});
          canvas.getContext("2d").drawImage(video, 0, 0);
          return canvas.toDataURL();
        }""")
        )
        coded = np.frombuffer(base64.b64decode(link.split(",")[1]), np.uint8)
        played = cv2.imdecode(coded, cv2.IMREAD_COLOR)
        assert np.argmin([abs(still - played).mean() for still in stills]) == i
    page.locator("#count").click()  # a touch beside the pictures, as in scrolling, leaves the walk alone
    for second in (1, 4, 7):
        page.wait_for_function(f"walk.places.indexOf(point) >= {second * 10}")
        now, shown, trail = page.evaluate(
            """[walk.places.indexOf(point), cameras.map(({view}) => {
              const box = view.querySelector(".box"), feet = view.querySelector(".point");
              return box.checkVisibility() && [box, feet].map(e => e.getBoundingClientRect().toJSON());
            }), trail.getAttribute("points")]"""
        )
        assert second * 10 <= now <= second * 10 + 5
        assert [bool(s) for s in shown] == [bool(row[now]) for row in walk["boxes"]]
        assert sum(map(bool, shown)) >= 3
        for box, feet in filter(None, shown):  # the point is at the feet: low in the box, or just under it
            assert box["left"] <= feet["x"] + feet["width"] / 2 <= box["right"]
            assert abs(feet["y"] + feet["height"] / 2 - box["bottom"]) < box["height"] * 0.35
        assert len(trail.split()) == min(now + 1, 31)
        assert trail.endswith(",".join(f"{v:g}" for v in walk["places"][now]))
    page.wait_for_function(
        "cameras.every(({video}) => video.currentTime < 1)"
    )  # the next round, all together
    page.locator("#follow").click()
    expect(page.locator("#follow")).to_have_text("Follow a person")
    assert page.evaluate("cameras.every(({video}) => video.paused)")
    expect(page.locator(".box:visible")).to_have_count(0)


def test_the_still_picture_shows_until_the_walk_and_after_it(browser, saved):
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, device_scale_factor=3, reduced_motion="reduce"
    )
    page.goto(saved)
    still = cv2.imread(str(EXAMPLE / "camera-5.jpg")).astype(int)[100:440, 100:800]

    def far_from_still():
        shown = cv2.imdecode(np.frombuffer(page.locator(camera(4)).screenshot(), np.uint8), cv2.IMREAD_COLOR)
        shown = cv2.resize(shown[9:-9, 9:-9], CAMERA, interpolation=cv2.INTER_AREA)  # without the border
        return abs(shown[100:440, 100:800] - still).mean()

    page.add_style_tag(content=".point, .box { visibility: hidden }")
    drag(page, "#map", PLAN, (400, 270), CLICKS[4]["map"][0])
    assert far_from_still() < 4  # the first picture of the video, which is smaller, is at 6
    page.locator("#follow").click()
    page.wait_for_function("cameras[4].video.currentTime > 2")
    assert far_from_still() > 10
    page.locator("#follow").click()
    page.wait_for_timeout(500)
    assert far_from_still() < 4
    page.close()


def test_the_page_is_small_and_credited(page, saved):
    assert Path(saved.removeprefix("file://")).stat().st_size < 2_000_000
    footer = page.locator("footer")
    expect(footer).to_contain_text("PhysicalAI-SmartSpaces by NVIDIA, CC BY 4.0")
    links = footer.locator("a").evaluate_all("all => all.map(a => a.href)")
    sources = (EXAMPLE / "SOURCES.txt").read_text()
    assert len(links) == 2 and all(link in sources for link in links)


SHOP = {"ceiling": 0, "door": 1, "till": 2}  # in the order of the page


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    folder = tmp_path_factory.mktemp("own") / "shop"
    write_matched_shop(folder)
    opened = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.argv", ["floor", "cameras", str(folder)])
        patch.setattr("webbrowser.open", opened.append)
        screen.main()
    assert opened == [(folder / "linked-cameras.html").resolve().as_uri()]
    return folder


@pytest.fixture
def own(browser, shop):
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    page.goto((shop / "linked-cameras.html").as_uri())
    yield page
    page.close()


@pytest.mark.parametrize("dragged", SHOP)
def test_a_drag_in_a_camera_of_your_own_folder_moves_the_point_everywhere(own, shop, dragged):
    clicks = {name: read_clicks(shop / f"plan_{name}_matched_points.csv") for name in SHOP}
    met = 0
    for on_map, on_camera in zip(clicks[dragged]["map"], clicks[dragged]["camera"], strict=True):
        if not (100 < on_map[0] < 900 and 100 < on_map[1] < 600):
            continue  # at the edge of the clicked spots, where a curved fit may end just before the click
        drag(own, camera(SHOP[dragged]), (WIDTH, HEIGHT), (640, 360), on_camera)
        assert np.linalg.norm(marked(own, "#map", (FLOOR_WIDTH, FLOOR_HEIGHT)) - on_map) < 20  # 0.4 m
        for name, i in SHOP.items():
            drawn = marked(own, camera(i), (WIDTH, HEIGHT))
            if drawn is not None and on_map in clicks[name]["map"]:
                met += name != dragged
                there = clicks[name]["camera"][clicks[name]["map"].index(on_map)]
                assert np.linalg.norm(drawn - there) < (
                    20 if name != dragged else 5
                )  # one screen pixel is 4.6
    assert met > 10


def test_a_camera_with_a_curved_fit_sees_only_the_spots_clicked_for_it(own):
    assert own.evaluate("cameras.map(camera => camera.to_map.length)") == [15, 3, 3]
    for spot, sees in (((500, 350), True), ((25, 25), False), ((975, 675), False)):
        drag(own, "#map", (FLOOR_WIDTH, FLOOR_HEIGHT), (400, 300), spot)
        assert (marked(own, camera(0), (WIDTH, HEIGHT)) is not None) == sees
    before = marked(own, "#map", (FLOOR_WIDTH, FLOOR_HEIGHT))
    beside = (258, 180)  # on the floor of the picture, left of the clicked spots
    assert own.evaluate("spot => inside(through(cameras[0].to_map, spot), map.size)", beside)
    drag(own, camera(0), (WIDTH, HEIGHT), beside, beside)
    assert np.array_equal(marked(own, "#map", (FLOOR_WIDTH, FLOOR_HEIGHT)), before)


def test_arrow_keys_cross_a_fisheye_picture(own):
    drag(own, camera(0), (WIDTH, HEIGHT), (640, 360), (640, 360))
    for _ in range(20):
        own.locator(camera(0)).press("ArrowRight")
    assert np.allclose(marked(own, camera(0), (WIDTH, HEIGHT)), (640 + 20 * 12.8, 360), atol=2)


def test_the_seen_area_of_a_large_map_is_outlined_in_its_own_pixels():
    # The picture shows the map at half its size, from (1000, 600) to (2200, 1400).
    to_camera = np.array([[0.5, 0, -500], [0, 0.5, -300], [0, 0, 1]])
    outline = np.array(seen_area(to_camera, (600, 400), (4000, 3000)))
    assert np.allclose(outline.min(axis=0), (1000, 600), atol=5)
    assert np.allclose(outline.max(axis=0), (2200, 1400), atol=5)


def test_your_own_page_names_its_cameras_and_leaves_out_what_belongs_to_the_scene(own):
    assert own.locator(".number").all_inner_texts() == ["ceiling", "door", "till"]
    expect(own.locator("h1")).to_have_text("One floor, all its cameras")
    expect(own.locator("#count")).to_have_text("3 of 3 cameras see this spot")
    assert np.linalg.norm(marked(own, "#map", (FLOOR_WIDTH, FLOOR_HEIGHT)) - (500, 350)) < 100
    expect(own.locator("#follow, footer")).to_have_count(0)
    expect(own.locator(".notes p")).to_have_count(1)
    plan, *around = (own.locator(view).bounding_box()["x"] for view in ("#map", *map(camera, range(3))))
    assert [x < plan for x in around] == [True, True, False]


def test_cameras_that_are_not_matched_are_named(tmp_path, monkeypatch, capsys):
    write_shop(tmp_path / "shop")
    clicks = tmp_path / "shop" / "plan_door_matched_points.csv"
    monkeypatch.setattr("sys.argv", ["floor", "cameras", str(tmp_path / "shop")])
    monkeypatch.setattr("webbrowser.open", lambda link: None)
    screen.main()
    assert "Left out till: " in capsys.readouterr().out
    for name, problem in ((clicks, "No camera is matched"), (tmp_path / "shop" / "plan.png", "plan.png")):
        name.rename(name.with_name(f"other{name.suffix}"))
        with pytest.raises(SystemExit):
            screen.main()
        assert problem in capsys.readouterr().err
