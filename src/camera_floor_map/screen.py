"""The clicking screen: one local page, and the commands of the tool."""

import argparse
import json
import shutil
import webbrowser
from contextlib import suppress
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from camera_floor_map.cameras import make_page, matched_cameras
from camera_floor_map.detector import write_boxes
from camera_floor_map.fit import FEWEST_PAIRS, fit, move, read_clicks, write_clicks
from camera_floor_map.people import beside_themselves, find_people, moments, write_people

EXAMPLE_CAMERAS = Path(__file__).with_name("example_cameras")
EXAMPLE_SCALE = 0.036  # metres per pixel of its plan


def find_pictures(folder):
    """Return the pictures in a folder and the folders in it, by name. A corrected picture stands for its camera."""
    pictures = {}
    for path in sorted([*folder.glob("*"), *folder.glob("*/*")]):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            name = path.stem.removesuffix("_corrected")
            if name not in pictures or path.stem != name:
                pictures[name] = path
    return pictures


def zones_of(picture_name, picture):
    """Return the outline of each zone that has a fit of its own, under the name its files carry."""
    path = picture.with_name(f"{picture_name}_sub_areas.json")
    outlines = json.loads(path.read_text()) if path.exists() else []
    return {f"{picture_name}area{i}": outline for i, outline in enumerate(outlines, 1)}


class Screen:
    """What the page shows: the pictures of one folder and the pairs clicked on them. The files hold it all."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.look()

    def look(self):
        self.pictures = find_pictures(self.folder)
        if len(self.pictures) < 2:
            raise ValueError(f"{self.folder} needs a floor map and a camera picture, as .jpg or .png files")
        self.zones = {name: zones_of(name, path) for name, path in self.pictures.items()}

    def state(self):
        self.look()
        return {
            "folder": str(self.folder.resolve()),
            "pictures": {name: path.name for name, path in self.pictures.items()},
            "zones": self.zones,
            "fewest_pairs": FEWEST_PAIRS,
        }

    def clicks_file(self, map_name, view):
        return self.folder / f"{map_name}_{view}_matched_points.csv"

    def pairs(self, map_name, view):
        """Return the points of the complete pairs, on the map and on the camera picture."""
        clicks = read_clicks(self.clicks_file(map_name, view))
        count = min(len(clicks["map"]), len(clicks["camera"]))
        return clicks["map"][:count], clicks["camera"][:count]

    def open_clicks(self, map_name, view):
        return {"clicks": read_clicks(self.clicks_file(map_name, view))} | self.check(map_name, view)

    def change_clicks(self, map_name, view, clicks):
        write_clicks(self.clicks_file(map_name, view), view, clicks)
        return self.check(map_name, view)

    def check(self, map_name, view):
        """Say how far pairs land from their place on the map when worked out from the other pairs."""
        on_map, on_camera = self.pairs(map_name, view)
        found = fit(on_camera, on_map)
        if not found:
            return {"error": None, "errors": []}
        fitted, errors = found
        return {"error": median(errors), "errors": errors, "fit": fitted["fit"]}

    def save(self, map_name, view, also):
        """Save the fit, and give the same clicks and fit to other views of the same camera."""
        on_map, on_camera = self.pairs(map_name, view)
        found = fit(on_camera, on_map)
        if not found:
            raise ValueError(
                f"Not saved: a fit needs {FEWEST_PAIRS} pairs of different spots, not nearly on one line"
            )
        picture = next(name for name in self.pictures if view in (name, *self.zones[name]))
        height, width = cv2.imread(str(self.pictures[picture])).shape[:2]
        saved = json.dumps(found[0] | {"picture_size": [width, height]})
        for name in also:
            write_clicks(self.clicks_file(map_name, name), name, {"map": on_map, "camera": on_camera})
        for name in [view, *also]:
            (self.folder / f"{name}_fit.json").write_text(saved + "\n")

    def view_at(self, picture_name, point):
        """Return the zone that holds a camera point, the last one if they overlap, or the whole picture."""
        view = picture_name
        for zone, outline in self.zones[picture_name].items():
            if cv2.pointPolygonTest(np.array(outline, np.float32), point, False) >= 0:
                view = zone
        return view

    def follow(self, map_name, picture_name, side, point):
        """Return where a point of one picture lies in the other, or None where nothing is fitted yet."""
        for view in [picture_name, *self.zones[picture_name]]:
            on_map, on_camera = self.pairs(map_name, view)
            # The way back has its own fit: the saved one only goes from the camera to the map.
            found = fit(on_camera, on_map) if side == "camera" else fit(on_map, on_camera)
            if not found:
                continue
            place = move([point], found[0])[0]
            camera_point = point if side == "camera" else place
            if self.view_at(picture_name, camera_point) == view:
                return place.tolist()


def make_server(screen):
    """Serve the page on this computer only, on any free port."""
    actions = {
        "/open": screen.open_clicks,
        "/clicks": screen.change_clicks,
        "/save": screen.save,
        "/follow": screen.follow,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.answer("text/html; charset=utf-8", Path(__file__).with_name("page.html").read_bytes)
            elif self.path == "/state":
                self.answer("application/json", lambda: json.dumps(screen.state()).encode())
            elif self.path.startswith("/picture/"):
                number = int(self.path.rpartition("/")[2])
                self.answer("image/*", lambda: list(screen.pictures.values())[number].read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            given = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path in actions:
                self.answer("application/json", lambda: json.dumps(actions[self.path](**given)).encode())
            else:
                self.send_error(404)

        def answer(self, kind, make_body):
            # Another web site open in the same browser must not see the pictures or change the files.
            here = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers["Host"] != here
                or self.headers.get("Origin", f"http://{here}") != f"http://{here}"
            ):
                self.send_error(403)
                return
            try:
                status, body = 200, make_body()
            except (OSError, ValueError) as problem:
                status, kind, body = 500, "text/plain; charset=utf-8", str(problem).encode()
            with suppress(ConnectionError):  # the tab was closed or reloaded while this was on its way
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *_):
            """Keep the terminal quiet."""

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def show(screen):
    """Open the page and serve it until Ctrl+C."""
    with make_server(screen) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"The floor map tool is open at {address}\nPress Ctrl+C here to stop it.", flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def save_page(path, page):
    path = path.resolve()
    path.write_text(page)
    print(f"Saved {path}")
    webbrowser.open(path.as_uri())


def show_people(folder, scale, rate, weights=None):
    """Write people.csv and people.html for a folder with matched cameras, and open the page.

    The people are those in boxes.csv. Without that file they are looked for in the videos, and the file is written.
    """
    screen = Screen(EXAMPLE_CAMERAS if folder == "demo" else folder)
    cameras = matched_cameras(screen)
    if not (screen.folder / "boxes.csv").exists():
        write_boxes(screen, cameras, rate, weights)
    people = find_people(screen, cameras, scale, rate)
    print(
        f"{beside_themselves(people, scale)} of {len(people)} dots have another dot 0.75 to 2 m away that only other "
        "cameras show. Many of them can mean that a video is out of step."
    )
    target = Path("." if folder == "demo" else folder)
    write_people(target / "people.csv", people, scale)
    save_page(target / "people.html", make_page(screen, cameras, moments(people, cameras, rate)))


def main():
    parser = argparse.ArgumentParser(prog="floor", description="Match a camera picture to a floor map.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="try it on a real room; saves to ./reading-room")
    own = commands.add_parser("open", help="the same screen for your own pictures")
    own.add_argument("folder", help="the folder with the floor map and the camera pictures")
    linked = commands.add_parser("cameras", help="one page where a point moves in all cameras at once")
    linked.add_argument(
        "folder", nargs="?", help="the folder with your matched cameras; without it, a scene with six cameras"
    )
    found = commands.add_parser("people", help="the people in your videos, as dots on the floor map")
    found.add_argument(
        "folder", help="the folder with your matched cameras and their videos; demo for a scene to try"
    )
    found.add_argument("--scale", type=float, help="metres per pixel of the floor map")
    found.add_argument("--rate", type=float, default=6, help="moments per second (6)")
    found.add_argument("--weights", help="the detector's file, if it is not to be downloaded")
    choice = parser.parse_args()
    if choice.command == "people" and choice.folder != "demo" and not choice.scale:
        found.error("--scale is needed: how many metres one pixel of your floor map is")
    try:
        if choice.command == "cameras":
            screen = Screen(choice.folder or EXAMPLE_CAMERAS)
            page = make_page(screen, matched_cameras(screen))
            return save_page(Path(choice.folder or ".", "linked-cameras.html"), page)
        if choice.command == "people":
            scale = EXAMPLE_SCALE if choice.folder == "demo" else choice.scale
            return show_people(choice.folder, scale, choice.rate, choice.weights)
        folder = Path("reading-room" if choice.command == "demo" else choice.folder)
        if choice.command == "demo" and not folder.exists():
            shutil.copytree(Path(__file__).with_name("example"), folder)
        show(Screen(folder))
    except (OSError, ValueError, HTTPException) as problem:
        parser.exit(1, f"{problem}\n")
