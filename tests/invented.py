"""An invented shop: its floor map, and what two invented cameras in it would see. No real place is involved."""

import cv2
import numpy as np

from camera_floor_map.fit import write_clicks

METRE = 50  # map pixels
FLOOR_WIDTH, FLOOR_HEIGHT = 20 * METRE, 14 * METRE
WIDTH, HEIGHT = 1280, 720
WALL = (214, 208, 200)
# Shelves and counters in metres: left, top, right, bottom, height, colour
BOXES = [
    (5, 3, 6, 8, 1.4, (150, 120, 70)),
    (8, 3, 9, 8, 1.4, (96, 150, 90)),
    (11, 3, 12, 8, 1.4, (80, 130, 200)),
    (14, 3, 15, 8, 1.4, (150, 110, 160)),
    (5, 11, 8, 12, 1.0, (90, 170, 205)),
    (12, 11, 15, 12, 1.0, (120, 160, 160)),
]
MATS = [(1, 11, 3, 13, (92, 142, 232)), (17, 1, 19, 3, (178, 148, 76)), (9, 9, 11, 10, (120, 168, 96))]
# Each camera hangs 6 metres up. Where it hangs and the floor spot it looks at, in metres, and its focal length in pixels.
# The ceiling camera looks straight down; a hair to the side tells which way is up in its picture.
CAMERAS = {
    "door": ((0, 14), (8, 8), 620),
    "till": ((20, 14), (12, 8), 620),
    "ceiling": ((10, 7), (10, 6.999), 300),
}

# People in clear view of the door camera: where they stand and how tall they are, in metres
PEOPLE = [
    (3, 10, 1.7),
    (7, 9.6, 1.9),
    (11, 9.2, 1.6),
    (16.5, 9.5, 1.8),
    (3.4, 6, 1.5),
    (2.4, 2.4, 1.75),
    (18.5, 11.5, 1.7),
]
# In clear view of the ceiling camera, all around the edges of its picture and one right under it
PEOPLE_BELOW = [
    (1.5, 2.6, 1.7),
    (3, 7, 1.8),
    (2, 11.4, 1.6),
    (10, 11.5, 1.7),
    (18, 11.2, 1.9),
    (17, 7.5, 1.5),
    (18, 2.8, 1.75),
    (10, 2.4, 1.8),
    (10.1, 7.1, 1.7),
]
BODY_WIDTH = 0.45


def camera_matrix(name):
    """Return the 3 x 4 matrix that takes map pixels and a height in map pixels to camera pixels."""
    (x, y), look_at, focal = CAMERAS[name]
    position = np.array([x, y, 6.0]) * METRE
    ahead = np.array([*look_at, 0.0]) * METRE - position
    ahead /= np.linalg.norm(ahead)
    right = np.cross([0, 0, 1], ahead)  # y runs down on the map, which turns the usual order round
    right /= np.linalg.norm(right)
    turn = np.array([right, np.cross(right, ahead), ahead])
    lens = np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1.0]])
    return lens @ turn @ np.column_stack([np.eye(3), -position])


def seen(name, spots):
    """Return the camera pixels of map spots, each with its height."""
    x, y, depth = camera_matrix(name) @ np.column_stack([spots, np.ones(len(spots))]).T
    return np.column_stack([x / depth, y / depth])


def person(name, x, y, height):
    """Return the camera pixels of an upright person's body, a cylinder, and of the head, a ball. All in metres."""
    turns, rises = (
        grid.ravel() for grid in np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(-1, 1, 9))
    )
    head, neck = 0.13, height - 0.26
    round_x, round_y = np.cos(turns), np.sin(turns)
    body = np.column_stack(
        [x + BODY_WIDTH / 2 * round_x, y + BODY_WIDTH / 2 * round_y, neck * (rises + 1) / 2]
    )
    wide = head * np.sqrt(1 - rises**2)
    ball = np.column_stack([x + wide * round_x, y + wide * round_y, neck + head + head * rises])
    return seen(name, body * METRE), seen(name, ball * METRE)


def box_around(pixels):
    return [*pixels.min(axis=0), *pixels.max(axis=0)]


def draw_floor():
    floor = np.full((FLOOR_HEIGHT, FLOOR_WIDTH, 3), (236, 242, 245), np.uint8)
    for left, top, right, bottom, colour in MATS:
        cv2.rectangle(floor, (left * METRE, top * METRE), (right * METRE, bottom * METRE), colour, -1)
    for x in range(0, FLOOR_WIDTH, METRE):
        cv2.line(floor, (x, 0), (x, FLOOR_HEIGHT), (190, 184, 178), 2)
    for y in range(0, FLOOR_HEIGHT, METRE):
        cv2.line(floor, (0, y), (FLOOR_WIDTH, y), (190, 184, 178), 2)
    return floor


def draw_map():
    plan = draw_floor()
    for left, top, right, bottom, _, colour in BOXES:
        corners = (left * METRE, top * METRE), (right * METRE, bottom * METRE)
        cv2.rectangle(plan, *corners, colour, -1)
        cv2.rectangle(plan, *corners, (70, 60, 50), 3)
    return plan


def draw_boxes(picture, name, colours, edge):
    """Draw every box as the camera sees it, the furthest first."""
    position = np.array(CAMERAS[name][0])
    order = sorted(
        range(len(BOXES)),
        key=lambda i: -np.hypot(*(np.add(BOXES[i][:2], BOXES[i][2:4]) / 2 - position)),
    )
    for i in order:
        left, top, right, bottom, height, _ = BOXES[i]
        around = [(left, top), (right, top), (right, bottom), (left, bottom)]
        low, high = (seen(name, [(x * METRE, y * METRE, z * METRE) for x, y in around]) for z in (0, height))
        sides = [np.array([low[k], low[k - 1], high[k - 1], high[k]]) for k in range(4)]
        distance = [np.hypot(*(np.add(around[k], around[k - 1]) / 2 - position)) for k in range(4)]
        faces = [sides[k] for k in np.argsort(distance)[::-1]] + [high]
        for face, light in zip(faces, (0.7, 0.7, 0.7, 0.8, 1), strict=True):
            corners = [np.rint(face).astype(int)]
            cv2.fillPoly(picture, corners, [int(c * light) for c in colours[i]], cv2.LINE_AA)
            cv2.polylines(picture, corners, True, edge, 2, cv2.LINE_AA)


def draw_camera(name):
    floor_to_picture = camera_matrix(name)[:, [0, 1, 3]]
    picture = cv2.warpPerspective(
        draw_floor(), floor_to_picture, (WIDTH, HEIGHT), flags=cv2.INTER_AREA, borderValue=WALL
    )
    draw_boxes(picture, name, [box[5] for box in BOXES], (70, 60, 50))
    return picture


def visible_spots(name):
    """Return the floor tile corners this camera can see, on the map and in its picture."""
    hidden = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    draw_boxes(hidden, name, [(255, 255, 255)] * len(BOXES), (255, 255, 255))
    spots = np.array([(x * METRE, y * METRE) for y in range(1, 14) for x in range(1, 20)])
    pixels = np.rint(seen(name, [(*spot, 0) for spot in spots])).astype(int)
    kept = [10 <= x < WIDTH - 10 and 10 <= y < HEIGHT - 10 and not hidden[y, x].any() for x, y in pixels]
    return spots[kept], pixels[kept]


def write_shop(folder):
    """Write the map and the two slanted cameras. The door camera has its pairs clicked already."""
    folder.mkdir(exist_ok=True)
    cv2.imwrite(str(folder / "plan.png"), draw_map())
    for name in ("door", "till"):
        cv2.imwrite(str(folder / f"{name}.jpg"), draw_camera(name))
    on_map, on_camera = visible_spots("door")
    pairs = {"map": on_map[::2].tolist(), "camera": on_camera[::2].tolist()}
    write_clicks(folder / "plan_door_matched_points.csv", "door", pairs)


def write_matched_shop(folder):
    """Write the shop with every camera matched, the ceiling one through a fisheye lens, and one more left unmatched."""
    write_shop(folder)
    cv2.imwrite(str(folder / "yard.jpg"), np.full((HEIGHT, WIDTH, 3), WALL, np.uint8))
    middle, focal = np.array([WIDTH / 2, HEIGHT / 2]), CAMERAS["ceiling"][2]
    across = np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), axis=2) - middle
    away = np.linalg.norm(across, axis=2, keepdims=True).clip(1) / focal
    flat = middle + across * np.tan((away / 1.3).clip(0, 1.5)) / away
    picture = cv2.remap(
        draw_camera("ceiling"), flat.astype(np.float32), None, cv2.INTER_LINEAR, borderValue=WALL
    )
    cv2.imwrite(str(folder / "ceiling.jpg"), picture)
    for name in ("till", "ceiling"):
        on_map, on_camera = visible_spots(name)
        if name == "ceiling":
            across = on_camera - middle
            away = np.linalg.norm(across, axis=1, keepdims=True).clip(1) / focal
            on_camera = np.rint(middle + across * np.arctan(away) * 1.3 / away).astype(int)
        pairs = {"map": on_map[::2].tolist(), "camera": on_camera[::2].tolist()}
        write_clicks(folder / f"plan_{name}_matched_points.csv", name, pairs)
