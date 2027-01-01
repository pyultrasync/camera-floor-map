# Camera floor map

A fixed camera sees people and things at some pixel of its picture. This tool finds where on your floor map that
pixel is. You click the same floor spots on the map and the picture, and it works out the rest.

It is for anyone who wants positions on a floor map without measuring the camera. The approach comes from work whose
results were used in more than 40 large retail stores, with about 150 cameras in each, most of them fisheye.

![A floor plan and a photo of the same reading room side by side, with numbered pairs](docs/screen.jpg)

The example is a real room: a 1914 plan and a photo from about 2009. Each of 29 desk corners, left out in turn,
typically lands 0.4 of a foot from its place, at most 0.7.

![The desk outlines of the plan, moved onto the photo, follow the real desks](docs/plan-on-photo.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a browser.

    git clone https://github.com/pyultrasync/camera-floor-map
    cd camera-floor-map
    uv run floor demo

Point at a picture: a ring marks the same place in the other. **Clear all pairs** lets you click your own.

- Click a spot on the map, then on the camera picture. A magnifier helps.
- Scroll to zoom. Drag points to move them.
- From 8 pairs you see the error after every click. Aim for 30, spread over the whole floor.
- A yellow pair is far off: check it.

## One spot in many cameras

![A floor plan and six cameras; four of them box the same person](docs/linked-cameras.jpg)

    uv run floor cameras

A rendered warehouse: a point moved on the plan or in a camera moves in all that see the spot.
Cameras typically agree on a visible spot to [about 4 cm](docs/linked-cameras.md).

`uv run floor cameras <folder>` writes this page for your own matched cameras.

## People on the plan

![Dots with short tails on a floor plan, and boxes around the same people in six cameras](docs/people-page.jpg)

    uv run floor people demo

People become moving dots on the plan. For your matched cameras, put a video next to each picture, like `door.mp4`:

    uv run --extra detector -p 3.12 floor people <folder> --scale 0.02

The detector is [ustc-community/dfine_s_coco](https://huggingface.co/ustc-community/dfine_s_coco) (Apache-2.0), a 42 MB
download the first time. `--scale`: metres per plan pixel.

In computer-made warehouses, 91 in 100 people in full view had their dot within 1 m in a busy room, 94 in a quiet one, 61 in a
crowd. In the quiet room 29 in 100 dots showed nobody. A trail changed about 5 times per person per minute, 15 in the crowd.

On short public videos from real cameras, a person found in both cameras became one dot 83% of the time in an open gym, 79%
in a crowded one. People with hidden legs are often missed or placed wrongly. Robots count as people, nobody is recognised.
[Results, files and limits](docs/people.md).

## Your own pictures

    uv run floor open <folder>

Put the floor map in the folder as `plan.png`, and each camera picture as `<camera>.jpg`. A folder saved by the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) can go inside it.

The pages stay on your computer and load nothing from the internet.

More: [several views, and floors with levels](docs/views-and-zones.md).

## What is saved

**Save the fit** writes the clicks to `plan_reading-room_matched_points.csv`, the fit to `reading-room_fit.json`.
In your code:

    from camera_floor_map.fit import load, move

    print(move([(1950, 1224)], load("reading-room/reading-room_fit.json")))  # camera pixels in, map pixels out

From 15 pairs a curved fit is tried too, and the better one kept.

## Boxes in your code

A fit clicked on the floor moves the bottom middle of a person's box, near the feet, to the map:

    from camera_floor_map.fit import footprints, load

    boxes = [(412, 180, 468, 340)]  # left, top, right, bottom in camera pixels
    print(footprints(boxes, "bottom", load("shop/door_fit.json")))

Click the pairs at the height of the anchor:

| Anchor | Detector | Click the pairs at |
|---|---|---|
| `bottom` | people | the floor |
| `top` | heads | head height |
| `centre` | low boxes, trolleys | half the height of the thing |

[How far off a real detector is, and ceiling cameras](docs/anchors.md).

## Limits

- Correct the lens curve first. A detector can still use the original picture:
  [join the two steps](docs/anchors.md#straightened-for-the-fit-original-for-the-boxes).
- Ignore points above the horizon: they have no floor.
- Trust it only inside the area you clicked. If the camera moves, click again.

## Development

The page tests need Google Chrome.

    uv run ruff check .
    uv run pytest

## Licence

Apache-2.0.

The example uses a photo by
[Carol M. Highsmith](https://commons.wikimedia.org/wiki/File:LOC_Main_Reading_Room_Highsmith.jpg) (public domain) and a
plan from the
[Annual Report of the Librarian of Congress, 1914](https://commons.wikimedia.org/wiki/File:Annual_Report_of_the_Librarian_of_Congress_(1914)_(14766894842).jpg)
(no known copyright restrictions). The warehouse scene and plan are from
[PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); pictures
made smaller, plan cropped, turned and brightened, boxes, points and labels added.
