# Camera floor map

A fixed camera sees people and things at some pixel of its picture. This tool finds where on your floor map that
pixel is. You click the same floor spots on the map and on the camera picture, and it works out the rest.

It is for anyone with a floor map and a fixed camera who wants positions on the map without measuring the camera. The
approach comes from work whose results were used in more than 40 large retail stores, with about 150 cameras in each,
most of them fisheye.

![A floor plan and a photo of the same reading room side by side, with numbered pairs](docs/screen.jpg)

The example is a real room: a 1914 plan and a photo from about 2009. Each of its 29 desk corners, left out in turn,
typically lands 0.4 of a foot from its place on the plan, and at most 0.7.

![The desk outlines of the plan, moved onto the photo, follow the real desks](docs/plan-on-photo.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a browser.

    git clone https://github.com/pyultrasync/camera-floor-map
    cd camera-floor-map
    uv run floor demo

Point at a picture: a ring marks the same place in the other. **Clear all pairs** lets you click your own.

- Click a spot on the map, then on the camera picture. A magnifier shows the exact pixel.
- Scroll to zoom. Drag a point to move it.
- From 8 pairs you see an error in map pixels after every click. Aim for 30 pairs, spread over the whole floor.
- A pair that is far off turns yellow: check it.
- **Save the fit** writes the result.

## One spot in many cameras

![A floor plan and six cameras; four of them box the same person](docs/linked-cameras.jpg)

    uv run floor cameras

A rendered warehouse: move a point on the plan or in any camera, and it moves in all that see the spot.
**Follow a person** plays a walk that comes with the scene. Cameras typically agree on a visible spot to about 4 cm:
[how this was measured](docs/linked-cameras.md).

Once your own cameras are matched, `uv run floor cameras <folder>` writes this page for them.

## Your own pictures

    uv run floor open <folder>

Put the floor map in the folder as `plan.png`, and each camera picture as `<camera>.jpg`. A folder saved by the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) can go inside it.

The page stays on your computer and loads nothing from the internet.

More: [several views, and floors with levels](docs/views-and-zones.md).

## What is saved

| File | What it is |
|---|---|
| `plan_reading-room_matched_points.csv` | every click, one `name,x,y` line each |
| `reading-room_fit.json` | the fit and its numbers |

In your code:

    from camera_floor_map.fit import load, move

    print(move([(1950, 1224)], load("reading-room/reading-room_fit.json")))  # camera pixels in, map pixels out

A straight fit is tried after every click, and from 15 pairs a curved one. The one with the smaller typical error is
kept.

## People from a detector

The middle of the bottom edge of a person's box is close to the feet. A fit clicked on the floor moves it to the map:

    from camera_floor_map.fit import footprints, load

    boxes = [(412, 180, 468, 340)]  # left, top, right, bottom in camera pixels
    print(footprints(boxes, "bottom", load("shop/door_fit.json")))

![Detected people in a rendered warehouse, with their found and true places on its plan](docs/people-on-the-plan.jpg)

A fit works only at the height it was clicked.

| Anchor | Detector | Click the pairs at |
|---|---|---|
| `bottom` | people | the floor |
| `top` | heads | head height |
| `centre` | low boxes, trolleys | half the height of the thing |

Tested with a real detector on 240 rendered pictures: `bottom` was typically 0.25 m off, 19 of 20
within 1.2 m. Most large errors come from hidden feet.

A ceiling camera sees people lean away from the spot below it. Give that pixel, normally the picture's centre. With
drawn people, the typical error falls from 1.65 m to 0.25 m:

    footprints(boxes, "bottom", load("shop/ceiling_fit.json"), vanishing_point=(640, 360))

[More on anchors](docs/anchors.md).

## Limits

- Correct the lens curve first. A detector can still use the original picture:
  [join the two steps](docs/anchors.md#straightened-for-the-fit-original-for-the-boxes).
- Ignore points above the horizon: they have no floor.
- Trust it only inside the area you clicked. If the camera moves, click the pairs again.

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
