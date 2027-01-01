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

- Click a spot on the map, then on the camera picture. Scroll to zoom, drag to move a point.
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

People become moving dots. For your matched cameras, put a video next to each picture, like `door.mp4`:

    uv run --extra detector -p 3.12 floor people <folder> --scale 0.02

The detector is [ustc-community/dfine_s_coco](https://huggingface.co/ustc-community/dfine_s_coco) (Apache-2.0), a 42 MB
download the first time. `--scale`: metres per plan pixel.

On short public videos from two real cameras, the detector found 72 in 100 people in full view in an open gym, 88 in a
crowded one. A person found in both cameras became one dot 83% and 79% of the time.

In computer-made warehouses, 91 in 100 people in full view had their dot within 1 m in a busy room, 94 in a quiet one, 61 in a
crowd. In the quiet room 29 in 100 dots showed nobody. People with hidden legs are often missed or placed wrongly, so do
not count visitors with it. [Results and files](docs/people.md).

## Your own pictures

    uv run floor open <folder>

Put the floor map in the folder as `plan.png`, and each camera picture as `<camera>.jpg`. A folder saved by the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) can go inside it.

The pages stay on your computer and load nothing from the internet. More: [several views, and floors with levels](docs/views-and-zones.md).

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

For heads use `top`, for low boxes `centre`, with pairs clicked at that height.
[How to, how far off a real detector is, and ceiling cameras](docs/anchors.md).

## Where it can improve

Can you help? [Open an issue](https://github.com/pyultrasync/camera-floor-map/issues).

- **Hidden legs.** In one gym, open and then crowded, 30 and 35 in 100 partly hidden people were found. A detector that guesses
  the legs would help.
- **Trails.** A trail changed 15.7 and 9.4 times per person per minute in that gym, about 5 in the warehouses and 15 in their
  crowd. Better following would help.
- **Robots** count as people. By design, nobody is recognised.

By design, a fit holds only inside the area you clicked, until the camera moves. Correct the lens curve first; a detector
can [use the original picture](docs/anchors.md#straightened-for-the-fit-original-for-the-boxes). Points above the horizon have no floor.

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
