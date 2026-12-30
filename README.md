# Camera floor map

A fixed camera sees people and things at some pixel of its picture. This tool finds where on your floor map that
pixel is. You click the same floor spots on the map and on the camera picture, and it works out the rest.

It is for anyone with a floor map and a fixed camera who wants positions on the map without measuring the camera.

![A floor plan and a photo of the same reading room side by side, with numbered pairs](docs/screen.jpg)

The example is a real room: a 1914 plan and a photo from about 2009. With each of
its 29 desk corners left out in turn, the corner typically lands 0.4 of a foot from its place on the plan, and at most
0.7 of a foot. Below, the plan's desks are laid over the photo.

![The desk outlines of the plan, moved onto the photo, follow the real desks](docs/plan-on-photo.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a web browser.

    git clone https://github.com/pyultrasync/camera-floor-map
    cd camera-floor-map
    uv run floor demo

Move the pointer over one picture and a ring marks the same place in the other. Use **Clear all pairs** to click your
own. Press Ctrl+C to stop.

- Click a spot on the map, then on the camera picture. A magnifier shows the exact pixel. **Undo** goes back.
- Scroll to zoom. Drag a point to move it.
- From 8 pairs you see an error in map pixels after every click. Aim for 30 pairs, spread over the whole floor.
- A pair that is far off turns yellow: check it, and add pairs around it.
- Clicks are kept as you make them. **Save the fit** writes the result.

## Your own pictures

    uv run floor open <folder>

Put the floor map in the folder as `plan.png`, and each camera picture as `<camera>.jpg`. A folder saved by the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) can go inside it as it is; its corrected picture
is used.

The page stays on your computer and loads nothing from the internet.

More: [several views, and floors with levels](docs/views-and-zones.md).

## What is saved

| File | What it is |
|---|---|
| `plan_reading-room_matched_points.csv` | every click, one `name,x,y` line each |
| `reading-room_fit.json` | the fit: which kind it is, its numbers, and the size of the camera picture |

In your own code:

    from camera_floor_map.fit import load, move

    print(move([(1950, 1224)], load("reading-room/reading-room_fit.json")))  # camera pixels in, map pixels out

Two fits are tried after every click: a straight one for pictures without lens curve, and from 15 pairs a curved one.
The one with the smaller typical error is kept, and the page says which.

## People from a detector

The middle of the bottom edge of a person's box is close to the feet. A fit clicked on the floor moves it to the map:

    from camera_floor_map.fit import footprints, load

    boxes = [(412, 180, 468, 340)]  # left, top, right, bottom in camera pixels
    print(footprints(boxes, "bottom", load("shop/door_fit.json")))

![Drawn people with their boxes in a drawn shop, and their places on its map](docs/people-on-the-map.png)

A fit works only at the height it was clicked at. The reading room is fitted at desk-top height, so do not use it for
people's feet.

| Anchor | Detector | Click the pairs at |
|---|---|---|
| `bottom` | people | the floor |
| `top` | heads | head height |
| `centre` | low boxes, trolleys | half the height of the thing |

Tested with drawn figures, no real detector: for a camera looking across the floor, `bottom` is typically 0.26 m off,
or 1.4 m with hidden feet.

A ceiling camera sees people lean away from the spot below it: near the edges `bottom` is 1.3 to 1.8 m off. Give that
pixel, normally the picture's centre, and it is about 0.25 m:

    footprints(boxes, "bottom", load("shop/ceiling_fit.json"), vanishing_point=(640, 360))

![Drawn people seen from above, and their places on the map with and without the point](docs/seen-from-above.png)

[More on anchors](docs/anchors.md).

## Limits

- It works best on a picture whose lens curve is corrected first.
- Points above the horizon of the picture have no place on the floor; ignore what `move` returns for them.
- Trust it only inside the area you clicked. Outside, the error grows fast.
- If you move the camera or correct its lens again, click the pairs again.
- A camera has one saved fit. Fitting it to a second map, or to another camera, replaces the first.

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
(no known copyright restrictions).
