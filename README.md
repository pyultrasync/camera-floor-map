# Camera floor map

A fixed camera sees people and things at some pixel of its picture. This tool finds where on your floor map that
pixel is. You click the same floor spots on the map and on the camera picture, and it works out the rest.

It is for anyone who has a floor map and a fixed camera, and wants positions on the map without measuring the camera.

![A floor plan and a photo of the same reading room side by side, with numbered pairs](docs/screen.jpg)

The example is a real room: a 1914 plan and a photo from about 2009. With each of
its 29 desk corners left out in turn, the corner typically lands 0.4 of a foot from its place on the plan, and at most
0.7 of a foot. Below, the desks drawn on the plan are laid over the photo.

![The desk outlines of the plan, moved onto the photo, follow the real desks](docs/plan-on-photo.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a web browser.

    git clone https://github.com/pyultrasync/camera-floor-map
    cd camera-floor-map
    uv run floor demo

A page opens with the reading room and its pairs: move the pointer over one picture and a ring marks the same place in
the other. Use **Clear all pairs** to click your own. Press Ctrl+C in the terminal to stop.

- Click a spot on the map, then the same spot on the camera picture. A magnifier shows the exact pixel.
- Scroll to zoom. Drag a point to move it. **Undo** takes back the last change.
- From 8 pairs you see an error in map pixels after every click. Aim for 30 pairs, spread over the whole floor.
- A pair that is far off turns yellow: check it, and add pairs around it.
- Clicks are kept as you make them. **Save the fit** writes the result.

## Your own pictures

    uv run floor open <folder>

Put the floor map in the folder as `plan.png`, and each camera picture as `<camera>.jpg`. A folder saved by the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) can go inside it as it is; its corrected picture
is used.

The page is served on your computer only and loads nothing from the internet.

- **Several views of one camera** can share one set of pairs: tick them before you save.
- **A camera in place of the map:** choose another camera picture as the floor map.
- **Zones:** a camera whose floor has more than one level can have one fit per zone. List the corners of each zone in
  `<camera>_sub_areas.json`, next to its picture, such as `[[[0, 0], [600, 0], [600, 400]]]` for one zone.

## What is saved

| File | What it is |
|---|---|
| `plan_reading-room_matched_points.csv` | every click, one `name,x,y` line each |
| `reading-room_fit.json` | the fit: which kind it is, its numbers, and the size of the camera picture |

To use the fit in your own code:

    from camera_floor_map.fit import load, move

    print(move([(1950, 1224)], load("reading-room/reading-room_fit.json")))  # camera pixels in, map pixels out

Two fits are tried after every click: a straight one for pictures without lens curve, and from 15 pairs a curved one.
The one with the smaller typical error is kept, and the page says which.

## Limits

- It works best on a picture whose lens curve is corrected first.
- It works for points at the height you clicked, which is normally the floor. The example uses the desk tops.
- Points above the horizon of the picture have no place on the floor; ignore what `move` returns for them.
- Trust it only inside the area you clicked. Outside, the error grows fast.
- The clicks belong to one picture. If you move the camera or correct its lens again, click the pairs again.
- A camera has one saved fit. Fitting it to a second map, or to another camera, replaces the first.
- It is not on PyPI; install it from a clone as above.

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
