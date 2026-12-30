# Camera floor map

A fixed camera sees people and things at some pixel of its picture. This tool finds where on your floor map that
pixel is. You click the same floor spots on the map and on the camera picture, and it works out the rest.

It is for anyone who has a floor map and a fixed camera, and wants positions on the map without measuring the camera.

![The floor map and the camera picture side by side, with numbered pairs](docs/screen.png)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a web browser.

    git clone https://github.com/pyultrasync/camera-floor-map
    cd camera-floor-map
    uv run floor demo

A page opens with a drawn shop. The camera `door` has its pairs already: move the pointer over one picture and a ring
marks the same place in the other. Choose the camera `till` to click pairs of your own. Press Ctrl+C in the terminal
to stop.

- Click a spot on the map, then the same spot on the camera picture. A magnifier shows the exact pixel.
- Scroll to zoom. Drag a point to move it. **Undo** takes back the last change.
- From 15 pairs you see an error in map pixels after every click. Aim for 30 pairs, spread over the whole floor.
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
| `plan_door_matched_points.csv` | every click, one `name,x,y` line each |
| `door_camera_transformation.p` | the fit: a 15 by 2 array of numbers, as a Python pickle |

To use the fit in your own code:

    import pickle
    from camera_floor_map.fit import move

    fitted = pickle.load(open("floor-demo/door_camera_transformation.p", "rb"))
    print(move([(640, 400)], fitted))  # camera pixels in, map pixels out

## Limits

- It works for points on the floor, not for things above it.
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
