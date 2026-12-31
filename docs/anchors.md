# Which point of the box to use

`footprints` moves one point of each detection box to the map. The fit must be clicked at the height of that point.

Unless a section says otherwise, the numbers come from upright drawn figures in the drawn shop of the tests. People are
1.5 to 1.9 m tall and 0.45 m wide. The camera hangs 6 m up and looks across the floor. Errors are in metres. "Most"
means 19 of 20.

| Thing | Anchor | Fit on the floor, typical / most | Fit at the anchor's height, typical / most |
|---|---|---|---|
| Person | `bottom` | 0.26 / 0.33 | the same fit |
| Person | `top` | 4.42 / 8.15 | 0.30 / 0.73, clicked at 1.7 m |
| Box 0.5 m high | `centre` | 0.46 / 0.83 | 0.01 / 0.02, clicked at 0.25 m |
| Trolley 1 m high | `centre` | 0.96 / 1.73 | 0.03 / 0.04, clicked at 0.5 m |

## People: the bottom centre

- Most of the 0.26 m is half a body's width: the box ends at the near side of the person.
- Boxes that wander by 5 pixels, in a picture 1280 wide, give 0.30 typical and 0.57 for most.
- **Feet hidden** behind a shelf: 1.4 typical, 4.0 for most.
- **A camera looking straight down:** 0.5 in the middle of the picture and 1.3 to 1.8 near its edges, where people
  lean outwards. The wider the view, the worse it gets. The next section brings this down to about 0.25.
- A camera rolled by 10 degrees, or a strong lens curve left in the picture, changes the typical error by less than
  0.1 m.

## People found by a real detector

![Detected people in a rendered warehouse, with their found and true places on its plan](people-on-the-plan.jpg)

Rendered people with known places, in 240 pictures from four cameras in one warehouse scene. The cameras are 5.5 to 6 m
up and look 24 to 35 degrees down. The detector is D-FINE small. Each floor fit uses 14 simulated clicks, 2 pixels off.
Only people at least 40 pixels high count.

| People | Found | Typical / most, in metres |
|---|---|---|
| All | 1,676 of 2,096 | 0.25 / 1.16 |
| Feet in clear view | 1,045 of 1,226 | 0.24 / 0.45 |
| Feet hidden | 61 of 136 | 1.17 / 3.09 |

- The largest error is 4.1 m. In the ten worst cases the box ends at whatever covers the legs, or runs on down a robot
  standing in front.
- Most missed people are small in the picture. The detector also took human-shaped robots for people.
- The scene has no lens curve, no camera looking straight down and no real people.

## People seen from above: the vanishing point

All vertical lines of a picture point to one pixel, the vertical vanishing point. It is the spot right below the
camera, and a standing person points to it too, feet first. With `vanishing_point`, `footprints` goes from the centre
of the box toward that pixel and takes the place where it leaves the box. When the pixel is inside the box, the person
is right under the camera and the centre of the box is used.

![Drawn people seen from above, and their places on the map with and without the point](seen-from-above.png)

Errors over the whole picture, with boxes that wander by 5 pixels, typical / most:

| Camera, 6 m up | Bottom centre | With the point | Point 60 pixels wrong |
|---|---|---|---|
| Straight down, straightened picture | 1.65 / 2.47 | 0.25 / 0.41 | 0.26 / 0.43 |
| Straight down, fisheye left as it is | 1.30 / 2.38 | 0.30 / 0.67 | 0.29 / 0.65 |
| The same fisheye, tilted 10 degrees | 1.31 / 2.39 | 0.28 / 0.62 | 0.28 / 0.61 |
| Looking across the floor | 0.30 / 0.61 | 0.25 / 0.63 | 0.26 / 0.63 |

- What is left is about half a body's width, toward the camera.
- For a camera that looks across the floor it changes little, so leave the point out.
- For a ceiling camera use the centre of the picture. With the fisheye it was as good up to a
  tilt of 10 degrees, the most tested.
- To find the point of a ceiling camera, click two points on each of four or more vertical edges, such as shelves or
  door frames, on different sides of the picture. Edges that do not settle a point are an error, which is normal for a
  wall camera.

      from camera_floor_map.fit import meeting_point

      point = meeting_point([[(314, 99), (390, 160)], [(966, 99), (890, 160)]])  # about (640, 361)

## Straightened for the fit, original for the boxes

A picture with lens curve is best straightened with the
[camera lens tool](https://github.com/pyultrasync/camera-lens-tool) before you click. A detector usually sees the
original picture. `one_step` joins the correction and the fit into one table, with the place on the map of every pixel
of the original picture:

    import numpy as np
    from camera_floor_map.fit import footprints, load
    from camera_floor_map.one_step import one_step

    lens_map = np.load("shop/ceiling/ceiling.map.npy")
    table = one_step(lens_map, load("shop/ceiling_fit.json"), 1280, 1280)  # the original picture's width and height
    np.save("shop/ceiling_floor.npy", table)

    footprints(boxes, "bottom", load("shop/ceiling_floor.npy"), vanishing_point=(640, 640))

Make it once per camera; it takes several seconds, and the file holds 8 bytes per pixel. Places the straightened
picture does not show, and those above the horizon, are `nan`. The boxes and the vanishing point are in pixels of the
original picture.

Floor errors in metres at the edges of the picture, typical / most, with 29 pairs clicked 1 pixel off:

| Camera, 6 m up | Fit on the original | Straightened first | Straightened with a lens curve 6% wrong |
|---|---|---|---|
| Wide lens, looking across the floor | 0.10 / 0.89 | 0.02 / 0.07 | 0.02 / 0.09 |
| Fisheye, straight down | 0.10 / 0.26 | 0.01 / 0.02 | 0.02 / 0.06 |
| Fisheye, tilted 10 degrees | 0.10 / 0.27 | 0.01 / 0.02 | 0.02 / 0.06 |

The table gives the same place as straightening each point first, within a millimetre. Without the lens tool, fit the
original picture with about 30 pairs over the whole floor. The lenses drawn here are ideal ones, so check the error the
page shows for yours.

## Heads and low things

Used with a floor fit, a head 1.7 m up under a camera 6 m up lands 0.4 m too far for every metre between the person and
the camera. The lower the camera, the worse it gets.

To click pairs at another height:

1. Stand a pole of that height on a spot you can find on the map, and save the camera's picture under a second name,
   such as `door-head.jpg`, so that it gets a fit of its own.
2. Click the spot on the map, and the top of the pole on the camera picture.
3. Move the pole, save the new picture over `door-head.jpg`, reload the page and choose `door-head` again.
   The earlier clicks stay.
