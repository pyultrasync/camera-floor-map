# Which point of the box to use

`footprints` moves one point of each detection box to the map. The fit must be clicked at the height of that point.

These numbers come from upright drawn figures in the drawn shop of the tests, not from a real detector. The people are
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

**A fisheye picture** can be used without straightening it, with about 30 pairs over the whole floor: the curved fit
was then 0.10 off on the floor, and 0.30 for most. The perspective fit alone was 0.67 off. The fisheye drawn here is an
ideal one, so check the error the page shows for yours.

## Heads and low things

Used with a floor fit, a head 1.7 m up under a camera 6 m up lands 0.4 m too far for every metre between the person and
the camera. The lower the camera, the worse it gets.

To click pairs at another height:

1. Stand a pole of that height on a spot you can find on the map, and save the camera's picture under a second name,
   such as `door-head.jpg`, so that it gets a fit of its own.
2. Click the spot on the map, and the top of the pole on the camera picture.
3. Move the pole, save the new picture over `door-head.jpg`, reload the page and choose `door-head` again.
   The earlier clicks stay.
