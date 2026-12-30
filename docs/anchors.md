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
  lean outwards. The wider the view, the worse it gets.
- A camera rolled by 10 degrees, or a strong lens curve left in the picture, changes the typical error by less than
  0.1 m.

## Heads and low things

Used with a floor fit, a head 1.7 m up under a camera 6 m up lands 0.4 m too far for every metre between the person and
the camera. The lower the camera, the worse it gets.

To click pairs at another height:

1. Stand a pole of that height on a spot you can find on the map, and save the camera's picture under a second name,
   such as `door-head.jpg`, so that it gets a fit of its own.
2. Click the spot on the map, and the top of the pole on the camera picture.
3. Move the pole, save the new picture over `door-head.jpg`, reload the page and choose `door-head` again.
   The earlier clicks stay.
