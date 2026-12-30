# One spot in many cameras

`floor cameras` writes `linked-cameras.html`: one file of 1.6 MB that works offline and on a phone. Drag the point, or
use the arrow keys on the plan or a camera.

Each camera has a fit from 24 matched pairs. The fit takes a pixel to the plan, and its inverse takes a place on the
plan to the picture. The point is always a spot on the floor.

## Your own cameras

`floor cameras <folder>` writes the same page into the folder you matched with `floor open <folder>`. The floor map must
be called `plan`. A camera whose pairs do not settle a fit yet is left out, and the command names it. The file holds
your pictures: share it only with people who may see them.

A camera with a curved fit counts only between the spots you clicked, because that fit goes wrong outside them.

Pairs clicked for a zone are not used.

## How far the cameras disagree

The rendered scene comes with exact camera data. The page does not use it, so it can judge the fits. For floor spots 10 cm apart,
the exact pixel in each camera was moved to the plan by that camera's fit. The distance is the widest between any two
cameras that see the spot.

| Floor spots | Typical | 19 of 20 within | Largest |
|---|---|---|---|
| not behind a shelf | 0.04 m | 0.13 m | 0.22 m |
| the whole plan, also behind shelves | 0.10 m | 0.31 m | 0.44 m |

The pairs were computed from the same camera data, with random errors of about one pixel on both sides. Pairs clicked by
hand can be worse.

A typical spot is inside the picture of three cameras, and in clear view of two.

## The walk

One rendered person walks 8.6 m in nine seconds. The places and boxes come with the scene. A box is left out where the
person is mostly hidden; the point stays.
