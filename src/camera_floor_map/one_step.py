"""From a pixel of the camera's own picture straight to the floor map, when the fit was made on a straightened picture."""

import numpy as np

from camera_floor_map.fit import look_up, move

CELL = 16  # pixels


def straightened_pixels(lens_map, width, height):
    """Return, for each pixel of the camera's picture, where it is in the straightened one. nan where it is not in it.

    A lens map is made for cv2.remap and goes the other way: for each straightened pixel, where it comes from.
    """
    rows, columns = lens_map.shape[:2]
    down, across = np.mgrid[0:rows, 0:columns]
    y, x = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([x.ravel(), y.ravel()])
    # Start from the average straightened pixel of each cell of the picture.
    cells = (y // CELL * width + x // CELL).ravel()
    used = ((lens_map >= 0) & (lens_map < [width, height])).all(axis=2)
    from_x, from_y = (lens_map[used] // CELL).astype(int).T
    cell = from_y * width + from_x
    count = np.bincount(cell, minlength=width * height)[cells]
    found = np.full((len(pixels), 2), np.nan)
    seen = np.flatnonzero(count)
    for axis, place in enumerate((across, down)):
        found[seen, axis] = np.bincount(cell, place[used], width * height)[cells[seen]] / count[seen]
    # Then correct it by how far the map lands from the pixel, divided by how fast the map changes there.
    lens_map = lens_map.astype(float)
    with_slopes = np.concatenate(
        [lens_map, np.gradient(lens_map, axis=1), np.gradient(lens_map, axis=0)], axis=2
    )
    for _ in range(6):
        found[seen] = np.clip(found[seen], 0, [columns - 1, rows - 1])
        at_x, at_y, right_x, right_y, down_x, down_y = look_up(with_slopes, found[seen]).T
        off_x, off_y = at_x - pixels[seen, 0], at_y - pixels[seen, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            area = right_x * down_y - right_y * down_x
            found[seen, 0] -= (off_x * down_y - off_y * down_x) / area
            found[seen, 1] -= (off_y * right_x - off_x * right_y) / area
    missed = ~(np.abs(look_up(lens_map, found) - pixels).max(axis=1) < 0.05)
    found[missed] = np.nan
    return found


def one_step(lens_map, fitted, width, height):
    """Join a lens map and the saved fit of its straightened picture. Width and height are those of the camera's picture.

    Returns the place on the floor map of every pixel of the camera's picture, for move and footprints. It is nan where
    the straightened picture does not reach, and above the horizon.
    """
    rows, columns = lens_map.shape[:2]
    if fitted["picture_size"] != [columns, rows]:
        raise ValueError(
            f"The fit is for a picture of {fitted['picture_size']} pixels, but this lens map makes {[columns, rows]}"
        )
    pixels = straightened_pixels(lens_map, width, height)
    floor = move(pixels, fitted)
    if fitted["fit"] == "perspective":
        numbers = np.array(fitted["numbers"])
        # Past the horizon the divisor changes sign and the floor would turn into its mirror image.
        divisor = np.column_stack([pixels, np.ones(len(pixels))]) @ numbers[2]
        floor[divisor * np.linalg.det(numbers) <= 0] = np.nan
    return floor.reshape(height, width, 2).astype(np.float32)
