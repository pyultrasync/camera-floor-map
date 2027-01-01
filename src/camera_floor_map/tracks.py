"""Follow the boxes of one camera from picture to picture. This needs no floor map."""

from itertools import count

import numpy as np

HALF_SECOND = 0.55  # a little more, as pictures are not taken exactly on time
A_SECOND = 0.95  # a little less, so that it holds 6 pictures and not 7 at 6 pictures a second
SAME_TRACK = 0.2  # part of the area that a box shares with the place where its track expects it, at least
SAME_COLOURS = 0.45  # part of the colours, less than half as the trousers can be hidden
TWO_THIRDS = 0.69  # of a second, a little more, as above
CUT_SHORT = 0.85  # a box shorter than this part of its track's height does not reach the feet


def shared(box, other):
    """Return the area two boxes share, as a part of all they cover."""
    both = np.prod(np.clip(np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2]), 0, None))
    return both / (np.prod(box[2:] - box[:2]) + np.prod(other[2:] - other[:2]) - both)


def closest_first(distances, reach):
    """Return the row and column of every distance within reach, the smallest first. The reach may differ by column."""
    rows, columns = np.nonzero(distances <= reach)
    order = np.argsort(distances[rows, columns], kind="stable")
    return zip(rows[order], columns[order], strict=True)


def follow(seconds, boxes, colours=None):
    """Return a track number for each box of one camera. Boxes with the same number are one person, as far as it can tell.

    A box goes on with a track when it overlaps the track's last box, moved on at the track's speed, and has much the same
    colours. The best pairs go first. The colours are parts of each box, as from count_colours(). Without them
    speed and overlap decide alone. A track ends after half a second without a box.
    """
    if colours is None:
        colours = np.ones((len(boxes), 1))  # everybody looks the same
    tracks = np.empty(len(boxes), int)
    numbers = count(1)
    last = {}  # when each track was seen last, its box, its speed and its colours
    for now in np.unique(seconds):
        here = np.flatnonzero(seconds == now)
        last = {track: seen for track, seen in last.items() if now - seen[0] <= HALF_SECOND}
        known, goes_on = list(last), {}
        unlike = np.full((len(here), len(known)), np.inf)
        for row, i in enumerate(here):
            for column, (then, box, speed, colour) in enumerate(last.values()):
                overlap = shared(boxes[i], box + speed * (now - then))
                alike = np.minimum(colours[i], colour).sum()
                if overlap >= SAME_TRACK and alike >= SAME_COLOURS:
                    unlike[row, column] = 2 - overlap - alike
        for i, j in closest_first(unlike, 2):
            if here[i] not in goes_on and known[j] not in goes_on.values():
                goes_on[here[i]] = known[j]
        for i in here:
            speed, colour = np.zeros(4), colours[i]
            if i in goes_on:
                then, box, old_speed, old_colour = last[goes_on[i]]
                speed = (old_speed + (boxes[i] - box) / (now - then)) / 2
                colour = 0.8 * old_colour + 0.2 * colour
            tracks[i] = goes_on[i] if i in goes_on else next(numbers)
            last[tracks[i]] = now, boxes[i], speed, colour
    return tracks


def often_seen(seconds, tracks, pictures):
    """Say which boxes are on a track that counts as a person, and not on nobody for a moment.

    Within some second the track needs as many boxes as the camera takes pictures in two thirds of a second: 4 at 6
    pictures a second, 2 at 3. At 2.5 or fewer one box is enough, as people can walk out of their own box between two
    pictures, and their tracks break. The time between two pictures is the usual one from five pictures before the track
    to five after it, as it can change during a video. One or two pictures alone do not tell it, and one box is enough.
    The pictures are the times of all that the camera gave, in order, also of those without a box.
    """
    gaps = np.diff(pictures, prepend=-np.inf)
    counts = np.empty(len(seconds), bool)
    for track in np.unique(tracks):
        own = np.sort(seconds[tracks == track])
        first, last = np.searchsorted(pictures, own[[0, -1]])
        usual = np.median(gaps[max(first - 4, 0) : last + 6])
        in_a_second = np.searchsorted(own, own + A_SECOND) - np.arange(len(own))
        counts[tracks == track] = in_a_second.max() >= TWO_THIRDS // usual
    return counts


def cut_short(seconds, boxes, tracks):
    """Say which boxes are much shorter than the others of their track within half a second, as when a shelf hides the feet."""
    tall = boxes[:, 3] - boxes[:, 1]
    usual = np.empty(len(boxes))
    for track in np.unique(tracks):
        ones = np.flatnonzero(tracks == track)
        for i in ones:
            near = tall[ones[np.abs(seconds[ones] - seconds[i]) <= HALF_SECOND]]
            usual[i] = (near**3).sum() / (near**2).sum()  # an average in which tall boxes count more
    return tall < CUT_SHORT * usual
