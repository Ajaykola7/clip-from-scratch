"""Small pictures of coloured shapes and the sentences that describe them.

Everything is made here, so every right answer is known and the tests can be exact about what a model was and was
not shown. A picture holds one shape ("a red circle") or two ("a red circle left of a blue square"). Six
combinations of colour and shape are never drawn during training, in any picture.
"""

from __future__ import annotations

import numpy as np

SIZE = 32
SHAPES = ("circle", "square", "triangle", "cross", "ring")
COLOURS = {"red": (0.90, 0.15, 0.15), "green": (0.15, 0.75, 0.25), "blue": (0.20, 0.35, 0.95), "yellow": (0.95, 0.85, 0.15),
           "purple": (0.65, 0.25, 0.85), "white": (0.95, 0.95, 0.95)}
HELD_OUT = (("red", "square"), ("green", "circle"), ("blue", "triangle"), ("yellow", "cross"), ("purple", "ring"), ("white", "square"))
PAIRS = tuple((colour, shape) for colour in COLOURS for shape in SHAPES)
SEEN = tuple(pair for pair in PAIRS if pair not in HELD_OUT)
OPPOSITE = {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}
WORDS = ("<pad>", "<start>", "a", "left", "right", "of", "above", "below") + tuple(COLOURS) + SHAPES
LENGTH = 10


def mask(shape, cx, cy, radius):
    """Which pixels a shape covers."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    dx, dy = x - cx, y - cy
    if shape == "circle":
        return dx ** 2 + dy ** 2 <= radius ** 2
    if shape == "ring":
        return (dx ** 2 + dy ** 2 <= radius ** 2) & (dx ** 2 + dy ** 2 >= (0.55 * radius) ** 2)
    if shape == "square":
        return (np.abs(dx) <= 0.85 * radius) & (np.abs(dy) <= 0.85 * radius)
    if shape == "cross":
        return ((np.abs(dx) <= 0.35 * radius) & (np.abs(dy) <= radius)) | ((np.abs(dy) <= 0.35 * radius) & (np.abs(dx) <= radius))
    if shape == "triangle":                                           # point up
        return (dy <= radius) & (dy >= -radius) & (np.abs(dx) <= (dy + radius) / 2)
    raise ValueError(shape)


def draw(things, rng):
    """A picture of the given things, each (colour, shape, x, y, radius), on a dark background with a little noise."""
    picture = np.full((SIZE, SIZE, 3), 0.12) + rng.normal(0, 0.03, (SIZE, SIZE, 3))
    for colour, shape, cx, cy, radius in things:
        picture[mask(shape, cx, cy, radius)] = np.array(COLOURS[colour]) * rng.uniform(0.85, 1.0)
    return np.clip(picture, 0, 1).astype(np.float32)


def one(rng, pairs):
    colour, shape = pairs[rng.integers(len(pairs))]
    radius = rng.uniform(5.0, 9.0)
    return [(colour, shape, rng.uniform(radius + 1, SIZE - radius - 1), rng.uniform(radius + 1, SIZE - radius - 1), radius)]


def two(rng, pairs):
    """Two things of different colours and different shapes, clearly side by side or one above the other."""
    first = pairs[rng.integers(len(pairs))]
    while True:
        second = pairs[rng.integers(len(pairs))]
        if second[0] != first[0] and second[1] != first[1]:
            break
    radius = rng.uniform(3.5, 5.5, 2)
    along, across = rng.uniform(7.0, 8.5), rng.uniform(-3.0, 3.0)   # half the gap along the axis that separates them, and the offset across it
    middle = rng.uniform(SIZE / 2 - 1.5, SIZE / 2 + 1.5, 2)
    if rng.random() < 0.5:                                           # side by side: the first is on the left
        centres = [(middle[0] - along, middle[1] - across), (middle[0] + along, middle[1] + across)]
    else:                                                            # one above the other: the first is on top
        centres = [(middle[0] - across, middle[1] - along), (middle[0] + across, middle[1] + along)]
    things = [(first[0], first[1], centres[0][0], centres[0][1], radius[0]), (second[0], second[1], centres[1][0], centres[1][1], radius[1])]
    return things[::-1] if rng.random() < 0.5 else things           # either may be mentioned first


def relation(first, second):
    """How the first thing lies relative to the second."""
    dx, dy = first[2] - second[2], first[3] - second[3]
    if abs(dx) >= abs(dy):
        return "left of" if dx < 0 else "right of"
    return "above" if dy < 0 else "below"


def caption(things):
    if len(things) == 1:
        return f"a {things[0][0]} {things[0][1]}"
    first, second = things
    return f"a {first[0]} {first[1]} {relation(first, second)} a {second[0]} {second[1]}"


def swapped_colours(things):
    """The same sentence with the two colours exchanged: the same words, a different picture."""
    first, second = things
    return f"a {second[0]} {first[1]} {relation(first, second)} a {first[0]} {second[1]}"


def swapped_relation(things):
    """The same sentence saying the opposite about where the things are."""
    first, second = things
    return f"a {first[0]} {first[1]} {OPPOSITE[relation(first, second)]} a {second[0]} {second[1]}"


def tokens(sentences):
    """Sentences as rows of word numbers, starting with <start> and padded to LENGTH."""
    out = np.zeros((len(sentences), LENGTH), np.int64)
    for row, sentence in enumerate(sentences):
        words = ["<start>"] + sentence.split()
        out[row, :len(words)] = [WORDS.index(word) for word in words]
    return out


def scenes(count, rng, share_of_two=0.5, pairs=SEEN):
    """`count` scenes: for each the things in it. A share of them hold two things."""
    return [two(rng, pairs) if rng.random() < share_of_two else one(rng, pairs) for _ in range(count)]


def pictures(listed, rng):
    return np.stack([draw(things, rng) for things in listed])
