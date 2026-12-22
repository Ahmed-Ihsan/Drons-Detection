"""Finds the places where an edited clip is spliced, so nothing is carried from one shot into the next."""

import math

import cv2
import numpy as np

IMAGE_CHANGE = 8.0  # mean grey-level change between frames; ordinary motion stays below 2
JUMP_PX = 60  # a hop the drone cannot make in one frame...
JUMP_CHANGE = 1.0  # ...counts as a splice only if the whole image also changed a little
JUMP_GAP = 20  # frames without a sighting the hop may span


class SceneCuts:
    """Feed it every frame with the drone's position; `frames` lists the first frame of each new shot."""

    def __init__(self):
        self.frames = []
        self._frame = -1
        self._small = self._seen = None  # previous thumbnail, and where the drone was last seen
        self._changes = []  # (image change, frame) since then

    def update(self, image, position):
        """position: drone centre in pixels, or None. Returns True if the past should be forgotten now.

        That is when a cut was found, or when the image changed a little while the drone was out of sight. The
        second may turn out to be a cut, but `frames` can only tell once the drone is seen again.
        """
        self._frame += 1
        small = cv2.resize(image, (64, 48)).astype(np.float32)
        change = 0.0 if self._small is None else float(np.abs(small - self._small).mean())
        self._small = small
        self._changes.append((change, self._frame))
        found = change > (JUMP_CHANGE if position is None else IMAGE_CHANGE)
        if change > IMAGE_CHANGE:
            self.frames.append(self._frame)
        if position is not None:
            jumped = self._seen is not None and math.dist(position, self._seen) > JUMP_PX
            largest, at = max(self._changes)
            if jumped and len(self._changes) <= JUMP_GAP and largest > JUMP_CHANGE and at not in self.frames:
                self.frames.append(at)
                found = True
            self._seen, self._changes = position, []
        return found
