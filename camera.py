"""Pinhole camera geometry: pixels to angles off the optical axis.

Angles are degrees. Pan is positive to the right, tilt positive upwards.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov: float  # horizontal field of view, degrees

    @property
    def focal(self):
        """Focal length in pixels."""
        return self.width / 2 / math.tan(math.radians(self.hfov) / 2)

    @property
    def center(self):
        return self.width / 2, self.height / 2

    def radius(self, deg):
        """Distance in pixels from the image centre of a point `deg` off-axis."""
        return self.focal * math.tan(math.radians(deg))

    def off_axis(self, u, v):
        """(pan, tilt) of a pixel relative to the optical axis."""
        cx, cy = self.center
        return math.degrees(math.atan((u - cx) / self.focal)), math.degrees(math.atan((cy - v) / self.focal))
