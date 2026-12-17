"""Extract observations from one public camera exposure at any solver level."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.v2.common import cf
from pipeline.v2.instrument_profile import PROFILE
import bragg


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    pixel_m: float
    electrons: float

    @classmethod
    def from_snapshot(cls, snapshot):
        return cls(np.asarray(snapshot["image"]), float(snapshot["pixel_size_m"]),
                   float(snapshot["electrons"]))

    def blank(self, on_rejection=None):
        """Keep exposure statistics even when the centroid must be rejected."""
        total = self.image.sum()
        fraction = float(total / max(self.electrons, 1.0))
        result = dict(px=self.pixel_m, capture=fraction, half=len(self.image) * self.pixel_m / 2.0,
                      detected=float(min(total, PROFILE.max_electrons)), blank=None)
        if fraction > 0.95:
            try:
                result["blank"] = cf.moment(self.image, self.pixel_m)
            except ValueError as error:
                if on_rejection is not None:
                    on_rejection(error)
        return result

    def diffraction(self, extract=bragg.measure):
        return extract(self.image, self.pixel_m)

    def grating(self, extract, spec, anchor, setting, *, undeflected):
        return extract(self.image, self.pixel_m, self.electrons, spec, anchor, setting,
                       undeflected=undeflected)
