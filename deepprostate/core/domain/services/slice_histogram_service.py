"""
core/domain/services/slice_histogram_service.py

Domain service that computes histogram data for a 2D image slice.
Pure computation — no I/O, no UI dependencies.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class HistogramData:
    """Value object carrying pre-computed histogram data for one slice."""

    bin_centers: np.ndarray
    counts: np.ndarray
    window: float
    level: float
    vmin: float
    vmax: float
    mean: float
    std: float
    n_pixels: int

    @property
    def wl_lower(self) -> float:
        return self.level - self.window / 2

    @property
    def wl_upper(self) -> float:
        return self.level + self.window / 2


class SliceHistogramService:
    """
    Computes a pixel-intensity histogram for a 2D slice together with
    the current Window/Level boundaries.
    """

    def compute(
        self,
        slice_array: np.ndarray,
        window: float,
        level: float,
        n_bins: int = 256,
    ) -> Optional[HistogramData]:
        if slice_array is None or slice_array.size == 0:
            return None

        try:
            flat = slice_array.astype(np.float32).ravel()

            # Remove exact-zero background pixels for cleaner stats
            nonzero = flat[flat > 0]
            stats_src = nonzero if nonzero.size > 0 else flat

            vmin = float(flat.min())
            vmax = float(flat.max())
            mean = float(stats_src.mean())
            std = float(stats_src.std())

            # Histogram over the full range, clipped to meaningful bounds
            hist_min = max(vmin, mean - 4 * std)
            hist_max = min(vmax, mean + 4 * std)
            if hist_max <= hist_min:
                hist_min, hist_max = vmin, vmax

            counts, edges = np.histogram(flat, bins=n_bins, range=(hist_min, hist_max))
            bin_centers = (edges[:-1] + edges[1:]) / 2

            return HistogramData(
                bin_centers=bin_centers,
                counts=counts,
                window=window,
                level=level,
                vmin=vmin,
                vmax=vmax,
                mean=mean,
                std=std,
                n_pixels=flat.size,
            )
        except Exception:
            return None
