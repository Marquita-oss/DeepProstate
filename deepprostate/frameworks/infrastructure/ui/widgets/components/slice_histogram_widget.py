"""
frameworks/infrastructure/ui/widgets/components/slice_histogram_widget.py

Compact histogram widget for the Quad View 4th quadrant.
Shows pixel-intensity distribution of the active slice with the
current Window/Level region highlighted.
"""

import numpy as np
import logging
from typing import Optional

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt6.QtCore import Qt, QTimer

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as mpatches

from deepprostate.core.domain.services.slice_histogram_service import (
    SliceHistogramService,
    HistogramData,
)


class SliceHistogramWidget(QWidget):
    """
    Displays a real-time intensity histogram for the current 2D slice.

    Updated automatically when the active slice, W/L, or plane changes.
    Renders entirely through SliceHistogramService (domain layer).
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._logger = logging.getLogger(__name__)
        self._service = SliceHistogramService()

        # Debounce timer — avoids re-rendering on every scroll step
        self._debounce = QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(80)
        self._debounce.timeout.connect(self._render_pending)

        self._pending_slice: Optional[np.ndarray] = None
        self._pending_window: float = 400.0
        self._pending_level: float = 40.0
        self._pending_plane: str = "axial"
        self._pending_slice_index: int = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self._title_label = QLabel("Intensity Histogram")
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title_label.setStyleSheet(
            "color: #aaaaaa; font-size: 9pt; font-weight: bold;"
        )
        layout.addWidget(self._title_label)

        self._figure = Figure(facecolor="#1a1a1a", tight_layout=True)
        self._ax = self._figure.add_subplot(111)
        self._canvas = FigureCanvas(self._figure)
        self._canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self._canvas)

        self._stats_label = QLabel("Load an image to see the histogram")
        self._stats_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._stats_label.setStyleSheet("color: #888888; font-size: 8pt;")
        layout.addWidget(self._stats_label)

        self._draw_empty()

    def update_slice(
        self,
        slice_data: np.ndarray,
        window: float,
        level: float,
        plane: str,
        slice_index: int,
    ) -> None:
        """Queue a histogram update (debounced to avoid thrashing during scroll)."""
        self._pending_slice = slice_data
        self._pending_window = window
        self._pending_level = level
        self._pending_plane = plane
        self._pending_slice_index = slice_index
        self._debounce.start()

    def _render_pending(self) -> None:
        if self._pending_slice is None:
            return
        data = self._service.compute(
            self._pending_slice,
            window=self._pending_window,
            level=self._pending_level,
        )
        if data:
            self._draw(data, self._pending_plane, self._pending_slice_index)
        else:
            self._draw_empty()

    def _draw(self, data: HistogramData, plane: str, slice_index: int) -> None:
        ax = self._ax
        ax.clear()
        ax.set_facecolor("#1a1a1a")
        self._figure.patch.set_facecolor("#1a1a1a")

        # Histogram bars
        bar_width = (
            data.bin_centers[1] - data.bin_centers[0]
            if len(data.bin_centers) > 1
            else 1
        )
        ax.bar(
            data.bin_centers,
            data.counts,
            width=bar_width,
            color="#4a90d9",
            alpha=0.75,
            linewidth=0,
        )

        # W/L shaded region
        ax.axvspan(
            data.wl_lower,
            data.wl_upper,
            alpha=0.18,
            color="#f5a623",
            label="W/L window",
        )

        # Level centre line
        ax.axvline(
            data.level,
            color="#f5a623",
            linewidth=1.2,
            linestyle="--",
            alpha=0.9,
            label=f"Level {data.level:.0f}",
        )

        # Axes styling
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        ax.tick_params(colors="#888888", labelsize=6)
        ax.xaxis.label.set_color("#888888")
        ax.yaxis.label.set_color("#888888")
        ax.set_xlabel("Intensity", fontsize=7, color="#888888")
        ax.set_ylabel("Pixels", fontsize=7, color="#888888")

        # Legend
        wl_patch = mpatches.Patch(
            color="#f5a623", alpha=0.5, label=f"W={data.window:.0f}  L={data.level:.0f}"
        )
        ax.legend(
            handles=[wl_patch],
            loc="upper right",
            fontsize=6,
            framealpha=0.3,
            labelcolor="#dddddd",
        )

        self._canvas.draw_idle()

        # Title and stats
        self._title_label.setText(f"{plane.capitalize()} · slice {slice_index}")
        self._stats_label.setText(
            f"min {data.vmin:.0f}  mean {data.mean:.0f}  max {data.vmax:.0f}  σ {data.std:.0f}"
        )

    def _draw_empty(self) -> None:
        ax = self._ax
        ax.clear()
        ax.set_facecolor("#1a1a1a")
        self._figure.patch.set_facecolor("#1a1a1a")
        ax.text(
            0.5,
            0.5,
            "No image loaded",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#555555",
            fontsize=9,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.set_xticks([])
        ax.set_yticks([])
        self._canvas.draw_idle()
        self._title_label.setText("Intensity Histogram")
        self._stats_label.setText("Load an image to see the histogram")
