"""
infrastructure/ui/widgets/components/canvas_manager.py

Manages the creation, layout, and state of MedicalImageCanvas instances.
Extracted from ImageViewer2D.
"""

from typing import Dict, List, Optional, Tuple, Any
import logging

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QSplitter
from PyQt6.QtCore import Qt, pyqtSignal, QObject

from deepprostate.frameworks.infrastructure.ui.widgets.components.medical_image_canvas import (
    MedicalImageCanvas,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.slice_histogram_widget import (
    SliceHistogramWidget,
)
from deepprostate.frameworks.infrastructure.ui.services.image_rendering_service import (
    ImageRenderingService,
)
from deepprostate.frameworks.infrastructure.ui.services.segmentation_overlay_service import (
    SegmentationOverlayService,
)
from deepprostate.core.domain.services.multi_view_manager_service import (
    MultiViewManagerService,
    ViewLayoutMode,
)


class CanvasManager(QObject):
    """
    Manages the lifecycle, layout, and active state of medical image canvases.
    """

    active_view_changed = pyqtSignal(str)

    def __init__(
        self,
        rendering_service: ImageRenderingService,
        overlay_service: SegmentationOverlayService,
        view_manager: MultiViewManagerService,
        parent=None,
    ):
        super().__init__(parent)
        self._rendering_service = rendering_service
        self._overlay_service = overlay_service
        self._view_manager = view_manager
        self.logger = logging.getLogger(self.__class__.__name__)

        self._canvases: Dict[str, MedicalImageCanvas] = {}
        self._active_view_plane = "axial"
        self._layout_mode = "single"

        # Main container widget
        self.widget = QWidget()
        self._layout = QVBoxLayout(self.widget)
        self._layout.setContentsMargins(0, 0, 0, 0)

        self._single_view_container = QWidget()
        self._quad_view_container = QWidget()

        self._layout.addWidget(self._single_view_container)
        self._layout.addWidget(self._quad_view_container)
        self._quad_view_container.hide()

        self._create_canvases()
        self._setup_layouts()

    def _create_canvases(self):
        """Creates the MedicalImageCanvas instances."""
        planes = ["axial", "sagittal", "coronal"]

        # Create specialized canvases
        for plane in planes:
            canvas = MedicalImageCanvas(plane)
            canvas.set_services(
                self._rendering_service, self._overlay_service, self._view_manager
            )
            self._canvases[plane] = canvas

        # Create main canvas (dynamic plane)
        self._main_canvas = MedicalImageCanvas("axial")
        self._main_canvas.set_services(
            self._rendering_service, self._overlay_service, self._view_manager
        )
        self._canvases["main"] = self._main_canvas

    def _setup_layouts(self):
        """Sets up the single and quad view layouts."""
        # Single View Layout
        single_layout = QVBoxLayout(self._single_view_container)
        single_layout.setContentsMargins(0, 0, 0, 0)
        single_layout.addWidget(self._main_canvas)

        # Quad View Layout
        quad_layout = QVBoxLayout(self._quad_view_container)
        quad_layout.setContentsMargins(0, 0, 0, 0)

        main_quad_splitter = QSplitter(Qt.Orientation.Horizontal)
        quad_layout.addWidget(main_quad_splitter)

        left_splitter = QSplitter(Qt.Orientation.Vertical)
        left_splitter.addWidget(self._canvases["axial"])
        left_splitter.addWidget(self._canvases["sagittal"])

        self._right_splitter = QSplitter(Qt.Orientation.Vertical)
        self._right_splitter.addWidget(self._canvases["coronal"])

        self._histogram_widget = SliceHistogramWidget()
        self._histogram_widget.setMinimumHeight(120)
        self._histogram_widget.hide()  # hidden until the user enables it
        self._right_splitter.addWidget(self._histogram_widget)

        main_quad_splitter.addWidget(left_splitter)
        main_quad_splitter.addWidget(self._right_splitter)
        main_quad_splitter.setSizes([400, 400])

    def set_layout_mode(self, mode: str):
        """Switches between 'single' and 'quad' layout modes."""
        if mode == self._layout_mode:
            return

        self._layout_mode = mode

        if mode == "single":
            self._quad_view_container.hide()
            self._single_view_container.show()

            self._main_canvas._plane = self._active_view_plane
            self._main_canvas.set_active(True)
            self._main_canvas.set_fit_to_widget(False)
            self._view_manager.set_layout_mode(ViewLayoutMode.SINGLE)

            for p, canvas in self._canvases.items():
                if p != "main":
                    canvas.set_fit_to_widget(False)

        elif mode == "quad":
            self._single_view_container.hide()
            self._quad_view_container.show()

            self._main_canvas.set_active(False)
            self._view_manager.set_layout_mode(ViewLayoutMode.QUAD)

            for p, canvas in self._canvases.items():
                if p != "main":
                    canvas.set_fit_to_widget(True)

            self.set_active_view(self._active_view_plane)

    def set_active_view(self, plane: str):
        """Sets the active view plane and updates canvas highlighting."""
        self._active_view_plane = plane

        if self._layout_mode == "single":
            self._main_canvas.set_active(True)
            self._main_canvas._plane = plane
            # Deactivate others
            for p, canvas in self._canvases.items():
                if p != "main":
                    canvas.set_active(False)
        else:
            self._main_canvas.set_active(False)
            for p, canvas in self._canvases.items():
                if p != "main":
                    canvas.set_active(p == plane)

        self._view_manager.set_active_view_plane(plane)
        self.active_view_changed.emit(plane)

    def get_canvas(self, plane: str) -> Optional[MedicalImageCanvas]:
        """Returns the canvas for the specified plane."""
        return self._canvases.get(plane)

    def get_active_canvas(self) -> Optional[MedicalImageCanvas]:
        """Returns the currently active canvas."""
        if self._layout_mode == "single":
            return self._main_canvas
        else:
            return self._canvases.get(self._active_view_plane)

    def get_main_canvas(self) -> MedicalImageCanvas:
        return self._main_canvas

    def get_all_canvases(self) -> List[MedicalImageCanvas]:
        return list(self._canvases.values())

    def get_active_plane(self) -> str:
        return self._active_view_plane

    def get_layout_mode(self) -> str:
        return self._layout_mode

    def update_all_canvases(self):
        """Triggers update on all canvases."""
        for canvas in self._canvases.values():
            canvas.update()

    def set_cursor_sync_visibility(self, visible: bool):
        """Updates visibility of cursor sync button/logic if needed."""
        # This might be handled by the parent, but we can expose helper methods
        pass

    def update_display(self, series_uid: str):
        """Updates all canvases with current slice data from view manager."""
        if self._layout_mode == "single":
            slice_data = self._view_manager.get_slice_data_for_plane(
                self._active_view_plane
            )
            if slice_data:
                self._main_canvas.set_image_data(
                    slice_data["slice_data"], slice_data["image_spacing"], series_uid
                )
        else:
            for plane in ["axial", "sagittal", "coronal"]:
                canvas = self._canvases.get(plane)
                if canvas:
                    slice_data = self._view_manager.get_slice_data_for_plane(plane)
                    if slice_data:
                        canvas.set_image_data(
                            slice_data["slice_data"],
                            slice_data["image_spacing"],
                            series_uid,
                        )

    def update_canvas(self, plane: str, series_uid: str):
        """Updates a specific canvas with current slice data."""
        slice_data = self._view_manager.get_slice_data_for_plane(plane)
        if not slice_data:
            return

        if self._layout_mode == "single" and plane == self._active_view_plane:
            self._main_canvas._plane = plane
            self._main_canvas.set_image_data(
                slice_data["slice_data"], slice_data["image_spacing"], series_uid
            )
        elif self._layout_mode == "quad":
            canvas = self._canvases.get(plane)
            if canvas:
                canvas.set_image_data(
                    slice_data["slice_data"], slice_data["image_spacing"], series_uid
                )

    def refresh_visuals(self):
        """Triggers visual update (overlays, etc) on all canvases."""
        for canvas in self._canvases.values():
            # Trigger the update timer to regenerate pixmap with overlays
            if hasattr(canvas, "_update_timer"):
                canvas._update_timer.start(1)

    def get_histogram_widget(self) -> SliceHistogramWidget:
        return self._histogram_widget

    def set_histogram_visible(self, visible: bool) -> None:
        """Show or hide the histogram in the Quad View 4th quadrant."""
        self._histogram_widget.setVisible(visible)
        if visible:
            # Give coronal ~65 % and histogram ~35 % of the right column
            total = self._right_splitter.height()
            self._right_splitter.setSizes([int(total * 0.65), int(total * 0.35)])

    def set_active_tool(self, tool):
        """Sets the active tool for all canvases."""
        for canvas in self._canvases.values():
            if hasattr(canvas, "set_tool"):
                canvas.set_tool(tool)
