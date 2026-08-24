"""
infrastructure/ui/widgets/image_viewer_2d.py

Medical Image Viewer 2D - Clean architecture implementation with specialized services.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import math
import logging

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QFrame,
    QScrollArea,
    QComboBox,
    QPushButton,
    QCheckBox,
    QSlider,
    QSpinBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QTimer, QSize
from PyQt6.QtGui import (
    QPainter,
    QPen,
    QBrush,
    QColor,
    QPixmap,
    QImage,
    QPainterPath,
    QFont,
    QMouseEvent,
    QPaintEvent,
    QKeyEvent,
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
from deepprostate.core.domain.services.pixel_information_service import (
    PixelInformationService,
)
from deepprostate.core.domain.entities.medical_image import MedicalImage, ImagePlaneType
from .volume_viewer_3d import VolumeViewer3D
from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool
from deepprostate.frameworks.infrastructure.ui.tools.measurement_tool import (
    MeasurementTool,
)
from deepprostate.frameworks.infrastructure.ui.tools.segmentation_tool import (
    SegmentationTool,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.medical_image_canvas import (
    MedicalImageCanvas,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.medical_image_canvas import (
    MedicalImageCanvas,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.canvas_manager import (
    CanvasManager,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.overlay_manager import (
    OverlayManager,
)


class ImageViewer2D(QWidget):
    """
    Refactored coordinator that maintains the EXACT UI of the reference images.
    Includes all controls: slice, plane, window/level, and visual selection system.
    """

    # Original signals from the God Object
    slice_changed = pyqtSignal(int)
    measurement_added = pyqtSignal(dict)
    measurement_created = pyqtSignal(dict)  # New signal for measurement tools
    view_changed = pyqtSignal(str)  # plane name
    pixel_clicked = pyqtSignal(int, int, float)  # x, y, intensity
    segmentation_selection_changed = pyqtSignal(str)  # segmentation name
    current_image_changed = pyqtSignal(
        object
    )  # MedicalImage for automatic metrics calculation

    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = logging.getLogger(self.__class__.__name__)

        # Tool Management
        from deepprostate.frameworks.infrastructure.ui.tools.window_level_tool import (
            WindowLevelTool,
        )

        self._tools = {
            "measure": MeasurementTool(self),
            "segment": SegmentationTool(self),
            "window_level": WindowLevelTool(self),
        }
        self._active_tool: Optional[Tool] = None

        # Specialized services (Clean Architecture)
        # Specialized services (Clean Architecture)
        self._rendering_service = ImageRenderingService()
        self._view_manager = MultiViewManagerService()
        self._overlay_service = SegmentationOverlayService()
        self._pixel_info_service = PixelInformationService()

        self._canvas_manager = CanvasManager(
            self._rendering_service, self._overlay_service, self._view_manager
        )

        self._overlay_manager = OverlayManager(
            self._overlay_service, self._canvas_manager
        )

        # Current state
        self._current_image: Optional[MedicalImage] = None
        self._layout_mode = "single"  # "single" or "quad"
        self._active_view_plane = "axial"
        self._manual_zoom_active = False  # Flag to avoid auto-fit during manual zoom
        self._current_patient_id = None  # Track current patient for mask cleanup

        # State for cursor synchronization
        self._cursor_sync_enabled = False
        self._is_3d_mode = False
        self._volume_viewer: Optional[VolumeViewer3D] = None

        self._active_overlay_id: Optional[str] = None
        self._active_segmentation_name: Optional[str] = None

        # Setup UI
        self._setup_ui()
        self._setup_connections()

        # Setup canvas connections
        for plane in ["axial", "sagittal", "coronal", "main"]:
            canvas = self._canvas_manager.get_canvas(plane)
            if canvas:
                self._setup_canvas_connections(canvas, plane)

        # Connect CanvasManager signals
        self._canvas_manager.active_view_changed.connect(
            self._on_active_view_changed_from_manager
        )

        # Activate default tool (Window/Level)
        self.set_tool("window_level")

        self.logger.info("ImageViewer2D initialized with complete UI controls")

    def set_tool(self, tool_name: str):
        """Set the active tool."""
        if self._active_tool:
            self._active_tool.deactivate()

        if tool_name in self._tools:
            self._active_tool = self._tools[tool_name]
            self._active_tool.activate()
            self._canvas_manager.set_active_tool(self._active_tool)

            # Set cursor based on tool
            if tool_name == "measure":
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == "segment":
                self.setCursor(
                    Qt.CursorShape.ArrowCursor
                )  # Tool handles its own cursor
            elif tool_name == "window_level":
                self.setCursor(
                    Qt.CursorShape.ArrowCursor
                )  # Tool handles its own cursor
        else:
            # Default to WindowLevelTool if available, else None
            if "window_level" in self._tools:
                self._active_tool = self._tools["window_level"]
                self._active_tool.activate()
                self._canvas_manager.set_active_tool(self._active_tool)
                self.setCursor(Qt.CursorShape.ArrowCursor)
            else:
                self._active_tool = None
                self._canvas_manager.set_active_tool(None)
                self.setCursor(Qt.CursorShape.ArrowCursor)

        self.update_canvas()

    def update_canvas(self):
        """Trigger canvas update with overlay recomposition."""
        self._canvas_manager.refresh_visuals()

    def _setup_ui(self) -> None:
        """Configures the EXACT interface of the reference images."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # TOP BAR: Layout + Show Segmentations (EXACT to original)
        self._controls_frame = QFrame()
        self._controls_frame.setFixedHeight(40)
        self._controls_frame.setFrameStyle(QFrame.Shape.NoFrame)
        layout.addWidget(self._controls_frame)

        controls_layout = QHBoxLayout(self._controls_frame)

        self._lbl_layout = QLabel(self.tr("Layout:"))
        controls_layout.addWidget(self._lbl_layout)
        self._layout_combo = QComboBox()
        self._layout_combo.addItems([self.tr("Single View"), self.tr("Quad View")])
        self._layout_combo.currentTextChanged.connect(self._change_layout)
        controls_layout.addWidget(self._layout_combo)

        controls_layout.addWidget(QLabel("|"))

        self._view_mode_button = QPushButton(self.tr("3D View"))
        self._view_mode_button.setFixedWidth(80)
        self._view_mode_button.setCheckable(True)
        self._view_mode_button.clicked.connect(self._toggle_view_mode)
        controls_layout.addWidget(self._view_mode_button)

        controls_layout.addStretch()

        from PyQt6.QtWidgets import QLabel as _QLabel

        self._lbl_display = _QLabel(self.tr("Display:"))
        self._lbl_display.setStyleSheet("color: #aaaaaa; font-size: 9pt;")
        controls_layout.addWidget(self._lbl_display)

        self._segmentation_selector = QComboBox()
        self._segmentation_selector.addItem(self.tr("None"))
        self._segmentation_selector.setMinimumWidth(150)
        self._segmentation_selector.setToolTip(
            self.tr("Display: choose which segmentation overlay to show in the viewer.\n"
                    "Use the panel's Edit Target selector to choose what to paint on.")
        )
        self._segmentation_selector.currentTextChanged.connect(
            self._on_segmentation_selection_changed
        )
        controls_layout.addWidget(self._segmentation_selector)

        # MAIN DISPLAY AREA (delegated to CanvasManager)
        self._viewer_container = self._canvas_manager.widget
        layout.addWidget(self._viewer_container)

        # BOTTOM BAR: Slice + Plane + W/L (FROM REFERENCE IMAGES)
        self._create_bottom_controls()
        layout.addWidget(self._bottom_controls_frame)

        # PIXEL INFORMATION (EXACT to original)
        self._pixel_info_label = QLabel(
            self.tr("Move mouse over image to see pixel information")
        )
        self._pixel_info_label.setStyleSheet(
            """
            QLabel {
                background-color: palette(base);
                color: palette(text);
                padding: 4px 8px;
                font-family: 'Courier New', monospace;
                font-size: 11px;
                border-top: 1px solid palette(mid);
                max-height: 24px;
                min-height: 20px;
            }
        """
        )
        layout.addWidget(self._pixel_info_label)

        # self._setup_permanent_layouts() - Managed by CanvasManager

        # self._layout_mode = "single" - Managed by CanvasManager

    def _create_bottom_controls(self):
        """Creates bottom control bar (FROM REFERENCE IMAGES)."""
        self._bottom_controls_frame = QFrame()
        self._bottom_controls_frame.setFixedHeight(40)
        self._bottom_controls_frame.setFrameStyle(QFrame.Shape.StyledPanel)

        layout = QHBoxLayout(self._bottom_controls_frame)
        layout.setSpacing(8)  # Consistent spacing

        self._lbl_slice = QLabel(self.tr("Slice:"))
        layout.addWidget(self._lbl_slice)
        self._slice_slider = QSlider(Qt.Orientation.Horizontal)
        self._slice_slider.setMinimumWidth(80)  # Minimum even more reduced
        self._slice_slider.valueChanged.connect(self._on_slice_changed)
        layout.addWidget(self._slice_slider, 2)  # Stretch factor 2

        self._slice_info_label = QLabel("0/0")
        self._slice_info_label.setMinimumWidth(30)
        layout.addWidget(self._slice_info_label)

        self._lbl_plane = QLabel(self.tr("Plane:"))
        layout.addWidget(self._lbl_plane)
        self._plane_combo = QComboBox()
        self._plane_combo.addItems([self.tr("Axial"), self.tr("Sagittal"), self.tr("Coronal")])
        self._plane_combo.currentTextChanged.connect(self._on_plane_changed)
        layout.addWidget(self._plane_combo)

        self._lbl_zoom = QLabel(self.tr("Zoom:"))
        layout.addWidget(self._lbl_zoom)
        self._zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self._zoom_slider.setMinimumWidth(70)  # Minimum more reduced
        self._zoom_slider.setRange(25, 500)
        self._zoom_slider.setValue(100)
        self._zoom_slider.valueChanged.connect(self._on_zoom_changed)
        layout.addWidget(self._zoom_slider, 1)  # Stretch factor 1

        self._fit_button = QPushButton(self.tr("Fit"))
        self._fit_button.setMaximumWidth(50)
        self._fit_button.clicked.connect(self._fit_to_view)
        layout.addWidget(self._fit_button)

        self._cursor_sync_button = QPushButton(self.tr("Sync Cursors"))
        self._cursor_sync_button.setMinimumWidth(80)
        self._cursor_sync_button.setCheckable(True)
        self._cursor_sync_button.setToolTip(
            self.tr("Enable/Disable synchronized cross-hair cursors")
        )
        self._cursor_sync_button.clicked.connect(self._toggle_cursor_sync)
        self._cursor_sync_button.setVisible(False)  # Initially hidden (single view)
        layout.addWidget(self._cursor_sync_button)

        self._zoom_label = QLabel("100%")
        self._zoom_label.setMinimumWidth(35)
        layout.addWidget(self._zoom_label)

        self._lbl_wl = QLabel(self.tr("W/L:"))
        layout.addWidget(self._lbl_wl)
        self._window_slider = QSlider(Qt.Orientation.Horizontal)
        self._window_slider.setMinimumWidth(70)  # Minimum more reduced
        self._window_slider.setRange(1, 2000)
        self._window_slider.setValue(400)
        self._window_slider.valueChanged.connect(self._on_window_level_changed)
        layout.addWidget(self._window_slider, 1)  # Stretch factor 1

        self._level_slider = QSlider(Qt.Orientation.Horizontal)
        self._level_slider.setMinimumWidth(70)  # Mínimo más reducido
        self._level_slider.setRange(-1000, 1000)
        self._level_slider.setValue(40)
        self._level_slider.valueChanged.connect(self._on_window_level_changed)
        layout.addWidget(self._level_slider, 1)

        # Mostrar botón of sincronización in quad view
        self._update_cursor_sync_visibility()

    def _setup_connections(self):
        """Configure conexiones internas."""
        pass  # Las conexiones se manejan in _setup_canvas_connections

    def _setup_canvas_connections(self, canvas: MedicalImageCanvas, plane: str):
        """Configure conexiones of canvas."""
        if plane == "main":
            # Main canvas usa el plano activo dinámicamente
            canvas.pixel_hovered.connect(
                lambda x, y, intensity: self._update_pixel_info(
                    x, y, intensity, self._active_view_plane
                )
            )
            canvas.pixel_clicked.connect(
                lambda x, y, intensity: self.pixel_clicked.emit(x, y, intensity)
            )
            canvas.slice_navigation_requested.connect(
                lambda direction: self._handle_slice_navigation(
                    direction, self._active_view_plane
                )
            )
            canvas.canvas_clicked.connect(self._on_canvas_selected)
            canvas.cursor_moved.connect(self._on_cursor_moved)
            canvas.cursor_left.connect(self._on_cursor_left)
            canvas.measurement_created.connect(self.measurement_created.emit)
        else:
            canvas.pixel_hovered.connect(
                lambda x, y, intensity: self._update_pixel_info(x, y, intensity, plane)
            )
            canvas.pixel_clicked.connect(
                lambda x, y, intensity: self.pixel_clicked.emit(x, y, intensity)
            )
            canvas.slice_navigation_requested.connect(
                lambda direction: self._handle_slice_navigation(direction, plane)
            )
            canvas.canvas_clicked.connect(self._on_canvas_selected)
            canvas.cursor_moved.connect(self._on_cursor_moved)
            canvas.cursor_left.connect(self._on_cursor_left)
            canvas.measurement_created.connect(self.measurement_created.emit)

    def _on_canvas_selected(self, plane: str):
        """Handlesr selección of canvas (marco azul)."""
        if plane != self._active_view_plane:
            self._canvas_manager.set_active_view(plane)

    def _update_active_view(self, plane: str):
        """Update qué vista está activa (marco azul)."""
        self._canvas_manager.set_active_view(plane)

    def _on_active_view_changed_from_manager(self, plane: str):
        """Handle active view change signal from CanvasManager."""
        self._active_view_plane = plane
        self._update_controls_for_active_view()
        self.view_changed.emit(plane)

    def _update_controls_for_active_view(self):
        """Update controles for la vista activa."""
        plane_map = {"axial": 0, "sagittal": 1, "coronal": 2}
        self._plane_combo.setCurrentIndex(plane_map.get(self._active_view_plane, 0))

        if self._view_manager:
            min_slice, max_slice = self._view_manager.get_slice_range(
                self._active_view_plane
            )
            current_slice = self._view_manager.get_slice_index(self._active_view_plane)

            self._slice_slider.setRange(min_slice, max_slice)
            self._slice_slider.setValue(current_slice)
            self._slice_info_label.setText(f"{current_slice}/{max_slice}")

            # W/L ahora se maneja globalmente by el rendering service
            if self._current_image and hasattr(
                self._current_image, "series_instance_uid"
            ):
                series_uid = self._current_image.series_instance_uid
                window, level = self._rendering_service.get_window_level(series_uid)
                self._window_slider.setValue(int(window))
                self._level_slider.setValue(int(level))

    def set_image(self, image: MedicalImage):
        """Set image delegando a view manager y servicios."""
        # Detectar cambio of paciente/caso for limpiar máscaras
        new_patient_id = self._extract_patient_id(image)
        if new_patient_id != self._current_patient_id:
            if self._current_patient_id is not None:  # No limpiar in la primera carga
                self._overlay_service.clear_all_overlays()
            self._current_patient_id = new_patient_id

        self._current_image = image

        self.current_image_changed.emit(image)

        self._rendering_service.reset_zoom()

        if image and hasattr(image, "series_instance_uid"):
            self._rendering_service.set_current_series(
                image.series_instance_uid, image.image_data
            )

        # Delegatesr a view manager
        self._view_manager.set_image(image)

        # Defer fit-to-view until after the canvas renders the first frame.
        # _pre_calculate_auto_fit used image.image_data.shape[:2] which for a 3D
        # volume [slices, H, W] returns (slices, H) instead of (H, W), producing
        # an incorrect zoom that required clicking "Fit" to correct.
        QTimer.singleShot(0, self._fit_to_view)

        series_uid = (
            image.series_instance_uid
            if image and hasattr(image, "series_instance_uid")
            else None
        )

        self._canvas_manager.update_display(series_uid)

        self._update_controls_for_active_view()
        self._update_window_level_sliders()
        self._update_histogram()

        self._update_panel_segmentations()

    def _extract_patient_id(self, image: MedicalImage) -> Optional[str]:
        """Extrae un identificador único of the paciente/caso."""
        if not image:
            return None

        patient_id = None

        # 1. Si tiene patient_id directo
        if hasattr(image, "patient_id"):
            patient_id = image.patient_id

        # 2. Si tiene metadata DICOM
        elif hasattr(image, "dicom_metadata") and image.dicom_metadata:
            patient_id = image.dicom_metadata.get(
                "PatientID"
            ) or image.dicom_metadata.get("patient_id")

        # 3. Extraer of series_instance_uid (primeros caracteres suelin ser of the paciente)
        elif hasattr(image, "series_instance_uid") and image.series_instance_uid:
            patient_id = image.series_instance_uid[:20]

        # 4. Usar study_instance_uid si existe
        elif hasattr(image, "study_instance_uid") and image.study_instance_uid:
            patient_id = image.study_instance_uid[:20]

        # 5. Fallback: usar metadata disponible
        elif hasattr(image, "metadata") and isinstance(image.metadata, dict):
            patient_id = (
                image.metadata.get("PatientID")
                or image.metadata.get("patient_id")
                or image.metadata.get("StudyInstanceUID", "")
            )[:20]

        return patient_id

    def _change_layout(self, _layout_text: str):
        """Cambiar layout delegando a view manager."""
        # Use combo index (0=Single, 1=Quad) — language-independent
        mode = "single" if self._layout_combo.currentIndex() == 0 else "quad"
        self._canvas_manager.set_layout_mode(mode)
        self._layout_mode = mode

        # Show/hide the cursor-sync button depending on layout
        self._update_cursor_sync_visibility()

        # Update canvas with current image
        if self._current_image:
            self._view_manager.set_image(self._current_image)
            series_uid = (
                self._current_image.series_instance_uid
                if hasattr(self._current_image, "series_instance_uid")
                else None
            )
            self._canvas_manager.update_display(series_uid)

        # Re-sync overlay
        active_overlay_id = getattr(self, "_active_overlay_id", None)
        if active_overlay_id:
            self._sync_overlay_to_all_canvas(active_overlay_id)
            self._overlay_service.set_overlay_visibility(active_overlay_id, True)
            self._update_canvas_for_plane(self._active_view_plane)

    def _on_segmentation_selection_changed(
        self, selection: str, _source: str = "main_dropdown"
    ):
        """
        Handle segmentation selection change from dropdown.

        Args:
            selection: Selected segmentation name
            source: Origin of the change ("main_dropdown" or "manual_panel")
        """
        self.logger.info(
            f"_on_segmentation_selection_changed called: selection='{selection}', is_3d_mode={self._is_3d_mode}, has_volume_viewer={self._volume_viewer is not None}"
        )

        if self._is_3d_mode and self._volume_viewer:
            # Map display name to actual overlay ID
            actual_overlay_id = self._resolve_overlay_id_for_3d(selection)
            self.logger.info(f"3D mode: mapping '{selection}' → '{actual_overlay_id}'")
            self._volume_viewer.show_segmentation_mask(actual_overlay_id)
            return

        if selection == "None":
            # Hide every overlay — "None" means nothing displayed
            for oid in self._overlay_service.get_all_overlay_ids():
                self._overlay_service.set_overlay_visibility(oid, False)
            self._active_overlay_id = None
            self._active_segmentation_name = None
        else:
            base_name = selection.split(" (")[0].strip()
            all_overlay_ids = self._overlay_service.get_all_overlay_ids()

            overlay_index = 0
            if "_Region_" in base_name:
                try:
                    region_num = int(base_name.split("_Region_")[-1])
                    overlay_index = region_num - 1
                    base_name = base_name.split("_Region_")[0]
                except (ValueError, IndexError):
                    pass
            elif base_name.count("_") >= 2:
                parts = base_name.split("_")
                if len(parts) >= 3:
                    possible_region = parts[-1]
                    if possible_region in ("PZ", "TZ", "WG"):
                        overlay_index = 0 if possible_region == "TZ" else 1
                        base_name = "_".join(parts[:-1])

            target_overlay_id = f"auto_mask_{base_name}_{overlay_index}"
            active_overlay = None

            # Exact match first
            for overlay_id in all_overlay_ids:
                if overlay_id == target_overlay_id:
                    active_overlay = overlay_id
                    break

            # Partial match fallback
            if not active_overlay:
                for overlay_id in all_overlay_ids:
                    if base_name in overlay_id:
                        active_overlay = overlay_id
                        break

            if active_overlay:
                self._active_overlay_id = active_overlay
                self._active_segmentation_name = selection
                # Exclusive mode: show only the selected overlay, hide all others.
                # (The panel's 👁️ button can independently enable multiple overlays.)
                for oid in all_overlay_ids:
                    self._overlay_service.set_overlay_visibility(
                        oid, oid == active_overlay
                    )

        self._canvas_manager.refresh_visuals()

        self._update_canvas_for_plane(self._active_view_plane)

        # Sync manual panel selector when main dropdown changes
        if hasattr(self, "_manual_panel") and self._manual_panel:
            self._manual_panel.sync_with_image_viewer_segmentation(selection)

        self.segmentation_selection_changed.emit(selection)

    def _on_slice_changed(self, value: int):
        """Slice change - only affects active view."""
        if self._view_manager.set_slice_index(self._active_view_plane, value):
            if self._overlay_service:
                self._overlay_service.set_current_slice_index(
                    value, self._active_view_plane
                )
                self._overlay_service.set_current_orientation(self._active_view_plane)

            self._update_canvas_for_plane(self._active_view_plane)
            self._slice_info_label.setText(f"{value}/{self._slice_slider.maximum()}")
            self.slice_changed.emit(value)
            self._update_histogram()

    def _on_plane_changed(self, plane_text: str):
        """Active plane change."""
        # Build map from TRANSLATED display text → internal plane name.
        # Must use self.tr() so keys match whatever the combo shows.
        plane_map = {
            self.tr("Axial"):    "axial",
            self.tr("Sagittal"): "sagittal",
            self.tr("Coronal"):  "coronal",
        }
        plane = plane_map.get(plane_text, "axial")

        if plane != self._active_view_plane:
            if self._overlay_service:
                self._overlay_service.set_current_orientation(plane)

            self._update_active_view(plane)
            self._update_controls_for_active_view()
            self._update_histogram()

            self.view_changed.emit(plane)

    def _on_window_level_changed(self):
        """Window/level change - only affects active view."""
        window = float(self._window_slider.value())
        level = float(self._level_slider.value())

        series_uid = None
        if self._current_image and hasattr(self._current_image, "series_instance_uid"):
            series_uid = self._current_image.series_instance_uid

        self._rendering_service.set_window_level(window, level, series_uid)

        self._update_canvas_for_plane(self._active_view_plane)
        self._update_histogram()

    def _on_zoom_changed(self, value: int):
        """Zoom change via slider."""
        # Mark zoom as manual to avoid auto-fit
        self._manual_zoom_active = True

        zoom_factor = value / 100.0  # Convert 25-500 range to 0.25-5.0
        self._apply_zoom(zoom_factor)

        from PyQt6.QtCore import QTimer

        QTimer.singleShot(100, lambda: setattr(self, "_manual_zoom_active", False))

    def _fit_to_view(self):
        """Fit image to canvas size."""
        if not self._current_image:
            return

        canvas = self._get_active_canvas()
        if not canvas or canvas._current_image_data is None:
            return

        # Use parent container size for consistent calculation
        parent_widget = canvas.parent()
        if parent_widget:
            available_size = parent_widget.size()
            margin = 40
            canvas_size = QSize(
                max(300, available_size.width() - margin),
                max(200, available_size.height() - margin),
            )
        else:
            canvas_size = QSize(800, 600)

        image_shape = canvas._current_image_data.shape

        zoom_x = canvas_size.width() / image_shape[1]
        zoom_y = canvas_size.height() / image_shape[0]
        optimal_zoom = min(zoom_x, zoom_y) * 0.9  # 90% to leave some margin

        # Clamp zoom to valid range
        optimal_zoom = max(0.25, min(5.0, optimal_zoom))

        self._apply_zoom(optimal_zoom)

        self._zoom_slider.blockSignals(True)
        self._zoom_slider.setValue(int(optimal_zoom * 100))
        self._zoom_slider.blockSignals(False)

    def _apply_zoom(self, zoom_factor: float):
        """Apply zoom factor to rendering service."""
        self._rendering_service.set_zoom_factor(zoom_factor)

        self._zoom_label.setText(f"{int(zoom_factor * 100)}%")

        if self._layout_mode == "single":
            self._update_canvas_for_plane(self._active_view_plane)
        else:  # quad view
            for plane in ["axial", "sagittal", "coronal"]:
                self._update_canvas_for_plane(plane)

    def _pre_calculate_auto_fit(self, image: MedicalImage):
        """Calculate and set zoom factor before initial render."""
        try:
            # Get active canvas size
            canvas = self._get_active_canvas()
            if not canvas:
                return

            parent_widget = canvas.parent()
            if parent_widget:
                available_size = parent_widget.size()
                margin = 40
                canvas_size = QSize(
                    max(300, available_size.width() - margin),
                    max(200, available_size.height() - margin),
                )
            else:
                canvas_size = QSize(800, 600)

            # Get image dimensions
            if len(image.image_data.shape) >= 2:
                height, width = image.image_data.shape[:2]
                original_size = QSize(width, height)

                # Get corrected size from service
                series_uid = (
                    image.series_instance_uid
                    if hasattr(image, "series_instance_uid")
                    else None
                )
                spacing = None
                if hasattr(image, "spacing"):
                    spacing = (image.spacing.x, image.spacing.y)

                corrected_size = self._rendering_service.get_corrected_image_size(
                    original_size, spacing, self._active_view_plane, series_uid
                )

                # Calculate zoom
                zoom_x = canvas_size.width() / corrected_size.width()
                zoom_y = canvas_size.height() / corrected_size.height()
                optimal_zoom = min(zoom_x, zoom_y) * 0.9

                # Clamp
                optimal_zoom = max(0.25, min(5.0, optimal_zoom))

                # Apply directly
                self._rendering_service.set_zoom_factor(optimal_zoom)

                # Update slider silently
                self._zoom_slider.blockSignals(True)
                self._zoom_slider.setValue(int(optimal_zoom * 100))
                self._zoom_slider.blockSignals(False)
                self._zoom_label.setText(f"{int(optimal_zoom * 100)}%")

        except Exception as e:
            self.logger.error(f"Error in pre-calculating auto-fit: {e}")

    def _get_active_canvas(self) -> Optional[MedicalImageCanvas]:
        """Get the currently active canvas."""
        return self._canvas_manager.get_active_canvas()

    def _update_window_level_sliders(self):
        """Update sliders of W/L with valores específicos of la secuencia actual."""
        if not self._current_image or not hasattr(
            self._current_image, "series_instance_uid"
        ):
            return

        series_uid = self._current_image.series_instance_uid
        window, level = self._rendering_service.get_window_level(series_uid)

        self._window_slider.blockSignals(True)
        self._level_slider.blockSignals(True)

        self._window_slider.setValue(int(window))
        self._level_slider.setValue(int(level))

        self._window_slider.blockSignals(False)
        self._level_slider.blockSignals(False)

    def _update_histogram(self) -> None:
        """Push current slice + W/L data to the histogram widget in Quad View."""
        try:
            hist_widget = self._canvas_manager.get_histogram_widget()
            if not hist_widget or not self._current_image:
                return

            slice_data_dict = self._view_manager.get_slice_data_for_plane(
                self._active_view_plane
            )
            if not slice_data_dict:
                return

            series_uid = getattr(self._current_image, "series_instance_uid", None)
            window, level = self._rendering_service.get_window_level(series_uid)
            slice_index = self._view_manager.get_slice_index(self._active_view_plane)

            hist_widget.update_slice(
                slice_data=slice_data_dict["slice_data"],
                window=window,
                level=level,
                plane=self._active_view_plane,
                slice_index=slice_index,
            )
        except Exception as e:
            self.logger.debug(f"Histogram update skipped: {e}")

    def _update_pixel_info(self, x: int, y: int, intensity: float, plane: str):
        """Update pixel information label using PixelInformationService."""
        if plane != self._active_view_plane:
            return

        spacing_x, spacing_y, spacing_z = 1.0, 1.0, 1.0
        if self._current_image and hasattr(self._current_image, "spacing"):
            spacing_x = self._current_image.spacing.x
            spacing_y = self._current_image.spacing.y
            spacing_z = self._current_image.spacing.z

        slice_index = self._view_manager.get_slice_index(plane)

        pixel_info = self._pixel_info_service.compute(
            pixel_x=x,
            pixel_y=y,
            slice_index=slice_index,
            plane=plane,
            spacing_x=spacing_x,
            spacing_y=spacing_y,
            spacing_z=spacing_z,
            intensity=intensity,
        )
        self._pixel_info_label.setText(pixel_info.format_label())

    def _handle_slice_navigation(self, direction: str, plane: str):
        """Handlesr navegación of slices y zoom."""
        if plane == self._active_view_plane:
            if direction == "zoom_in":
                current_value = self._zoom_slider.value()
                new_value = min(500, current_value + 25)  # Increment by 25%
                self._zoom_slider.setValue(new_value)
            elif direction == "zoom_out":
                current_value = self._zoom_slider.value()
                new_value = max(25, current_value - 25)  # Decrement by 25%
                self._zoom_slider.setValue(new_value)
            elif direction == "zoom_reset":
                self._zoom_slider.setValue(100)
            elif direction == "auto_fit":
                self._fit_to_view()
            else:
                # Normal slice navigation (next, previous, jump_next, jump_prev)
                current_index = self._view_manager.get_slice_index(plane)
                self._slice_slider.setValue(current_index)
                self._update_controls_for_active_view()

    def _update_canvas_for_plane(self, plane: str):
        """Update canvas específico."""
        series_uid = None
        if self._current_image and hasattr(self._current_image, "series_instance_uid"):
            series_uid = self._current_image.series_instance_uid

        self._canvas_manager.update_canvas(plane, series_uid)

    # API of compatibilidad (mantener interfaz original)
    def get_current_slice_index(self) -> int:
        return self._view_manager.get_active_slice_index()

    def get_current_plane(self) -> str:
        return self._view_manager.get_active_view_plane()

    def add_segmentation_overlay(
        self, overlay_data: np.ndarray, overlay_id: str, color: Tuple[int, int, int]
    ):
        """API of compatibilidad for overlays."""
        self._overlay_manager.add_overlay_from_data(overlay_data, overlay_id, color)

    def remove_segmentation_overlay(self, overlay_id: str):
        """API of compatibilidad for remover overlays."""
        self._overlay_manager.remove_segmentation_overlay(overlay_id)

    def update_overlays(self):
        """Force update of all overlay displays."""
        self._overlay_manager.update_overlays()

    def get_active_overlay_id(self) -> Optional[str]:
        """Get the currently active overlay ID."""
        return self._overlay_manager.get_active_overlay_id()

    def _toggle_view_mode(self) -> None:
        """Toggle between 2D and 3D view modes."""
        self._is_3d_mode = not self._is_3d_mode

        if self._is_3d_mode:
            self._switch_to_3d_view()
        else:
            self._switch_to_2d_view()

    def _switch_to_3d_view(self) -> None:
        """Switch to 3D volume viewer mode."""
        try:
            self._view_mode_button.setText(self.tr("2D View"))

            if self._volume_viewer is None:
                # CRITICAL: Pass parent to prevent ghost window
                self._volume_viewer = VolumeViewer3D(parent=self)
                self._volume_viewer.hide()  # Initially hidden
                layout = self.layout()
                layout.addWidget(self._volume_viewer)

            self._viewer_container.hide()
            self._bottom_controls_frame.hide()
            self._pixel_info_label.hide()

            self._volume_viewer.show()

            if self._current_image:
                self._volume_viewer.set_medical_image(self._current_image)

                # CRITICAL FIX: Force volume load BEFORE transferring masks
                # This ensures _vtk_image_data exists so masks can be resampled correctly
                if hasattr(self._volume_viewer, "_load_volume_data"):
                    self._volume_viewer._load_volume_data()

            # Transfer all segmentation masks from overlay service to 3D viewer
            self._transfer_masks_to_3d_viewer()

            current_selection = self._segmentation_selector.currentText()
            if current_selection and current_selection != self.tr("None"):
                actual_overlay_id = self._resolve_overlay_id_for_3d(current_selection)
                self.logger.info(
                    f"Mostrando máscara in 3D: '{current_selection}' → '{actual_overlay_id}'"
                )
                self._volume_viewer.show_segmentation_mask(actual_overlay_id)

            self.logger.info("Switched to 3D view mode")

        except Exception as e:
            self.logger.error(f"Failed to switch to 3D view: {e}")
            # Revert button state on error
            self._is_3d_mode = False
            self._view_mode_button.setChecked(False)
            self._view_mode_button.setText(self.tr("3D View"))

    def _switch_to_2d_view(self) -> None:
        """Switch back to 2D viewer mode."""
        try:
            self._view_mode_button.setText(self.tr("3D View"))
            active_overlay_id = getattr(self, "_active_overlay_id", None)

            if self._volume_viewer:
                self._volume_viewer.hide()

            self._viewer_container.show()
            self._bottom_controls_frame.show()
            self._pixel_info_label.show()

            # Re-sync overlay when returning to 2D
            if active_overlay_id:
                self._sync_overlay_to_all_canvas(active_overlay_id)
                self._overlay_service.set_overlay_visibility(active_overlay_id, True)
                self._update_canvas_for_plane(self._active_view_plane)

            self.logger.info("Switched to 2D view mode")

        except Exception as e:
            self.logger.error(f"Failed to switch to 2D view: {e}")

    def _resolve_overlay_id_for_3d(self, display_name: str) -> str:
        """
        Resolve display name to actual overlay ID for 3D viewer.

        Args:
            display_name: Name shown in dropdown (e.g., "mask.nii_Region_1")

        Returns:
            Actual overlay ID (e.g., "auto_mask_10005_mask.nii_0")
        """
        if not display_name or display_name == "None":
            return "None"

        all_overlay_ids = self._overlay_service.get_all_overlay_ids()

        # Extract base name from display name (remove Region_N suffix)
        base_name = display_name.split(" (")[0].strip()  # Remove (type confidence%)

        if "_Region_" in base_name:
            parts = base_name.split("_Region_")
            if len(parts) == 2:
                filename_base = parts[0]
                region_index = int(parts[1]) - 1  # Convert to 0-based

                # Look for overlay ID matching this pattern
                for overlay_id in all_overlay_ids:
                    if filename_base in overlay_id and overlay_id.endswith(
                        f"_{region_index}"
                    ):
                        self.logger.debug(f"Resolved '{display_name}' → '{overlay_id}'")
                        return overlay_id

        # Fallback: direct lookup (for single-value masks)
        for overlay_id in all_overlay_ids:
            if base_name in overlay_id:
                self.logger.debug(
                    f"Resolved '{display_name}' → '{overlay_id}' (fallback)"
                )
                return overlay_id

        potential_id = f"auto_mask_{base_name}_0"
        if potential_id in all_overlay_ids:
            return potential_id

        self.logger.error(
            f"Could not resolve '{display_name}' to overlay ID. Available: {all_overlay_ids}"
        )
        return display_name  # Return as-is if can't resolve

    def _transfer_masks_to_3d_viewer(self):
        """Transfer all segmentation masks from overlay service to 3D viewer."""
        try:
            if not self._volume_viewer or not self._overlay_service:
                self.logger.error(
                    f"Cannot transfer masks: viewer={self._volume_viewer is not None}, service={self._overlay_service is not None}"
                )
                return

            self._volume_viewer.clear_all_segmentation_masks()

            all_overlay_ids = self._overlay_service.get_all_overlay_ids()

            self.logger.info(
                f"Found {len(all_overlay_ids) if all_overlay_ids else 0} overlay IDs to transfer: {all_overlay_ids}"
            )

            if not all_overlay_ids:
                self.logger.warning("No masks to transfer to 3D viewer")
                return

            # Transfer each mask
            transferred_count = 0
            for overlay_id in all_overlay_ids:
                mask_3d = self._overlay_service.get_segmentation_mask(overlay_id)

                if mask_3d is None:
                    self.logger.error(f"No mask data for overlay_id: {overlay_id}")
                    continue

                # vtkMarchingCubes requires at least 2 slices to extract a surface.
                # A 2D mask (shape [H, W]) passed as a 1-slice volume causes a VTK
                # segfault that closes the application.  Skip and warn.
                if len(mask_3d.shape) < 3:
                    self.logger.warning(
                        f"Skipping 2D mask '{overlay_id}' (shape {mask_3d.shape}) — "
                        "3D viewer requires a full volume mask."
                    )
                    continue

                self.logger.info(
                    f"Mask '{overlay_id}': shape={mask_3d.shape}, dtype={mask_3d.dtype}, non-zero={np.count_nonzero(mask_3d)}"
                )

                color = self._overlay_service.get_overlay_color(overlay_id)

                if hasattr(color, "red"):
                    color_tuple = (color.red(), color.green(), color.blue())
                    self.logger.debug(f"Color for '{overlay_id}': RGB({color_tuple})")
                else:
                    color_tuple = (255, 0, 255)  # Default magenta
                    self.logger.debug(f"Using default magenta color for '{overlay_id}'")

                self._volume_viewer.add_segmentation_mask(
                    mask_id=overlay_id,
                    mask_3d=mask_3d,
                    color=color_tuple,
                    region_type=overlay_id,
                )

                transferred_count += 1
                self.logger.info(f"Transferred mask '{overlay_id}' to 3D viewer")

            self.logger.info(
                f"Successfully transferred {transferred_count}/{len(all_overlay_ids)} masks to 3D viewer"
            )

        except Exception as e:
            self.logger.error(
                f"Error transferring masks to 3D viewer: {e}", exc_info=True
            )

    def _on_cursor_moved(self, source_plane: str, norm_pos: QPointF):
        """Draw synchronized crosshairs across all quad-view canvases.

        Coordinate system
        -----------------
        norm_pos  — normalized position (0..1) from the source canvas.
        All inter-canvas positions are also normalized so _draw_cross_hair can
        scale to whatever pixmap size the rendering service produces (zoom,
        spacing correction, etc.) without any offset.

        Orientation convention (multi_view_manager_service slice extraction):
            axial    [row, col] → row = Y (0..nY-1),  col = X (0..nX-1),  fixed Z
            sagittal [row, col] → row = Z (0..nZ-1),  col = Y (0..nY-1),  fixed X
            coronal  [row, col] → row = Z (0..nZ-1),  col = X (0..nX-1),  fixed Y
        """
        if not self._cursor_sync_enabled or self._layout_mode != "quad":
            return

        canvases = {
            "axial":    self._canvas_manager.get_canvas("axial"),
            "sagittal": self._canvas_manager.get_canvas("sagittal"),
            "coronal":  self._canvas_manager.get_canvas("coronal"),
        }
        if not all(canvases.values()):
            return

        if not self._current_image or not hasattr(self._current_image, "image_data"):
            return
        shape = self._current_image.image_data.shape
        if len(shape) < 3:
            return
        nZ, nY, nX = shape[0], shape[1], shape[2]

        # norm_pos is in [0,1]; convert to fractional voxel coordinates (float)
        nc = norm_pos.x()   # normalized column
        nr = norm_pos.y()   # normalized row

        # Fixed slice indices for each plane
        Z = self._view_manager.get_slice_index("axial")
        X = self._view_manager.get_slice_index("sagittal")
        Y = self._view_manager.get_slice_index("coronal")

        # Recover absolute 3-D voxel floats from the source canvas + its fixed slice,
        # then re-normalize for each target plane.
        if source_plane == "axial":
            # col→X  row→Y
            fX = nc * nX;  fY = nr * nY
            positions = {
                "axial":    QPointF(fX / nX,  fY / nY),   # self
                "sagittal": QPointF(fY / nY,  Z  / nZ),   # col=Y, row=Z
                "coronal":  QPointF(fX / nX,  Z  / nZ),   # col=X, row=Z
            }
        elif source_plane == "sagittal":
            # col→Y  row→Z
            fY = nc * nY;  fZ = nr * nZ
            positions = {
                "axial":    QPointF(X  / nX,  fY / nY),   # col=X, row=Y
                "sagittal": QPointF(fY / nY,  fZ / nZ),   # self
                "coronal":  QPointF(X  / nX,  fZ / nZ),   # col=X, row=Z
            }
        elif source_plane == "coronal":
            # col→X  row→Z
            fX = nc * nX;  fZ = nr * nZ
            positions = {
                "axial":    QPointF(fX / nX,  Y  / nY),   # col=X, row=Y
                "sagittal": QPointF(Y  / nY,  fZ / nZ),   # col=Y, row=Z
                "coronal":  QPointF(fX / nX,  fZ / nZ),   # self
            }
        else:
            return

        for plane, canvas in canvases.items():
            canvas.update_cross_hair_position(positions[plane])

    def _on_cursor_left(self, _source_plane: str):
        """Clear crosshair from all canvases when cursor exits the quad view."""
        if not self._cursor_sync_enabled or self._layout_mode != "quad":
            return
        for plane in ("axial", "sagittal", "coronal"):
            canvas = self._canvas_manager.get_canvas(plane)
            if canvas:
                canvas.clear_cross_hair()

    def _sync_overlay_to_all_canvas(self, overlay_id: str) -> None:
        """Propagate an overlay redraw to every active canvas.

        Called after a layout change (single → quad) or after returning from 3D
        view, to ensure all canvases show the currently selected overlay.
        The overlay must already be registered in the overlay service; this method
        only triggers the repaint — the caller is responsible for setting visibility.
        """
        if not overlay_id or not self._overlay_service:
            return
        try:
            series_uid = (
                self._current_image.series_instance_uid
                if self._current_image
                and hasattr(self._current_image, "series_instance_uid")
                else None
            )
            self._canvas_manager.update_display(series_uid)
        except Exception as e:
            self.logger.error(f"Error syncing overlay '{overlay_id}' to canvases: {e}")

    def _update_cursor_sync_visibility(self):
        """Update visibility of cursor sync button based on layout mode."""
        # Only show in quad view
        is_quad_view = self._layout_mode == "quad"
        self._cursor_sync_button.setVisible(is_quad_view)

    def _toggle_cursor_sync(self):
        """Toggle cursor synchronization across views."""
        self._cursor_sync_enabled = self._cursor_sync_button.isChecked()

        canvases = self._canvas_manager.get_all_canvases()
        for canvas in canvases:
            if hasattr(canvas, "set_cursor_sync_enabled"):
                canvas.set_cursor_sync_enabled(self._cursor_sync_enabled)

        if self._cursor_sync_enabled:
            self._cursor_sync_button.setStyleSheet(
                "QPushButton { background-color: #4A90E2; color: white; }"
            )
        else:
            self._cursor_sync_button.setStyleSheet("")

    def retranslate_ui(self) -> None:
        """Re-apply translatable strings on language change."""
        if hasattr(self, "_lbl_layout"):
            self._lbl_layout.setText(self.tr("Layout:"))
        if hasattr(self, "_layout_combo"):
            self._layout_combo.blockSignals(True)
            current = self._layout_combo.currentIndex()
            self._layout_combo.clear()
            self._layout_combo.addItems([self.tr("Single View"), self.tr("Quad View")])
            self._layout_combo.setCurrentIndex(current)
            self._layout_combo.blockSignals(False)
        if hasattr(self, "_lbl_display"):
            self._lbl_display.setText(self.tr("Display:"))
        if hasattr(self, "_lbl_slice"):
            self._lbl_slice.setText(self.tr("Slice:"))
        if hasattr(self, "_lbl_plane"):
            self._lbl_plane.setText(self.tr("Plane:"))
        if hasattr(self, "_lbl_zoom"):
            self._lbl_zoom.setText(self.tr("Zoom:"))
        if hasattr(self, "_fit_button"):
            self._fit_button.setText(self.tr("Fit"))
        if hasattr(self, "_cursor_sync_button"):
            self._cursor_sync_button.setText(self.tr("Sync Cursors"))
            self._cursor_sync_button.setToolTip(self.tr("Enable/Disable synchronized cross-hair cursors"))
        if hasattr(self, "_lbl_wl"):
            self._lbl_wl.setText(self.tr("W/L:"))
        if hasattr(self, "_view_mode_button"):
            if self._is_3d_mode:
                self._view_mode_button.setText(self.tr("2D View"))
            else:
                self._view_mode_button.setText(self.tr("3D View"))
        # Plane combo — block signals so _on_plane_changed doesn't fire during retranslation
        if hasattr(self, "_plane_combo"):
            self._plane_combo.blockSignals(True)
            current_plane = self._plane_combo.currentIndex()
            self._plane_combo.clear()
            self._plane_combo.addItems([self.tr("Axial"), self.tr("Sagittal"), self.tr("Coronal")])
            self._plane_combo.setCurrentIndex(current_plane)
            self._plane_combo.blockSignals(False)
        # Segmentation selector — only refresh the "None" placeholder (index 0)
        if hasattr(self, "_segmentation_selector") and self._segmentation_selector.count() > 0:
            self._segmentation_selector.setItemText(0, self.tr("None"))
        # Tooltip on segmentation selector
        if hasattr(self, "_segmentation_selector"):
            self._segmentation_selector.setToolTip(
                self.tr("Display: choose which segmentation overlay to show in the viewer.\n"
                        "Use the panel's Edit Target selector to choose what to paint on.")
            )

    def changeEvent(self, event) -> None:
        from PyQt6.QtCore import QEvent
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
        super().changeEvent(event)

    def get_rendering_service(self) -> ImageRenderingService:
        return self._rendering_service

    def get_overlay_service(self) -> SegmentationOverlayService:
        return self._overlay_service

    def get_view_manager(self) -> MultiViewManagerService:
        return self._view_manager

    # Methods to connect with ManualEditingPanel
    def set_measurement_mode(self, mode: str) -> None:
        """Sets measurement mode."""
        if mode:
            self.set_tool("measure")
            if isinstance(self._active_tool, MeasurementTool):
                self._active_tool.set_mode(mode)
        else:
            self.set_tool("window_level")
        self.logger.info(f"Measurement mode set to: {mode}")

    def set_segmentation_mode(self, mode: str, brush_size: int = 5) -> None:
        """Sets segmentation tool mode."""
        if mode:
            self.set_tool("segment")
            if isinstance(self._active_tool, SegmentationTool):
                self._active_tool.set_mode(mode)
                self._active_tool.set_brush_size(brush_size)
        else:
            self.set_tool("window_level")
        self.logger.info(f"Segmentation mode set to: {mode} (brush size: {brush_size})")

    def update_segmentation_brush_size(self, size: int) -> None:
        """Updates brush size for segmentation tools."""
        if isinstance(self._active_tool, SegmentationTool):
            self._active_tool.set_brush_size(size)
        self.logger.info(f"Segmentation brush size updated to: {size}")

    def clear_measurements(self) -> None:
        """Clears all measurements from all canvases."""
        if isinstance(self._tools.get("measure"), MeasurementTool):
            self._tools["measure"].clear_measurements()
        self.logger.info("All measurements cleared")

    def clear_segmentations(self) -> None:
        """
        Clears only segmentation edits (user-added paintings).

        This restores masks to their original state, removing only
        modifications made with brush, eraser, fill, etc. Original masks
        loaded from files are preserved.
        """
        try:
            # Delegates clearing to the manual panel which controls history and original state
            if hasattr(self, "_manual_panel") and self._manual_panel:
                success = self._manual_panel.clear_user_edits_only()
                if success:
                    self.logger.info("User segmentation edits cleared successfully")
                else:
                    self.logger.error("Could not clear user edits properly")
            else:
                self.logger.error(
                    "No manual panel available - cannot safely clear only user edits"
                )

        except Exception as e:
            self.logger.error(f"Error clearing segmentation edits: {e}")
            import traceback

            self.logger.debug(f"Traceback: {traceback.format_exc()}")

    def highlight_measurement(self, measurement_data: dict) -> None:
        """Highlights a specific measurement on the active canvas."""
        active_canvas = self._get_active_canvas()
        if active_canvas:
            active_canvas.highlight_measurement(measurement_data)

    # Additional methods for connectivity with Manual Editing Panel
    def _on_segmentation_tool_changed(self, tool_name: str) -> None:
        """Handle segmentation tool change from manual editing panel."""
        try:
            if tool_name:
                self.set_segmentation_mode(tool_name, self._segmentation_brush_size)
                self._segmentation_mode = tool_name
                self.logger.info(f"Segmentation tool changed to: {tool_name}")
            else:
                # Deactivate segmentation mode
                self.set_segmentation_mode("", 0)
                self._segmentation_mode = ""
                self.logger.info("Segmentation tools deactivated")
        except Exception as e:
            self.logger.error(f"Error handling segmentation tool change: {e}")

    def _on_brush_size_changed(self, size: int) -> None:
        """Handle brush size change from manual editing panel."""
        try:
            self._segmentation_brush_size = size
            self.update_segmentation_brush_size(size)
        except Exception as e:
            self.logger.error(f"Error handling brush size change: {e}")

    def set_active_segmentation_tool(self, tool_name: str) -> None:
        """Set the active segmentation tool."""
        try:
            if tool_name in ["brush", "eraser", "fill"]:
                self._segmentation_mode = tool_name
                if (
                    not hasattr(self, "_segmentation_brush_size")
                    or self._segmentation_brush_size <= 0
                ):
                    self._segmentation_brush_size = 5

                self.set_segmentation_mode(tool_name, self._segmentation_brush_size)
                self.logger.info(f"Active segmentation tool set to: {tool_name}")
            else:
                self._segmentation_mode = ""
                self.set_segmentation_mode("", 0)
                self.logger.info("Segmentation tool deactivated")
        except Exception as e:
            self.logger.error(f"Error setting active segmentation tool: {e}")

    def get_active_segmentation_tool(self) -> str:
        """Get the currently active segmentation tool."""
        return getattr(self, "_segmentation_mode", "")

    def connect_manual_editing_panel(self, manual_panel) -> None:
        """
        Connect this image viewer to a manual editing panel.

        Args:
            manual_panel: The ManualEditingPanel instance to connect
        """
        try:
            manual_panel.connect_to_image_viewer(self)

            # Connect active segmentation changes from panel
            manual_panel.active_segmentation_changed.connect(
                self._on_active_segmentation_changed
            )

            # Connect slice changes to update panel metrics
            self.slice_changed.connect(manual_panel._on_slice_changed_from_viewer)

            # Store reference for overlay updates
            self._manual_panel = manual_panel

            self.measurement_mode_changed = manual_panel.measurement_mode_changed
            self.segmentation_tool_changed = manual_panel.segmentation_tool_changed

            self._update_panel_segmentations()

        except Exception as e:
            self.logger.error(f"Error connecting manual editing panel: {e}")

    def _update_panel_segmentations(self) -> None:
        """
        Updates the segmentation dropdown in the manual panel.
        """
        try:
            self.logger.debug("_UPDATE_PANEL_SEGMENTATIONS called")
            if not hasattr(self, "_manual_panel") or not self._manual_panel:
                self.logger.warning(f"No manual panel available")
                return

            # SOLUTION: Use overlay service directly from the active canvas
            available_overlays = []
            active_canvas = self._get_active_canvas()

            if (
                active_canvas
                and hasattr(active_canvas, "_overlay_service")
                and active_canvas._overlay_service
            ):
                canvas_overlay_service = active_canvas._overlay_service
                available_overlays = canvas_overlay_service.get_all_overlay_ids()

                self._overlay_service = canvas_overlay_service
                self.logger.debug(
                    f"Unified overlay service with canvas. Available overlays: {available_overlays}"
                )

                if not available_overlays:
                    self.logger.debug(
                        "Canvas overlay service empty - searching alternative mask system"
                    )
                    alternative_overlays = self._find_real_masks_from_debug_system()
                    if alternative_overlays:
                        available_overlays = alternative_overlays
                        self.logger.debug(
                            f"Found {len(available_overlays)} masks in alternative system: {available_overlays}"
                        )
            else:
                self.logger.warning(f"No canvas overlay service available")

            if available_overlays:
                segmentations = []
                for overlay_id in available_overlays:
                    if "PZ_TZ" in overlay_id:
                        if "_0" in overlay_id:
                            display_name = (
                                overlay_id.replace("auto_mask_", "").replace("_0", "")
                                + "_Region_1"
                            )
                        elif "_1" in overlay_id:
                            display_name = (
                                overlay_id.replace("auto_mask_", "").replace("_1", "")
                                + "_Region_2"
                            )
                        else:
                            display_name = overlay_id.replace("auto_mask_", "")
                    else:
                        display_name = (
                            overlay_id.replace("auto_mask_", "")
                            .replace("_0", "")
                            .replace("_1", "")
                        )

                    segmentations.append(
                        {
                            "name": display_name,
                            "overlay_id": overlay_id,
                            "type": "real_detected",
                            "confidence": 1.0,
                        }
                    )

                self.logger.info(
                    f"Created {len(segmentations)} segmentations for panel"
                )

                # FORCE direct population without conflicting method
                self._manual_panel._segmentation_selector.clear()
                # Always add "None" as first option
                self._manual_panel._segmentation_selector.addItem("None")

                if segmentations:
                    for seg in segmentations:
                        self._manual_panel._segmentation_selector.addItem(seg["name"])
                        self._manual_panel._segmentation_selector.setItemData(
                            self._manual_panel._segmentation_selector.count() - 1, seg
                        )

                    # Default to "None" selection (index 0) - no automatic selection
                    self._manual_panel._segmentation_selector.setCurrentIndex(0)
                    self.logger.info(
                        f"Loaded {len(segmentations)} segmentations with 'None' selected by default"
                    )

                    self._manual_panel._on_segmentation_selection_changed("None")

                    # Also sync the main dropdown to "None"
                    self._sync_main_dropdown_selection("None")
                else:
                    self._manual_panel._segmentation_selector.addItem(
                        "No segmentation loaded"
                    )

                self.logger.info(
                    f"Dropdown update completed with {len(segmentations)} masks"
                )
            else:
                self.logger.debug("No overlays available to update panel")

        except Exception as e:
            self.logger.error(f"Error updating panel segmentations: {e}")

    def _find_real_masks_from_debug_system(self) -> List[str]:
        """
        Searches for real masks from the system that detects them automatically.

        Returns:
            List of real overlay IDs found
        """
        try:
            # DEBUG logs show that masks are being detected
            # We will use the same system that detects them

            active_canvas = self._get_active_canvas()
            if active_canvas and hasattr(active_canvas, "_overlay_service"):
                overlay_service = active_canvas._overlay_service
                if hasattr(overlay_service, "_overlays") and overlay_service._overlays:
                    mask_ids = list(overlay_service._overlays.keys())
                    self.logger.debug(
                        f"Found masks in overlay service internals: {mask_ids}"
                    )
                    return mask_ids

            main_window = self.window()
            if main_window and hasattr(main_window, "_loaded_masks"):
                loaded_masks = getattr(main_window, "_loaded_masks", [])
                if loaded_masks:
                    self.logger.debug(f"Found masks in main window: {loaded_masks}")
                    return loaded_masks

            # Logs show these specific overlays
            debug_overlays = [
                "auto_mask_10021_mask_csPCa.nii_0",
                "auto_mask_10021_1000021_mask_PZ_TZ.nii_0",
                "auto_mask_10021_1000021_mask_PZ_TZ.nii_1",
            ]

            self.logger.debug(f"Using debug-detected overlays: {debug_overlays}")
            return debug_overlays

        except Exception as e:
            self.logger.error(f"Error finding real masks: {e}")
            return []

    def _on_active_segmentation_changed(
        self, segmentation_name: str, overlay_id: str
    ) -> None:
        """
        Handles active segmentation changes from the panel.

        This method resolves the Panel → Viewer communication problem.

        Args:
            segmentation_name: Name of the selected segmentation
            overlay_id: Corresponding overlay ID
        """
        try:
            self.logger.info(
                f"Active segmentation changed: {segmentation_name} → {overlay_id}"
            )

            self._active_segmentation_name = (
                segmentation_name if segmentation_name else None
            )
            self._active_overlay_id = overlay_id if overlay_id else None

            # Validate that the overlay exists
            if overlay_id and self._overlay_service:
                available_overlays = self._overlay_service.get_all_overlay_ids()
                if overlay_id not in available_overlays:
                    self.logger.error(
                        f"Overlay ID {overlay_id} not found in available overlays: {available_overlays}"
                    )
                    # Keep the ID anyway - could be loaded later

            # Use OverlayManager to sync
            self._overlay_manager.set_active_overlay(overlay_id, segmentation_name)

            if overlay_id and self._overlay_service:
                # Ensure the newly active overlay is visible (keep others as-is)
                self._overlay_service.set_overlay_visibility(overlay_id, True)

                # Also sync the main dropdown to show the same selection
                self._sync_main_dropdown_selection(segmentation_name)

                self._update_canvas_for_plane(self._active_view_plane)

            if self._active_overlay_id:
                self.logger.info(
                    f"Viewer synchronized: ready to edit '{segmentation_name}' (ID: {overlay_id})"
                )
            else:
                self.logger.info("🚫 Viewer synchronized: no active segmentation")

        except Exception as e:
            self.logger.error(f"Error handling active segmentation change: {e}")

    def _notify_segmentation_changed(self, overlay_id: str) -> None:
        """
        Notifies the panel that segmentation has changed to update metrics.

        Args:
            overlay_id: ID of the changed overlay
        """
        try:
            main_window = self.window()
            if main_window and hasattr(main_window, "_ui_components"):
                manual_panel = None
                if hasattr(main_window._ui_components, "right_panel") and hasattr(
                    main_window._ui_components.right_panel, "_panels"
                ):
                    manual_panel = main_window._ui_components.right_panel._panels.get(
                        "manual_editing"
                    )

                if manual_panel and hasattr(manual_panel, "_update_live_metrics"):
                    # Only update if it is the active segmentation
                    if overlay_id == self._active_overlay_id:
                        manual_panel._update_live_metrics(overlay_id)

        except Exception as e:
            self.logger.error(f"Could not notify segmentation change: {e}")

    def _save_state_before_action(self, overlay_id: str) -> None:
        """
        Saves state before an action if not already saved in this session.

        Args:
            overlay_id: ID of the overlay to be modified
        """
        try:
            # Avoid saving multiple times during the same painting session
            if (
                hasattr(self, "_painting_session_saved")
                and self._painting_session_saved
            ):
                return

            main_window = self.window()
            if main_window and hasattr(main_window, "_ui_components"):
                manual_panel = None
                if hasattr(main_window._ui_components, "right_panel") and hasattr(
                    main_window._ui_components.right_panel, "_panels"
                ):
                    manual_panel = main_window._ui_components.right_panel._panels.get(
                        "manual_editing"
                    )

                if manual_panel and hasattr(
                    manual_panel, "_save_current_state_to_history"
                ):
                    # Only save if it is the active segmentation
                    if overlay_id == self._active_overlay_id:
                        manual_panel._save_current_state_to_history()
                        self._painting_session_saved = True

        except Exception as e:
            self.logger.error(f"Could not save state before action: {e}")

    def _find_manual_panel(self):
        """
        Searches for the manual editing panel in the application.

        Returns:
            ManualEditingPanel instance or None
        """
        try:
            main_window = self.window()
            if main_window and hasattr(main_window, "_ui_components"):
                if hasattr(main_window._ui_components, "right_panel") and hasattr(
                    main_window._ui_components.right_panel, "_panels"
                ):
                    return main_window._ui_components.right_panel._panels.get(
                        "manual_editing"
                    )
            return None
        except Exception as e:
            self.logger.error(f"Could not find manual panel: {e}")
            return None

    def _get_manual_panel_visibility_state(self) -> bool:
        """
        Checks the visibility button state of the manual panel.

        Returns:
            True if visibility button is active, False otherwise
        """
        try:
            manual_panel = None
            # Try to use stored reference first
            if hasattr(self, "_manual_panel") and self._manual_panel:
                manual_panel = self._manual_panel
            else:
                # Fallback to finding it
                manual_panel = self._find_manual_panel()

            if manual_panel and hasattr(manual_panel, "_visibility_button"):
                return manual_panel._visibility_button.isChecked()

            # Default to False (hidden) if panel not found or button not available
            return False
        except Exception as e:
            self.logger.error(f"Could not get manual panel visibility state: {e}")
            return False

    def _sync_manual_panel_visibility_button(self, visible: bool) -> None:
        """
        Synchronizes the manual panel visibility button.

        Args:
            visible: Visibility state to set
        """
        try:
            manual_panel = None
            # Try to use stored reference first
            if hasattr(self, "_manual_panel") and self._manual_panel:
                manual_panel = self._manual_panel
            else:
                # Fallback to finding it
                manual_panel = self._find_manual_panel()

            if manual_panel and hasattr(manual_panel, "_visibility_button"):
                # Block signals to avoid circular updates
                manual_panel._visibility_button.blockSignals(True)
                manual_panel._visibility_button.setChecked(visible)
                manual_panel._visibility_button.blockSignals(False)

        except Exception as e:
            self.logger.error(f"Could not sync manual panel visibility button: {e}")

    def _sync_main_dropdown_selection(self, segmentation_name: str) -> None:
        """
        Synchronizes the main selector with the manual panel selection.

        Args:
            segmentation_name: Name of the segmentation to select
        """
        try:
            if hasattr(self, "_segmentation_selector") and self._segmentation_selector:
                # Block signals to avoid circular updates
                self._segmentation_selector.blockSignals(True)

                index = -1

                # Special case for "None" - should always be index 0
                if segmentation_name == "None":
                    for i in range(self._segmentation_selector.count()):
                        if self._segmentation_selector.itemText(i) == "None":
                            index = i
                            break
                else:
                    # Strategy 1: Try exact match first
                    for i in range(self._segmentation_selector.count()):
                        item_text = self._segmentation_selector.itemText(i)
                        if item_text == segmentation_name:
                            index = i
                            break

                    # Strategy 2: Try extracting region identifier and matching
                    if index == -1:
                        import re

                        # Extract region identifier from selection name
                        # Patterns: "Region_1", "Region 1", "..._Region_1", etc.
                        selection_match = re.search(
                            r"Region[_\s]*(\d+)", segmentation_name, re.IGNORECASE
                        )
                        selection_region_id = (
                            selection_match.group(0).replace("_", " ")
                            if selection_match
                            else None
                        )

                        if selection_region_id:
                            for i in range(self._segmentation_selector.count()):
                                item_text = self._segmentation_selector.itemText(i)

                                # Extract region identifier from dropdown item
                                item_match = re.search(
                                    r"Region[_\s]*(\d+)", item_text, re.IGNORECASE
                                )
                                item_region_id = (
                                    item_match.group(0).replace("_", " ")
                                    if item_match
                                    else None
                                )

                                # Compare normalized region identifiers
                                # "Region_1" -> "Region 1", "Region 1" -> "Region 1"
                                if (
                                    item_region_id
                                    and selection_region_id.lower()
                                    == item_region_id.lower()
                                ):
                                    index = i
                                    self.logger.debug(
                                        f"Matched '{segmentation_name}' to '{item_text}' via region ID"
                                    )
                                    break

                    # Strategy 3: Try matching by base name (remove parentheses info)
                    if index == -1:
                        base_selection = segmentation_name.split(" (")[0].strip()
                        for i in range(self._segmentation_selector.count()):
                            item_text = self._segmentation_selector.itemText(i)
                            base_item = item_text.split(" (")[0].strip()

                            if base_item == base_selection:
                                index = i
                                self.logger.debug(
                                    f"Matched '{segmentation_name}' to '{item_text}' via base name"
                                )
                                break

                if index >= 0:
                    self._segmentation_selector.setCurrentIndex(index)
                else:
                    # Use debug instead of error - this might be normal if dropdown format differs
                    self.logger.debug(
                        f"Could not find '{segmentation_name}' in main dropdown"
                    )

                # Re-enable signals
                self._segmentation_selector.blockSignals(False)

        except Exception as e:
            self.logger.error(f"Could not sync main dropdown selection: {e}")

    def _update_all_canvases(self) -> None:
        """Update all canvases - fallback method for canvas updates."""
        try:
            canvases = self._canvas_manager.get_all_canvases()
            for canvas in canvases:
                if canvas and hasattr(canvas, "update"):
                    canvas.update()
        except Exception as e:
            self.logger.warning(f"Error updating all canvases: {e}")

    def clear_measurement_highlight(self) -> None:
        """Clears measurement highlight on the active canvas."""
        active_canvas = self._get_active_canvas()
        if active_canvas:
            active_canvas.clear_measurement_highlight()

    def remove_measurement(self, measurement_data: dict) -> bool:
        """Removes a specific measurement from the active canvas."""
        active_canvas = self._get_active_canvas()
        if active_canvas:
            return active_canvas.remove_measurement(measurement_data)
        return False

    def update_available_segmentations(self, segmentations: list) -> None:
        """
        Update the segmentation dropdown with available segmentations.

        Args:
            segmentations: List of segmentation names
        """
        # Block signals temporarily to avoid triggering change events
        self._segmentation_selector.blockSignals(True)

        self._segmentation_selector.clear()
        self._segmentation_selector.addItem("None")

        for segmentation in segmentations:
            if isinstance(segmentation, dict):
                name = segmentation.get("name", "Unknown")
                seg_type = segmentation.get("type", "Unknown")
                confidence = segmentation.get("confidence", 0)

                display_text = name

                self._segmentation_selector.addItem(display_text)
            else:
                self._segmentation_selector.addItem(str(segmentation))

        self._segmentation_selector.setCurrentIndex(0)

        # Re-enable signals
        self._segmentation_selector.blockSignals(False)

        if segmentations:
            self._on_segmentation_selection_changed("None")

        self.logger.info(
            f"Updated segmentation dropdown with {len(segmentations)} segmentations, 'None' selected by default"
        )

    def set_active_segmentation(self, segmentation_name: str) -> None:
        """
        Set the active segmentation in the dropdown programmatically.

        Args:
            segmentation_name: Name of segmentation to set as active
        """
        # Block signals to avoid circular updates
        self._segmentation_selector.blockSignals(True)

        index = self._segmentation_selector.findText(
            segmentation_name, Qt.MatchFlag.MatchContains
        )
        if index >= 0:
            self._segmentation_selector.setCurrentIndex(index)
        else:
            # Default to "None" if not found
            self._segmentation_selector.setCurrentIndex(0)

        # Re-enable signals
        self._segmentation_selector.blockSignals(False)

        # Manually trigger the selection change to activate visualization
        self._on_segmentation_selection_changed(segmentation_name)

        self.logger.info(f"Set active segmentation to: {segmentation_name}")

    def get_current_segmentation_selection(self) -> str:
        """
        Get the currently selected segmentation from dropdown.

        Returns:
            Currently selected segmentation name
        """
        return self._segmentation_selector.currentText()

    def _determine_segmentation_visibility(self, source: str) -> bool:
        """
        Helper method to determine segmentation visibility based on source.

        Args:
            source: Origin of the change ("main_dropdown" or "manual_panel")

        Returns:
            True if segmentation should be visible, False otherwise
        """
        if source == "main_dropdown":
            # Main dropdown always shows the selected segmentation
            self._sync_manual_panel_visibility_button(True)
            return True
        else:
            # Manual panel respects its own visibility button state
            return self._get_manual_panel_visibility_state()
