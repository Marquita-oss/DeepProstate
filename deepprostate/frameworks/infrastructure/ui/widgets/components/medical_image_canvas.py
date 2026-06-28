"""
infrastructure/ui/widgets/components/medical_image_canvas.py

Canvas component for displaying medical images and handling interactions.
Extracted from ImageViewer2D to reduce complexity.
"""

import numpy as np
from typing import Optional, Tuple
import math
import logging

from PyQt6.QtWidgets import QLabel
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QPointF, QTimer
from PyQt6.QtGui import QPainter, QPen, QColor, QPixmap, QMouseEvent, QKeyEvent

from deepprostate.frameworks.infrastructure.ui.services.image_rendering_service import (
    ImageRenderingService,
)
from deepprostate.frameworks.infrastructure.ui.services.segmentation_overlay_service import (
    SegmentationOverlayService,
)
from deepprostate.core.domain.services.multi_view_manager_service import (
    MultiViewManagerService,
)
from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool


class MedicalImageCanvas(QLabel):
    """Canvas with visual selection system delegating to specialized services."""

    pixel_clicked = pyqtSignal(int, int, float)
    pixel_hovered = pyqtSignal(int, int, float)
    measurement_created = pyqtSignal(dict)
    slice_changed = pyqtSignal(int)
    slice_navigation_requested = pyqtSignal(str)
    canvas_clicked = pyqtSignal(str)
    zoom_changed = pyqtSignal(float)
    keyboard_navigation = pyqtSignal(str, str)
    cursor_moved = pyqtSignal(str, QPointF)
    cursor_left  = pyqtSignal(str)          # emitted when cursor leaves this canvas

    def __init__(self, plane: str = "axial"):
        super().__init__()

        self._plane = plane
        self._is_active = plane == "axial"
        self.logger = logging.getLogger(self.__class__.__name__)

        self._rendering_service: Optional[ImageRenderingService] = None
        self._overlay_service: Optional[SegmentationOverlayService] = None
        self._view_manager: Optional[MultiViewManagerService] = None

        self._current_image_data: Optional[np.ndarray] = None
        self._current_series_uid: Optional[str] = None
        self._current_spacing: Tuple[float, float] = (1.0, 1.0)
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        self._is_panning = False
        self._last_pan_point = QPointF()

        self._cursor_sync_enabled = False
        self._cross_hair_position = QPointF()
        self._show_cross_hair = False

        self._active_overlay_id: Optional[str] = None
        self._synchronized_overlay_id: Optional[str] = None

        self._current_slice_info = {
            "plane": "axial",
            "index": 0,
            "position_mm": 0.0,
            "spacing": (1.0, 1.0, 1.0),
        }

        self._fit_to_widget = False  # True for Quad View canvases

        self.setMinimumSize(100, 100)  # Quad View canvases can be small
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_selection_style()

        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._update_timer = QTimer()
        self._update_timer.setSingleShot(True)
        self._update_timer.timeout.connect(self._update_display)
        self._painting_session_saved = False

        self._tool: Optional[Tool] = None

    def set_tool(self, tool: Optional[Tool]):
        """Sets the active tool."""
        self._tool = tool
        self._update_display()

    def _sample_pixel_intensity(self, x: int, y: int) -> float:
        """Return the intensity value at pixel (x, y) in the current 2D slice."""
        if self._current_image_data is None:
            return 0.0
        try:
            h, w = self._current_image_data.shape[:2]
            if 0 <= y < h and 0 <= x < w:
                return float(self._current_image_data[y, x])
        except (IndexError, TypeError):
            pass
        return 0.0

    def set_active(self, active: bool):
        self._is_active = active
        self._update_selection_style()

    def _update_selection_style(self):
        if self._is_active:
            self.setStyleSheet(
                """QLabel {
                background-color: black;
                border: 3px solid #007ACC;
            }"""
            )
        else:
            self.setStyleSheet(
                """QLabel {
                background-color: black;
                border: 2px solid #404040;
            }"""
            )

    def set_services(
        self,
        rendering_service: ImageRenderingService,
        overlay_service: SegmentationOverlayService,
        view_manager: MultiViewManagerService,
    ):
        self._rendering_service = rendering_service
        self._overlay_service = overlay_service
        self._view_manager = view_manager

    def set_image_data(
        self,
        image_data: np.ndarray,
        spacing: Tuple[float, float] = (1.0, 1.0),
        series_uid: str = None,
    ):
        self._current_image_data = image_data
        self._current_series_uid = series_uid
        self._current_spacing = spacing
        self._update_timer.start(16)

    def _update_display(self):
        if not self._rendering_service:
            self.setText("Loading...")
            return

        if self._current_image_data is None:
            self.setText("No image loaded")
            return

        series_uid = getattr(self, "_current_series_uid", None)
        current_spacing = getattr(self, "_current_spacing", (1.0, 1.0))
        current_plane = getattr(self, "_plane", "axial")

        base_pixmap = self._rendering_service.convert_to_qpixmap(
            self._current_image_data,
            series_uid=series_uid,
            spacing=current_spacing,
            plane=current_plane,
        )

        if not base_pixmap:
            self.setText("Failed to render image")
            return

        if self._overlay_service and self._overlay_service.has_overlays():
            final_pixmap = self._overlay_service.compose_overlays_on_image(
                base_pixmap, orientation=self._plane
            )
        else:
            final_pixmap = base_pixmap

        if self._show_cross_hair and self._cursor_sync_enabled:
            final_pixmap = self._draw_cross_hair(final_pixmap)

        if self._fit_to_widget:
            widget_size = self.size()
            if not widget_size.isEmpty():
                final_pixmap = final_pixmap.scaled(
                    widget_size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )

        # Draw tool cursor AFTER scaling so coordinates match widget space
        if self._tool:
            painter = QPainter(final_pixmap)
            try:
                self._tool.draw(painter, canvas=self, final_pixmap=final_pixmap)
            finally:
                painter.end()

        self.setPixmap(final_pixmap)

    def set_fit_to_widget(self, fit: bool) -> None:
        """Scale rendered pixmap to fit within the widget bounds (Quad View mode)."""
        self._fit_to_widget = fit

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._is_panning = True
            self._last_pan_point = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        # Emit canvas_clicked for any left click so Quad View selection
        # works regardless of whether the click lands inside the image bounds.
        self.canvas_clicked.emit(self._plane)

        image_pos = self._screen_to_image_coords(event.pos())
        if image_pos:
            full_coords = (
                image_pos[0],
                image_pos[1],
                self._current_slice_info["index"],
            )

            if self._tool:
                handled = self._tool.handle_mouse_press(event, full_coords)
                if handled:
                    return

            self.pixel_clicked.emit(image_pos[0], image_pos[1], 0.0)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._is_panning:
            delta = event.pos() - self._last_pan_point
            self._pan_offset += delta
            self._last_pan_point = event.pos()
            self._update_display()
            return

        # Always track screen position for cursor drawing, even outside image bounds
        if self._tool and hasattr(self._tool, "_last_screen_pos"):
            self._tool._last_screen_pos = event.pos()
            self._update_timer.start(16)  # ~60 fps — redraws cursor each mouse move

        image_pos = self._screen_to_image_coords(event.pos())
        if image_pos:
            x, y = image_pos
            full_coords = (x, y, self._current_slice_info["index"])

            if self._tool:
                self._tool.handle_mouse_move(event, full_coords)

            intensity = self._sample_pixel_intensity(x, y)
            self.pixel_hovered.emit(x, y, intensity)

            # Emit NORMALIZED position (0..1) so _draw_cross_hair can scale
            # correctly regardless of the rendered pixmap size (zoom, spacing).
            img_h, img_w = self._current_image_data.shape[:2]
            norm_x = x / img_w if img_w > 0 else 0.0
            norm_y = y / img_h if img_h > 0 else 0.0
            self.cursor_moved.emit(self._plane, QPointF(norm_x, norm_y))

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._is_panning = False
        self.setCursor(Qt.CursorShape.ArrowCursor)  # Reset cursor

        image_pos = self._screen_to_image_coords(event.pos())
        if image_pos:
            full_coords = (
                image_pos[0],
                image_pos[1],
                self._current_slice_info["index"],
            )

            if self._tool:
                self._tool.handle_mouse_release(event, full_coords)

    def _screen_to_image_coords(self, screen_pos: QPoint) -> Optional[tuple]:
        """Converts screen coordinates to image coordinates using relative proportions."""
        if self._current_image_data is None:
            return None

        current_pixmap = self.pixmap()
        if not current_pixmap or current_pixmap.isNull():
            return None

        widget_rect = self.rect()
        pixmap_size = current_pixmap.size()
        img_height, img_width = self._current_image_data.shape[:2]

        pixmap_x = (widget_rect.width() - pixmap_size.width()) // 2
        pixmap_y = (widget_rect.height() - pixmap_size.height()) // 2

        click_x = screen_pos.x() - pixmap_x
        click_y = screen_pos.y() - pixmap_y

        visible_width = min(pixmap_size.width(), widget_rect.width())
        visible_height = min(pixmap_size.height(), widget_rect.height())

        if (
            click_x < 0
            or click_x >= visible_width
            or click_y < 0
            or click_y >= visible_height
        ):
            return None

        x_proportion = click_x / pixmap_size.width()
        y_proportion = click_y / pixmap_size.height()

        x_img = int(x_proportion * img_width)
        y_img = int(y_proportion * img_height)

        x_img = max(0, min(x_img, img_width - 1))
        y_img = max(0, min(y_img, img_height - 1))

        return (x_img, y_img)

    def _calculate_angle(self, p1: tuple, p2: tuple, p3: tuple) -> float:
        """Calculates angle formed by three points (p2 is vertex)."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3

        v1 = (x1 - x2, y1 - y2)
        v2 = (x3 - x2, y3 - y2)

        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        magnitude1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
        magnitude2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        angle_rad = math.acos(cos_angle)
        return math.degrees(angle_rad)

    def _get_active_overlay_id(self) -> Optional[str]:
        """
        Obtiene el ID of the overlay actualmente seleccionado usando estado sincronizado.

        Returns:
            ID of the overlay activo o None si no hay ninguno seleccionado
        """
        if hasattr(self, "_synchronized_overlay_id") and self._synchronized_overlay_id:
            return self._synchronized_overlay_id

        if self._active_overlay_id:
            return self._active_overlay_id

        try:
            if self._overlay_service:
                available_overlays = self._overlay_service.get_all_overlay_ids()
                if available_overlays:
                    return available_overlays[0]
            else:
                self.logger.warning("No overlay service available")

        except Exception as e:
            self.logger.error(f"Error getting active overlay ID: {e}")

        return None

    def _convert_selection_to_overlay_id(self, selection: str) -> Optional[str]:
        """
        Convierte el nombre of selección of the dropdown a overlay ID real.

        Args:
            selection: Nombre mostrado in the dropdown

        Returns:
            ID of the overlay correspondiente
        """
        try:
            base_name = selection.split(" (")[0].strip()

            overlay_index = 0

            if "_Region_" in base_name:
                region_num = int(base_name.split("_Region_")[-1])
                overlay_index = region_num - 1
                base_name = base_name.split("_Region_")[0]
            elif base_name.count("_") >= 2:
                parts = base_name.split("_")
                if len(parts) >= 3:
                    possible_region = parts[-1]
                    if possible_region in ["PZ", "TZ", "WG"]:
                        if possible_region == "TZ":
                            overlay_index = 0
                        elif possible_region == "PZ":
                            overlay_index = 1
                        base_name = "_".join(parts[:-1])

            overlay_id = f"auto_mask_{base_name}_{overlay_index}"

            return overlay_id

        except Exception as e:
            self.logger.error(f"Error converting selection to overlay ID: {e}")
            return None

    def _image_to_screen_coords(self, img_point: tuple) -> Optional[QPoint]:
        """Converts image coordinates to screen coordinates using relative proportions."""
        if self._current_image_data is None:
            return None

        current_pixmap = self.pixmap()
        if not current_pixmap or current_pixmap.isNull():
            return None

        x_img, y_img = img_point
        img_height, img_width = self._current_image_data.shape[:2]

        widget_rect = self.rect()
        pixmap_size = current_pixmap.size()

        # QLabel ALWAYS centers the pixmap, regardless of size
        pixmap_x = (widget_rect.width() - pixmap_size.width()) // 2
        pixmap_y = (widget_rect.height() - pixmap_size.height()) // 2

        x_proportion = x_img / img_width
        y_proportion = y_img / img_height

        pixmap_x_pos = x_proportion * pixmap_size.width()
        pixmap_y_pos = y_proportion * pixmap_size.height()

        screen_x = int(pixmap_x + pixmap_x_pos)
        screen_y = int(pixmap_y + pixmap_y_pos)

        return QPoint(screen_x, screen_y)

    def _image_to_pixmap_coords(self, img_point: tuple) -> Optional[QPoint]:
        """Converts image coordinates to pixmap coordinates (for drawing)."""
        if self._current_image_data is None:
            return None

        current_pixmap = self.pixmap()
        if not current_pixmap or current_pixmap.isNull():
            return None

        x_img, y_img = img_point
        img_height, img_width = self._current_image_data.shape[:2]

        pixmap_size = current_pixmap.size()

        x_proportion = x_img / img_width
        y_proportion = y_img / img_height

        pixmap_x_pos = x_proportion * pixmap_size.width()
        pixmap_y_pos = y_proportion * pixmap_size.height()

        return QPoint(int(pixmap_x_pos), int(pixmap_y_pos))

    def _get_current_zoom_factor(self) -> float:
        """Obtiene el factor of zoom actual of the rendering service."""
        if self._rendering_service:
            return self._rendering_service.get_zoom_factor()
        return 1.0

    def wheelEvent(self, event):
        """Navegación of slices o zoom with modificadores."""
        if not self._view_manager or not self._is_active:
            return

        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.slice_navigation_requested.emit("zoom_in")
            else:
                self.slice_navigation_requested.emit("zoom_out")
        else:
            # Normal slice navigation
            delta = event.angleDelta().y()
            if delta > 0:
                if self._view_manager.next_slice(self._plane):
                    self.slice_navigation_requested.emit("next")
            else:
                if self._view_manager.previous_slice(self._plane):
                    self.slice_navigation_requested.emit("previous")

    def set_cursor_sync_enabled(self, enabled: bool):
        """Habilita/deshabilita los cursores sincronizados."""
        self._cursor_sync_enabled = enabled
        # Mouse tracking must be on so mouseMoveEvent fires on hover (no button held).
        self.setMouseTracking(enabled)
        if not enabled:
            self._show_cross_hair = False
        self._update_timer.start(16)

    def update_cross_hair_position(self, position: QPointF):
        """Actualiza la posición of the cross-hair from otra vista."""
        if self._cursor_sync_enabled:
            self._cross_hair_position = position
            self._show_cross_hair = True
            self._update_timer.start(16)

    def clear_cross_hair(self):
        """Oculta el crosshair (el cursor salió de todos los canvases)."""
        self._show_cross_hair = False
        self._update_timer.start(16)

    def leaveEvent(self, event):
        """Cuando el cursor sale del canvas, notifica al coordinador para limpiar."""
        if self._cursor_sync_enabled:
            self.cursor_left.emit(self._plane)
        super().leaveEvent(event)

    def _draw_cross_hair(self, pixmap: QPixmap) -> QPixmap:
        """Dibuja cross-hair in the pixmap."""
        if pixmap.isNull():
            return pixmap

        result_pixmap = QPixmap(pixmap)
        painter = QPainter(result_pixmap)

        try:
            pen = QPen(QColor(0, 255, 255, 180))  # Cyan semi-transparent
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.SolidLine)
            painter.setPen(pen)

            width = result_pixmap.width()
            height = result_pixmap.height()

            # Position is normalized (0..1); scale to actual pixmap dimensions so
            # the crosshair is correct regardless of zoom or spacing correction.
            x = int(self._cross_hair_position.x() * width)
            y = int(self._cross_hair_position.y() * height)

            if 0 <= x < width and 0 <= y < height:
                painter.drawLine(x, 0, x, height)
                painter.drawLine(0, y, width, y)

        finally:
            painter.end()

        return result_pixmap

    def keyPressEvent(self, event: QKeyEvent):
        """Navegación by teclado for slices y zoom."""
        if not self._view_manager or not self._is_active:
            super().keyPressEvent(event)
            return

        key = event.key()
        modifiers = event.modifiers()

        # Shift+arrows: jump 5 slices — must be checked before plain arrows
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            if key == Qt.Key.Key_Up or key == Qt.Key.Key_Right:
                for _ in range(5):
                    if not self._view_manager.next_slice(self._plane):
                        break
                self.slice_navigation_requested.emit("jump_next")
                event.accept()
                return
            elif key == Qt.Key.Key_Down or key == Qt.Key.Key_Left:
                for _ in range(5):
                    if not self._view_manager.previous_slice(self._plane):
                        break
                self.slice_navigation_requested.emit("jump_prev")
                event.accept()
                return

        # Plain arrows: navigate one slice at a time
        if key == Qt.Key.Key_Up or key == Qt.Key.Key_Right:
            if self._view_manager.next_slice(self._plane):
                self.slice_navigation_requested.emit("next")
                event.accept()
                return
        elif key == Qt.Key.Key_Down or key == Qt.Key.Key_Left:
            if self._view_manager.previous_slice(self._plane):
                self.slice_navigation_requested.emit("previous")
                event.accept()
                return
        elif key == Qt.Key.Key_Plus or key == Qt.Key.Key_Equal:
            self.slice_navigation_requested.emit("zoom_in")
            event.accept()
            return
        elif key == Qt.Key.Key_Minus:
            self.slice_navigation_requested.emit("zoom_out")
            event.accept()
            return
        elif key == Qt.Key.Key_0:
            self.slice_navigation_requested.emit("zoom_reset")
            event.accept()
            return
        elif key == Qt.Key.Key_F:
            self.slice_navigation_requested.emit("auto_fit")
            event.accept()
            return

        super().keyPressEvent(event)

    def _find_parent_viewer(self):
        """Finds the parent ImageViewer2D."""
        parent = self.parent()
        while parent:
            if (
                hasattr(parent, "__class__")
                and "ImageViewer2D" in parent.__class__.__name__
            ):
                return parent
            parent = parent.parent()
        return None
