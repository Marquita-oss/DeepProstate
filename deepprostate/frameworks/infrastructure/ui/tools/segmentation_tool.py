from typing import Tuple, Optional
from PyQt6.QtGui import QMouseEvent, QPainter, QColor, QPen
from PyQt6.QtCore import Qt, QPoint

from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool


class SegmentationTool(Tool):
    """
    Tool for manual segmentation (brush, eraser, fill).

    Paints directly on the active overlay mask via SegmentationOverlayService.
    Draws a real-time cursor so the user can see the brush area while painting.
    """

    def __init__(self, viewer):
        super().__init__(viewer)
        self._mode = "brush"  # brush | eraser | fill
        self._brush_size = 5
        self._fill_tolerance = 10
        self._is_painting = False
        self._last_paint_point: Optional[Tuple[int, int]] = None
        self._last_screen_pos: Optional[QPoint] = None

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._is_painting = False
        self._last_paint_point = None

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(1, size)

    def set_fill_tolerance(self, tolerance: int) -> None:
        self._fill_tolerance = max(0, min(100, tolerance))

    def handle_mouse_press(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False

        pos = (image_coords[0], image_coords[1])
        self._last_screen_pos = event.pos()

        if self._mode == "brush":
            self._apply_brush_paint(pos)
        elif self._mode == "eraser":
            self._apply_eraser_paint(pos)
        elif self._mode == "fill":
            self._apply_flood_fill(pos)

        self._is_painting = True
        self._last_paint_point = pos
        return True

    def handle_mouse_move(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        pos = (image_coords[0], image_coords[1])
        self._last_screen_pos = event.pos()

        if self._is_painting and self._mode != "fill":
            if self._last_paint_point:
                self._interpolate_paint(self._last_paint_point, pos)
            if self._mode == "brush":
                self._apply_brush_paint(pos)
            elif self._mode == "eraser":
                self._apply_eraser_paint(pos)
            self._last_paint_point = pos
            return True

        return False

    def handle_mouse_release(
        self, event: QMouseEvent, _image_coords: Tuple[int, int, int]
    ) -> bool:
        if self._is_painting and event.button() == Qt.MouseButton.LeftButton:
            self._is_painting = False
            self._last_paint_point = None
            return True
        return False

    def draw(self, painter: QPainter, canvas=None, final_pixmap=None) -> None:
        """Draw a brush-size cursor aligned with the mouse pointer.

        canvas and final_pixmap must be passed by the calling canvas so that
        coordinate conversion uses the correct widget dimensions and the
        already-scaled pixmap (Quad View scales the pixmap after rendering).
        """
        if self._last_screen_pos is None or self._mode == "fill":
            return

        cx, cy = self._widget_to_pixmap_coords(
            self._last_screen_pos.x(), self._last_screen_pos.y(),
            canvas=canvas, pixmap=final_pixmap,
        )
        if cx is None:
            return

        radius = self._screen_brush_radius(canvas=canvas, pixmap=final_pixmap)
        color = (
            QColor(255, 220, 0, 220)
            if self._mode == "brush"
            else QColor(255, 80, 80, 220)
        )

        pen = QPen(color, 1.5, Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)

        painter.setPen(QPen(color, 2))
        painter.drawPoint(cx, cy)

    def _widget_to_pixmap_coords(self, wx: int, wy: int, canvas=None, pixmap=None):
        """Convert widget-space coordinates to pixmap-space coordinates.

        Uses the provided canvas and pixmap (the final, already-scaled one) so
        that the offset calculation is correct in both Single and Quad View.
        """
        try:
            if canvas is None:
                canvas = self._viewer._canvas_manager.get_active_canvas()
            if canvas is None:
                return None, None
            if pixmap is None:
                pixmap = canvas.pixmap()
            if pixmap is None or pixmap.isNull():
                return None, None
            offset_x = (canvas.width() - pixmap.width()) // 2
            offset_y = (canvas.height() - pixmap.height()) // 2
            return wx - offset_x, wy - offset_y
        except Exception:
            return None, None

    def _screen_brush_radius(self, canvas=None, pixmap=None) -> int:
        """Convert brush_size (image pixels) to approximate screen pixels."""
        try:
            if canvas is None:
                canvas = self._viewer._canvas_manager.get_active_canvas()
            if canvas is None:
                return max(1, self._brush_size // 2)
            if pixmap is None:
                pixmap = canvas.pixmap()
            img_data = canvas._current_image_data
            if pixmap and not pixmap.isNull() and img_data is not None:
                img_w = img_data.shape[1]
                if img_w > 0:
                    scale = pixmap.width() / img_w
                    return max(1, int(self._brush_size * scale / 2))
        except Exception:
            pass
        return max(1, self._brush_size // 2)

    def _get_overlay_service(self):
        if hasattr(self._viewer, "get_overlay_service"):
            return self._viewer.get_overlay_service()
        return None

    def _get_active_overlay_id(self):
        if hasattr(self._viewer, "get_active_overlay_id"):
            return self._viewer.get_active_overlay_id()
        return None

    def _apply_brush_paint(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        if not service or not overlay_id:
            return
        if service.modify_mask_at_position(
            overlay_id=overlay_id,
            position=pos,
            brush_size=self._brush_size,
            operation="add",
        ):
            self._viewer.update_canvas()

    def _apply_eraser_paint(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        if not service or not overlay_id:
            return
        if service.modify_mask_at_position(
            overlay_id=overlay_id,
            position=pos,
            brush_size=self._brush_size,
            operation="remove",
        ):
            self._viewer.update_canvas()

    def _apply_flood_fill(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        if not service or not overlay_id:
            return
        if service.flood_fill_mask(
            overlay_id=overlay_id,
            position=pos,
            tolerance=self._fill_tolerance,
            operation="add",
        ):
            self._viewer.update_canvas()

    def _interpolate_paint(self, start_pos: tuple, end_pos: tuple) -> None:
        x1, y1 = start_pos
        x2, y2 = end_pos
        distance = max(abs(x2 - x1), abs(y2 - y1))
        if distance <= 1:
            return
        for i in range(1, int(distance)):
            t = i / distance
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            if self._mode == "brush":
                self._apply_brush_paint((x, y))
            elif self._mode == "eraser":
                self._apply_eraser_paint((x, y))
