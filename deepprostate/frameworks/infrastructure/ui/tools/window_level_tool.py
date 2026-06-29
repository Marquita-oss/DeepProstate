from typing import Optional, Tuple
from PyQt6.QtCore import Qt, QPoint, QPointF
from PyQt6.QtGui import QMouseEvent, QPainter, QCursor

from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool
from deepprostate.frameworks.infrastructure.ui.services.image_rendering_service import (
    ImageRenderingService,
)


class WindowLevelTool(Tool):
    """
    Tool for adjusting Window/Level (Brightness/Contrast) by dragging the mouse.
    """

    def __init__(self, viewer):
        super().__init__(viewer)
        self._rendering_service: Optional[ImageRenderingService] = None
        self._last_pos: Optional[QPoint] = None
        self._is_adjusting = False
        self._sensitivity = 0.5  # Adjustment sensitivity

    def activate(self):
        super().activate()
        # We need access to the rendering service.
        # Assuming viewer has it or we can get it from canvas.
        if hasattr(self._viewer, "_rendering_service"):
            self._rendering_service = self._viewer._rendering_service
        self._viewer.setCursor(Qt.CursorShape.SizeAllCursor)

    def deactivate(self):
        super().deactivate()
        self._is_adjusting = False
        self._last_pos = None
        self._viewer.setCursor(Qt.CursorShape.ArrowCursor)

    def handle_mouse_press(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_adjusting = True
            self._last_pos = event.pos()
            return True
        return False

    def handle_mouse_move(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        if not self._is_adjusting or not self._last_pos or not self._rendering_service:
            return False

        delta = event.pos() - self._last_pos
        self._last_pos = event.pos()

        # Get current W/L
        current_window, current_level = self._rendering_service.get_window_level()

        # Adjust based on delta
        # Horizontal drag changes Window (Width)
        # Vertical drag changes Level (Center)
        new_window = current_window + (delta.x() * self._sensitivity * 2)
        new_level = current_level + (delta.y() * self._sensitivity * 2)

        # Update service
        self._rendering_service.set_window_level(new_window, new_level)

        # Trigger update in viewer (which updates sliders and canvases)
        # We can call _update_window_level_sliders directly if accessible,
        # or just trigger a canvas update and let signals handle sliders?
        # Ideally, we update the service, and the viewer should listen to changes or we force update.

        # For now, we'll manually update sliders in viewer if possible, or just force canvas update.
        # But updating sliders is important for feedback.
        if hasattr(self._viewer, "_update_window_level_sliders"):
            self._viewer._update_window_level_sliders()

        self._viewer.update_canvas()
        return True

    def handle_mouse_release(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        if event.button() == Qt.MouseButton.LeftButton and self._is_adjusting:
            self._is_adjusting = False
            self._last_pos = None
            return True
        return False

    def draw(self, painter: QPainter, canvas=None, final_pixmap=None):
        pass
