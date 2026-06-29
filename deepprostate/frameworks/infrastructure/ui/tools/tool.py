from abc import ABC, abstractmethod
from typing import Optional, Tuple
from PyQt6.QtGui import QMouseEvent, QWheelEvent, QKeyEvent, QPainter


class Tool(ABC):
    """
    Abstract base class for image viewer tools (Strategy Pattern).
    """

    def __init__(self, viewer):
        self._viewer = viewer
        self._active = False

    @property
    def name(self) -> str:
        """Return the name of the tool."""
        return self.__class__.__name__

    def activate(self):
        """Called when the tool is activated."""
        self._active = True

    def deactivate(self):
        """Called when the tool is deactivated."""
        self._active = False

    @abstractmethod
    def handle_mouse_press(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        """Handle mouse press event. Return True if handled."""
        pass

    @abstractmethod
    def handle_mouse_move(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        """Handle mouse move event. Return True if handled."""
        pass

    @abstractmethod
    def handle_mouse_release(
        self, event: QMouseEvent, image_coords: Tuple[int, int, int]
    ) -> bool:
        """Handle mouse release event. Return True if handled."""
        pass

    def handle_wheel(self, event: QWheelEvent) -> bool:
        """Handle mouse wheel event. Return True if handled."""
        return False

    def handle_key_press(self, event: QKeyEvent) -> bool:
        """Handle key press event. Return True if handled."""
        return False

    def draw(self, painter: QPainter, canvas=None, final_pixmap=None):
        """Draw tool-specific overlays."""
        pass
