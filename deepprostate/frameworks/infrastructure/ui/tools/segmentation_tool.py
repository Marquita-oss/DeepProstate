from typing import Tuple, Optional
from PyQt6.QtGui import QMouseEvent, QPainter, QColor
from PyQt6.QtCore import Qt, QPointF, QPoint

from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool

class SegmentationTool(Tool):
    """
    Tool for manual segmentation (brush, eraser, fill).
    """
    
    def __init__(self, viewer):
        super().__init__(viewer)
        self._mode = "brush" # brush, eraser, fill
        self._brush_size = 5
        self._is_painting = False
        self._last_paint_point: Optional[Tuple[int, int]] = None

    def set_mode(self, mode: str):
        self._mode = mode
        self._is_painting = False
        self._last_paint_point = None

    def set_brush_size(self, size: int):
        self._brush_size = size

    def handle_mouse_press(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        if event.button() == Qt.MouseButton.LeftButton:
            # image_coords is (x, y, z)
            pos = (image_coords[0], image_coords[1])
            
            if self._mode == "brush":
                self._apply_brush_paint(pos)
            elif self._mode == "eraser":
                self._apply_eraser_paint(pos)
            elif self._mode == "fill":
                self._apply_flood_fill(pos)
                
            self._is_painting = True
            self._last_paint_point = pos
            return True
        return False

    def handle_mouse_move(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        if self._is_painting and self._mode != "fill":
            pos = (image_coords[0], image_coords[1])
            
            if self._last_paint_point:
                self._interpolate_paint(self._last_paint_point, pos)
                
            if self._mode == "brush":
                self._apply_brush_paint(pos)
            elif self._mode == "eraser":
                self._apply_eraser_paint(pos)
                
            self._last_paint_point = pos
            return True
        return False

    def handle_mouse_release(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        if self._is_painting and event.button() == Qt.MouseButton.LeftButton:
            self._is_painting = False
            self._last_paint_point = None
            return True
        return False

    def _get_overlay_service(self):
        if hasattr(self._viewer, 'get_overlay_service'):
            return self._viewer.get_overlay_service()
        return None

    def _get_active_overlay_id(self):
        if hasattr(self._viewer, 'get_active_overlay_id'):
            return self._viewer.get_active_overlay_id()
        return None

    def _apply_brush_paint(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        
        if not service or not overlay_id:
            return

        # We assume z is handled by the service or we need to pass it.
        # The service modify_mask_at_position expects position (x, y) or (x, y, z)?
        # MedicalImageCanvas passed (x, y).
        # Let's assume (x, y) for 2D painting on active slice.
        
        # Wait, if we are in 3D volume, we need Z.
        # But MedicalImageCanvas was passing (x, y).
        # The service likely assumes active slice or handles 2D.
        # Let's check SegmentationOverlayService.modify_mask_at_position later.
        # For now, we match MedicalImageCanvas.
        
        success = service.modify_mask_at_position(
            overlay_id=overlay_id,
            position=pos,
            brush_size=self._brush_size,
            operation="add"
        )
        
        if success:
            self._viewer.update_canvas()

    def _apply_eraser_paint(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        
        if not service or not overlay_id:
            return

        success = service.modify_mask_at_position(
            overlay_id=overlay_id,
            position=pos,
            brush_size=self._brush_size,
            operation="remove"
        )
        
        if success:
            self._viewer.update_canvas()

    def _apply_flood_fill(self, pos: tuple) -> None:
        service = self._get_overlay_service()
        overlay_id = self._get_active_overlay_id()
        
        if not service or not overlay_id:
            return

        success = service.flood_fill_mask(
            overlay_id=overlay_id,
            position=pos,
            tolerance=10,
            operation="add"
        )
        
        if success:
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

    def draw(self, painter: QPainter):
        # Draw brush cursor?
        pass
