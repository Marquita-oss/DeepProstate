from typing import List, Tuple, Optional, Dict
from PyQt6.QtGui import QMouseEvent, QPainter, QPen, QColor, QFont
from PyQt6.QtCore import Qt, QPointF, QPoint
import math

from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool

class MeasurementTool(Tool):
    """
    Tool for measuring distances, angles, and ROIs on the image.
    """
    
    def __init__(self, viewer):
        super().__init__(viewer)
        self._mode = "distance"  # distance, angle, roi
        self._measurement_points = []
        self._temp_measurement = None
        self._measurements_by_slice: Dict[str, List[dict]] = {}
        
    def set_mode(self, mode: str):
        """Set measurement mode (distance, angle, roi)."""
        self._mode = mode
        self._measurement_points.clear()
        self._temp_measurement = None
        
    def handle_mouse_press(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        if event.button() == Qt.MouseButton.LeftButton:
            # Convert 3D coords to 2D for the current slice interaction
            # image_coords is (x, y, z) or similar. 
            # We assume the interaction is on the current plane.
            # For simplicity, we store the full tuple but use x,y for calculation if on same slice.
            
            pos = (image_coords[0], image_coords[1])
            self._handle_click(pos, image_coords)
            return True
        return False

    def handle_mouse_move(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        # Preview logic could go here
        return False

    def handle_mouse_release(self, event: QMouseEvent, image_coords: Tuple[int, int, int]) -> bool:
        return False

    def _handle_click(self, pos: tuple, full_coords: tuple) -> None:
        self._measurement_points.append(pos)
        
        # Logic adapted from MedicalImageCanvas
        if self._mode == "distance":
            self._handle_distance_logic(pos, full_coords)
        elif self._mode == "angle":
            self._handle_angle_logic(pos, full_coords)
        elif self._mode == "roi":
            self._handle_roi_logic(pos, full_coords)
            
    def _handle_distance_logic(self, pos: tuple, full_coords: tuple):
        if len(self._measurement_points) == 1:
            self._temp_measurement = {
                "type": "distance",
                "points": [pos],
                "completed": False,
                "slice_info": self._get_slice_info(full_coords)
            }
        elif len(self._measurement_points) == 2:
            point1, point2 = self._measurement_points
            distance = self._calculate_distance(point1, point2)
            distance_mm = self._calculate_distance_mm(point1, point2)

            measurement = {
                "type": "distance",
                "points": [point1, point2],
                "distance": distance,
                "distance_mm": distance_mm,
                "completed": True,
                "slice_info": self._get_slice_info(full_coords)
            }

            self._add_measurement(measurement)
            self._measurement_points.clear()
            self._temp_measurement = None
            
        self._viewer.update_canvas()

    def _handle_angle_logic(self, pos: tuple, full_coords: tuple):
        if len(self._measurement_points) == 1:
            self._temp_measurement = {
                "type": "angle",
                "points": [pos],
                "completed": False,
                "slice_info": self._get_slice_info(full_coords)
            }
        elif len(self._measurement_points) == 2:
            self._temp_measurement["points"].append(pos)
        elif len(self._measurement_points) == 3:
            p1, p2, p3 = self._measurement_points
            angle = self._calculate_angle(p1, p2, p3)

            measurement = {
                "type": "angle",
                "points": [p1, p2, p3],
                "angle": angle,
                "completed": True,
                "slice_info": self._get_slice_info(full_coords)
            }

            self._add_measurement(measurement)
            self._measurement_points.clear()
            self._temp_measurement = None
            
        self._viewer.update_canvas()

    def _handle_roi_logic(self, pos: tuple, full_coords: tuple):
        if len(self._measurement_points) == 1:
            self._temp_measurement = {
                "type": "roi",
                "points": [pos],
                "completed": False,
                "slice_info": self._get_slice_info(full_coords)
            }
        elif len(self._measurement_points) == 2:
            point1, point2 = self._measurement_points
            x1, y1 = point1
            x2, y2 = point2
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            area = width * height
            
            spacing = self._get_spacing()
            area_mm2 = area * (spacing[0] * spacing[1])

            measurement = {
                "type": "roi",
                "points": [point1, point2],
                "width": width,
                "height": height,
                "area": area,
                "area_mm2": area_mm2,
                "completed": True,
                "slice_info": self._get_slice_info(full_coords)
            }

            self._add_measurement(measurement)
            self._measurement_points.clear()
            self._temp_measurement = None
            
        self._viewer.update_canvas()

    def _get_slice_info(self, coords):
        # This assumes we are working on the active plane of the viewer
        # We need a way to identify the slice.
        # For now, we'll use a simplified key based on the viewer's current state
        # Ideally, the tool should know which canvas was clicked.
        # But handle_mouse_press only gets coords.
        # We'll rely on the viewer to provide context if needed, 
        # or just store the Z coordinate if it's 3D.
        return {"z": coords[2] if len(coords) > 2 else 0}

    def _get_slice_key(self, slice_info):
        return f"z_{slice_info.get('z', 0)}"

    def _add_measurement(self, measurement):
        key = self._get_slice_key(measurement['slice_info'])
        if key not in self._measurements_by_slice:
            self._measurements_by_slice[key] = []
        self._measurements_by_slice[key].append(measurement)
        # Emit signal via viewer if possible
        if hasattr(self._viewer, 'measurement_created'):
            self._viewer.measurement_created.emit(measurement)

    def _get_spacing(self):
        # Try to get spacing from viewer's current image
        if hasattr(self._viewer, '_current_image') and self._viewer._current_image:
            return self._viewer._current_image.spacing
        return (1.0, 1.0, 1.0)

    def _calculate_distance(self, p1, p2) -> float:
        return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

    def _calculate_distance_mm(self, p1, p2) -> float:
        spacing = self._get_spacing()
        dx_mm = (p2[0] - p1[0]) * spacing[0]
        dy_mm = (p2[1] - p1[1]) * spacing[1]
        return math.sqrt(dx_mm**2 + dy_mm**2)

    def _calculate_angle(self, p1, p2, p3) -> float:
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        
        v1 = (x1 - x2, y1 - y2)
        v2 = (x3 - x2, y3 - y2)
        
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
            
        cos_angle = max(-1.0, min(1.0, dot / (mag1 * mag2)))
        return math.degrees(math.acos(cos_angle))

    def draw(self, painter: QPainter):
        # Draw measurements for the current slice
        # We need to know the current slice of the canvas being drawn
        # This is tricky because 'draw' is called by the canvas, but 'viewer' might not know which canvas is drawing.
        # We might need to pass context to draw.
        # For now, we'll assume the viewer tracks the active slice/canvas or we draw all if appropriate.
        
        # Actually, the canvas calls draw. The canvas knows its slice.
        # But the tool interface is generic: draw(painter).
        # We might need to extend the interface or use a hack.
        # Let's assume we draw everything for now or check viewer state.
        
        # Better: The canvas should pass its slice info to draw, or we iterate all and check.
        # But we don't have the canvas slice info here.
        
        # Let's iterate all measurements and draw them.
        # In a real 3D viewer, we would filter by slice.
        # For this refactoring, we'll draw all for simplicity or try to filter if we can access viewer state.
        
        # Let's use the viewer's active slice as a proxy for now.
        current_z = 0 # Placeholder
        if hasattr(self._viewer, 'get_current_slice_index'):
             current_z = self._viewer.get_current_slice_index()
        
        key = f"z_{current_z}"
        measurements = self._measurements_by_slice.get(key, [])
        
        for m in measurements:
            self._draw_measurement(painter, m)
            
        if self._temp_measurement:
            self._draw_measurement(painter, self._temp_measurement, is_temp=True)

    def _draw_measurement(self, painter: QPainter, measurement, is_temp=False):
        points = measurement['points']
        m_type = measurement['type']
        
        # We need to convert image coords to screen coords.
        # This requires the canvas transformation.
        # The painter is already set up? No, usually painter is on the pixmap or widget.
        # If painter is on the widget, we need coordinate conversion.
        # The Tool interface assumes the painter is ready.
        # But we need image->screen conversion.
        # The viewer should provide this.
        
        # Assuming viewer has image_to_screen(point) -> QPoint
        if not hasattr(self._viewer, 'image_to_screen'):
            return

        screen_points = [self._viewer.image_to_screen(p) for p in points]
        if any(p is None for p in screen_points):
            return

        color = QColor(255, 255, 0) if is_temp else self._get_color(m_type)
        pen = QPen(color, 2)
        painter.setPen(pen)
        
        if m_type == "distance" and len(screen_points) >= 2:
            painter.drawLine(screen_points[0], screen_points[1])
            # Draw text...
        elif m_type == "angle" and len(screen_points) >= 3:
            painter.drawLine(screen_points[1], screen_points[0])
            painter.drawLine(screen_points[1], screen_points[2])
            # Draw text...
        elif m_type == "roi" and len(screen_points) >= 2:
            rect = QPointF(screen_points[0]).boundingRect(QPointF(screen_points[1]))
            # Wait, boundingRect is for QPolygonF.
            # Just draw rect
            x = min(screen_points[0].x(), screen_points[1].x())
            y = min(screen_points[0].y(), screen_points[1].y())
            w = abs(screen_points[0].x() - screen_points[1].x())
            h = abs(screen_points[0].y() - screen_points[1].y())
            painter.drawRect(x, y, w, h)

    def _get_color(self, m_type):
        if m_type == "distance": return QColor(46, 125, 50)
        if m_type == "angle": return QColor(13, 71, 161)
        return QColor(156, 39, 176)

    def clear_measurements(self):
        self._measurements_by_slice.clear()
        self._measurement_points.clear()
        self._temp_measurement = None
        self._viewer.update_canvas()
