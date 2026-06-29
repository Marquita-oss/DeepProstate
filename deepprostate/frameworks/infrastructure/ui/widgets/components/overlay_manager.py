"""
infrastructure/ui/widgets/components/overlay_manager.py

Manages segmentation overlays for the image viewer.
Extracted from ImageViewer2D to separate concerns.
"""

import logging
from typing import Optional, Dict, List
from PyQt6.QtCore import QObject, pyqtSignal

from deepprostate.frameworks.infrastructure.ui.services.segmentation_overlay_service import (
    SegmentationOverlayService,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.canvas_manager import (
    CanvasManager,
)


class OverlayManager(QObject):
    """
    Manages segmentation overlays and their synchronization across canvases.
    """

    overlay_changed = pyqtSignal(str)  # overlay_id

    def __init__(
        self, overlay_service: SegmentationOverlayService, canvas_manager: CanvasManager
    ):
        super().__init__()
        self._overlay_service = overlay_service
        self._canvas_manager = canvas_manager
        self._logger = logging.getLogger(__name__)

        self._active_overlay_id: Optional[str] = None
        self._active_segmentation_name: Optional[str] = None

    def set_active_overlay(
        self, overlay_id: Optional[str], segmentation_name: Optional[str] = None
    ):
        """Set the currently active overlay ID."""
        self._active_overlay_id = overlay_id
        if segmentation_name:
            self._active_segmentation_name = segmentation_name

        # Sync to all canvases
        self._sync_overlay_to_all_canvases()

    def get_active_overlay_id(self) -> Optional[str]:
        """Get the currently active overlay ID."""
        return self._active_overlay_id

    def add_overlay_from_data(self, overlay_data, overlay_id: str, color):
        """Add overlay from raw data (compatibility)."""
        self._overlay_service.add_overlay(overlay_data, overlay_id, color)
        self._canvas_manager.update_all_canvases()

    def add_segmentation_overlay(self, segmentation, name: str, visible: bool = True):
        """Add a segmentation overlay."""
        try:
            overlay_id = self._overlay_service.create_overlay_from_segmentation(
                segmentation, name
            )
            self._overlay_service.set_overlay_visibility(overlay_id, visible)

            # Update all canvases
            self._canvas_manager.update_all_canvases()

            self._logger.info(f"Added overlay: {name} (ID: {overlay_id})")
            return overlay_id
        except Exception as e:
            self._logger.error(f"Error adding overlay {name}: {e}")
            return None

    def remove_segmentation_overlay(self, overlay_id: str):
        """Remove a segmentation overlay."""
        try:
            self._overlay_service.remove_overlay(overlay_id)
            self._canvas_manager.update_all_canvases()
            self._logger.info(f"Removed overlay: {overlay_id}")
        except Exception as e:
            self._logger.error(f"Error removing overlay {overlay_id}: {e}")

    def update_overlays(self):
        """Update all overlays (trigger redraw)."""
        self._canvas_manager.update_all_canvases()

    def _sync_overlay_to_all_canvases(self):
        """Sync active overlay state to all canvases."""
        canvases = self._canvas_manager.get_all_canvases()
        for canvas in canvases:
            if hasattr(canvas, "_synchronized_overlay_id"):
                canvas._synchronized_overlay_id = self._active_overlay_id
                canvas._active_segmentation_name = self._active_segmentation_name
