"""
core/domain/services/pixel_information_service.py

Domain service that computes physical-space information for a hovered pixel.
Pure computation, no I/O or UI dependencies.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class PixelInfo:
    """Value object carrying all information about a hovered pixel."""

    pixel_x: int
    pixel_y: int
    slice_index: int
    plane: str
    intensity: float
    physical_x_mm: float
    physical_y_mm: float
    physical_z_mm: float

    def format_label(self) -> str:
        """Return a compact single-line string suitable for a status label."""
        plane_label = self.plane.capitalize()
        return (
            f"{plane_label}  |  "
            f"Pixel ({self.pixel_x}, {self.pixel_y}, z={self.slice_index})  |  "
            f"Physical ({self.physical_x_mm:.1f}, {self.physical_y_mm:.1f}, "
            f"{self.physical_z_mm:.1f}) mm  |  "
            f"Value: {self.intensity:.1f}"
        )


class PixelInformationService:
    """
    Computes physical coordinates from pixel coordinates given the imaging plane
    and voxel spacing.

    Plane → axis mapping (RAS convention, Z = slice axis):
      Axial:   col→X (sp_x), row→Y (sp_y), slice→Z (sp_z)
      Sagittal: col→Y (sp_y), row→Z (sp_z), slice→X (sp_x)
      Coronal:  col→X (sp_x), row→Z (sp_z), slice→Y (sp_y)
    """

    def compute(
        self,
        pixel_x: int,
        pixel_y: int,
        slice_index: int,
        plane: str,
        spacing_x: float,
        spacing_y: float,
        spacing_z: float,
        intensity: float,
    ) -> PixelInfo:
        sp_x = max(spacing_x, 1e-6)
        sp_y = max(spacing_y, 1e-6)
        sp_z = max(spacing_z, 1e-6)

        if plane == "axial":
            phys_x = pixel_x * sp_x
            phys_y = pixel_y * sp_y
            phys_z = slice_index * sp_z
        elif plane == "sagittal":
            phys_x = pixel_x * sp_y
            phys_y = pixel_y * sp_z
            phys_z = slice_index * sp_x
        elif plane == "coronal":
            phys_x = pixel_x * sp_x
            phys_y = pixel_y * sp_z
            phys_z = slice_index * sp_y
        else:
            phys_x = pixel_x * sp_x
            phys_y = pixel_y * sp_y
            phys_z = slice_index * sp_z

        return PixelInfo(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            slice_index=slice_index,
            plane=plane,
            intensity=intensity,
            physical_x_mm=phys_x,
            physical_y_mm=phys_y,
            physical_z_mm=phys_z,
        )
