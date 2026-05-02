from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
from deepprostate.core.domain.entities.medical_image import MedicalImage


class ImageConversionService(ABC):
    @abstractmethod
    def convert_to_nifti(
        self,
        medical_image: MedicalImage,
        temp_dir: Path,
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Convert a MedicalImage to NIfTI format.

        Args:
            medical_image: The image to convert.
            temp_dir: Directory to save the converted file.
            output_filename: Optional filename (without extension).

        Returns:
            Path to the converted .nii.gz file.
        """
        pass

    @abstractmethod
    def cleanup_temp_files(self) -> int:
        """Clean up temporary files created by the service."""
        pass
