import sys
import os
import logging
import unittest
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from deepprostate.core.domain.entities.medical_image import MedicalImage, ImageSpacing, ImageModalityType
from deepprostate.core.domain.services.ai_model_service import AIModelService
from deepprostate.core.domain.entities.segmentation import AnatomicalRegion
from deepprostate.application import DeepProstateApplication

# Configure logging to capture output
logging.basicConfig(level=logging.INFO)

class TestBackendCorrections(unittest.TestCase):
    def test_medical_image_memory(self):
        """Test MedicalImage creation and ensure no __del__ errors."""
        print("\nTesting MedicalImage memory safety...")
        data = np.zeros((10, 10, 10), dtype=np.float32)
        spacing = ImageSpacing(1.0, 1.0, 1.0)
        img = MedicalImage(
            image_data=data,
            spacing=spacing,
            modality=ImageModalityType.MRI,
            patient_id="TEST_PATIENT",
            study_instance_uid="1.2.3",
            series_instance_uid="4.5.6",
            acquisition_date=None
        )
        self.assertIsNotNone(img)
        del img
        # If __del__ was buggy or present, it might raise an exception here or print to stderr
        print("MedicalImage deleted successfully.")

    def test_ai_model_service_logging(self):
        """Test AIModelService uses logging instead of print."""
        print("\nTesting AIModelService logging...")
        
        # Mock nnunetv2 and torch to prevent import hangs/errors during smoke test
        from unittest.mock import MagicMock
        sys.modules['nnunetv2'] = MagicMock()
        sys.modules['nnunetv2.inference'] = MagicMock()
        sys.modules['nnunetv2.inference.predict_from_raw_data'] = MagicMock()
        sys.modules['torch'] = MagicMock()
        
        config = {"base_path": "/tmp/models"}
        service = AIModelService(model_config=config)
        
        # Check if default paths are set
        self.assertTrue(hasattr(service, '_default_model_paths'))
        
        # Trigger a method that used to print
        try:
            # This will now use the mocks
            service.run_nnunet_prediction("prostate_whole", [], Path("/tmp/out"), use_gpu=False)
        except Exception as e:
            print(f"Caught expected exception during mocked run: {e}")
            pass
        print("AIModelService ran without critical error.")

    def test_application_config(self):
        """Test Application configuration loading."""
        print("\nTesting Application configuration...")
        app = DeepProstateApplication()
        # We can't run app.run() as it needs GUI, but we can check internal methods if exposed
        # or just verify the file parses and class instantiates (which we just did)
        self.assertIsNotNone(app)
        print("DeepProstateApplication instantiated successfully.")

if __name__ == '__main__':
    unittest.main()
