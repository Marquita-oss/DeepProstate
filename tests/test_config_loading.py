import unittest
import tempfile
import shutil
from pathlib import Path
from deepprostate.core.domain.services.dynamic_model_config_service import DynamicModelConfigService
from deepprostate.core.domain.services.ai_model_service import AIModelService

class TestDynamicConfigLoading(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for models
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)
        
        # Create expected directory structure
        self.structure = {
            "prostate_whole": "Dataset998_PICAI_Prostate/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
            "prostate_zones": "Dataset600_PICAI_PZ_TZ_T2W/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres",
            "lesion_detection": "Dataset500_PICAI_csPCa/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres"
        }
        
        for task, rel_path in self.structure.items():
            model_path = self.base_path / rel_path
            model_path.mkdir(parents=True, exist_ok=True)
            # Create dummy metadata file if needed (ModelMetadataService might look for it)
            # But for now let's see if directory existence is enough (it logs warning if metadata missing but should still work)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dynamic_update(self):
        dynamic_service = DynamicModelConfigService()
        
        # Initialize AIModelService with dynamic service
        ai_service = AIModelService(model_config={}, dynamic_config_service=dynamic_service)
        
        # Initially, no base path set, should use fallback
        # But we can't easily check internal state if it falls back silently.
        # AIModelService._get_model_parameters logs warning.
        
        # Set base path
        success = dynamic_service.set_base_model_path(self.base_path)
        self.assertTrue(success, "Failed to set base model path")
        
        # Verify AIModelService picks up the config
        params = ai_service._get_model_parameters("prostate_whole")
        expected_path = self.base_path / self.structure["prostate_whole"]
        self.assertEqual(str(params["model_path"]), str(expected_path))
        
        # Verify other tasks
        params_zones = ai_service._get_model_parameters("prostate_zones")
        expected_path_zones = self.base_path / self.structure["prostate_zones"]
        self.assertEqual(str(params_zones["model_path"]), str(expected_path_zones))

if __name__ == '__main__':
    unittest.main()
