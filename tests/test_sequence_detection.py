import unittest
from unittest.mock import MagicMock
from deepprostate.core.domain.services.sequence_detection_service import SequenceDetectionService

class TestSequenceDetection(unittest.TestCase):
    def setUp(self):
        self.service = SequenceDetectionService()

    def create_mock_image(self, description, protocol="", b_value=None):
        image = MagicMock()
        image.series_description = description
        image.protocol_name = protocol
        
        # Mock dicom_metadata dict
        metadata = {
            "SeriesDescription": description,
            "ProtocolName": protocol
        }
        if b_value is not None:
            # Add B-value to description or protocol usually, but here we simulate it via text
            # The service extracts from text.
            pass
            
        image.dicom_metadata = metadata
        return image

    def test_detect_t2w(self):
        img = self.create_mock_image("t2_tse_tra")
        result = self.service.detect_sequence_type(img)
        self.assertEqual(result.sequence_type, "T2W")
        self.assertGreater(result.confidence, 0.0)

    def test_detect_adc(self):
        img = self.create_mock_image("ep2d_diff_adc")
        result = self.service.detect_sequence_type(img)
        self.assertEqual(result.sequence_type, "ADC")
        self.assertGreater(result.confidence, 0.0)

    def test_detect_hbv(self):
        # HBV needs high b-value
        img = self.create_mock_image("ep2d_diff_b1400")
        result = self.service.detect_sequence_type(img)
        self.assertEqual(result.sequence_type, "HBV")
        self.assertGreater(result.confidence, 0.0)
        
    def test_detect_hbv_low_b(self):
        # Low b-value should not be HBV
        img = self.create_mock_image("ep2d_diff_b50")
        result = self.service.detect_sequence_type(img)
        self.assertNotEqual(result.sequence_type, "HBV")

    def test_exclusion(self):
        img = self.create_mock_image("localizer")
        result = self.service.detect_sequence_type(img)
        self.assertIsNone(result.sequence_type)
        self.assertEqual(result.matched_patterns, ["EXCLUSION"])

if __name__ == '__main__':
    unittest.main()
