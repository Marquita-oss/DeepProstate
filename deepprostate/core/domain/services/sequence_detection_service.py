import re
import logging
from typing import Optional, List, Dict, Set
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SequenceDetectionResult:
    sequence_type: Optional[str]
    confidence: float
    matched_patterns: List[str]
    metadata_source: str


class SequenceDetectionService:
    def __init__(self, config_path: Optional[str] = None):
        self._load_config(config_path)
        self._compile_patterns()

    def _load_config(self, config_path: Optional[str]):
        import json

        if config_path is None:
            # Default to resource file: domain/resources/sequence_patterns.json
            # __file__ is in domain/services/sequence_detection_service.py
            config_path = (
                Path(__file__).parent.parent / "resources" / "sequence_patterns.json"
            )

        try:
            with open(config_path, "r") as f:
                self.config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load sequence patterns from {config_path}: {e}")
            # Fallback to empty or hardcoded defaults if critical
            self.config = {}

    def _compile_patterns(self):
        self.t2w_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.config.get("t2w_patterns", [])
        ]
        self.adc_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.config.get("adc_patterns", [])
        ]
        self.hbv_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.config.get("hbv_patterns", [])
        ]
        self.exclusion_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in self.config.get("exclusion_patterns", [])
        ]
        self.hbv_b_value_threshold = self.config.get("hbv_b_value_threshold", 800)

    def detect_sequence_type(self, medical_image) -> SequenceDetectionResult:
        metadata_text = self._extract_metadata_text(medical_image)

        if self._is_excluded_sequence(metadata_text):
            return SequenceDetectionResult(
                sequence_type=None,
                confidence=1.0,
                matched_patterns=["EXCLUSION"],
                metadata_source="exclusion_check",
            )

        adc_result = self._detect_adc(metadata_text)
        if adc_result.sequence_type:
            return adc_result

        hbv_result = self._detect_hbv(metadata_text, medical_image)
        if hbv_result.sequence_type:
            return hbv_result

        t2w_result = self._detect_t2w(metadata_text)
        if t2w_result.sequence_type:
            return t2w_result

        return SequenceDetectionResult(
            sequence_type=None,
            confidence=0.0,
            matched_patterns=[],
            metadata_source="no_match",
        )

    def detect_related_sequences(
        self, primary_image, all_loaded_images: Dict
    ) -> Dict[str, Optional[object]]:
        detected_sequences = {"ADC": None, "HBV": None}

        if not primary_image:
            return detected_sequences

        primary_study_uid = self._get_study_uid(primary_image)
        primary_patient_id = self._get_patient_id(primary_image)

        if not primary_study_uid:
            logger.warning(
                "Primary image has no StudyInstanceUID - cannot detect related sequences"
            )
            return detected_sequences

        for series_uid, medical_image in all_loaded_images.items():
            if series_uid == self._get_series_uid(primary_image):
                continue

            if self._get_study_uid(medical_image) != primary_study_uid:
                continue

            if self._get_patient_id(medical_image) != primary_patient_id:
                continue

            result = self.detect_sequence_type(medical_image)

            if result.sequence_type == "ADC" and not detected_sequences["ADC"]:
                detected_sequences["ADC"] = medical_image
                logger.info(f"Detected related ADC sequence: {series_uid}")

            elif result.sequence_type == "HBV" and not detected_sequences["HBV"]:
                detected_sequences["HBV"] = medical_image
                logger.info(f"Detected related HBV sequence: {series_uid}")

        return detected_sequences

    def filter_t2w_sequences(self, loaded_images: Dict) -> Dict:
        t2w_images = {}
        logger.debug(f"Filtering T2W sequences from {len(loaded_images)} total images")

        for series_uid, medical_image in loaded_images.items():
            result = self.detect_sequence_type(medical_image)

            if result.sequence_type == "T2W":
                t2w_images[series_uid] = medical_image
                logger.debug(
                    f"Added T2W sequence: {series_uid[:8]} - {getattr(medical_image, 'series_description', 'N/A')}"
                )

        logger.info(
            f"Filtered {len(t2w_images)} T2W sequences from {len(loaded_images)} total cases"
        )
        return t2w_images

    def _extract_metadata_text(self, medical_image) -> str:
        texts = []

        if hasattr(medical_image, "dicom_metadata") and medical_image.dicom_metadata:
            texts.append(medical_image.dicom_metadata.get("SeriesDescription", ""))
            texts.append(medical_image.dicom_metadata.get("ProtocolName", ""))
            texts.append(medical_image.dicom_metadata.get("SequenceName", ""))
            texts.append(medical_image.dicom_metadata.get("SeriesNumber", ""))

        if hasattr(medical_image, "series_description"):
            texts.append(medical_image.series_description or "")

        if hasattr(medical_image, "protocol_name"):
            texts.append(medical_image.protocol_name or "")

        if hasattr(medical_image, "series_instance_uid"):
            texts.append(medical_image.series_instance_uid or "")

        if hasattr(medical_image, "file_path"):
            texts.append(str(medical_image.file_path))

        result_text = " ".join(str(t) for t in texts if t)
        return result_text

    def _is_excluded_sequence(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self.exclusion_patterns)

    def _detect_t2w(self, text: str) -> SequenceDetectionResult:
        matched_patterns = []

        for pattern in self.t2w_patterns:
            if pattern.search(text):
                matched_patterns.append(pattern.pattern)

        if matched_patterns:
            confidence = min(0.7 + 0.1 * len(matched_patterns), 1.0)
            return SequenceDetectionResult(
                sequence_type="T2W",
                confidence=confidence,
                matched_patterns=matched_patterns,
                metadata_source="dicom_metadata",
            )

        return SequenceDetectionResult(None, 0.0, [], "")

    def _detect_adc(self, text: str) -> SequenceDetectionResult:
        matched_patterns = []

        for pattern in self.adc_patterns:
            if pattern.search(text):
                matched_patterns.append(pattern.pattern)

        if matched_patterns:
            # ADC is very specific, high confidence
            confidence = 0.95
            return SequenceDetectionResult(
                sequence_type="ADC",
                confidence=confidence,
                matched_patterns=matched_patterns,
                metadata_source="dicom_metadata",
            )

        return SequenceDetectionResult(None, 0.0, [], "")

    def _detect_hbv(self, text: str, medical_image) -> SequenceDetectionResult:
        matched_patterns = []

        for pattern in self.hbv_patterns:
            match = pattern.search(text)
            if match:
                matched_patterns.append(pattern.pattern)

        if not matched_patterns:
            return SequenceDetectionResult(None, 0.0, [], "")

        b_value = self._extract_b_value(text)

        if b_value and b_value >= self.hbv_b_value_threshold:
            confidence = 0.9
        elif b_value and b_value < self.hbv_b_value_threshold:
            return SequenceDetectionResult(None, 0.0, [], "b_value_too_low")
        else:
            confidence = 0.7

        return SequenceDetectionResult(
            sequence_type="HBV",
            confidence=confidence,
            matched_patterns=matched_patterns,
            metadata_source="dicom_metadata_with_b_value",
        )

    def _extract_b_value(self, text: str) -> Optional[int]:
        match = re.search(r"(?:^|[_\s])B[_\s]?(\d{3,4})\b", text, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None

    def _get_study_uid(self, medical_image) -> Optional[str]:
        if hasattr(medical_image, "dicom_metadata") and medical_image.dicom_metadata:
            return medical_image.dicom_metadata.get("StudyInstanceUID")
        if hasattr(medical_image, "study_instance_uid"):
            return medical_image.study_instance_uid
        return None

    def _get_patient_id(self, medical_image) -> Optional[str]:
        if hasattr(medical_image, "dicom_metadata") and medical_image.dicom_metadata:
            return medical_image.dicom_metadata.get("PatientID")
        if hasattr(medical_image, "patient_id"):
            return medical_image.patient_id
        return None

    def _get_series_uid(self, medical_image) -> Optional[str]:
        if hasattr(medical_image, "series_instance_uid"):
            return medical_image.series_instance_uid
        if hasattr(medical_image, "dicom_metadata") and medical_image.dicom_metadata:
            return medical_image.dicom_metadata.get("SeriesInstanceUID")
        return None
