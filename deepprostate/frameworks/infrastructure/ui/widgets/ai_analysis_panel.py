"""
infrastructure/ui/widgets/ai_analysis_panel.py

AI Analysis Panel for medical image analysis with nnUNet models.
Provides UI controls for selecting analysis type, managing input sequences,
and controlling visualization overlays.
"""

import asyncio
import logging
import numpy as np

logger = logging.getLogger(__name__)
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QRadioButton,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QComboBox,
    QProgressBar,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QTextEdit,
    QSplitter,
    QScrollArea,
    QSlider,
    QFrame,
    QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, QTimer, QSettings, QEvent
from PyQt6.QtGui import QFont, QColor, QPixmap

from deepprostate.core.domain.entities.ai_analysis import (
    AIAnalysisType,
    AIAnalysisRequest,
    AIAnalysisResult,
    AISequenceRequirement,
)
from deepprostate.core.domain.entities.medical_image import MedicalImage
from deepprostate.use_cases.application.services.ai_analysis_orchestrator import (
    AIAnalysisOrchestrator,
)
from deepprostate.core.domain.services.patient_browser_integration_service import (
    PatientBrowserIntegrationService,
)
from deepprostate.core.domain.services.ai_analysis_persistence_service import (
    AIAnalysisPersistenceService,
)
from deepprostate.core.domain.services.ai_analysis_export_service import (
    AIAnalysisExportService,
)
from deepprostate.core.domain.services.dynamic_model_config_service import (
    DynamicModelConfigService,
)

# Specialized services
from deepprostate.core.domain.services.sequence_detection_service import (
    SequenceDetectionService,
)
from deepprostate.core.domain.services.analysis_validation_service import (
    AnalysisValidationService,
)

from deepprostate.frameworks.infrastructure.ui.widgets.components.analysis_type_selector import (
    AnalysisTypeSelector,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.sequence_input_list import (
    SequenceInputList,
)
from deepprostate.frameworks.infrastructure.ui.widgets.components.result_visualizer import (
    ResultVisualizer,
)


class AIAnalysisWorkerThread(QThread):
    """Background thread for AI analysis to prevent UI blocking."""

    analysis_completed = pyqtSignal(object)  # AIAnalysisResult
    analysis_failed = pyqtSignal(str)  # Error message
    progress_update = pyqtSignal(str)  # Status message

    def __init__(
        self,
        orchestrator: AIAnalysisOrchestrator,
        analysis_type: AIAnalysisType,
        primary_image: MedicalImage,
        additional_sequences: Dict[str, MedicalImage],
        confidence_threshold: float = 0.75,
        apply_refinement: bool = True,
        save_intermediate_files: bool = False,
    ):
        super().__init__()
        self.orchestrator = orchestrator
        self.analysis_type = analysis_type
        self.primary_image = primary_image
        self.additional_sequences = additional_sequences
        self.confidence_threshold = confidence_threshold
        self.apply_refinement = apply_refinement
        self.save_intermediate_files = save_intermediate_files

    def run(self):
        """Execute AI analysis in background thread."""
        try:
            # Run async analysis in thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                result = loop.run_until_complete(
                    self.orchestrator.prepare_and_run_analysis(
                        analysis_type=self.analysis_type,
                        primary_image=self.primary_image,
                        additional_sequences=self.additional_sequences,
                        confidence_threshold=self.confidence_threshold,
                        apply_refinement=self.apply_refinement,
                        save_intermediate_files=self.save_intermediate_files,
                    )
                )
                self.analysis_completed.emit(result)
            finally:
                loop.close()

        except Exception as e:
            logger.error(f"WORKER ERROR: {e}")
            import traceback

            traceback.print_exc()
            self.analysis_failed.emit(str(e))


class AIAnalysisPanel(QWidget):
    """
    Complete UI panel for AI analysis functionality.

    Provides controls for:
    - Selecting analysis type (Prostate Gland, TZ/PZ Zones, csPCa Detection)
    - Managing required input sequences
    - Running analysis with progress tracking
    - Displaying results and controlling overlays
    - Saving generated masks
    """

    analysis_requested = pyqtSignal(object)  # AIAnalysisRequest
    overlay_visibility_changed = pyqtSignal(str, bool)  # overlay_id, visible
    overlay_opacity_changed = pyqtSignal(float)  # opacity (0.0-1.0)
    analysis_completed = pyqtSignal(object)  # AIAnalysisResult

    def __init__(
        self,
        orchestrator: AIAnalysisOrchestrator,
        dynamic_config_service: Optional[DynamicModelConfigService] = None,
        sequence_detection_service: Optional[SequenceDetectionService] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._orchestrator = orchestrator
        self._dynamic_config = dynamic_config_service
        self._logger = logging.getLogger(__name__)

        self._patient_browser_service = PatientBrowserIntegrationService()
        self._export_service = AIAnalysisExportService()

        # Specialized services
        self._sequence_detector = (
            sequence_detection_service or SequenceDetectionService()
        )
        self._validation_service = AnalysisValidationService(
            sequence_detection_service=self._sequence_detector
        )

        # State management
        self._current_analysis_result: Optional[AIAnalysisResult] = None
        self._worker_thread: Optional[AIAnalysisWorkerThread] = None
        self._current_medical_image = None
        self._current_image_file_path = None
        self._patient_browser = None
        self._case_selected_from_input_sequences = False
        self._analysis_buttons = {}
        self._selected_sequences: Dict[str, Path] = {}
        self._models_available = False

        # Components
        self._type_selector = AnalysisTypeSelector()
        self._type_selector.setEnabled(False)  # Disabled until models loaded
        self._sequence_list = SequenceInputList()
        self._result_visualizer = ResultVisualizer(self._export_service)

        self._setup_ui()
        self._setup_connections()

        # Check model availability
        if self._dynamic_config:
            self._dynamic_config.add_config_listener(self._on_model_config_changed)

        # Try to load saved model path
        self._load_saved_model_path()

    def _load_saved_model_path(self):
        """Load the previously saved AI model path from settings."""
        try:
            settings = QSettings("DeepProstate", "AIAnalysis")
            saved_path = settings.value("model_base_path")

            if saved_path:
                path = Path(saved_path)
                if path.exists() and path.is_dir():
                    self._logger.info(f"Found saved model path: {path}")

                    # Configure environment
                    self._configure_nnunet_environment(path)

                    # Initialize dynamic config if needed
                    if not self._dynamic_config:
                        self._dynamic_config = DynamicModelConfigService()
                        self._dynamic_config.add_config_listener(
                            self._on_model_config_changed
                        )

                    # Set path
                    success = self._dynamic_config.set_base_model_path(path)

                    if success:
                        self._switch_to_analysis_mode()
                        self._logger.info("Automatically loaded saved AI models")
        except Exception as e:
            self._logger.error(f"Failed to load saved model path: {e}")

    # ... (methods)

    def _create_analysis_type_content(self) -> QWidget:
        """Create clean analysis type selection content using extracted component."""
        return self._type_selector

    def _create_sequences_content(self) -> QWidget:
        """Create sequence input management content using extracted component."""
        return self._sequence_list

    def set_patient_browser_reference(self, patient_browser):
        """Set reference to Patient Browser for Clean Architecture integration."""
        self._patient_browser = patient_browser
        self._patient_browser_service.set_patient_browser_reference(patient_browser)

    def sizeHint(self):
        """Provide size hint for optimal AI analysis panel layout."""
        from PyQt6.QtCore import QSize

        optimal_width = 400  # Generous width for all content
        optimal_height = 600  # Height to accommodate all sections
        return QSize(optimal_width, optimal_height)

    def minimumSizeHint(self):
        """Provide minimum size hint."""
        from PyQt6.QtCore import QSize

        return QSize(350, 400)  # Minimum usable size for AI analysis

    def _setup_ui(self):
        """Set up clean vertical navigation UI layout."""
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        # Main content widget
        content_widget = QWidget()
        content_layout = QVBoxLayout()
        content_layout.setSpacing(1)  # Minimal spacing between sections
        content_layout.setContentsMargins(0, 0, 0, 0)

        self._create_navigation_sections(content_layout)

        content_layout.addStretch(1)

        content_widget.setLayout(content_layout)
        scroll_area.setWidget(content_widget)

        main_layout.addWidget(scroll_area)
        self.setLayout(main_layout)

        self._apply_navigation_styling()

    def _create_navigation_sections(self, parent_layout):
        """Create clean vertical navigation sections."""
        # 1. Analysis Type Selection - Always visible
        analysis_section = self._create_collapsible_section(
            "🔍 Analysis Type",
            self._create_analysis_type_content(),
            initially_expanded=True,
        )
        parent_layout.addWidget(analysis_section)

        # 2. Input Sequences - Expandable
        sequences_section = self._create_collapsible_section(
            "📁 Input Sequences",
            self._create_sequences_content(),
            initially_expanded=False,
        )
        parent_layout.addWidget(sequences_section)

        # 3. Advanced Settings - HIDDEN (reserved for future implementation)
        #   - Confidence threshold (currently at line 1275)
        #   - Post-processing presets (Conservative/Aggressive/Minimal)
        #   - Expert mode toggles
        # settings_section = self._create_collapsible_section(
        #     "⚙️ Advanced Settings",
        #     self._create_settings_content(),
        #     initially_expanded=False
        # )
        # parent_layout.addWidget(settings_section)

        # 4. Analysis Control - Always visible when ready
        control_section = self._create_collapsible_section(
            "▶️ Run Analysis", self._create_control_content(), initially_expanded=True
        )
        parent_layout.addWidget(control_section)

        # 5. Results & Overlays - Shown after analysis
        results_section = self._create_collapsible_section(
            "📊 Results & Overlays",
            self._create_results_section(),
            initially_expanded=False,
        )
        parent_layout.addWidget(results_section)

        self._results_section = results_section
        results_section.setVisible(False)  # Hidden until analysis completes

        self._sections = {
            "analysis_type": analysis_section,
            "sequences": sequences_section,
            "control": control_section,
            "results": results_section,
        }

    def _create_collapsible_section(
        self, title: str, content_widget: QWidget, initially_expanded: bool = True
    ) -> QWidget:
        """Create a collapsible section with professional medical styling."""
        section_widget = QWidget()
        section_layout = QVBoxLayout()
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(0)

        # Header button for expand/collapse
        header_button = QPushButton(title)
        header_button.setCheckable(True)
        header_button.setChecked(initially_expanded)
        header_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        header_button.setMinimumHeight(40)

        content_container = QWidget()
        content_container_layout = QVBoxLayout()
        content_container_layout.setContentsMargins(8, 8, 8, 12)
        content_container_layout.addWidget(content_widget)
        content_container.setLayout(content_container_layout)
        content_container.setVisible(initially_expanded)

        header_button.toggled.connect(content_container.setVisible)

        section_layout.addWidget(header_button)
        section_layout.addWidget(content_container)
        section_widget.setLayout(section_layout)

        return section_widget

    def _create_analysis_type_content(self) -> QWidget:
        """Return the analysis type selector component."""
        return self._type_selector

    def _create_sequences_content(self) -> QWidget:
        """Return the sequence input list component."""
        return self._sequence_list

    # _create_analysis_option removed (replaced by AnalysisTypeSelector)

    # _create_sequences_content removed (replaced by SequenceInputList)

    #   - Confidence threshold slider (move from hardcoded 0.75)
    #   - Post-processing presets (Conservative/Aggressive/Minimal)
    #   - Expert mode toggles
    # The removed code created dead controls that were never read:
    #   - self._smooth_boundaries_cb (NEVER USED)
    #   - self._fill_holes_cb (NEVER USED)
    #   - self._remove_small_cb (NEVER USED)

    def _create_control_content(self) -> QWidget:
        """Create clean analysis control content."""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(8)

        self._status_label = QLabel(self.tr("AI models not loaded"))
        self._status_label.setFont(QFont("", 9))
        self._status_label.setStyleSheet("color: #d32f2f; padding: 4px;")
        layout.addWidget(self._status_label)

        self._load_models_button = QPushButton(self.tr("📁 Load AI Models Path"))
        self._load_models_button.setMinimumHeight(36)
        self._load_models_button.setFont(QFont("", 10, QFont.Weight.DemiBold))
        self._load_models_button.setStyleSheet(
            """
            QPushButton {
                background-color: #2196f3;
                color: white;
                border: 1px solid #1976d2;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976d2;
                border-color: #1565c0;
            }
        """
        )
        layout.addWidget(self._load_models_button)

        # Run Analysis button (hiddin initially)
        self._run_button = QPushButton(self.tr("🚀 Run AI Analysis"))
        self._run_button.setMinimumHeight(36)
        self._run_button.setFont(QFont("", 10, QFont.Weight.DemiBold))
        self._run_button.setEnabled(False)
        self._run_button.setVisible(False)  # Hiddin until models are loaded
        self._run_button.setStyleSheet(
            """
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: 1px solid #45a049;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
                border-color: #3e8e41;
            }
        """
        )
        layout.addWidget(self._run_button)

        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        widget.setLayout(layout)
        return widget

    def _apply_navigation_styling(self):
        """Apply professional medical styling to the navigation."""
        self.setStyleSheet(
            """
            /* Main panel styling */
            AIAnalysisPanel {
                background-color: #fafafa;
                border: none;
            }
            
            /* Section headers */
            QPushButton[checkable="true"] {
                background-color: #e3f2fd;
                border: 1px solid #bbdefb;
                border-radius: 6px;
                text-align: left;
                padding-left: 12px;
                font-weight: 600;
                color: #1565c0;
            }
            
            QPushButton[checkable="true"]:hover {
                background-color: #bbdefb;
                border-color: #90caf9;
            }
            
            QPushButton[checkable="true"]:checked {
                background-color: #2196f3;
                color: white;
                border-color: #1976d2;
            }
            
            /* Content areas */
            QWidget {
                background-color: transparent;
            }
            
            /* Radio buttons */
            QRadioButton {
                font-size: 11px;
            }
            
            QRadioButton::indicator {
                width: 16px;
                height: 16px;
                border-radius: 8px;
                border: 2px solid #1976d2;
                background-color: white;
            }
            
            QRadioButton::indicator:checked {
                background-color: #2196f3;
                border-color: #1976d2;
            }
            
            /* Sliders */
            QSlider::groove:horizontal {
                border: 1px solid #bbb;
                background: #f0f0f0;
                height: 6px;
                border-radius: 3px;
            }
            
            QSlider::handle:horizontal {
                background: #2196f3;
                border: 1px solid #1976d2;
                width: 16px;
                margin: -5px 0;
                border-radius: 8px;
            }
            
            /* Checkboxes */
            QCheckBox {
                spacing: 8px;
            }
            
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border: 2px solid #1976d2;
                border-radius: 3px;
                background-color: white;
            }
            
            QCheckBox::indicator:checked {
                background-color: #2196f3;
                border-color: #1976d2;
            }
            
            /* Progress bar */
            QProgressBar {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: #f5f5f5;
                text-align: center;
                height: 18px;
            }
            
            QProgressBar::chunk {
                background-color: #4caf50;
                border-radius: 3px;
            }
            
            /* Run button - REMOVED: was causing button to always be green
               Now button styling is controlled dynamically via _update_analysis_status()
            QPushButton[text*="Run"] {
                background-color: #4caf50;
                color: white;
                border: none;
                border-radius: 6px;
                font-weight: bold;
            }
            
            QPushButton[text*="Run"]:hover {
                background-color: #45a049;
            }
            
            QPushButton[text*="Run"]:pressed {
                background-color: #3d8b40;
            }
            */
            
            /* Scroll area */
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            
            QScrollBar:vertical {
                background-color: #f0f0f0;
                width: 8px;
                border-radius: 4px;
            }
            
            QScrollBar::handle:vertical {
                background-color: #c0c0c0;
                border-radius: 4px;
                min-height: 20px;
            }
            
            QScrollBar::handle:vertical:hover {
                background-color: #a0a0a0;
            }
        """
        )

    def _create_analysis_configuration_section(self) -> QWidget:
        """Create the analysis configuration controls."""
        config_widget = QWidget()
        layout = QVBoxLayout()

        self._grp_analysis_type = QGroupBox(self.tr("AI Analysis Type"))
        analysis_layout = QVBoxLayout()

        self._analysis_buttons = {}
        # (type, title_key, subtitle_key, description_key) — keys for tr()
        self._analysis_info_keys = [
            (AIAnalysisType.PROSTATE_GLAND,
             "Prostate Gland Segmentation",
             "T2W single-label model (DICE: 95%)",
             "Single T2W sequence required"),
            (AIAnalysisType.ZONES_TZ_PZ,
             "Prostate Zones (TZ/PZ)",
             "T2W dual-label model (DICE: 80%)",
             "Single T2W sequence required"),
            (AIAnalysisType.CSPCA_DETECTION,
             "csPCa Detection",
             "Multi-sequence model (DICE: 75%)",
             "T2W + ADC + HBV sequences required"),
        ]
        # Store subtitle/desc labels so retranslate_ui can update them
        self._analysis_subtitle_labels = {}
        self._analysis_desc_labels = {}

        for analysis_type, title_key, subtitle_key, desc_key in self._analysis_info_keys:
            radio_widget = QWidget()
            radio_layout = QVBoxLayout()
            radio_layout.setSpacing(2)

            radio_button = QRadioButton(self.tr(title_key))
            radio_button.setFont(QFont("", 10, QFont.Weight.Bold))

            subtitle_label = QLabel(self.tr(subtitle_key))
            subtitle_label.setStyleSheet("color: #666; font-size: 9pt;")

            desc_label = QLabel(self.tr(desc_key))
            desc_label.setStyleSheet("color: #888; font-size: 8pt; font-style: italic;")
            desc_label.setWordWrap(True)

            radio_layout.addWidget(radio_button)
            radio_layout.addWidget(subtitle_label)
            radio_layout.addWidget(desc_label)
            radio_widget.setLayout(radio_layout)

            analysis_layout.addWidget(radio_widget)

            self._analysis_buttons[analysis_type] = radio_button
            self._analysis_subtitle_labels[analysis_type] = subtitle_label
            self._analysis_desc_labels[analysis_type] = desc_label
            radio_button.setEnabled(False)
            radio_button.toggled.connect(
                lambda checked, at=analysis_type: self._on_analysis_type_changed(at, checked)
            )

        self._grp_analysis_type.setLayout(analysis_layout)
        layout.addWidget(self._grp_analysis_type)

        # Sequence File Selection
        self._grp_sequences = QGroupBox(self.tr("Required Image Sequences"))
        files_layout = QVBoxLayout()

        # Sequence requirements display
        self._requirements_label = QLabel(
            self.tr("Select an analysis type to see requirements.")
        )
        self._requirements_label.setWordWrap(True)
        self._requirements_label.setStyleSheet("color: #666; font-style: italic; padding: 8px;")
        files_layout.addWidget(self._requirements_label)

        self._sequence_list = QListWidget()
        self._sequence_list.setMaximumHeight(150)
        self._sequence_list.setAlternatingRowColors(True)
        files_layout.addWidget(self._sequence_list)

        file_buttons_layout = QHBoxLayout()
        self._add_sequence_btn = QPushButton(self.tr("Add Sequence File..."))
        self._add_sequence_btn.clicked.connect(self._add_sequence_file)
        self._add_sequence_btn.setEnabled(False)
        file_buttons_layout.addWidget(self._add_sequence_btn)

        self._remove_sequence_btn = QPushButton(self.tr("Remove Selected"))
        self._remove_sequence_btn.clicked.connect(self._remove_selected_sequence)
        self._remove_sequence_btn.setEnabled(False)
        file_buttons_layout.addWidget(self._remove_sequence_btn)

        file_buttons_layout.addStretch()
        files_layout.addLayout(file_buttons_layout)

        self._grp_sequences.setLayout(files_layout)
        layout.addWidget(self._grp_sequences)

        self._grp_execution = QGroupBox(self.tr("Analysis Execution"))
        execution_layout = QVBoxLayout()

        options_layout = QHBoxLayout()
        self._apply_refinement_cb = QCheckBox(self.tr("Apply post-processing refinement"))
        self._apply_refinement_cb.setChecked(True)
        self._apply_refinement_cb.setToolTip(
            self.tr("Apply conservative morphological operations to improve mask quality")
        )
        options_layout.addWidget(self._apply_refinement_cb)

        self._save_temp_files_cb = QCheckBox(self.tr("Keep temporary files"))
        self._save_temp_files_cb.setToolTip(self.tr("Keep intermediate .nii.gz files for debugging"))
        options_layout.addWidget(self._save_temp_files_cb)

        options_layout.addStretch()
        execution_layout.addLayout(options_layout)

        controls_layout = QHBoxLayout()
        self._run_button.setEnabled(False)
        controls_layout.addWidget(self._run_button)

        self._cancel_analysis_btn = QPushButton(self.tr("Cancel"))
        self._cancel_analysis_btn.clicked.connect(self._cancel_analysis)
        self._cancel_analysis_btn.setEnabled(False)
        controls_layout.addWidget(self._cancel_analysis_btn)
        execution_layout.addLayout(controls_layout)

        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        execution_layout.addWidget(self._progress_bar)

        self._status_label = QLabel(
            self.tr("Ready - Select analysis type and add required sequences")
        )
        self._status_label.setStyleSheet("color: #666; font-style: italic;")
        execution_layout.addWidget(self._status_label)

        self._grp_execution.setLayout(execution_layout)
        layout.addWidget(self._grp_execution)

        config_widget.setLayout(layout)
        return config_widget

    def _create_results_section(self) -> QWidget:
        """Create the results display and overlay controls (delegated)."""
        return self._result_visualizer.widget

    def _run_analysis(self):
        """Execute the analysis with selected options."""
        if not self._current_medical_image:
            return

        selected_type = self._type_selector.get_selected_type()
        if not selected_type:
            return

        # Prepare request
        request = AIAnalysisRequest(
            analysis_type=selected_type,
            primary_image=self._current_medical_image,
            sequences=self._selected_sequences,
        )

        # Update UI state
        self._run_button.setEnabled(False)
        self._status_label.setText(self.tr("Running analysis..."))
        self._progress_bar.setVisible(True)
        self._progress_bar.setRange(0, 0)  # Indeterminate

        # Run in worker thread
        self._worker_thread = AIAnalysisWorkerThread(self._orchestrator, request)
        self._worker_thread.analysis_finished.connect(self._on_analysis_finished)
        self._worker_thread.analysis_error.connect(self._on_analysis_error)
        self._worker_thread.start()

    def _setup_connections(self):
        """Connect signals and slots."""
        # Analysis Type Selection
        self._type_selector.analysis_type_changed.connect(
            self._on_analysis_type_changed
        )

        # Sequence Input
        self._sequence_list.sequence_selected.connect(self._on_sequence_selected)
        self._sequence_list.sequence_cleared.connect(self._on_sequence_cleared)

        # Controls
        self._load_models_button.clicked.connect(self._on_load_models_clicked)
        self._run_button.clicked.connect(self._run_analysis)

        # Result Visualizer
        self._result_visualizer.overlay_visibility_changed.connect(
            self.overlay_visibility_changed.emit
        )
        self._result_visualizer.overlay_opacity_changed.connect(
            self.overlay_opacity_changed.emit
        )

    def _on_analysis_type_changed(self, analysis_type: AIAnalysisType):
        """Handle analysis type change."""
        self._update_required_sequences(analysis_type)
        self._update_run_button_state()

    def _update_required_sequences(self, analysis_type: AIAnalysisType):
        """Update the sequence input list based on selected analysis type."""
        requirements = AISequenceRequirement.get_requirements_for_analysis(
            analysis_type
        )
        self._sequence_list.update_requirements(requirements)

        # Try to auto-fill from currently loaded patient
        if self._patient_browser:
            self._auto_fill_sequences(requirements)

    def _auto_fill_sequences(self, requirements: List[AISequenceRequirement]):
        """Attempt to auto-fill sequences from loaded patient data."""
        if not self._patient_browser:
            return

        # Get loaded images via service
        loaded_images = self._patient_browser_service.get_loaded_cases()
        if not loaded_images:
            return

        # Simple matching logic (can be enhanced with SequenceDetectionService)
        for req in requirements:
            # Check if we already have this sequence selected
            if req.sequence_name in self._selected_sequences:
                continue

            # Look for a match in loaded images
            for image_uid, image in loaded_images.items():
                # This is a simplified check. Real logic would check series description, etc.
                # Assuming image.modality or description matches req.sequence_name
                # For now, we'll just log that we would auto-fill
                # self._logger.debug(f"Attempting to auto-fill {req.sequence_name}")
                pass

    def _on_sequence_selected(self, sequence_type: str, file_path: Path):
        """Handle sequence file selection."""
        self._selected_sequences[sequence_type] = file_path
        self._update_run_button_state()

        # If primary sequence (T2W), load it into viewer if not already
        if sequence_type == "T2W":
            self._load_image_into_viewer(file_path)

    def _on_sequence_cleared(self, sequence_type: str):
        """Handle sequence file clearance."""
        if sequence_type in self._selected_sequences:
            del self._selected_sequences[sequence_type]
        self._update_run_button_state()

    def _update_run_button_state(self):
        """Enable run button only if all requirements are met."""
        if not self._models_available:
            self._run_button.setEnabled(False)
            self._status_label.setText(self.tr("AI models not loaded"))
            return

        selected_type = self._type_selector.get_selected_type()
        if not selected_type:
            self._run_button.setEnabled(False)
            self._status_label.setText(self.tr("Select analysis type"))
            return

        # Check requirements
        requirements = AIAnalysisRequest.get_requirements_for_type(selected_type)
        missing = []
        for req in requirements:
            if (
                not req.is_required
                and req.sequence_name not in self._selected_sequences
            ):
                missing.append(req.sequence_name)

        if missing:
            self._run_button.setEnabled(False)
            self._status_label.setText(
                self.tr("Missing: %1").replace("%1", ", ".join(missing))
            )
            self._status_label.setStyleSheet("color: #d32f2f; padding: 4px;")
        else:
            self._run_button.setEnabled(True)
            self._status_label.setText(self.tr("Ready to analyze"))
            self._status_label.setStyleSheet(
                "color: #4caf50; padding: 4px; font-weight: bold;"
            )

    def _update_analysis_status(self):
        """Update analysis status display."""
        self._update_run_button_state()

    # Legacy methods kept for compatibility if needed, or can be removed
    def _detect_related_sequences(self, primary_image):
        """Detect related sequences using multiple criteria (Delegated to service)."""
        if not self._patient_browser:
            return {}

        loaded_images = self._patient_browser_service.get_loaded_cases()
        return self._sequence_detector.detect_related_sequences(
            primary_image=primary_image, all_loaded_images=loaded_images
        )

    def _get_selected_analysis_type(self) -> Optional[AIAnalysisType]:
        """Get the currently selected analysis type."""
        for analysis_type, radio_button in self._analysis_buttons.items():
            if radio_button.isChecked():
                return analysis_type
        return None

    def _configure_nnunet_environment(self, models_base_path: Path) -> bool:
        """
        Configure nnUNet environment variables automatically for portable deployment.

        This method sets up the required nnUNet environment variables without requiring
        users to manually configure their system. It creates necessary dummy directories
        that nnUNet expects but doesn't actually use during inference.

        Args:
            models_base_path: Path where the user's AI models are stored

        Returns:
            bool: True if configuration successful, False otherwise
        """
        try:
            import os

            # Configure nnUNet_results to point to the user-selected models directory
            os.environ["nnUNet_results"] = str(models_base_path.absolute())

            # Create dummy directories for nnUNet_raw and nnUNet_preprocessed
            # These are required by nnUNet's initialization code but NOT used during inference
            nnunet_config_dir = models_base_path / ".nnunet_config"
            nnunet_config_dir.mkdir(exist_ok=True)

            nnunet_raw_dir = nnunet_config_dir / "nnUNet_raw"
            nnunet_raw_dir.mkdir(exist_ok=True)

            nnunet_preprocessed_dir = nnunet_config_dir / "nnUNet_preprocessed"
            nnunet_preprocessed_dir.mkdir(exist_ok=True)

            os.environ["nnUNet_raw"] = str(nnunet_raw_dir.absolute())
            os.environ["nnUNet_preprocessed"] = str(nnunet_preprocessed_dir.absolute())

            self._logger.info("nnUNet environment configured successfully:")
            self._logger.info(f"  nnUNet_results = {os.environ['nnUNet_results']}")
            self._logger.info(f"  nnUNet_raw = {os.environ['nnUNet_raw']}")
            self._logger.info(
                f"  nnUNet_preprocessed = {os.environ['nnUNet_preprocessed']}"
            )

            return True

        except Exception as e:
            self._logger.error(f"Failed to configure nnUNet environment: {e}")
            return False

    def _on_load_models_clicked(self):
        """Handle load AI models button click."""
        try:
            # Opin file dialog to select models directory
            suggested_dir = str(Path.home() / "Downloads")

            dialog = QFileDialog()
            dialog.setFileMode(QFileDialog.FileMode.Directory)
            dialog.setDirectory(suggested_dir)
            dialog.setWindowTitle(self.tr("Select AI Models Directory"))

            if dialog.exec():
                selected_paths = dialog.selectedFiles()
                if selected_paths:
                    selected_path = Path(selected_paths[0])
                    self._logger.info(f"User selected model directory: {selected_path}")

                    # Configure nnUNet environment variables automatically (PORTABLE DEPLOYMENT)
                    env_configured = self._configure_nnunet_environment(selected_path)
                    if not env_configured:
                        QMessageBox.warning(
                            self,
                            self.tr("Environment Setup Warning"),
                            self.tr("Failed to configure nnUNet environment variables.\n"
                                    "Model loading may fail. Please check the logs for details."),
                        )

                    self._load_models_button.setText(self.tr("🔄 Loading..."))
                    self._load_models_button.setEnabled(False)
                    self._status_label.setText(
                        self.tr("Configuring environment and validating AI models...")
                    )

                    if not self._dynamic_config:
                        self._dynamic_config = DynamicModelConfigService()
                        self._dynamic_config.add_config_listener(
                            self._on_model_config_changed
                        )

                    success = self._dynamic_config.set_base_model_path(selected_path)

                    # Restore button state
                    self._load_models_button.setText(self.tr("📁 Load AI Models Path"))
                    self._load_models_button.setEnabled(True)

                    if success:
                        status = self._dynamic_config.get_model_status()
                        available_count = status.get("available_count", 0)
                        total_count = status.get("total_models", 0)

                        QMessageBox.information(
                            self,
                            self.tr("Models Loaded Successfully"),
                            self.tr("Successfully loaded AI models from:\n%1\n\n"
                                    "Available models: %2/%3\n\n"
                                    "The AI Analysis panel is now ready for use.")
                            .replace("%1", str(selected_path))
                            .replace("%2", str(available_count))
                            .replace("%3", str(total_count)),
                        )

                        settings = QSettings("DeepProstate", "AIAnalysis")
                        settings.setValue("model_base_path", str(selected_path))
                        self._switch_to_analysis_mode()

                    else:
                        QMessageBox.warning(
                            self,
                            self.tr("Invalid Model Directory"),
                            self.tr("The selected directory does not contain valid AI models:\n%1\n\n"
                                    "Please ensure you have downloaded the correct model files from ZENODO "
                                    "and extracted them properly.\n\n"
                                    "Expected structure:\n"
                                    "• Dataset998_PICAI_Prostate/\n"
                                    "• Dataset600_PICAI_PZ_TZ_T2W/\n"
                                    "• Dataset500_PICAI_csPCa/")
                            .replace("%1", str(selected_path)),
                        )

        except Exception as e:
            self._logger.error(f"Error loading models: {e}")
            self._load_models_button.setText(self.tr("📁 Load AI Models Path"))
            self._load_models_button.setEnabled(True)
            self._status_label.setText(self.tr("Error loading models"))

            QMessageBox.critical(
                self, self.tr("Error"),
                self.tr("An error occurred while loading models:\n%1").replace("%1", str(e))
            )

    def _switch_to_analysis_mode(self):
        """Switch the panel from model loading mode to analysis mode."""
        self._load_models_button.setVisible(False)

        self._run_button.setVisible(True)
        self._run_button.setEnabled(True)

        self._status_label.setText(self.tr("Models loaded - Ready for analysis"))
        self._status_label.setStyleSheet(
            "color: #2e7d32; padding: 4px; font-weight: 500;"
        )

        if hasattr(self, "_analysis_buttons"):
            for button in self._analysis_buttons.values():
                button.setEnabled(True)

        self._update_analysis_status()

        # Enable analysis type selection
        self._type_selector.setEnabled(True)

        # Update available types based on config
        if self._dynamic_config:
            available_models = self._dynamic_config.get_available_models()
            self._type_selector.set_enabled_types(available_models)

        self._logger.info("Switched to analysis mode")

    def _on_run_analysis_clicked(self):
        """Handle run analysis button click."""
        selected_type = self._get_selected_analysis_type()
        if not selected_type:
            return

        if not self._show_case_confirmation_dialog(selected_type):
            return

        try:
            # Use current medical image as primary source
            if not self._current_medical_image:
                self._show_error(self.tr("No medical image loaded from Patient Studies"))
                return

            # Detect and collect related sequences for multi-modal analysis
            additional_sequences = {}
            if selected_type == AIAnalysisType.CSPCA_DETECTION:
                detected_sequences = self._detect_related_sequences(
                    self._current_medical_image
                )

                # Filter for required sequences (ADC, HBV)
                for seq_name, seq_image in detected_sequences.items():
                    if seq_name.upper() in ["ADC", "HBV"]:
                        additional_sequences[seq_name] = seq_image
                        self._logger.info(
                            f"Added {seq_name} sequence for multi-modal analysis"
                        )

            # Start analysis in background thread (delegating conversion to orchestrator)
            self._start_background_analysis(
                analysis_type=selected_type,
                primary_image=self._current_medical_image,
                additional_sequences=additional_sequences,
                confidence_threshold=0.75,
                apply_refinement=getattr(self, "_apply_refinement_cb", None)
                and self._apply_refinement_cb.isChecked(),
                save_intermediate_files=getattr(self, "_save_temp_files_cb", None)
                and self._save_temp_files_cb.isChecked(),
            )

        except Exception as e:
            self._logger.error(f"Error starting analysis: {e}")
            self._show_error(f"Error starting analysis: {str(e)}")

    def _show_error(self, message: str):
        """Show error message and reset UI state."""
        self._status_label.setText(f"Error: {message}")
        self._status_label.setStyleSheet("color: #d32f2f; padding: 4px;")
        self._progress_bar.setVisible(False)
        self._progress_timer.stop()
        # Use proper logic instead of forcing button enabled
        self._update_analysis_status()

    def _update_requirements_display(self, analysis_type: AIAnalysisType):
        """Update the requirements display for selected analysis type."""
        requirements = AISequenceRequirement.get_requirements_for_analysis(
            analysis_type
        )

        if not requirements:
            self._requirements_label.setText("No specific requirements defined.")
            return

        req_text = f"<b>Required sequences for {analysis_type.value.replace('_', ' ').title()}:</b><br>"
        for req in requirements:
            status = "✓ Required" if req.is_required else "○ Optional"
            req_text += (
                f"• <b>{req.sequence_name}</b> - {req.description} [{status}]<br>"
            )

        self._requirements_label.setText(req_text)

    def _add_sequence_file(self):
        """Opin file dialog to add a sequence file."""
        file_dialog = QFileDialog(self)
        file_dialog.setWindowTitle(self.tr("Select Medical Image Sequence"))
        file_dialog.setNameFilters(
            [
                "Medical Images (*.dcm *.nii *.nii.gz *.mha *.mhd)",
                "DICOM Files (*.dcm)",
                "NIfTI Files (*.nii *.nii.gz)",
                "MetaImage Files (*.mha *.mhd)",
                "All Files (*)",
            ]
        )
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if file_dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = file_dialog.selectedFiles()
            if selected_files:
                file_path = Path(selected_files[0])
                self._add_sequence_to_list(file_path)

    def _add_sequence_to_list(self, file_path: Path):
        """Add a sequence file to the list."""
        # Determine sequence type (for multi-sequence analysis)
        sequence_name = self._determine_sequence_type(file_path)

        self._selected_sequences[sequence_name] = file_path

        item = QListWidgetItem(f"{sequence_name}: {file_path.name}")
        item.setData(Qt.ItemDataRole.UserRole, sequence_name)
        item.setToolTip(str(file_path))
        self._sequence_list.addItem(item)

        self._validate_analysis_readiness()

    def _determine_sequence_type(self, file_path: Path) -> str:
        """Determine sequence type from filename or user selection."""
        filename_lower = file_path.name.lower()

        if "adc" in filename_lower:
            return "ADC"
        elif "hbv" in filename_lower or "dwi" in filename_lower:
            return "HBV"
        elif "t2" in filename_lower:
            return "T2W"
        else:
            return "T2W"

    def _remove_selected_sequence(self):
        """Remove selected sequence from list."""
        current_item = self._sequence_list.currentItem()
        if current_item:
            sequence_name = current_item.data(Qt.ItemDataRole.UserRole)

            self._selected_sequences.pop(sequence_name, None)

            row = self._sequence_list.row(current_item)
            self._sequence_list.takeItem(row)

            self._validate_analysis_readiness()

    def _on_sequence_selection_changed(self):
        """Handle sequence list selection changes."""
        has_selection = self._sequence_list.currentItem() is not None
        self._remove_sequence_btn.setEnabled(has_selection)

    def _validate_analysis_readiness(self):
        """
        Check if all requirements are met for analysis (REFACTORED - delegated to service).

        This method now delegates to AnalysisValidationService for comprehensive validation.
        Returns True if analysis is ready, False otherwise (for backward compatibility).
        """
        selected_type = getattr(self, "_selected_analysis_type", None)
        current_image = getattr(self, "_current_medical_image", None)

        # Detect related sequences if needed
        available_sequences = {}
        if current_image and selected_type == AIAnalysisType.CSPCA_DETECTION:
            available_sequences = self._detect_related_sequences(current_image)

        # Delegate to AnalysisValidationService
        validation_result = self._validation_service.validate_analysis_readiness(
            analysis_type=selected_type,
            current_image=current_image,
            available_sequences=available_sequences,
            models_available=self._models_available,
            case_explicitly_selected=self._case_selected_from_input_sequences,
        )

        return validation_result.is_valid

    def _start_background_analysis(
        self,
        analysis_type,
        primary_image,
        additional_sequences,
        confidence_threshold=0.75,
        apply_refinement=True,
        save_intermediate_files=False,
    ):
        """Start analysis in background thread."""
        if hasattr(self, "_run_button"):
            self._run_button.setEnabled(False)

        if hasattr(self, "_cancel_analysis_btn"):
            self._cancel_analysis_btn.setEnabled(True)

        if hasattr(self, "_progress_bar"):
            self._progress_bar.setVisible(True)
            self._progress_bar.setRange(0, 0)  # Indeterminate progress

        if hasattr(self, "_status_label"):
            self._status_label.setText(self.tr("Starting AI analysis..."))

        # Start progress animation
        if hasattr(self, "_progress_timer"):
            self._progress_timer.start(100)

        self._worker_thread = AIAnalysisWorkerThread(
            orchestrator=self._orchestrator,
            analysis_type=analysis_type,
            primary_image=primary_image,
            additional_sequences=additional_sequences,
            confidence_threshold=confidence_threshold,
            apply_refinement=apply_refinement,
            save_intermediate_files=save_intermediate_files,
        )
        self._worker_thread.analysis_completed.connect(self._on_analysis_completed)
        self._worker_thread.analysis_failed.connect(self._on_analysis_failed)
        self._worker_thread.progress_update.connect(self._on_progress_update)
        self._worker_thread.finished.connect(self._on_worker_finished)

        self._worker_thread.start()

    def _cancel_analysis(self):
        """Cancel running analysis safely."""
        if self._worker_thread and self._worker_thread.isRunning():
            self._logger.info("Cancelling analysis...")

            # Disconnect signals first to prevent stray emissions
            try:
                self._worker_thread.analysis_completed.disconnect()
                self._worker_thread.analysis_failed.disconnect()
                self._worker_thread.progress_update.disconnect()
                self._worker_thread.finished.disconnect()
            except TypeError:
                # Signals already disconnected
                pass

            # Request graceful interruption first
            self._worker_thread.requestInterruption()

            # Wait for graceful shutdown (1 second)
            if not self._worker_thread.wait(1000):
                # If thread doesn't respond, force termination
                self._logger.warning(
                    "Worker thread not responding, forcing termination"
                )
                self._worker_thread.terminate()
                self._worker_thread.wait(3000)  # Wait up to 3 seconds

            # Clean up thread object
            self._worker_thread.deleteLater()
            self._worker_thread = None

        self._on_worker_finished()
        self._status_label.setText(self.tr("Analysis cancelled by user"))
        self._logger.info("Analysis cancelled successfully")

    def _update_progress_animation(self):
        """Update progress bar animation during analysis."""
        if hasattr(self, "_progress_bar") and self._progress_bar:
            self._progress_bar.setRange(0, 0)

    def _on_progress_update(self, message: str):
        """Handle progress updates from worker thread."""
        self._status_label.setText(message)

    def _on_analysis_completed(self, result: AIAnalysisResult):
        """Handle successful analysis completion."""
        self._current_analysis_result = result

        self._display_analysis_results(result)

        if hasattr(self, "_show_all_btn"):
            self._show_all_btn.setEnabled(True)
        if hasattr(self, "_hide_all_btn"):
            self._hide_all_btn.setEnabled(True)
        if hasattr(self, "_opacity_slider"):
            self._opacity_slider.setEnabled(True)
        if hasattr(self, "_save_masks_btn"):
            self._save_masks_btn.setEnabled(True)

        # Prediction history removed - no UI to display it
        # self._persistence_service.add_prediction_to_history(result)

        if hasattr(self, "_status_label"):
            self._status_label.setText(
                self.tr("Analysis completed in %1s - %2 structures found")
                .replace("%1", f"{result.processing_time_seconds:.1f}")
                .replace("%2", str(len(result.segmentations)))
            )

        self.analysis_completed.emit(result)

    def _on_analysis_failed(self, error_message: str):
        """Handle analysis failure."""
        logger.error(f"PANEL: _on_analysis_failed called: {error_message}")
        if hasattr(self, "_status_label"):
            self._status_label.setText(
                self.tr("Analysis failed: %1").replace("%1", error_message)
            )

        if hasattr(self, "_summary_text"):
            self._summary_text.setPlainText(
                f"Analysis Failed\n\nError: {error_message}"
            )
        elif hasattr(self, "_results_summary"):
            self._results_summary.setStyleSheet(
                "color: #d32f2f; background-color: #ffebee; padding: 12px; border-radius: 6px;"
            )
            self._results_summary.setText(
                f"<b>{self.tr('Analysis Failed')}</b><br><br>{self.tr('Error:')} {error_message}"
            )

        QMessageBox.critical(
            self,
            self.tr("Analysis Failed"),
            self.tr("The AI analysis could not be completed:\n\n%1").replace("%1", error_message),
        )

        self._logger.error(f"Analysis failed: {error_message}")

    def _on_worker_finished(self):
        """Clean up after worker thread finishes."""
        if hasattr(self, "_cancel_analysis_btn"):
            self._cancel_analysis_btn.setEnabled(False)
        if hasattr(self, "_progress_bar"):
            self._progress_bar.setVisible(False)
        if hasattr(self, "_progress_timer"):
            self._progress_timer.stop()

        # Clean up worker thread
        if self._worker_thread:
            self._worker_thread.deleteLater()
            self._worker_thread = None

        self._update_analysis_status()

    def _display_analysis_results(self, result: AIAnalysisResult):
        """Display analysis results (delegated)."""
        self._result_visualizer.display_results(result)

    def get_current_result(self) -> Optional[AIAnalysisResult]:
        """Get the current analysis result."""
        return self._current_analysis_result

    def clear_results(self):
        """Clear current analysis results."""
        self._current_analysis_result = None
        self._result_visualizer.clear_results()

    def set_current_medical_image(self, medical_image, file_path=None):
        """Set the currently loaded medical image from Patient Studies."""
        # Clean up temporary files from previous case
        if self._current_medical_image != medical_image:
            self._cleanup_temp_files()

        self._current_medical_image = medical_image
        self._current_image_file_path = file_path
        self._patient_browser_service.set_current_medical_image(
            medical_image, file_path
        )
        self._update_current_case_display()

        # User must explicitly select from Input Sequences to enable analysis
        self._case_selected_from_input_sequences = False

    def set_current_image_file_path(self, file_path):
        """Set the file path of the currently loaded image."""
        self._current_image_file_path = file_path
        if self._current_medical_image:
            self._update_current_case_display()

    def _refresh_sequences_display(self):
        """Refresh the Input Sequences display to show newly loaded cases."""
        try:
            if (
                hasattr(self, "_selected_analysis_type")
                and self._selected_analysis_type
            ):
                self._update_sequence_requirements(self._selected_analysis_type)
        except Exception as e:
            self._logger.error(f"Error refreshing sequences display: {e}")

    def get_current_medical_image(self):
        """Get the currently loaded medical image."""
        return self._current_medical_image

    def retranslate_ui(self) -> None:
        """Re-apply translatable strings on language change."""
        if hasattr(self, "_load_models_button"):
            self._load_models_button.setText(self.tr("📁 Load AI Models Path"))
        if hasattr(self, "_run_button"):
            self._run_button.setText(self.tr("🚀 Run AI Analysis"))
        if hasattr(self, "_grp_analysis_type"):
            self._grp_analysis_type.setTitle(self.tr("AI Analysis Type"))
        # Retranslate radio buttons and their subtitle/description labels
        if hasattr(self, "_analysis_info_keys"):
            for at, title_key, subtitle_key, desc_key in self._analysis_info_keys:
                btn = self._analysis_buttons.get(at)
                if btn:
                    btn.setText(self.tr(title_key))
                sub_lbl = self._analysis_subtitle_labels.get(at)
                if sub_lbl:
                    sub_lbl.setText(self.tr(subtitle_key))
                desc_lbl = self._analysis_desc_labels.get(at)
                if desc_lbl:
                    desc_lbl.setText(self.tr(desc_key))
        if hasattr(self, "_grp_sequences"):
            self._grp_sequences.setTitle(self.tr("Required Image Sequences"))
        if hasattr(self, "_requirements_label"):
            self._requirements_label.setText(self.tr("Select an analysis type to see requirements."))
        if hasattr(self, "_add_sequence_btn"):
            self._add_sequence_btn.setText(self.tr("Add Sequence File..."))
        if hasattr(self, "_remove_sequence_btn"):
            self._remove_sequence_btn.setText(self.tr("Remove Selected"))
        if hasattr(self, "_grp_execution"):
            self._grp_execution.setTitle(self.tr("Analysis Execution"))
        if hasattr(self, "_apply_refinement_cb"):
            self._apply_refinement_cb.setText(self.tr("Apply post-processing refinement"))
        if hasattr(self, "_save_temp_files_cb"):
            self._save_temp_files_cb.setText(self.tr("Keep temporary files"))
        if hasattr(self, "_cancel_analysis_btn"):
            self._cancel_analysis_btn.setText(self.tr("Cancel"))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
        super().changeEvent(event)

    def set_patient_browser(self, patient_browser):
        """Set reference to Patient Browser for accessing loaded cases."""
        self._patient_browser = patient_browser
        self._patient_browser_service.set_patient_browser_reference(patient_browser)

    def _update_current_case_display(self):
        """Update the display to show information about the currently selected case."""
        if not self._current_medical_image:
            self._status_label.setText(self.tr("No case selected from Patient Studies"))
            self._clear_sequence_inputs()
            return

        case_info = (
            self.tr("Current case: %1")
            .replace("%1", self._current_medical_image.patient_id)
        )
        if hasattr(self._current_medical_image, "series_description"):
            case_info += f" - {self._current_medical_image.series_description}"

        self._status_label.setText(case_info)
        self._status_label.setStyleSheet(
            "color: #1565c0; font-weight: 500; padding: 4px;"
        )

        # Auto-populate sequences from current medical image
        self._auto_populate_sequences_from_current_image()

    def _show_case_confirmation_dialog(self, analysis_type):
        """Show confirmation dialog for the case to be analyzed."""
        if not self._current_medical_image:
            QMessageBox.warning(
                self,
                self.tr("No Case Selected"),
                self.tr("Please select and load a case from Patient Studies before running AI analysis."),
            )
            return False

        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout, QLabel

        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Confirm AI Analysis"))
        dialog.setModal(True)

        layout = QVBoxLayout(dialog)

        case_info = (
            f"<b>{self.tr('Patient ID:')}</b> {self._current_medical_image.patient_id}<br>"
            f"<b>{self.tr('Series:')}</b> {getattr(self._current_medical_image, 'series_description', 'N/A')}<br>"
            f"<b>{self.tr('Analysis Type:')}</b> {analysis_type.value.replace('_', ' ').title()}<br><br>"
            f"<b>{self.tr('Do you want to proceed with AI analysis for this case?')}</b>"
        )

        info_label = QLabel(case_info)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            dialog,
        )
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        return dialog.exec() == QDialog.DialogCode.Accepted

    def _clear_sequence_inputs(self):
        """Clear all sequence input displays."""
        if hasattr(self, "_sequence_inputs"):
            for seq_name, seq_info in self._sequence_inputs.items():
                seq_info["path_label"].setText("No file selected")
                seq_info["path_label"].setStyleSheet(
                    "color: #666; padding: 6px; border: 1px solid #ddd; border-radius: 4px; background: #fafafa;"
                )
                seq_info["selected_path"] = None

    def _auto_populate_sequences_from_current_image(self):
        """Auto-populate sequence inputs from current medical image."""
        if not self._current_medical_image:
            return

        if not hasattr(self, "_sequence_inputs") or not self._sequence_inputs:
            return

        # Use stored file path if available, otherwise create a placeholder
        if self._current_image_file_path:
            current_image_path = Path(self._current_image_file_path)
        else:
            current_image_path = Path(
                f"temp_{self._current_medical_image.series_instance_uid}.dcm"
            )

        for seq_name, seq_info in self._sequence_inputs.items():
            requirement = seq_info["requirement"]

            # the DICOM metadata to determine the actual sequence type
            if seq_name == "T2W" or len(self._sequence_inputs) == 1:
                # Auto-populate with current image
                seq_info["selected_path"] = current_image_path

                display_path = (
                    str(current_image_path.name)
                    if len(str(current_image_path)) > 50
                    else str(current_image_path)
                )
                seq_info["path_label"].setText(f"✓ {display_path}")
                seq_info["path_label"].setStyleSheet(
                    "color: #2d5016; padding: 6px; border: 1px solid #81c784; border-radius: 4px; background: #f1f8e9;"
                )

            else:
                # Future enhancement: search for related sequences in the same study
                seq_info["path_label"].setText("Required - Please select file")
                seq_info["path_label"].setStyleSheet(
                    "color: #b71c1c; padding: 6px; border: 1px solid #e57373; border-radius: 4px; background: #ffebee;"
                )
                seq_info["selected_path"] = None

    def _display_available_cases(self):
        """Display all available cases from Patient Studies."""
        for i in reversed(range(self._sequences_layout.count())):
            child = self._sequences_layout.itemAt(i).widget()
            if child:
                child.setParent(None)

        if not self._patient_browser:
            no_browser_label = QLabel("Patient Browser not available")
            no_browser_label.setStyleSheet(
                "color: #d32f2f; padding: 8px; font-style: italic;"
            )
            self._sequences_layout.addWidget(no_browser_label)
            return

        loaded_images = self._patient_browser_service.get_loaded_cases()

        if not loaded_images:
            no_cases_label = QLabel("No cases loaded in Patient Studies")
            no_cases_label.setStyleSheet(
                "color: #666666; padding: 8px; font-style: italic;"
            )
            self._sequences_layout.addWidget(no_cases_label)
            return

        for series_uid, medical_image in loaded_images.items():
            case_widget = self._create_case_display_widget(medical_image, series_uid)
            self._sequences_layout.addWidget(case_widget)

    def _create_case_display_widget(self, medical_image, series_uid):
        """Create a widget to display a case from Patient Studies."""
        from PyQt6.QtWidgets import QFrame, QRadioButton, QCheckBox

        frame = QFrame()
        frame.setFrameStyle(QFrame.Shape.StyledPanel)
        frame.setLineWidth(1)
        layout = QVBoxLayout(frame)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 6, 8, 6)

        # Case header
        header_layout = QHBoxLayout()

        # Selection radio button
        radio_button = QRadioButton()
        radio_button.setObjectName(f"case_radio_{series_uid}")

        # Case info
        case_info = f"Patient: {medical_image.patient_id}"
        if hasattr(medical_image, "series_description"):
            case_info += f" | Series: {medical_image.series_description}"
        case_info += f" | Modality: {medical_image.modality.value}"

        case_label = QLabel(case_info)
        case_label.setFont(QFont("", 9, QFont.Weight.DemiBold))

        header_layout.addWidget(radio_button)
        header_layout.addWidget(case_label, 1)
        layout.addLayout(header_layout)

        details_text = f"Series UID: {series_uid[:20]}..."
        if hasattr(medical_image, "acquisition_date"):
            details_text += (
                f" | Date: {medical_image.acquisition_date.strftime('%Y-%m-%d')}"
            )

        details_label = QLabel(details_text)
        details_label.setFont(QFont("", 8))
        details_label.setStyleSheet("color: #666666;")
        layout.addWidget(details_label)

        # Store reference for selection handling
        radio_button.toggled.connect(
            lambda checked, uid=series_uid: self._on_case_selected(uid, checked)
        )

        # Highlight current case if it matches
        if (
            self._current_medical_image
            and hasattr(self._current_medical_image, "series_instance_uid")
            and self._current_medical_image.series_instance_uid == series_uid
        ):
            radio_button.setChecked(True)
            frame.setStyleSheet(
                "QFrame { background-color: #e8f5e8; border: 2px solid #4caf50; }"
            )

        return frame

    def _on_case_selected(self, series_uid, checked):
        """Handle case selection from the list."""
        if not checked or not self._patient_browser:
            return

        loaded_images = self._patient_browser_service.get_loaded_cases()
        if series_uid in loaded_images:
            medical_image = loaded_images[series_uid]
            self.set_current_medical_image(medical_image)

            # Note: Do not update analysis status here - only from Input Sequences radio buttons

    def _cleanup_temp_files(self):
        """Clean up temporary files created for previous analyses (REFACTORED - delegated to service)."""
        # Clean up temporary files
        if hasattr(self, "_temp_files_created"):
            deleted_count = 0
            for temp_file in self._temp_files_created:
                try:
                    if Path(temp_file).exists():
                        Path(temp_file).unlink()
                        deleted_count += 1
                except Exception as e:
                    self._logger.warning(f"Could not delete temp file {temp_file}: {e}")
            self._temp_files_created.clear()

        self._logger.info(f"Cleaned up {deleted_count} temporary files")

    def _display_loaded_cases(self):
        """Display only T2W sequences from Patient Studies with radio buttons."""
        if not self._patient_browser:
            self._logger.warning(
                "Patient Browser not connected - cannot display loaded cases"
            )
            no_browser_label = QLabel("Patient Browser not available")
            no_browser_label.setStyleSheet(
                "color: #999; padding: 8px; font-style: italic;"
            )
            self._sequences_layout.addWidget(no_browser_label)
            return

        loaded_images = self._patient_browser_service.get_loaded_cases()
        self._logger.info(
            f"Retrieved {len(loaded_images)} loaded cases from Patient Browser"
        )

        if not loaded_images:
            self._logger.warning("No cases loaded in Patient Studies")
            no_cases_label = QLabel("No cases loaded in Patient Studies")
            no_cases_label.setStyleSheet(
                "color: #999; padding: 8px; font-style: italic;"
            )
            self._sequences_layout.addWidget(no_cases_label)
            return

        # Filter only T2W sequences
        t2w_images = self._filter_t2w_sequences(loaded_images)
        self._logger.info(
            f"Filtered to {len(t2w_images)} T2W sequences from {len(loaded_images)} total cases"
        )

        if not t2w_images:
            self._logger.warning("No T2W sequences found in loaded cases")
            no_t2w_label = QLabel(self.tr("No T2W sequences found in loaded cases"))
            no_t2w_label.setStyleSheet("color: #999; padding: 8px; font-style: italic;")
            self._sequences_layout.addWidget(no_t2w_label)
            return

        # Header
        header_label = QLabel(self.tr("Select T2W sequence for analysis:"))
        header_label.setFont(QFont("", 10, QFont.Weight.DemiBold))
        header_label.setStyleSheet("color: #222; margin-bottom: 8px;")
        self._sequences_layout.addWidget(header_label)

        # Radio button group for case selection
        from PyQt6.QtWidgets import QButtonGroup

        self._case_button_group = QButtonGroup()

        for i, (series_uid, medical_image) in enumerate(t2w_images.items()):
            case_widget = self._create_case_radio_widget(medical_image, series_uid)
            self._sequences_layout.addWidget(case_widget)

            # Auto-select current medical image if it matches
            if (
                self._current_medical_image
                and hasattr(self._current_medical_image, "series_instance_uid")
                and self._current_medical_image.series_instance_uid == series_uid
            ):
                radio_button = case_widget.findChild(QRadioButton)
                if radio_button:
                    radio_button.setChecked(True)

    def _filter_t2w_sequences(self, loaded_images):
        """Filter loaded images to show only T2W sequences (REFACTORED - delegated to service)."""
        # Delegate to SequenceDetectionService
        return self._sequence_detector.filter_t2w_sequences(loaded_images)

    def _create_case_radio_widget(self, medical_image, series_uid):
        """Create a radio button widget for case selection."""
        from PyQt6.QtWidgets import QFrame, QRadioButton

        frame = QFrame()
        frame.setFrameStyle(QFrame.Shape.StyledPanel)
        frame.setLineWidth(1)
        frame.setStyleSheet(
            "QFrame { border: 1px solid #ccc; border-radius: 4px; margin: 2px; background: #fefefe; }"
        )

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        # Radio button
        radio_button = QRadioButton()
        radio_button.setObjectName(f"case_radio_{series_uid}")
        self._case_button_group.addButton(radio_button)

        # Case information - emphasize T2W sequence
        case_info = f"Patient: {medical_image.patient_id} | T2W Sequence"
        if (
            hasattr(medical_image, "series_description")
            and medical_image.series_description
        ):
            case_info += f" | {medical_image.series_description}"

        case_label = QLabel(case_info)
        case_label.setFont(QFont("", 10))
        case_label.setStyleSheet("color: #111;")

        radio_button.toggled.connect(
            lambda checked, uid=series_uid: self._on_case_radio_selected(uid, checked)
        )

        layout.addWidget(radio_button)
        layout.addWidget(case_label, 1)

        return frame

    def _on_case_radio_selected(self, series_uid, checked):
        """Handle case radio button selection."""
        if not checked or not self._patient_browser:
            if not checked:
                self._case_selected_from_input_sequences = False
                self._update_analysis_status()
            return

        loaded_images = self._patient_browser_service.get_loaded_cases()
        if series_uid in loaded_images:
            medical_image = loaded_images[series_uid]
            self.set_current_medical_image(medical_image)

            # Mark that a case was selected from Input Sequences
            self._case_selected_from_input_sequences = True

            self._update_analysis_status()

            self._sync_viewer_with_selected_case(medical_image)

    def _sync_viewer_with_selected_case(self, medical_image):
        """Synchronize the main viewer with the selected case."""
        try:
            if self._patient_browser and medical_image:
                self._patient_browser.cached_image_selected.emit(medical_image)
            else:
                self._logger.debug(
                    "Cannot sync viewer: missing patient_browser or medical_image"
                )
        except Exception as e:
            self._logger.error(f"Error synchronizing viewer with selected case: {e}")

    def _add_multi_sequence_requirements(self):
        """Add additional sequence requirements for multi-sequence analysis."""
        if not self._current_medical_image:
            return

        separator = QLabel("Additional sequences required for csPCa Detection:")
        separator.setFont(QFont("", 9, QFont.Weight.DemiBold))
        separator.setStyleSheet("color: #333; margin-top: 16px; margin-bottom: 8px;")
        self._sequences_layout.addWidget(separator)

        info_widget = QFrame()
        info_widget.setFrameStyle(QFrame.Shape.StyledPanel)
        info_widget.setLineWidth(1)
        info_widget.setStyleSheet(
            "QFrame { border: 1px solid #2196f3; border-radius: 4px; background: #e3f2fd; margin: 2px; }"
        )

        info_layout = QHBoxLayout(info_widget)
        info_layout.setContentsMargins(10, 8, 10, 8)
        info_layout.setSpacing(10)

        info_icon = QLabel("ℹ")
        info_icon.setStyleSheet("color: #1976d2; font-weight: bold; font-size: 16px;")

        info_text = QLabel(
            "ADC and HBV sequences will be loaded automatically when available in Patient Studies"
        )
        info_text.setFont(QFont("", 10))
        info_text.setStyleSheet("color: #1565c0;")
        info_text.setWordWrap(True)

        info_layout.addWidget(info_icon)
        info_layout.addWidget(info_text)

        self._sequences_layout.addWidget(info_widget)

    def _create_detected_sequence_widget(self, seq_name, medical_image):
        """Create widget for automatically detected sequence."""
        frame = QFrame()
        frame.setFrameStyle(QFrame.Shape.StyledPanel)
        frame.setLineWidth(1)
        frame.setStyleSheet(
            "QFrame { border: 1px solid #4caf50; border-radius: 4px; background: #f8fff8; margin: 2px; }"
        )

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        status_label = QLabel("✓")
        status_label.setStyleSheet(
            "color: #2e7d32; font-weight: bold; font-size: 16px;"
        )

        # Sequence info
        info_text = f"{seq_name}: {medical_image.patient_id}"
        if hasattr(medical_image, "dicom_metadata") and medical_image.dicom_metadata:
            series_desc = medical_image.dicom_metadata.get("SeriesDescription", "")
            if series_desc:
                info_text += f" | {series_desc}"

        info_label = QLabel(info_text)
        info_label.setFont(QFont("", 10))
        info_label.setStyleSheet("color: #1b5e20;")

        layout.addWidget(status_label)
        layout.addWidget(info_label, 1)

        return frame

    def _set_warning_button_style(self):
        """Helper method to consolidate warning button styling."""
        self._run_button.setStyleSheet(
            """
            QPushButton {
                background-color: #fff3e0;
                color: #f57c00;
                border: 1px solid #ffb74d;
                border-radius: 6px;
                padding: 8px 16px;
            }
            QPushButton:hover {
                background-color: #ffe0b2;
            }
        """
        )

    def _set_models_not_loaded_button_style(self):
        """Style for when AI models are not loaded."""
        self._run_button.setStyleSheet(
            """
            QPushButton {
                background-color: #ffebee;
                color: #c62828;
                border: 2px solid #ef5350;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #ffcdd2;
                border-color: #d32f2f;
            }
        """
        )

    def _check_model_availability(self) -> bool:
        """Check if AI models are available for analysis."""
        try:
            if self._dynamic_config:
                status = self._dynamic_config.get_model_status()
                return status.get("available_count", 0) > 0

            # Fallback: usar el orchestrator existente for verificar modelos
            if hasattr(self._orchestrator, "_segmentation_service"):
                model_status = (
                    self._orchestrator._segmentation_service.get_system_health()
                )
                model_availability = model_status.get("model_availability", {})
                return any(model_availability.values())

            # Último fallback: asumir que no hay modelos disponibles
            return False

        except Exception as e:
            self._logger.error(f"Could not check model availability: {e}")
            return False

    def set_models_available(self, available: bool):
        """Enable/disable the entire panel based on model availability."""
        self._models_available = available

        model_dependent_controls = []

        if hasattr(self, "_run_button"):
            model_dependent_controls.append(self._run_button)
        if hasattr(self, "_show_all_btn"):
            model_dependent_controls.append(self._show_all_btn)
        if hasattr(self, "_hide_all_btn"):
            model_dependent_controls.append(self._hide_all_btn)
        if hasattr(self, "_save_masks_btn"):
            model_dependent_controls.append(self._save_masks_btn)

        if hasattr(self, "_analysis_buttons"):
            for button in self._analysis_buttons.values():
                button.setEnabled(available)
                if not available:
                    button.setStyleSheet(
                        """
                        QRadioButton {
                            color: #999;
                        }
                        QRadioButton::indicator {
                            background-color: #f0f0f0;
                            border: 1px solid #ccc;
                        }
                    """
                    )
                else:
                    button.setStyleSheet("")  # Reset to default styling

        self._update_analysis_status()

    def _check_initial_model_availability(self):
        """Check model availability during initialization."""
        try:
            available = self._check_model_availability()
            self.set_models_available(available)
            self._logger.info(f"Initial model availability check: {available}")
        except Exception as e:
            self._logger.error(f"Error during initial model availability check: {e}")
            self.set_models_available(False)

    def _on_model_config_changed(self, new_status: Dict[str, Any]):
        """Handle configuration changes from dynamic config service."""
        try:
            available_count = new_status.get("available_count", 0)
            models_available = available_count > 0

            self._logger.info(
                f"Model config changed: {available_count} models available"
            )
            self.set_models_available(models_available)

        except Exception as e:
            self._logger.error(f"Error handling model config change: {e}")
            self.set_models_available(False)

    def get_sections(self) -> dict:
        return {
            "analysis_type": "🔍 Analysis Type",
            "sequences": "📁 Input Sequences",
            "control": "▶️ Run Analysis",
            "results": "📊 Results & Overlays",
        }

    def set_section_visible(self, section_id: str, visible: bool) -> None:
        sections = getattr(self, "_sections", {})
        if section_id in sections:
            sections[section_id].setVisible(visible)

    def closeEvent(self, event):
        """Handle widget close event and cleanup resources."""
        try:
            if self._dynamic_config:
                self._dynamic_config.remove_config_listener(
                    self._on_model_config_changed
                )

            # Cancel any running analysis safely
            if self._worker_thread and self._worker_thread.isRunning():
                self._logger.info("Closing panel - cancelling running analysis...")

                # Disconnect signals first
                try:
                    self._worker_thread.analysis_completed.disconnect()
                    self._worker_thread.analysis_failed.disconnect()
                    self._worker_thread.progress_update.disconnect()
                    self._worker_thread.finished.disconnect()
                except TypeError:
                    pass

                # Request graceful interruption
                self._worker_thread.requestInterruption()

                # Wait for graceful shutdown
                if not self._worker_thread.wait(1000):
                    # Force termination if necessary
                    self._logger.warning("Forcing thread termination on close")
                    self._worker_thread.terminate()
                    self._worker_thread.wait(3000)

                # Clean up thread object
                self._worker_thread.deleteLater()
                self._worker_thread = None

            # Clean up temporary files
            self._cleanup_temp_files()

            self._logger.info("AI Analysis Panel closed and cleaned up")

        except Exception as e:
            self._logger.error(f"Error during AI Analysis Panel cleanup: {e}")

        super().closeEvent(event)
