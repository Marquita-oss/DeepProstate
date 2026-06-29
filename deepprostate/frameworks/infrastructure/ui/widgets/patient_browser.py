"""
infrastructure/ui/widgets/patient_browser.py

Patient Browser Panel - Clean architecture implementation with specialized services.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QGroupBox,
    QSplitter,
    QTextEdit,
    QProgressBar,
    QMessageBox,
    QMenu,
    QHeaderView,
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, pyqtSlot, QEvent
from PyQt6.QtGui import QAction, QIcon, QFont

from deepprostate.frameworks.infrastructure.storage.dicom_repository import (
    DICOMImageRepository,
)
from deepprostate.core.domain.services.patient_data_management_service import (
    PatientDataManagementService,
)
from deepprostate.core.domain.services.medical_image_cache_service import (
    MedicalImageCacheService,
)
from deepprostate.core.domain.services.patient_search_service import (
    PatientSearchService,
    SearchCriteria,
)
from deepprostate.frameworks.infrastructure.ui.services.batch_operation_service import (
    BatchOperationService,
)
from deepprostate.core.domain.services.sequence_analysis_service import (
    SequenceAnalysisService,
)


class PatientTreeWidget(QTreeWidget):
    """Specialized tree widget for patient navigation."""

    patient_selected = pyqtSignal(str)  # patient_id
    study_selected = pyqtSignal(str)  # study_uid
    series_selected = pyqtSignal(str)  # series_uid
    batch_series_load_requested = pyqtSignal(
        list
    )  # List of series_uids for batch loading

    def __init__(self):
        super().__init__()
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._setup_tree()
        self._current_data = {}

    def _setup_tree(self):
        """Configures the tree widget."""
        self._retranslate_headers()
        self.setAlternatingRowColors(True)
        self.setExpandsOnDoubleClick(True)

        # Configure selection
        self.itemSelectionChanged.connect(self._on_selection_changed)
        self.itemDoubleClicked.connect(self._on_item_double_clicked)

        # Context menu
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

        # Configure columns
        header = self.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

    def _retranslate_headers(self):
        self.setHeaderLabels([
            self.tr("Name"),
            self.tr("Date"),
            self.tr("Modality/Sequence"),
            self.tr("Description"),
        ])

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate_headers()
        super().changeEvent(event)

    def populate_tree(self, patient_data: Dict[str, Any]):
        """Populates the tree with patient data."""
        self._current_data = patient_data

        # Preserve the currently selected series_uid so we can re-select it
        # after clearing and rebuilding (clear() resets selection, which makes
        # the user think the click did nothing even though the image loaded).
        selected_series_uid = None
        current = self.currentItem()
        if current:
            item_data = current.data(0, Qt.ItemDataRole.UserRole)
            if item_data and item_data.get("type") == "series":
                selected_series_uid = item_data.get("series_uid")

        self.clear()

        patients = patient_data.get("patients", {})

        for patient_id, patient_info in patients.items():
            self._add_patient_to_tree(patient_id, patient_info)

        # Expand all nodes by default
        self.expandAll()

        # Restore selection if we had one
        if selected_series_uid:
            self._reselect_series(selected_series_uid)

    def _reselect_series(self, series_uid: str) -> None:
        """Re-select the series item with the given UID after a tree rebuild."""
        iterator = QTreeWidgetItemIterator(self)
        while iterator.value():
            item = iterator.value()
            item_data = item.data(0, Qt.ItemDataRole.UserRole)
            if (
                item_data
                and item_data.get("type") == "series"
                and item_data.get("series_uid") == series_uid
            ):
                self.setCurrentItem(item)
                return
            iterator += 1

    def _add_patient_to_tree(self, patient_id: str, patient_info: Dict[str, Any]):
        """Adds a patient to the tree."""
        patient_item = QTreeWidgetItem(self)

        # Patient data
        patient_name = patient_info.get("patient_name", "Unknown Patient")
        birth_date = patient_info.get("birth_date", "")
        sex = patient_info.get("sex", "")

        # Configure patient items
        patient_item.setText(0, f"👤 {patient_name} ({patient_id})")
        patient_item.setText(1, birth_date)
        patient_item.setText(2, sex)
        patient_item.setText(3, f"{len(patient_info.get('studies', {}))} studies")

        # Metadata for identification
        patient_item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            {"type": "patient", "patient_id": patient_id, "data": patient_info},
        )

        # Add studies
        studies = patient_info.get("studies", {})
        for study_uid, study_info in studies.items():
            self._add_study_to_tree(patient_item, study_uid, study_info, patient_id)

    def _add_study_to_tree(
        self,
        parent_item: QTreeWidgetItem,
        study_uid: str,
        study_info: Dict[str, Any],
        patient_id: str,
    ):
        """Adds a study to the tree."""
        study_item = QTreeWidgetItem(parent_item)

        # Study data
        study_desc = study_info.get("study_description", "Unknown Study")
        study_date = study_info.get("study_date", "")
        study_time = study_info.get("study_time", "")
        modality = study_info.get("modality", "")

        # Format date and time
        datetime_str = study_date
        if study_time:
            datetime_str += f" {study_time[:5]}"

        # Configure study items
        study_item.setText(0, f"📁 {study_desc}")
        study_item.setText(1, datetime_str)
        study_item.setText(2, modality)
        study_item.setText(3, f"{len(study_info.get('series', {}))} series")

        # Metadata for identification
        study_item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            {
                "type": "study",
                "patient_id": patient_id,
                "study_uid": study_uid,
                "data": study_info,
            },
        )

        # Add series
        series = study_info.get("series", {})
        for series_uid, series_info in series.items():
            self._add_series_to_tree(
                study_item, series_uid, series_info, patient_id, study_uid
            )

    def _add_series_to_tree(
        self,
        parent_item: QTreeWidgetItem,
        series_uid: str,
        series_info: Dict[str, Any],
        patient_id: str,
        study_uid: str,
    ):
        """Adds a series to the tree."""
        series_item = QTreeWidgetItem(parent_item)

        # Series data
        series_desc = series_info.get("series_description", "Unknown Series")
        series_number = series_info.get("series_number", "")
        modality = series_info.get("modality", "")
        images_count = series_info.get("images_count", 0)
        slice_thickness = series_info.get("slice_thickness", "")

        # Format description
        display_desc = f"{series_desc}"
        if series_number:
            display_desc += f" #{series_number}"

        # Configure series items
        series_item.setText(0, display_desc)
        series_item.setText(1, f"{images_count} imgs")
        series_item.setText(2, modality)

        # Technical details
        details = []
        if slice_thickness:
            details.append(f"{slice_thickness}mm")
        if images_count:
            details.append(f"{images_count} images")

        series_item.setText(3, " | ".join(details))

        # Add mask information as child items
        masks_count = series_info.get("masks_count", 0)
        has_masks = series_info.get("has_masks", False)

        if has_masks and masks_count > 0:
            mask_item = QTreeWidgetItem(series_item)
            mask_item.setText(0, self.tr("%1 Associated Mask(s)").replace("%1", str(masks_count)))
            mask_item.setText(1, self.tr("Auto-detected"))
            mask_item.setText(2, self.tr("MASK"))

            # Store mask paths for potential loading
            associated_masks = series_info.get("associated_masks", [])
            mask_item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                {
                    "type": "mask_collection",
                    "mask_paths": associated_masks,
                    "parent_series_uid": series_uid,
                    "parent_patient_id": patient_id,
                    "parent_study_uid": study_uid,
                },
            )

        # Metadata for identification
        series_item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            {
                "type": "series",
                "patient_id": patient_id,
                "study_uid": study_uid,
                "series_uid": series_uid,
                "data": series_info,
            },
        )

    def _on_selection_changed(self):
        """Handles selection changes."""
        current_item = self.currentItem()
        if not current_item:
            return

        item_data = current_item.data(0, Qt.ItemDataRole.UserRole)
        if not item_data:
            return

        item_type = item_data.get("type")

        if item_type == "patient":
            self.patient_selected.emit(item_data.get("patient_id", ""))
        elif item_type == "study":
            self.study_selected.emit(item_data.get("study_uid", ""))
        # NOTE: series_selected is emitted only on double-click, not on single selection to avoid duplication

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        """Handles double click on items."""
        item_data = item.data(0, Qt.ItemDataRole.UserRole)
        if not item_data:
            return

        # Emit appropriate signal based on type
        item_type = item_data.get("type")
        if item_type == "series":
            series_uid = item_data.get("series_uid", "")
            self.series_selected.emit(series_uid)
        elif item_type == "study":
            # For studies, load the first available series or expand the study
            study_uid = item_data.get("study_uid", "")
            if study_uid:
                self._load_first_series_from_study(item, study_uid)
        elif item_type == "patient":
            # For patients, expand/collapse the node
            if item.isExpanded():
                item.setExpanded(False)
            else:
                item.setExpanded(True)

    def _load_first_series_from_study(
        self, study_item: QTreeWidgetItem, study_uid: str
    ):
        """Loads the first available series of a study."""
        try:
            # Search for the first child series
            for i in range(study_item.childCount()):
                child_item = study_item.child(i)
                child_data = child_item.data(0, Qt.ItemDataRole.UserRole)

                if child_data and child_data.get("type") == "series":
                    series_uid = child_data.get("series_uid", "")
                    if series_uid:
                        self._logger.debug(
                            f"Loading first series from study: {series_uid}"
                        )
                        self.series_selected.emit(series_uid)
                        return

            # If there are no direct series, expand the study to show series
            if not study_item.isExpanded():
                study_item.setExpanded(True)

        except Exception as e:
            self._logger.error(
                f"Error loading first series from study {study_uid}: {e}"
            )

    def _show_context_menu(self, position):
        """Shows context menu."""
        item = self.itemAt(position)
        if not item:
            return

        item_data = item.data(0, Qt.ItemDataRole.UserRole)
        if not item_data:
            return

        menu = QMenu(self)
        item_type = item_data.get("type")

        if item_type == "patient":
            menu.addAction(self.tr("ℹ️ Info available in Image Information panel")).setEnabled(False)
        elif item_type == "study":
            menu.addAction(self.tr("⚡ Load All Series"), lambda: self._load_all_series(item_data))
        elif item_type == "series":
            menu.addAction(self.tr("📁 Load Series"), lambda: self._load_series(item_data))

        if menu.actions():
            menu.exec(self.mapToGlobal(position))

    def _load_all_series(self, item_data):
        """
        Loads all series of a study - New valuable functionality.
        Reuses existing batch_series_load_requested signal.
        """
        try:
            if not item_data:
                self._logger.error("No item data provided for batch series loading")
                return

            study_data = item_data.get("data", {})
            series_dict = study_data.get("series", {})

            if not series_dict:
                self._logger.warning("No series found in study for batch loading")
                return

            # Extract series_uids from all series of the study
            series_uids = []
            for series_uid, series_info in series_dict.items():
                if series_uid and isinstance(series_uid, str):
                    series_uids.append(series_uid)

            if series_uids:
                self._logger.info(
                    f"Loading {len(series_uids)} series from study via context menu"
                )
                self.batch_series_load_requested.emit(series_uids)
            else:
                self._logger.warning("No valid series UIDs found for batch loading")

        except Exception as e:
            self._logger.error(f"Error in batch series loading: {e}")

    def _load_series(self, item_data):
        """
        Loads individual series - Reuses double-click logic.
        Maintains consistency between double-click and context menu.
        """
        try:
            if not item_data:
                self._logger.error("No item data provided for series loading")
                return

            series_uid = item_data.get("series_uid", "")
            if series_uid:
                self._logger.debug(f"Loading series via context menu: {series_uid}")
                self.series_selected.emit(series_uid)
            else:
                self._logger.warning(
                    "No series_uid found in item_data for context menu load"
                )

        except Exception as e:
            self._logger.error(f"Error in series loading: {e}")


class PatientBrowserPanel(QWidget):
    """
    Patient Browser Panel refactored with Clean Architecture principles.
    Maintains EXACT original visual appearance while delegating to specialized services.
    """

    # Signals for main window integration - EXACT same as original
    image_selected = pyqtSignal(str)  # series_uid (for file-based loading)
    file_reload_requested = pyqtSignal(str)  # file/folder path — reload from disk
    cached_image_selected = pyqtSignal(
        object
    )  # MedicalImage object (for cached reloading without patient browser updates)
    multi_modal_sequence_selected = pyqtSignal(
        str, str
    )  # study_analysis_path, modality_key (for multi-modal reloading)
    filename_based_sequence_selected = pyqtSignal(
        str, str
    )  # file_path, sequence_type (for filename-based studies)
    patient_changed = pyqtSignal(str)  # patient_id
    batch_series_load_requested = pyqtSignal(list)  # List of series_uids to load
    batch_studies_load_requested = pyqtSignal(list)  # List of study_uids to load

    def __init__(self, repository: DICOMImageRepository, parent=None):
        super().__init__(parent)
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Initialize specialized services (Clean Architecture)
        self._data_service = PatientDataManagementService(repository)
        self._cache_service = MedicalImageCacheService(
            max_cached_images=50, max_memory_mb=2048
        )
        self._search_service = PatientSearchService()
        self._batch_service = BatchOperationService(repository)
        self._sequence_service = SequenceAnalysisService()

        # UI Components - EXACT same names as original
        self.search_edit: Optional[QLineEdit] = None
        self.search_button: Optional[QPushButton] = None
        self.modality_filter: Optional[QComboBox] = None
        self.clear_filters_button: Optional[QPushButton] = None
        self.filter_status_label: Optional[QLabel] = None
        self.refresh_button: Optional[QPushButton] = None
        self.progress_bar: Optional[QProgressBar] = None
        self.progress_detail_label: Optional[QLabel] = None
        self.cache_status_label: Optional[QLabel] = None
        self.patient_tree: Optional[PatientTreeWidget] = None
        self.clear_button: Optional[QPushButton] = None

        # State management
        self.current_patient_data = {}
        self._current_search_criteria: Optional[SearchCriteria] = None

        # Session persistence: save/restore loaded cases across restarts.
        # Stored next to the DICOM repository so it survives app updates.
        self._session_file: Path = (
            Path(str(self._data_service.get_repository()._storage_path))
            / "patient_session.json"
        )

        # Setup UI and connections - EXACT same as original
        self._setup_ui()
        self._setup_connections()

        # Setup timers
        self._setup_timers()

        # Load initial data
        self._load_initial_data()

    def _setup_ui(self):
        """Configures the panel interface - EXACT same as original."""
        layout = QVBoxLayout(self)
        layout.setSpacing(5)

        # Search and filter group
        self._grp_search = QGroupBox(self.tr("Search & Filters "))
        layout.addWidget(self._grp_search)

        search_layout = QVBoxLayout(self._grp_search)

        # Search bar
        search_row = QHBoxLayout()
        search_layout.addLayout(search_row)

        self._lbl_search = QLabel(self.tr("Search:"))
        search_row.addWidget(self._lbl_search)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(self.tr("Patient name, ID, ..."))
        search_row.addWidget(self.search_edit)

        try:
            from deepprostate.frameworks.infrastructure.ui.components import MedicalButton
            self.search_button = MedicalButton(text="🔍", button_type="default", size="compact")
            self.search_button.setFixedWidth(40)
        except ImportError:
            self.search_button = QPushButton("🔍")
            self.search_button.setFixedWidth(40)

        search_row.addWidget(self.search_button)

        # Filters
        filter_row = QHBoxLayout()
        search_layout.addLayout(filter_row)

        self._lbl_modality = QLabel(self.tr("Modality:"))
        filter_row.addWidget(self._lbl_modality)
        self.modality_filter = QComboBox()
        self.modality_filter.addItems([self.tr("All"), "CT", "MRI", "US", "XR", "PT"])
        self.modality_filter.setToolTip(
            self.tr("Filter cases by imaging modality.\nNote: Single cases may contain multiple modalities/sequences\n(e.g., T1, T2, FLAIR, ADC for MRI studies)")
        )
        filter_row.addWidget(self.modality_filter)

        self.clear_filters_button = QPushButton(self.tr(" Clear"))
        self.clear_filters_button.setToolTip(self.tr("Clear all search and filter criteria"))
        self.clear_filters_button.setFixedWidth(80)
        filter_row.addWidget(self.clear_filters_button)

        self.filter_status_label = QLabel(self.tr(" All cases shown"))
        self.filter_status_label.setStyleSheet("color: #666; font-size: 10px; padding: 2px;")
        search_layout.addWidget(self.filter_status_label)

        self._help_text_label = QLabel(
            self.tr(" Cases may contain multiple modalities/sequences\n(e.g., MRI with T1, T2, FLAIR, ADC, DWI)")
        )
        self._help_text_label.setStyleSheet("color: #888; font-size: 9px; padding: 3px; font-style: italic;")
        self._help_text_label.setWordWrap(True)
        search_layout.addWidget(self._help_text_label)

        self.refresh_button = QPushButton(self.tr(" Refresh"))
        search_layout.addWidget(self.refresh_button)

        # Navigation tree
        self._grp_patients = QGroupBox(self.tr("Patient Studies"))
        layout.addWidget(self._grp_patients)

        tree_group = self._grp_patients

        tree_layout = QVBoxLayout(tree_group)

        # Enhanced progress feedback - EXACT same styling
        progress_container = QVBoxLayout()

        # Main progress bar with EXACT same styling
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet(
            """
            QProgressBar {
                border: 2px solid #555;
                border-radius: 5px;
                text-align: center;
                background-color: #2b2b2b;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 3px;
            }
        """
        )
        progress_container.addWidget(self.progress_bar)

        # Detailed progress label - EXACT same styling
        self.progress_detail_label = QLabel()
        self.progress_detail_label.setVisible(False)
        self.progress_detail_label.setStyleSheet(
            """
            QLabel {
                color: #bbb;
                font-size: 11px;
                padding: 2px 5px;
                background-color: rgba(45, 45, 45, 0.8);
                border-radius: 3px;
            }
        """
        )
        self.progress_detail_label.setWordWrap(True)
        progress_container.addWidget(self.progress_detail_label)

        # Cache status indicator - EXACT same styling
        self.cache_status_label = QLabel()
        self.cache_status_label.setStyleSheet(
            """
            QLabel {
                color: #888;
                font-size: 10px;
                padding: 2px 5px;
            }
        """
        )
        self._update_cache_status_display()
        progress_container.addWidget(self.cache_status_label)

        tree_layout.addLayout(progress_container)

        # Tree widget
        self.patient_tree = PatientTreeWidget()
        tree_layout.addWidget(self.patient_tree)

        # Action button - Only Clear All
        buttons_layout = QHBoxLayout()
        layout.addLayout(buttons_layout)

        # Button to clear cases
        self.clear_button = QPushButton(self.tr(" Clear All"))
        self.clear_button.setToolTip(self.tr("Clear all loaded cases"))
        buttons_layout.addWidget(self.clear_button)

    def _setup_connections(self):
        """Configures connections between widgets - EXACT same as original."""
        # Search connections
        self.search_button.clicked.connect(self._perform_search)
        self.search_edit.returnPressed.connect(self._perform_search)
        self.refresh_button.clicked.connect(self._refresh_view)

        # Filter connections
        self.modality_filter.currentTextChanged.connect(self._apply_filters)
        self.clear_filters_button.clicked.connect(self._clear_all_filters)

        # Tree connections
        self.patient_tree.patient_selected.connect(self._on_patient_selected)
        self.patient_tree.study_selected.connect(self._on_study_selected)
        # Connect series_selected to cache-first handler
        self.patient_tree.series_selected.connect(self._on_series_selected)
        self.patient_tree.batch_series_load_requested.connect(
            self._on_batch_series_load_requested
        )

        # Clear All button connection
        self.clear_button.clicked.connect(self._confirm_clear_all_cases)

        # Batch operation signals
        self._batch_service.operation_started.connect(self._on_batch_operation_started)
        self._batch_service.progress_updated.connect(self._on_batch_progress_updated)
        self._batch_service.operation_completed.connect(
            self._on_batch_operation_completed
        )
        self._batch_service.operation_failed.connect(self._on_batch_operation_failed)

    def _setup_timers(self):
        """Setup periodic update timers."""
        # Cache status update timer
        self._cache_status_timer = QTimer()
        self._cache_status_timer.timeout.connect(self._update_cache_status_display)
        self._cache_status_timer.start(10000)  # Update every 10 seconds

        # Memory cleanup timer
        self._cleanup_timer = QTimer()
        self._cleanup_timer.timeout.connect(self._periodic_memory_cleanup)
        self._cleanup_timer.start(60000)  # Cleanup every minute

    def _load_initial_data(self):
        """Restore patient studies from the session file saved on the last close."""
        try:
            if self._session_file.exists():
                with open(self._session_file, "r", encoding="utf-8") as f:
                    patient_data = json.load(f)
                # Basic sanity check
                if "patients" not in patient_data:
                    raise ValueError("Invalid session file format")
                self.current_patient_data = patient_data
                self.patient_tree.populate_tree(patient_data)
                count = len(patient_data.get("patients", {}))
                self._logger.info(
                    f"Patient Studies: restored {count} patient(s) from previous session"
                )
            else:
                empty_data = {"patients": {}}
                self.current_patient_data = empty_data
                self.patient_tree.populate_tree(empty_data)
                self._logger.info("Patient Studies: no previous session found")
        except Exception as e:
            self._logger.error(f"Error restoring patient session: {e}")
            empty_data = {"patients": {}}
            self.current_patient_data = empty_data
            self.patient_tree.populate_tree(empty_data)

    def retranslate_ui(self) -> None:
        """Re-apply translatable strings. Called automatically on QEvent::LanguageChange."""
        self._grp_search.setTitle(self.tr("Search & Filters "))
        self._lbl_search.setText(self.tr("Search:"))
        self.search_edit.setPlaceholderText(self.tr("Patient name, ID, ..."))
        self._lbl_modality.setText(self.tr("Modality:"))
        self.modality_filter.setItemText(0, self.tr("All"))
        self.modality_filter.setToolTip(
            self.tr("Filter cases by imaging modality.\nNote: Single cases may contain multiple modalities/sequences\n(e.g., T1, T2, FLAIR, ADC for MRI studies)")
        )
        self.clear_filters_button.setText(self.tr(" Clear"))
        self.clear_filters_button.setToolTip(self.tr("Clear all search and filter criteria"))
        self.filter_status_label.setText(self.tr(" All cases shown"))
        self._help_text_label.setText(
            self.tr(" Cases may contain multiple modalities/sequences\n(e.g., MRI with T1, T2, FLAIR, ADC, DWI)")
        )
        self.refresh_button.setText(self.tr(" Refresh"))
        self._grp_patients.setTitle(self.tr("Patient Studies"))
        self.clear_button.setText(self.tr(" Clear All"))
        self.clear_button.setToolTip(self.tr("Clear all loaded cases"))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
        super().changeEvent(event)

    def save_session(self) -> None:
        """Persist current_patient_data to disk so it survives an app restart."""
        try:
            if not self.current_patient_data.get("patients"):
                return  # nothing loaded — don't overwrite a valid previous session
            self._session_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._session_file, "w", encoding="utf-8") as f:
                json.dump(self.current_patient_data, f, indent=2, ensure_ascii=False)
            count = len(self.current_patient_data.get("patients", {}))
            self._logger.info(f"Patient session saved ({count} patient(s))")
        except Exception as e:
            self._logger.error(f"Error saving patient session: {e}")

    # Delegate all business logic to services while maintaining exact UI behavior
    @pyqtSlot()
    def _perform_search(self):
        """Perform search using PatientSearchService - maintains exact original behavior."""
        try:
            search_text = self.search_edit.text().strip()
            modality = self.modality_filter.currentText()

            # Create search criteria using service
            criteria = self._search_service.create_search_criteria(
                free_text=search_text if search_text else None,
                modality=modality if modality != "All" else None,
                case_insensitive=True,
            )

            # Apply search filters using service
            filtered_data, filter_result = self._search_service.apply_search_filters(
                self.current_patient_data, criteria
            )

            # Update tree with filtered data
            self.patient_tree.populate_tree(filtered_data)

            # Update filter status - exact same format as original
            if filter_result.filter_applied:
                self.filter_status_label.setText(
                    self.tr(" Showing %1 of %2 patients")
                    .replace("%1", str(filter_result.filtered_patients))
                    .replace("%2", str(filter_result.total_patients))
                )
            else:
                self.filter_status_label.setText(self.tr(" All cases shown"))

            self._current_search_criteria = criteria

        except Exception as e:
            self._logger.error(f"Search error: {e}")
            self.filter_status_label.setText(f" Search error: {e}")

    @pyqtSlot()
    def _apply_filters(self):
        """Apply filters - delegates to service."""
        if self._current_search_criteria:
            self._perform_search()

    @pyqtSlot()
    def _clear_all_filters(self):
        """Clear all filters - exact same behavior as original."""
        self.search_edit.clear()
        self.modality_filter.setCurrentIndex(0)   # index 0 is always "All/Todos"
        self._current_search_criteria = None

        self.patient_tree.populate_tree(self.current_patient_data)
        self.filter_status_label.setText(self.tr(" All cases shown"))

    @pyqtSlot()
    def _refresh_view(self):
        """Refresh view - delegates to data service."""
        try:
            # Use data service to refresh
            self._show_loading("Refreshing patient data...")

            # Reload data
            patient_data = self._data_service.get_current_patient_data()
            self.current_patient_data = patient_data

            # Update tree
            self.patient_tree.populate_tree(patient_data)
            self._update_modality_filter()

            self._hide_loading()

        except Exception as e:
            self._logger.error(f"Refresh error: {e}")
            self._hide_loading()

    def _show_loading(self, message: str, detailed_message: str = None):
        """Show loading - exact same as original."""
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate

        if detailed_message:
            self.progress_detail_label.setText(detailed_message)
            self.progress_detail_label.setVisible(True)
        else:
            self.progress_detail_label.setVisible(False)

    def _hide_loading(self):
        """Hiof loading - exact same as original."""
        self.progress_bar.setVisible(False)
        self.progress_detail_label.setVisible(False)
        self.progress_bar.setRange(0, 100)

    def _update_cache_status_display(self):
        """Update cache status - delegates to cache service."""
        stats = self._cache_service.get_cache_statistics()
        self.cache_status_label.setText(
            f"Cache: {stats['cached_images_count']}/{stats['max_cached_images']} | "
            f"{stats['total_memory_mb']:.0f}MB ({stats['memory_usage_percent']:.0f}%)"
        )

    def _periodic_memory_cleanup(self):
        """Perform periodic memory cleanup using cache service."""
        if self._cache_service.should_cleanup_memory():
            cleaned = self._cache_service.cleanup_old_images(max_age_minutes=30)
            if cleaned > 0:
                self._logger.info(f"Cleaned up {cleaned} old cached images")

    def _update_modality_filter(self):
        """Update modality filter - delegates to search service."""
        modalities = self._search_service.get_available_modalities(
            self.current_patient_data
        )

        current_text = self.modality_filter.currentText()
        self.modality_filter.clear()
        self.modality_filter.addItem(self.tr("All"))

        for modality in sorted(modalities):
            self.modality_filter.addItem(modality)

        # Restore previous selection
        index = self.modality_filter.findText(current_text)
        if index >= 0:
            self.modality_filter.setCurrentIndex(index)

    # Signal handlers - exact same behavior as original
    @pyqtSlot(str)
    def _on_patient_selected(self, patient_id: str):
        """Handle patient selection."""
        self.patient_changed.emit(patient_id)
        self._update_button_states(True, "patient")

    @pyqtSlot(str)
    def _on_study_selected(self, study_uid: str):
        """Handle study selection."""
        self._update_button_states(True, "study")

    def _on_batch_series_load_requested(self, series_uids: list):
        """
        Handle batch series loading request from tree widget.
        Forward to main window via existing signal.
        """
        if series_uids:
            self._logger.info(
                f"Forwarding batch load request for {len(series_uids)} series to main window"
            )
            self.batch_series_load_requested.emit(series_uids)
        else:
            self._logger.warning("Empty series list received for batch loading")

    def _update_button_states(self, enabled: bool, item_type: str):
        """Update button states based on selection. Clear All button always enabled."""
        # Clear All button always stays enabled - no state change needed
        pass

    @pyqtSlot()
    def _confirm_clear_all_cases(self):
        """Confirm and clear all cases."""
        reply = QMessageBox.question(
            self,
            self.tr("Clear All Cases"),
            self.tr("Are you sure you want to clear all loaded cases?\nThis will free memory but you'll need to reload cases."),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            self._clear_all_cases()

    def _clear_all_cases(self):
        """Clear all cases - delegates to services."""
        # Clear data using data service
        self._data_service.clear_patient_data()

        # Clear cache using cache service
        cleared_count = self._cache_service.clear_cache()

        # Update UI
        empty_data = {"patients": {}}
        self.current_patient_data = empty_data
        self.patient_tree.populate_tree(empty_data)

        self.filter_status_label.setText(
            f" Cleared all cases (freed {cleared_count} cached images)"
        )
        self._update_button_states(False, "")

    # Batch operation handlers
    @pyqtSlot(str, str)
    def _on_batch_operation_started(self, operation_id: str, description: str):
        """Handle batch operation started."""
        self._show_loading("Batch loading...", description)

    @pyqtSlot(str, int, str)
    def _on_batch_progress_updated(
        self, operation_id: str, progress: int, message: str
    ):
        """Handle batch progress update."""
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(progress)
        self.progress_detail_label.setText(message)
        self.progress_detail_label.setVisible(True)

    @pyqtSlot(str, dict)
    def _on_batch_operation_completed(self, operation_id: str, results: Dict[str, Any]):
        """Handle batch operation completion."""
        self._hide_loading()

        loaded_count = len(results.get("loaded_series", [])) + len(
            results.get("loaded_studies", [])
        )
        failed_count = len(results.get("failed_series", [])) + len(
            results.get("failed_studies", [])
        )

        self.filter_status_label.setText(
            f" Batch complete: {loaded_count} loaded, {failed_count} failed"
        )

    @pyqtSlot(str, str)
    def _on_batch_operation_failed(self, operation_id: str, error_message: str):
        """Handle batch operation failure."""
        self._hide_loading()
        self.filter_status_label.setText(f" Batch failed: {error_message}")

    # Public interface methods - exact same as original for compatibility
    def get_loaded_cases_summary(self) -> Dict[str, int]:
        """Get summary of loaded cases."""
        return self._data_service.get_data_statistics()

    def refresh_data(self):
        """Refresh patient data."""
        self._refresh_view()

    def get_cached_medical_image(self, series_uid: str):
        """Get cached medical image."""
        return self._cache_service.get_cached_image(series_uid)

    def add_medical_image_to_cache(self, series_uid: str, medical_image) -> None:
        """Add medical image to cache."""
        try:
            success = self._cache_service.cache_image(series_uid, medical_image)
            if success:
                self._logger.debug(f"Cached image for series_uid: {series_uid}")
            else:
                self._logger.error(
                    f"Failed to cache image for series_uid: {series_uid}"
                )
        except Exception as e:
            self._logger.error(f"Error caching image for series_uid {series_uid}: {e}")

    @pyqtSlot(str)
    def _on_series_selected(self, series_uid: str):
        """Handle series selection with cache-first logic."""
        self._logger.debug(f"Series selected with cache-first logic: {series_uid}")

        cached_image = self._cache_service.get_cached_image(series_uid)
        if cached_image:
            self._logger.debug(f"Found cached image for series: {series_uid}")
            self.cached_image_selected.emit(cached_image)
        else:
            file_path = self._find_source_file_path(series_uid)
            if file_path:
                self._logger.debug(
                    f"Reloading series {series_uid} from stored path: {file_path}"
                )
                self.file_reload_requested.emit(file_path)
            else:
                self._logger.debug(
                    f"Image not cached and no stored path, trying series_uid load: {series_uid}"
                )
                self.image_selected.emit(series_uid)

    def _find_source_file_path(self, series_uid: str) -> str:
        """Return the source_file_path stored in current_patient_data for this series_uid."""
        patients = self.current_patient_data.get("patients", {})
        for patient_info in patients.values():
            for study_info in patient_info.get("studies", {}).values():
                series_data = study_info.get("series", {}).get(series_uid)
                if series_data:
                    return series_data.get("source_file_path", "")
        return ""

    def shutdown(self):
        """Shutdown the panel and cleanup resources."""
        if hasattr(self, "_cache_status_timer"):
            self._cache_status_timer.stop()
        if hasattr(self, "_cleanup_timer"):
            self._cleanup_timer.stop()
        self._batch_service.shutdown()
        self._logger.debug("Patient browser panel shut down")
