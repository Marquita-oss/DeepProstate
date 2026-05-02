"""
infrastructure/ui/widgets/components/result_visualizer.py

Handles the visualization of AI analysis results, including summary text,
results tree/list, overlay controls, and export functionality.
Extracted from AIAnalysisPanel.
"""

import logging
from typing import Optional, List, Dict, Any
from pathlib import Path

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QPushButton,
    QLabel,
    QSlider,
    QComboBox,
    QFileDialog,
    QMessageBox,
    QFrame,
    QCheckBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont

from deepprostate.core.domain.entities.ai_analysis import AIAnalysisResult
from deepprostate.core.domain.services.ai_analysis_export_service import (
    AIAnalysisExportService,
)


class ResultVisualizer(QObject):
    """
    Manages the display and interaction of AI analysis results.
    """

    overlay_visibility_changed = pyqtSignal(str, bool)
    overlay_opacity_changed = pyqtSignal(float)

    def __init__(self, export_service: AIAnalysisExportService, parent=None):
        super().__init__(parent)
        self._export_service = export_service
        self.logger = logging.getLogger(self.__class__.__name__)
        self._current_analysis_result: Optional[AIAnalysisResult] = None

        # UI Components
        self.widget = QWidget()
        self._setup_ui()

    def _setup_ui(self):
        """Create the results display and overlay controls."""
        layout = QVBoxLayout(self.widget)

        # Results Group
        results_group = QGroupBox("Analysis Results")
        results_layout = QVBoxLayout()

        self._summary_text = QTextEdit()
        self._summary_text.setReadOnly(True)
        self._summary_text.setMinimumHeight(100)
        self._summary_text.setMaximumHeight(150)
        self._summary_text.setPlainText("No analysis performed yet.")
        self._summary_text.setStyleSheet(
            """
            QTextEdit {
                background-color: #f5f5f5;
                border: 1px solid #ddd;
                border-radius: 4px;
                padding: 8px;
                font-size: 10pt;
            }
        """
        )
        results_layout.addWidget(self._summary_text)

        self._results_tree = QTreeWidget()
        self._results_tree.setHeaderLabels(
            ["Structure", "Confidence", "Volume (mm³)", "Visible"]
        )
        self._results_tree.setAlternatingRowColors(True)
        self._results_tree.setMinimumHeight(150)
        self._results_tree.setStyleSheet(
            """
            QTreeWidget {
                border: 1px solid #ddd;
                border-radius: 4px;
            }
            QTreeWidget::item {
                padding: 4px;
            }
        """
        )
        self._results_tree.itemChanged.connect(self._on_tree_item_changed)
        results_layout.addWidget(self._results_tree, 1)

        results_group.setLayout(results_layout)
        layout.addWidget(results_group)

        # Overlay Controls Group
        overlay_group = QGroupBox("Overlay Controls")
        overlay_layout = QVBoxLayout()

        # Global overlay controls
        global_controls_layout = QHBoxLayout()

        self._show_all_btn = QPushButton("Show All")
        self._show_all_btn.clicked.connect(lambda: self.toggle_all_overlays(True))
        self._show_all_btn.setEnabled(False)
        global_controls_layout.addWidget(self._show_all_btn)

        self._hide_all_btn = QPushButton("Hide All")
        self._hide_all_btn.clicked.connect(lambda: self.toggle_all_overlays(False))
        self._hide_all_btn.setEnabled(False)
        global_controls_layout.addWidget(self._hide_all_btn)

        global_controls_layout.addStretch()

        opacity_label = QLabel("Opacity:")
        global_controls_layout.addWidget(opacity_label)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(70)  # Default 70%
        self._opacity_slider.setMinimumWidth(120)
        self._opacity_slider.setEnabled(False)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        global_controls_layout.addWidget(self._opacity_slider)

        self._opacity_value_label = QLabel("70%")
        self._opacity_value_label.setMinimumWidth(40)
        self._opacity_value_label.setStyleSheet("color: #666; font-weight: bold;")
        global_controls_layout.addWidget(self._opacity_value_label)

        overlay_layout.addLayout(global_controls_layout)

        # Placeholder for dynamic overlay controls (if not using tree)
        self._overlay_controls_layout = QVBoxLayout()
        overlay_layout.addLayout(self._overlay_controls_layout)

        overlay_group.setLayout(overlay_layout)
        layout.addWidget(overlay_group)

        # Save Group
        save_group = QGroupBox("Save Analysis Results")
        save_layout = QHBoxLayout()

        save_layout.addWidget(QLabel("Format:"))

        self._save_format_combo = QComboBox()
        self._save_format_combo.addItems(
            [
                ".nii.gz (NIfTI Compressed)",
                ".dcm (DICOM Segmentation)",
                ".stl (3D Surface Mesh)",
                ".mha (MetaImage)",
            ]
        )
        save_layout.addWidget(self._save_format_combo)

        self._save_masks_btn = QPushButton("Save Masks...")
        self._save_masks_btn.clicked.connect(self._save_masks)
        self._save_masks_btn.setEnabled(False)
        save_layout.addWidget(self._save_masks_btn)

        save_layout.addStretch()
        save_group.setLayout(save_layout)
        layout.addWidget(save_group)

    def display_results(self, result: AIAnalysisResult):
        """Display analysis results."""
        self._current_analysis_result = result
        try:
            summary = result.get_analysis_summary()

            summary_text = f"<b>Analysis Complete!</b><br><br>"
            summary_text += (
                f"<b>Type:</b> {summary['analysis_type'].replace('_', ' ').title()}<br>"
            )
            summary_text += (
                f"<b>Structures Found:</b> {summary['segmentations_count']}<br>"
            )
            summary_text += (
                f"<b>Overall Confidence:</b> {summary['overall_confidence']}<br>"
            )
            summary_text += f"<b>Processing Time:</b> {summary['processing_time']}<br>"

            if summary["total_volume_mm3"] > 0:
                summary_text += (
                    f"<b>Total Volume:</b> {summary['total_volume_mm3']:.1f} mm³<br>"
                )

            if summary["structures_detected"]:
                summary_text += f"<br><b>Detected Structures:</b><br>"
                for structure in summary["structures_detected"]:
                    structure_name = structure.replace("_", " ").title()
                    summary_text += f"• {structure_name}<br>"

            import re

            plain_text = re.sub("<[^<]+?>", "", summary_text).replace("<br>", "\n")
            self._summary_text.setPlainText(plain_text)

            self._populate_results_tree(result)

            # Enable controls
            self._show_all_btn.setEnabled(True)
            self._hide_all_btn.setEnabled(True)
            self._opacity_slider.setEnabled(True)
            self._save_masks_btn.setEnabled(True)

        except Exception as e:
            self.logger.error(f"Error displaying analysis results: {e}")
            self._summary_text.setPlainText(f"Error displaying results: {str(e)}")

    def _populate_results_tree(self, result: AIAnalysisResult):
        """Populate the results tree widget."""
        try:
            self._results_tree.clear()

            for i, segmentation in enumerate(result.segmentations):
                item = QTreeWidgetItem(self._results_tree)

                # Structure name
                structure_name = segmentation.anatomical_region.value.replace(
                    "_", " "
                ).title()
                item.setText(0, structure_name)

                confidence = getattr(segmentation, "confidence_score", 0.0)
                item.setText(1, f"{confidence:.2f}")

                # Volume
                volume_text = "N/A"
                if i < len(result.overlay_data):
                    volume_mm3 = result.overlay_data[i].volume_mm3
                    if volume_mm3 > 0:
                        volume_text = f"{volume_mm3:.1f}"
                item.setText(2, volume_text)

                # Visibility checkbox
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(3, Qt.CheckState.Checked)

                # Store overlay ID
                overlay_id = f"ai_{result.analysis_type.value}_{segmentation.anatomical_region.value}"
                item.setData(0, Qt.ItemDataRole.UserRole, overlay_id)

        except Exception as e:
            self.logger.error(f"Error populating results tree: {e}")

    def _on_tree_item_changed(self, item, column: int):
        """Handle tree item changes (visibility checkbox)."""
        if column == 3:  # Visibility column
            try:
                overlay_id = item.data(0, Qt.ItemDataRole.UserRole)
                is_visible = item.checkState(3) == Qt.CheckState.Checked

                if overlay_id:
                    self.overlay_visibility_changed.emit(overlay_id, is_visible)
            except Exception as e:
                self.logger.error(f"Error handling tree overlay visibility change: {e}")

    def toggle_all_overlays(self, visible: bool):
        """Show or hide all overlays."""
        try:
            for i in range(self._results_tree.topLevelItemCount()):
                item = self._results_tree.topLevelItem(i)
                item.setCheckState(
                    3, Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked
                )
        except Exception as e:
            self.logger.error(f"Error toggling all overlays: {e}")

    def _on_opacity_changed(self, value: int):
        """Handle opacity slider value changes."""
        try:
            self._opacity_value_label.setText(f"{value}%")
            opacity = value / 100.0
            self.overlay_opacity_changed.emit(opacity)
        except Exception as e:
            self.logger.error(f"Error changing overlay opacity: {e}")

    def _save_masks(self):
        """Save generated masks to file."""
        if not self._current_analysis_result:
            return

        format_text = self._save_format_combo.currentText()
        if ".nii.gz" in format_text:
            extension = ".nii.gz"
        elif ".dcm" in format_text:
            extension = ".dcm"
        elif ".stl" in format_text:
            extension = ".stl"
        elif ".mha" in format_text:
            extension = ".mha"
        else:
            extension = ".nii.gz"

        file_dialog = QFileDialog(self.widget)
        file_dialog.setWindowTitle("Save AI Analysis Masks")
        file_dialog.setFileMode(QFileDialog.FileMode.Directory)
        file_dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)

        if file_dialog.exec() == QFileDialog.DialogCode.Accepted:
            save_dir = Path(file_dialog.selectedFiles()[0])

            format_map = {
                ".nii.gz": "nifti",
                ".dcm": "dicom_seg",
                ".stl": "stl",
                ".mha": "nifti",
            }
            export_format = format_map.get(extension, "nifti")

            try:
                exported_files = self._export_service.export_analysis_masks(
                    analysis_result=self._current_analysis_result,
                    format=export_format,
                    export_path=save_dir,
                )

                if exported_files:
                    QMessageBox.information(
                        self.widget,
                        "Masks Saved",
                        f"Successfully saved {len(exported_files)} mask file(s) to:\n{save_dir}\n\nFormat: {extension}",
                    )
                else:
                    QMessageBox.warning(
                        self.widget,
                        "Save Failed",
                        "Failed to save masks. Check the logs for details.",
                    )
            except Exception as e:
                self.logger.error(f"Error saving masks: {e}", exc_info=True)
                QMessageBox.critical(
                    self.widget,
                    "Save Error",
                    f"An error occurred while saving masks:\n{str(e)}",
                )

    def clear_results(self):
        """Clear current analysis results."""
        self._current_analysis_result = None
        self._results_tree.clear()
        self._summary_text.setPlainText("No analysis performed yet.")
        self._show_all_btn.setEnabled(False)
        self._hide_all_btn.setEnabled(False)
        self._opacity_slider.setEnabled(False)
        self._opacity_slider.setValue(70)
        self._save_masks_btn.setEnabled(False)
