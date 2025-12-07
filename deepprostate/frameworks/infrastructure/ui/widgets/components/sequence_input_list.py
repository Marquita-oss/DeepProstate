from typing import Dict, List, Optional
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QListWidget, QListWidgetItem, 
    QPushButton, QHBoxLayout, QFileDialog, QMessageBox
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QColor, QIcon

from deepprostate.core.domain.entities.ai_analysis import AISequenceRequirement

class SequenceInputList(QWidget):
    """
    Widget for managing input sequences for AI analysis.
    """
    
    sequence_selected = pyqtSignal(str, Path)  # sequence_type, file_path
    sequence_cleared = pyqtSignal(str)         # sequence_type

    def __init__(self, parent=None):
        super().__init__(parent)
        self._requirements: List[AISequenceRequirement] = []
        self._selected_files: Dict[str, Path] = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self._list_widget = QListWidget()
        self._list_widget.setAlternatingRowColors(True)
        self._list_widget.setStyleSheet("""
            QListWidget {
                background-color: #1e1e1e;
                border: 1px solid #333;
                border-radius: 4px;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #2a2a2a;
            }
        """)
        layout.addWidget(self._list_widget)

    def update_requirements(self, requirements: List[AISequenceRequirement]):
        """Update the list based on analysis requirements."""
        self._requirements = requirements
        self._refresh_list()

    def _refresh_list(self):
        self._list_widget.clear()
        
        for req in self._requirements:
            item = QListWidgetItem(self._list_widget)
            widget = self._create_sequence_item_widget(req)
            item.setSizeHint(widget.sizeHint())
            self._list_widget.setItemWidget(item, widget)

    def _create_sequence_item_widget(self, req: AISequenceRequirement) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(4, 4, 4, 4)
        
        # Status indicator
        status_color = "#4CAF50" if req.sequence_name in self._selected_files else "#FF5252"
        if req.is_required is False and req.sequence_name not in self._selected_files:
            status_color = "#FFC107"  # Yellow for optional missing
            
        status_indicator = QLabel("●")
        status_indicator.setStyleSheet(f"color: {status_color}; font-size: 16px;")
        layout.addWidget(status_indicator)
        
        # Info
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        
        name_label = QLabel(f"{req.sequence_name}")
        name_label.setStyleSheet("font-weight: bold;")
        info_layout.addWidget(name_label)
        
        # Show selected file or "Missing"
        if req.sequence_name in self._selected_files:
            path = self._selected_files[req.sequence_name]
            file_label = QLabel(path.name)
            file_label.setStyleSheet("color: #AAA; font-size: 11px;")
        else:
            text = "Optional" if req.is_required is False else "Required"
            file_label = QLabel(text)
            file_label.setStyleSheet("color: #666; font-style: italic; font-size: 11px;")
            
        info_layout.addWidget(file_label)
        layout.addLayout(info_layout)
        
        layout.addStretch()
        
        # Actions
        if req.sequence_name in self._selected_files:
            clear_btn = QPushButton("✕")
            clear_btn.setFixedSize(24, 24)
            clear_btn.setToolTip("Clear selection")
            clear_btn.clicked.connect(lambda: self._clear_sequence(req.sequence_name))
            layout.addWidget(clear_btn)
        else:
            select_btn = QPushButton("Select File...")
            select_btn.setFixedSize(80, 24)
            select_btn.clicked.connect(lambda: self._select_file(req.sequence_name))
            layout.addWidget(select_btn)
            
        return widget

    def _select_file(self, sequence_type: str):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {sequence_type} Image",
            str(Path.home()),
            "Medical Images (*.nii.gz *.mha *.dcm);;All Files (*)"
        )
        
        if file_path:
            path = Path(file_path)
            self._selected_files[sequence_type] = path
            self.sequence_selected.emit(sequence_type, path)
            self._refresh_list()

    def _clear_sequence(self, sequence_type: str):
        if sequence_type in self._selected_files:
            del self._selected_files[sequence_type]
            self.sequence_cleared.emit(sequence_type)
            self._refresh_list()

    def set_sequence(self, sequence_type: str, path: Path):
        """Programmatically set a sequence (e.g. from drag & drop or auto-detection)."""
        self._selected_files[sequence_type] = path
        self._refresh_list()

    def get_selected_files(self) -> Dict[str, Path]:
        return self._selected_files.copy()
