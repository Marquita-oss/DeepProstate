from typing import Dict, Optional, List, Tuple
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QRadioButton,
    QLabel,
    QGroupBox,
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QFont

from deepprostate.core.domain.entities.ai_analysis import AIAnalysisType


class AnalysisTypeSelector(QWidget):
    """
    Widget for selecting the type of AI analysis to perform.
    """

    analysis_type_changed = pyqtSignal(object)  # AIAnalysisType

    def __init__(self, parent=None):
        super().__init__(parent)
        self._analysis_buttons: Dict[AIAnalysisType, QRadioButton] = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        analysis_types = [
            {
                "type": AIAnalysisType.PROSTATE_GLAND,
                "name": "Prostate Gland",
                "description": "Complete prostate segmentation",
                "accuracy": "DICE: 95%",
                "sequences": ["T2W"],
            },
            {
                "type": AIAnalysisType.ZONES_TZ_PZ,
                "name": "Prostate Zones",
                "description": "Transition & Peripheral zones",
                "accuracy": "DICE: 80%",
                "sequences": ["T2W"],
            },
            {
                "type": AIAnalysisType.CSPCA_DETECTION,
                "name": "csPCa Detection",
                "description": "Clinically significant cancer",
                "accuracy": "AUC: 0.85",
                "sequences": ["T2W", "ADC", "HBV"],
            },
        ]

        for info in analysis_types:
            container, btn = self._create_analysis_option(info)
            self._analysis_buttons[info["type"]] = btn
            layout.addWidget(container)

        # Select first by default
        if self._analysis_buttons:
            first_type = list(self._analysis_buttons.keys())[0]
            self._analysis_buttons[first_type].setChecked(True)

    def _create_analysis_option(self, info: Dict) -> Tuple[QWidget, QRadioButton]:
        """Create a rich radio button option using a container and label."""
        container = QWidget()
        container.setObjectName("option_container")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Radio button (indicator only)
        btn = QRadioButton()
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(btn)

        # Rich text label
        title = f"<b>{info['name']}</b>"
        desc = f"<span style='color: #888;'>{info['description']}</span>"
        meta = f"<span style='color: #666; font-size: 10px;'>{info['accuracy']} • Req: {', '.join(info['sequences'])}</span>"

        label = QLabel(f"{title}<br>{desc}<br>{meta}")
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )  # Let clicks pass to container
        layout.addWidget(label, 1)  # Stretch factor 1 to take available space

        # Container styling
        self._update_container_style(container, False)

        # Connect signals
        btn.toggled.connect(
            lambda checked: self._on_button_toggled(checked, info["type"])
        )
        btn.toggled.connect(
            lambda checked: self._update_container_style(container, checked)
        )

        # Make container clickable
        # We need to monkey-patch mousePressEvent or use an event filter
        # Simpler: just assign a custom mousePressEvent
        original_mouse_press = container.mousePressEvent

        def mouse_press(event):
            btn.setChecked(True)
            if original_mouse_press:
                original_mouse_press(event)

        container.mousePressEvent = mouse_press
        container.setCursor(Qt.CursorShape.PointingHandCursor)

        return container, btn

    def _update_container_style(self, container: QWidget, checked: bool):
        """Update container style based on selection."""
        if checked:
            border_color = "#4CAF50"
            bg_color = "#1e3a1e"
        else:
            border_color = "#333"
            bg_color = "#2a2a2a"

        container.setStyleSheet(
            f"""
            #option_container {{
                border: 1px solid {border_color};
                border-radius: 6px;
                background-color: {bg_color};
            }}
            #option_container:hover {{
                border-color: #555;
            }}
        """
        )

    def _on_button_toggled(self, checked: bool, analysis_type: AIAnalysisType):
        if checked:
            self.analysis_type_changed.emit(analysis_type)

    def get_selected_type(self) -> Optional[AIAnalysisType]:
        for type_, btn in self._analysis_buttons.items():
            if btn.isChecked():
                return type_
        return None

    def set_enabled_types(
        self, available_types: List[str]
    ):  # available_types are strings from config
        """Enable/disable options based on model availability."""
        # Map config strings to enum types
        mapping = {
            "prostate_whole": AIAnalysisType.PROSTATE_GLAND,
            "prostate_zones": AIAnalysisType.ZONES_TZ_PZ,
            "lesion_detection": AIAnalysisType.CSPCA_DETECTION,
        }

        available_enums = [mapping.get(t) for t in available_types if mapping.get(t)]

        for type_, btn in self._analysis_buttons.items():
            is_available = type_ in available_enums
            btn.setEnabled(is_available)

            container = btn.parent()
            if container and container.objectName() == "option_container":
                container.setEnabled(is_available)
                if not is_available:
                    container.setStyleSheet(
                        """
                        #option_container {
                            border: 1px solid #333;
                            border-radius: 6px;
                            background-color: #1a1a1a;
                            color: #555;
                        }
                    """
                    )
                else:
                    self._update_container_style(container, btn.isChecked())
