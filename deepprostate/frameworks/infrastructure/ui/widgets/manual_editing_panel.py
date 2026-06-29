"""
infrastructure/ui/widgets/manual_editing_panel.py

Orchestrator panel for manual medical image editing tools.
Coordinates modular tools maintaining clean architecture.

RESPONSIBILITY: Orchestration and coordination of specialized tools.
Does NOT implement tool logic, only coordinates them.
"""

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QFrame,
    QGroupBox,
    QPushButton,
    QButtonGroup,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QComboBox,
    QSlider,
    QGridLayout,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QColorDialog,
)
from PyQt6.QtGui import QColor, QBrush
from PyQt6.QtCore import Qt, pyqtSignal, QEvent
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
import logging
from typing import Optional, Dict, Any, List

# Import modular tools
from .tools import (
    DistanceMeasurementTool,
    AngleMeasurementTool,
    ROITool,
    BrushTool,
    EraserTool,
    FillTool,
)
from .shared import BaseTool


class ManualEditingPanel(QWidget):
    """
    Orchestrator panel for modularized manual editing tools.

    CLEAN ARCHITECTURE:
    - Coordinates specialized tools
    - Maintains separation between base image and segmentation tools
    - Provides unified interface without duplicating logic
    - Emits consolidated signals for communication with ImageViewer

    RESPONSIBILITIES:
    - Tool orchestration
    - UI and layout management
    - Signal consolidation
    - State coordination between tools
    """

    measurement_mode_changed = pyqtSignal(str)
    segmentation_tool_changed = pyqtSignal(str)
    brush_size_changed = pyqtSignal(int)
    clear_measurements_requested = pyqtSignal()
    clear_segmentations_requested = pyqtSignal()
    measurement_selected = pyqtSignal(dict)
    measurement_delete_requested = pyqtSignal(dict)
    active_segmentation_changed = pyqtSignal(str, str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.logger = logging.getLogger(__name__)

        self._measurement_tools: Dict[str, BaseTool] = {}
        self._segmentation_tools: Dict[str, BaseTool] = {}

        self._active_measurement_tool: Optional[str] = None
        self._active_segmentation_tool: Optional[str] = None
        self._active_segmentation_name: Optional[str] = None
        self._active_overlay_id: Optional[str] = None

        self._history_stack: List[Dict[str, Any]] = []
        self._history_index: int = -1
        self._max_history_size: int = 50
        self._original_segmentation_data: Optional[Dict[str, Any]] = None

        self._current_slice_info: Dict[str, Any] = {
            "plane": "axial",
            "index": 0,
            "total_slices": 1,
            "position_mm": 0.0,
        }

        self._selected_measurement_row = -1
        self._selected_measurement_data = None
        self._current_measurements_data = []

        # Internal measurement store keyed by slice (e.g. "axial_010")
        self._all_measurements: Dict[str, List[Dict]] = {}

        # Persisted tool settings — survive tool switches
        self._tool_sizes: Dict[str, int] = {"brush": 5, "eraser": 5, "fill": 5}
        self._brush_hardness_value: int = 100  # 0–100
        self._fill_tolerance_value: int = 10  # 0–100

        self._setup_tools()
        self._setup_ui()
        self._setup_connections()

    def _setup_tools(self) -> None:
        """Initialize all modular tools."""
        self._measurement_tools = {
            "distance": DistanceMeasurementTool(self),
            "angle": AngleMeasurementTool(self),
            "roi": ROITool(self),
        }

        self._segmentation_tools = {
            "brush": BrushTool(self),
            "eraser": EraserTool(self),
            "fill": FillTool(self),
        }

    def _setup_ui(self) -> None:
        """Configures the orchestrator interface with organized tabs."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        self._title_label = QLabel(self.tr("🛠️ Manual Editing Tools"))
        self._title_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title_label)

        layout.addWidget(self._create_separator())

        self._tab_widget = QTabWidget()
        self._tab_widget.setStyleSheet(
            """
            QTabWidget::pane {
                border: none;
            }
        """
        )

        measurement_tab = self._create_measurement_tab()
        self._tab_widget.addTab(measurement_tab, self.tr("📏 Measurements"))

        segmentation_tab = self._create_segmentation_tab()
        self._tab_widget.addTab(segmentation_tab, self.tr("🎨 Segmentation"))

        layout.addWidget(self._tab_widget)
        layout.addWidget(self._create_separator())

        actions_layout = self._create_global_actions()
        layout.addLayout(actions_layout)

        self._deactivate_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._deactivate_shortcut.activated.connect(self.deactivate_all_tools)
        self._deactivate_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )

    def _create_separator(self) -> QFrame:
        """Creates a separator line."""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        return separator

    def _create_slice_info_widget(self) -> QLabel:
        """Creates simple widget with current slice information."""
        self._measurements_slice_info_label = QLabel("Axial 0/1 (0.0mm)")
        self._measurements_slice_info_label.setFont(
            QFont("monospace", 10, QFont.Weight.Bold)
        )
        self._measurements_slice_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._measurements_slice_info_label.setStyleSheet(
            """
            QLabel {
                color: #2C3E50;
                background-color: #ECF0F1;
                padding: 8px;
                border-radius: 4px;
                border: 1px solid #BDC3C7;
                margin: 5px;
            }
        """
        )

        return self._measurements_slice_info_label

    def _create_unified_measurement_interface(self) -> QWidget:
        """Creates unified interface for measurement tool selection."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Tool selector with radio buttons
        tools_layout = QHBoxLayout()
        self._tool_button_group = QButtonGroup()

        self._distance_radio = QPushButton(self.tr("📏 Distance"))
        self._distance_radio.setCheckable(True)
        self._distance_radio.clicked.connect(lambda: self._on_tool_selected("distance"))
        self._tool_button_group.addButton(self._distance_radio, 0)
        tools_layout.addWidget(self._distance_radio)

        self._angle_radio = QPushButton(self.tr("📐 Angle"))
        self._angle_radio.setCheckable(True)
        self._angle_radio.clicked.connect(lambda: self._on_tool_selected("angle"))
        self._tool_button_group.addButton(self._angle_radio, 1)
        tools_layout.addWidget(self._angle_radio)

        self._roi_radio = QPushButton(self.tr("⬛ ROI"))
        self._roi_radio.setCheckable(True)
        self._roi_radio.clicked.connect(lambda: self._on_tool_selected("roi"))
        self._tool_button_group.addButton(self._roi_radio, 2)
        tools_layout.addWidget(self._roi_radio)

        layout.addLayout(tools_layout)

        self._dynamic_status_label = QLabel(self.tr("Select a measurement tool above"))
        self._dynamic_status_label.setStyleSheet(
            "color: #666; font-style: italic; padding: 8px; text-align: center;"
        )
        self._dynamic_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._dynamic_status_label)

        # Table controls row: filter toggle + export button
        table_controls = QHBoxLayout()

        self._show_all_slices_cb = QCheckBox(self.tr("Show all slices"))
        self._show_all_slices_cb.setChecked(False)
        self._show_all_slices_cb.setToolTip(
            "When checked, measurements from every slice are listed"
        )
        self._show_all_slices_cb.toggled.connect(self._on_slice_filter_changed)
        table_controls.addWidget(self._show_all_slices_cb)

        table_controls.addStretch()

        self._export_measurements_btn = QPushButton(self.tr("⬇ Export CSV"))
        export_btn = self._export_measurements_btn
        export_btn.setToolTip(self.tr("Export measurements to a CSV file"))
        export_btn.setFixedHeight(24)
        export_btn.clicked.connect(self._export_measurements_to_csv)
        table_controls.addWidget(export_btn)

        layout.addLayout(table_controls)

        # Measurements table
        self._measurements_table = QTableWidget()
        self._measurements_table.setColumnCount(4)
        self._measurements_table.setHorizontalHeaderLabels(
            ["Type", "Value", "Unit", "Slice"]
        )

        header = self._measurements_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        self._measurements_table.setAlternatingRowColors(True)
        self._measurements_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self._measurements_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._measurements_table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout.addWidget(self._measurements_table)

        return widget

    def _on_tool_selected(self, tool_name: str) -> None:
        """Handles unified tool selection."""
        for name, tool in self._measurement_tools.items():
            if name != tool_name and tool.is_active:
                tool.deactivate()

        selected_tool = self._measurement_tools.get(tool_name)
        if selected_tool:
            if not selected_tool.is_active:
                selected_tool.activate()

                instructions = {
                    "distance": self.tr("Click two points to measure distance"),
                    "angle":    self.tr("Click three points to measure angle"),
                    "roi":      self.tr("Draw a region of interest on the image"),
                }
                self._dynamic_status_label.setText(
                    instructions.get(tool_name, self.tr("Tool active"))
                )
                self._dynamic_status_label.setStyleSheet(
                    "color: #27AE60; font-weight: bold; padding: 8px; text-align: center;"
                )
            else:
                selected_tool.deactivate()
                self._dynamic_status_label.setText(self.tr("Select a measurement tool above"))
                self._dynamic_status_label.setStyleSheet(
                    "color: #666; font-style: italic; padding: 8px; text-align: center;"
                )

                button = {
                    "distance": self._distance_radio,
                    "angle": self._angle_radio,
                    "roi": self._roi_radio,
                }.get(tool_name)
                if button:
                    button.setChecked(False)

    def _create_measurement_tab(self) -> QWidget:
        """Creates the measurement tools tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Tab information
        info_label = QLabel("Tools for measuring on the base image")
        info_label.setStyleSheet("color: #666; font-style: italic; padding: 5px;")
        layout.addWidget(info_label)

        self._slice_info_widget = self._create_slice_info_widget()
        layout.addWidget(self._slice_info_widget)

        self._unified_tool_widget = self._create_unified_measurement_interface()
        layout.addWidget(self._unified_tool_widget)

        return widget

    def _create_segmentation_tab(self) -> QWidget:
        """Creates the unified segmentation tools tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(8)

        active_seg_group = self._create_active_segmentation_selector()
        layout.addWidget(active_seg_group)
        layout.addWidget(self._create_separator())

        tools_group = self._create_grouped_editing_tools()
        layout.addWidget(tools_group)
        layout.addWidget(self._create_separator())

        self._tool_settings_widget = self._create_contextual_tool_settings()
        layout.addWidget(self._tool_settings_widget)
        layout.addWidget(self._create_separator())

        actions_group = self._create_segmentation_actions()
        layout.addWidget(actions_group)
        layout.addWidget(self._create_separator())

        info_group = self._create_live_segmentation_info()
        layout.addWidget(info_group)

        layout.addStretch()
        return widget

    def _create_global_actions(self) -> QHBoxLayout:
        """Creates global action buttons."""
        layout = QHBoxLayout()

        # Button to intelligently deactivate tools
        self._deactivate_all_button = QPushButton(self.tr("⏹️ Deactivate All"))
        self._deactivate_all_button.setToolTip(
            self.tr("Smart deactivation:\n"
                    "• In Measurements tab: deactivates measurement tools\n"
                    "• In Segmentation tab: deactivates segmentation tools + resets view\n"
                    "• If both types active: deactivates all tools\n"
                    "• Hotkey: Escape")
        )
        self._deactivate_all_button.clicked.connect(self.deactivate_all_tools)
        layout.addWidget(self._deactivate_all_button)

        layout.addStretch()

        self._clear_all_button = QPushButton(self.tr("🗑️ Clear All"))
        self._clear_all_button.setToolTip(
            self.tr("⚠️ PERMANENTLY delete all data:\n"
                    "• All measurements (distances, angles, ROIs)\n"
                    "• All segmentation edits\n"
                    "• Requires confirmation - action cannot be undone")
        )
        self._clear_all_button.clicked.connect(self._clear_all)
        layout.addWidget(self._clear_all_button)

        return layout

    def _create_active_segmentation_selector(self) -> QWidget:
        """Creates the active segmentation selector."""
        self._grp_edit_target = QGroupBox(self.tr("✏️ Edit Target"))
        group = self._grp_edit_target
        outer = QVBoxLayout(group)

        # Top row: selector + visibility + color
        layout = QHBoxLayout()

        self._segmentation_selector = QComboBox()
        self._segmentation_selector.addItem(self.tr("No segmentation loaded"))
        self._segmentation_selector.setMinimumWidth(150)
        self._segmentation_selector.currentTextChanged.connect(
            self._on_segmentation_selection_changed
        )
        layout.addWidget(self._segmentation_selector)

        self._visibility_button = QPushButton("👁️")
        self._visibility_button.setCheckable(True)
        self._visibility_button.setChecked(False)
        self._visibility_button.setFixedSize(55, 25)
        self._visibility_button.setToolTip(self.tr("Toggle segmentation visibility"))
        self._visibility_button.clicked.connect(self._toggle_visibility)
        layout.addWidget(self._visibility_button)

        self._color_button = QPushButton("🎨")
        self._color_button.setFixedSize(55, 25)
        self._color_button.setToolTip(self.tr("Change segmentation color"))
        self._color_button.clicked.connect(self._change_color)
        layout.addWidget(self._color_button)

        outer.addLayout(layout)

        # Second row: New Annotation button
        self._new_annotation_btn = QPushButton(self.tr("➕ New Annotation"))
        new_btn = self._new_annotation_btn
        new_btn.setToolTip(
            self.tr("Create a new empty mask to draw on from scratch.\n"
                    "An image must be loaded first.")
        )
        new_btn.clicked.connect(self._create_new_annotation)
        outer.addWidget(new_btn)

        return group

    def _create_grouped_editing_tools(self) -> QWidget:
        """Creates grouped editing tools."""
        self._grp_editing_tools = QGroupBox(self.tr("🛠️ Editing Tools"))
        group = self._grp_editing_tools
        layout = QGridLayout(group)
        layout.setSpacing(8)

        self._brush_button = QPushButton(self.tr("🖌️ Brush"))
        self._brush_button.setCheckable(True)
        self._brush_button.clicked.connect(
            lambda: self._toggle_tool_activation("brush")
        )
        layout.addWidget(self._brush_button, 0, 0)

        self._eraser_button = QPushButton(self.tr("🧽 Eraser"))
        self._eraser_button.setCheckable(True)
        self._eraser_button.clicked.connect(
            lambda: self._toggle_tool_activation("eraser")
        )
        layout.addWidget(self._eraser_button, 0, 1)

        self._fill_button = QPushButton(self.tr("🪣 Fill"))
        self._fill_button.setCheckable(True)
        self._fill_button.clicked.connect(lambda: self._toggle_tool_activation("fill"))
        layout.addWidget(self._fill_button, 1, 0, 1, 2)

        return group

    def _create_contextual_tool_settings(self) -> QWidget:
        """Creates contextual settings based on active tool."""
        self._grp_tool_settings = QGroupBox(self.tr("⚙️ Tool Settings"))
        group = self._grp_tool_settings
        layout = QVBoxLayout(group)

        # Size configuration (common for brush and eraser)
        size_layout = QHBoxLayout()
        self._lbl_size = QLabel(self.tr("Size:"))
        size_layout.addWidget(self._lbl_size)

        self._size_slider = QSlider(Qt.Orientation.Horizontal)
        self._size_slider.setRange(1, 50)
        self._size_slider.setValue(5)
        self._size_slider.valueChanged.connect(self._on_tool_size_changed)
        size_layout.addWidget(self._size_slider)

        self._size_label = QLabel("5px")
        self._size_label.setMinimumWidth(35)
        size_layout.addWidget(self._size_label)
        layout.addLayout(size_layout)

        # Specific configuration (hardness, tolerance, etc.)
        self._specific_settings_widget = QWidget()
        self._specific_settings_layout = QVBoxLayout(self._specific_settings_widget)
        # layout.addWidget(self._specific_settings_widget)

        # Opacity + Contour — always visible, tool-independent
        sep = self._create_mini_separator()
        layout.addWidget(sep)

        opacity_row = QHBoxLayout()
        self._lbl_opacity = QLabel(self.tr("Opacity:"))
        opacity_row.addWidget(self._lbl_opacity)

        self._overlay_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._overlay_opacity_slider.setRange(0, 100)
        self._overlay_opacity_slider.setValue(60)
        self._overlay_opacity_slider.setToolTip(
            self.tr("Overlay transparency for the selected segmentation")
        )
        self._overlay_opacity_slider.valueChanged.connect(
            self._on_overlay_opacity_changed
        )
        opacity_row.addWidget(self._overlay_opacity_slider)

        self._opacity_value_label = QLabel("60%")
        self._opacity_value_label.setMinimumWidth(35)
        opacity_row.addWidget(self._opacity_value_label)

        self._contour_button = QPushButton(self.tr("◯ Contour"))
        self._contour_button.setCheckable(True)
        self._contour_button.setFixedHeight(24)
        self._contour_button.setToolTip(
            self.tr("Show only the outline of the segmentation.\n"
                    "Toggle off to restore the filled view.")
        )
        self._contour_button.toggled.connect(self._on_contour_toggled)
        opacity_row.addWidget(self._contour_button)

        layout.addLayout(opacity_row)

        # Initially empty, updates based on active tool
        self._update_contextual_settings("brush")

        return group

    def _create_segmentation_actions(self) -> QWidget:
        """Creates segmentation control actions."""
        self._grp_actions = QGroupBox(self.tr("🔄 Actions"))
        group = self._grp_actions
        group.setVisible(True)  # Force visible
        layout = QHBoxLayout(group)

        # History
        self._undo_button = QPushButton("↶")
        self._undo_button.setToolTip(self.tr("Undo last edit"))
        self._undo_button.setFixedSize(35, 25)
        self._undo_button.clicked.connect(self._undo_action)
        self._undo_button.setVisible(True)  # Force visible
        layout.addWidget(self._undo_button)

        self._redo_button = QPushButton("↷")
        self._redo_button.setToolTip(self.tr("Redo last edit"))
        self._redo_button.setFixedSize(35, 25)
        self._redo_button.clicked.connect(self._redo_action)
        self._redo_button.setVisible(True)  # Force visible
        layout.addWidget(self._redo_button)

        layout.addWidget(self._create_mini_separator())

        # Apply/Cancel changes
        self._apply_button = QPushButton(self.tr("✓ Apply"))
        self._apply_button.setStyleSheet("background-color: #4CAF50; color: white;")
        self._apply_button.clicked.connect(self._apply_changes)
        self._apply_button.setVisible(True)  # Force visible
        layout.addWidget(self._apply_button)

        self._cancel_button = QPushButton(self.tr("✗ Cancel"))
        self._cancel_button.setStyleSheet("background-color: #f44336; color: white;")
        self._cancel_button.clicked.connect(self._cancel_changes)
        self._cancel_button.setVisible(True)  # Force visible
        layout.addWidget(self._cancel_button)

        layout.addWidget(self._create_mini_separator())

        # Save
        self._save_segmentation_button = QPushButton(self.tr("💾 Save"))
        self._save_segmentation_button.setToolTip(self.tr("Save current segmentation to file"))
        self._save_segmentation_button.clicked.connect(self._save_segmentation_to_file)
        layout.addWidget(self._save_segmentation_button)

        return group

    def _create_live_segmentation_info(self) -> QWidget:
        """Creates real-time segmentation information."""
        self._grp_live_info = QGroupBox(self.tr("📊 Live Info"))
        group = self._grp_live_info
        layout = QVBoxLayout(group)

        # Main info
        self._slice_info_label = QLabel("Slice: 1/1 (Axial)")
        self._slice_info_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._slice_info_label)

        # Real-time metrics
        metrics_layout = QHBoxLayout()
        self._volume_label = QLabel("Vol: 0.0 cm³")
        self._voxels_label = QLabel("Voxels: 0")
        self._changes_label = QLabel("Modified")

        metrics_layout.addWidget(self._volume_label)
        metrics_layout.addWidget(self._voxels_label)
        metrics_layout.addStretch()
        metrics_layout.addWidget(self._changes_label)

        layout.addLayout(metrics_layout)

        return group

    def _create_mini_separator(self) -> QFrame:
        """Creates a mini vertical separator."""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        separator.setFixedWidth(1)
        return separator

    def _on_tool_size_changed(self, value: int) -> None:
        """Handles tool size change — persists per tool and propagates to the tool."""
        self._size_label.setText(f"{value}px")

        if self._active_segmentation_tool and self._active_segmentation_tool in (
            "brush",
            "eraser",
        ):
            self._tool_sizes[self._active_segmentation_tool] = value
            tool = self._segmentation_tools[self._active_segmentation_tool]
            if hasattr(tool, "set_brush_size"):
                tool.set_brush_size(value)

        self.brush_size_changed.emit(value)

    def _on_overlay_opacity_changed(self, value: int) -> None:
        """Set per-overlay opacity from the slider and refresh the canvas."""
        if hasattr(self, "_opacity_value_label"):
            self._opacity_value_label.setText(f"{value}%")
        overlay_id = self._get_active_overlay_id()
        if not overlay_id:
            return
        overlay_service = self._get_overlay_service()
        if overlay_service and hasattr(overlay_service, "set_overlay_opacity"):
            overlay_service.set_overlay_opacity(overlay_id, value / 100.0)
        viewer = getattr(self, "_image_viewer_ref", None)
        if viewer and hasattr(viewer, "_canvas_manager"):
            viewer._canvas_manager.refresh_visuals()

    def _on_contour_toggled(self, active: bool) -> None:
        """Switch the active overlay between filled and contour-only rendering."""
        overlay_id = self._get_active_overlay_id()
        if not overlay_id:
            return
        overlay_service = self._get_overlay_service()
        if overlay_service and hasattr(overlay_service, "set_contour_mode"):
            overlay_service.set_contour_mode(overlay_id, active)
        viewer = getattr(self, "_image_viewer_ref", None)
        if viewer and hasattr(viewer, "_canvas_manager"):
            viewer._canvas_manager.refresh_visuals()

    def _on_hardness_changed(self, value: int) -> None:
        """Kept for backward compatibility; hardness is no longer exposed in the UI."""
        self._brush_hardness_value = value
        brush = self._segmentation_tools.get("brush")
        if brush and hasattr(brush, "set_hardness"):
            brush.set_hardness(value)

    def _on_tolerance_changed(self, value: int) -> None:
        """Persist tolerance, update the UI fill tool and the actual painting tool."""
        self._fill_tolerance_value = value
        # Update the settings widget
        fill = self._segmentation_tools.get("fill")
        if fill and hasattr(fill, "set_tolerance"):
            fill.set_tolerance(value)
        # Propagate to the real SegmentationTool on the canvas
        if hasattr(self, "_image_viewer_ref") and self._image_viewer_ref:
            seg_tool = getattr(self._image_viewer_ref, "_tools", {}).get("segment")
            if seg_tool and hasattr(seg_tool, "set_fill_tolerance"):
                seg_tool.set_fill_tolerance(value)

    def _update_contextual_settings(self, tool_name: str) -> None:
        """Rebuild specific settings for the active tool and restore persisted values."""
        # Remove old widgets
        for i in reversed(range(self._specific_settings_layout.count())):
            child = self._specific_settings_layout.takeAt(i)
            if child.widget():
                child.widget().deleteLater()
            elif child.layout():
                # Clear nested layouts
                while child.layout().count():
                    sub = child.layout().takeAt(0)
                    if sub.widget():
                        sub.widget().deleteLater()

        # Restore persisted size for this tool
        saved_size = self._tool_sizes.get(tool_name, 5)
        self._size_slider.blockSignals(True)
        self._size_slider.setValue(saved_size)
        self._size_label.setText(f"{saved_size}px")
        self._size_slider.blockSignals(False)
        # Apply to the tool directly
        active_tool = self._segmentation_tools.get(tool_name)
        if active_tool and hasattr(active_tool, "set_brush_size"):
            active_tool.set_brush_size(saved_size)

        # Show/hide size row based on tool (fill doesn't use size)
        size_row_visible = tool_name in ("brush", "eraser")
        if hasattr(self, "_size_slider"):
            (
                self._size_slider.parent().setVisible(size_row_visible)
                if hasattr(self._size_slider, "parent")
                else None
            )

        if tool_name == "brush":
            pass  # brush-specific settings handled in Edit Target group

        elif tool_name == "fill":
            row = QHBoxLayout()
            row.addWidget(QLabel("Tolerance:"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(self._fill_tolerance_value)
            value_label = QLabel(str(self._fill_tolerance_value))
            value_label.setMinimumWidth(35)
            slider.valueChanged.connect(lambda v, lbl=value_label: lbl.setText(str(v)))
            slider.valueChanged.connect(self._on_tolerance_changed)
            row.addWidget(slider)
            row.addWidget(value_label)
            self._specific_settings_layout.addLayout(row)

    def _update_tool_buttons_state(self, active_tool: Optional[str]) -> None:
        """Updates the visual state of tool buttons."""
        if hasattr(self, "_brush_button"):
            self._brush_button.setChecked(False)
        if hasattr(self, "_eraser_button"):
            self._eraser_button.setChecked(False)
        if hasattr(self, "_fill_button"):
            self._fill_button.setChecked(False)

        if active_tool == "brush" and hasattr(self, "_brush_button"):
            self._brush_button.setChecked(True)
        elif active_tool == "eraser" and hasattr(self, "_eraser_button"):
            self._eraser_button.setChecked(True)
        elif active_tool == "fill" and hasattr(self, "_fill_button"):
            self._fill_button.setChecked(True)

    def _setup_connections(self) -> None:
        """Configures connections between tools and orchestrator signals."""
        for tool_name, tool in self._measurement_tools.items():
            tool.tool_activated.connect(
                lambda name=tool_name: self._on_measurement_tool_activated(name)
            )
            tool.tool_deactivated.connect(
                lambda name=tool_name: self._on_measurement_tool_deactivated(name)
            )
            tool.measurement_created.connect(self._on_measurement_created)

        for tool_name, tool in self._segmentation_tools.items():
            tool.tool_activated.connect(
                lambda name=tool_name: self._on_segmentation_tool_activated(name)
            )
            tool.tool_deactivated.connect(
                lambda name=tool_name: self._on_segmentation_tool_deactivated(name)
            )

            if hasattr(tool, "brush_size_changed"):
                tool.brush_size_changed.connect(self.brush_size_changed.emit)

        self._measurements_table.itemSelectionChanged.connect(
            self._on_table_selection_changed
        )
        self._measurements_table.keyPressEvent = self._on_table_key_press

    def _on_measurement_tool_activated(self, tool_name: str) -> None:
        """Handles measurement tool activation."""
        for name, tool in self._measurement_tools.items():
            if name != tool_name and tool.is_active:
                tool.deactivate()

        for tool in self._segmentation_tools.values():
            if tool.is_active:
                tool.deactivate()

        self._active_measurement_tool = tool_name
        self._active_segmentation_tool = None

        self.measurement_mode_changed.emit(tool_name)

    def _on_measurement_tool_deactivated(self, tool_name: str) -> None:
        """Handles measurement tool deactivation."""
        if self._active_measurement_tool == tool_name:
            self._active_measurement_tool = None
            self.measurement_mode_changed.emit("")

    @property
    def _current_slice_key(self) -> str:
        """Canonical key for the currently active slice."""
        return (
            f"{self._current_slice_info['plane']}_"
            f"{self._current_slice_info['index']:03d}"
        )

    def _on_measurement_created(self, measurement: Dict[str, Any]) -> None:
        """Store the measurement and refresh the table immediately."""
        slice_key = self._current_slice_key
        slice_info = self._current_slice_info.copy()
        slice_info["slice_key"] = slice_key
        measurement["slice_info"] = slice_info

        self._all_measurements.setdefault(slice_key, []).append(measurement)
        self._refresh_table_for_current_slice()

    def _on_segmentation_tool_activated(self, tool_name: str) -> None:
        """Handles segmentation tool activation."""
        for name, tool in self._segmentation_tools.items():
            if name != tool_name and tool.is_active:
                tool.deactivate()

        for tool in self._measurement_tools.values():
            if tool.is_active:
                tool.deactivate()

        self._active_segmentation_tool = tool_name
        self._active_measurement_tool = None

        self._update_tool_buttons_state(tool_name)
        self._update_contextual_settings(tool_name)

        self.segmentation_tool_changed.emit(tool_name)

    def _on_segmentation_tool_deactivated(self, tool_name: str) -> None:
        """Handles segmentation tool deactivation."""
        if self._active_segmentation_tool == tool_name:
            self._active_segmentation_tool = None

            # Update button UI
            self._update_tool_buttons_state(None)

            self.segmentation_tool_changed.emit("")

    def deactivate_all_tools(self) -> None:
        """
        Intelligently deactivates tools based on current context.
        """
        current_tab_index = self._tab_widget.currentIndex()
        current_tab_name = self._tab_widget.tabText(current_tab_index)

        active_measurement_tools = [
            name for name, tool in self._measurement_tools.items() if tool.is_active
        ]
        active_segmentation_tools = [
            name for name, tool in self._segmentation_tools.items() if tool.is_active
        ]

        deactivated_types = []

        if current_tab_name == "📏 Measurements":
            if active_measurement_tools:
                for tool in self._measurement_tools.values():
                    if tool.is_active:
                        tool.deactivate()
                self._active_measurement_tool = None
                deactivated_types.append("measurement")

        elif current_tab_name == "🎨 Segmentation":
            if active_segmentation_tools:
                for tool in self._segmentation_tools.values():
                    if tool.is_active:
                        tool.deactivate()
                self._active_segmentation_tool = None
                deactivated_types.append("segmentation")

                if hasattr(self, "_segmentation_selector"):
                    self._segmentation_selector.blockSignals(True)
                    self._segmentation_selector.setCurrentText("None")
                    self._segmentation_selector.blockSignals(False)
                    self._on_segmentation_selection_changed("None")

        if active_measurement_tools and active_segmentation_tools:
            for tool in self._measurement_tools.values():
                if tool.is_active:
                    tool.deactivate()
            for tool in self._segmentation_tools.values():
                if tool.is_active:
                    tool.deactivate()

            self._active_measurement_tool = None
            self._active_segmentation_tool = None

            if hasattr(self, "_segmentation_selector"):
                self._segmentation_selector.blockSignals(True)
                self._segmentation_selector.setCurrentText("None")
                self._segmentation_selector.blockSignals(False)
                self._on_segmentation_selection_changed("None")

            deactivated_types = ["measurement", "segmentation"]

        self._update_tool_buttons_state(None)

        if deactivated_types:
            types_str = " & ".join(deactivated_types)
            self.logger.debug(f"Deactivated tools: {types_str}")

    def _build_save_suggestion(self) -> str:
        """
        Build a suggested save path so the file is auto-detected by MaskDetectionService.

        Uses the pattern '{image_stem}_mask.nii.gz' in the same directory as the
        loaded image, which matches the naming patterns watched by find_associated_masks().
        Falls back to a generic name if the image path cannot be resolved.
        """
        from pathlib import Path

        viewer = getattr(self, "_image_viewer_ref", None)
        if viewer:
            current_image = getattr(viewer, "_current_image", None)
            if current_image:
                # Try to get file path from metadata
                meta = getattr(current_image, "_dicom_metadata", {}) or {}
                raw_path = meta.get("file_path") or meta.get("source_path")

                if not raw_path:
                    # Reconstruct from series_uid heuristic (e.g. series_abc_prostate_21)
                    series_uid = getattr(current_image, "series_instance_uid", "")
                    parts = series_uid.split("_")
                    if len(parts) >= 3:
                        raw_path = "_".join(parts[2:])  # best-effort stem

                if raw_path:
                    p = Path(raw_path)
                    stem = p.stem
                    if p.suffix.lower() == ".gz":
                        stem = Path(stem).stem  # strip .nii from .nii.gz
                    return str(p.parent / f"{stem}_mask.nii.gz")

        # Generic fallback
        selection = self.get_current_segmentation_selection() or "annotation"
        return f"{selection}_mask.nii.gz"

    def _extract_reference_affine(self):
        """
        Build a 4×4 NIfTI affine from the currently loaded image metadata.

        Priority:
        1. Read directly from the original NIfTI file via nibabel (most accurate).
        2. Reconstruct from SimpleITK metadata (spacing, origin, direction).
        3. Return None so the caller uses an identity affine as fallback.
        """
        import numpy as np

        viewer = getattr(self, "_image_viewer_ref", None)
        if not viewer:
            return None

        current_image = getattr(viewer, "_current_image", None)
        if not current_image:
            return None

        meta = getattr(current_image, "_dicom_metadata", {}) or {}

        # Strategy 1 — nibabel from original file path (cached on the image object)
        raw_path = meta.get("file_path") or meta.get("source_path")
        if raw_path:
            cached = meta.get("_cached_affine")
            if cached is not None:
                return cached
            try:
                import nibabel as nib
                from pathlib import Path

                p = Path(raw_path)
                if p.exists():
                    affine = nib.load(str(p)).affine
                    meta["_cached_affine"] = affine
                    return affine
            except Exception:
                pass

        # Strategy 2 — reconstruct from SimpleITK metadata
        try:
            spacing = np.array(meta.get("spacing", (1.0, 1.0, 1.0)), dtype=float)
            origin = np.array(meta.get("origin", (0.0, 0.0, 0.0)), dtype=float)
            direction_flat = meta.get("direction", None)

            if direction_flat is not None:
                direction = np.array(direction_flat, dtype=float).reshape(3, 3)
            else:
                direction = np.eye(3)

            affine = np.eye(4)
            affine[:3, :3] = direction * spacing  # scale each column by its spacing
            affine[:3, 3] = origin
            return affine
        except Exception:
            pass

        return None

    def _register_saved_mask_in_browser(self, saved_path: str) -> None:
        """
        Register a newly saved mask file in the Patient Browser without requiring
        the user to reload the image.

        Steps:
        1. Add saved_path to the current image's associated_masks metadata.
        2. Delegate to main_window._handle_automatic_mask_loading so the mask
           is loaded, added as an overlay, and appears in the patient tree.
        """
        try:
            viewer = getattr(self, "_image_viewer_ref", None)
            if not viewer:
                return

            current_image = getattr(viewer, "_current_image", None)
            if not current_image:
                return

            # 1. Inject the saved path into the image metadata so
            #    _handle_automatic_mask_loading picks it up.
            metadata = getattr(current_image, "_dicom_metadata", None)
            if metadata is None:
                current_image._dicom_metadata = {}
                metadata = current_image._dicom_metadata

            existing = metadata.get("associated_masks", [])
            if saved_path not in existing:
                existing.append(saved_path)
                metadata["associated_masks"] = existing
                metadata["has_associated_masks"] = True
                metadata["masks_count"] = len(existing)

            # 2. Ask the main window to load and register the mask.
            main_window = self.window()
            if main_window and hasattr(main_window, "_handle_automatic_mask_loading"):
                main_window._handle_automatic_mask_loading(current_image)

        except Exception as e:
            self.logger.error(f"Could not auto-register mask in browser: {e}")

    def _save_segmentation_to_file(self) -> None:
        """Saves current segmentation to a file."""
        try:
            active_overlay_id = self._get_active_overlay_id()
            if not active_overlay_id:
                QMessageBox.warning(
                    self,
                    "No Active Segmentation",
                    "Please select an active segmentation to save.",
                )
                return

            overlay_service = self._get_overlay_service()
            if not overlay_service:
                raise Exception("Cannot access overlay service")

            mask_data = overlay_service.get_overlay_mask_data(active_overlay_id)
            if mask_data is None:
                raise Exception(f"No mask data found for {active_overlay_id}")

            suggested_name = self._build_save_suggestion()

            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Segmentation Mask",
                suggested_name,
                "NIfTI files (*.nii *.nii.gz);;All files (*.*)",
            )

            if not file_path:
                return

            reference_affine = self._extract_reference_affine()
            success = overlay_service.save_segmentation_to_file(
                active_overlay_id, file_path, reference_affine=reference_affine
            )

            if success:
                self.logger.info(f"Successfully saved segmentation to: {file_path}")
                self._register_saved_mask_in_browser(file_path)
                QMessageBox.information(
                    self, "Success", f"Segmentation saved successfully to:\n{file_path}"
                )
            else:
                raise Exception("Failed to save segmentation")

        except Exception as e:
            self.logger.error(f"Error saving segmentation: {e}")
            QMessageBox.critical(
                self, self.tr("Save Error"),
                self.tr("Failed to save segmentation:\n%1").replace("%1", str(e))
            )

    def _clear_all(self) -> None:
        """Permanently deletes all measurements and segmentations with confirmation."""

        reply = QMessageBox.question(
            self,
            self.tr("Confirm Clear All"),
            self.tr("⚠️ This will permanently delete ALL measurements and segmentation edits.\n\n"
                    "This action cannot be undone.\n\n"
                    "Are you sure you want to continue?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.deactivate_all_tools()
            self.clear_measurements_requested.emit()
            self.clear_segmentations_requested.emit()

            QMessageBox.information(
                self,
                self.tr("Data Cleared"),
                self.tr("✅ All measurements and segmentation edits have been cleared."),
            )

    def get_active_measurement_tool(self) -> Optional[str]:
        """Gets the active measurement tool."""
        return self._active_measurement_tool

    def get_active_segmentation_tool(self) -> Optional[str]:
        """Gets the active segmentation tool."""
        return self._active_segmentation_tool

    def get_measurement_tool(self, tool_name: str) -> Optional[BaseTool]:
        """Gets a specific measurement tool."""
        return self._measurement_tools.get(tool_name)

    def get_segmentation_tool(self, tool_name: str) -> Optional[BaseTool]:
        """Gets a specific segmentation tool."""
        return self._segmentation_tools.get(tool_name)

    def update_available_segmentations(
        self, segmentations: List[Dict[str, Any]]
    ) -> None:
        """
        Updates available segmentations in the selector.

        Args:
            segmentations: List of dictionaries with segmentation info
                         Each dict must have: {'name', 'path', 'type', 'confidence'}
        """
        if not hasattr(self, "_segmentation_selector"):
            return

        # Clear current selector
        self._segmentation_selector.clear()

        if not segmentations:
            self._segmentation_selector.addItem(self.tr("No segmentation loaded"))
            return

        # Add available segmentations
        for seg in segmentations:
            name = seg.get("name", "Unknown")
            display_name = name

            # Save full data in the item
            self._segmentation_selector.addItem(display_name)
            self._segmentation_selector.setItemData(
                self._segmentation_selector.count() - 1, seg
            )

        # Select the first one by default
        if segmentations:
            self._segmentation_selector.setCurrentIndex(0)

    def get_current_segmentation(self) -> Optional[Dict[str, Any]]:
        """Gets the currently selected segmentation."""
        if not hasattr(self, "_segmentation_selector"):
            return None

        current_index = self._segmentation_selector.currentIndex()
        if current_index < 0:
            return None

        return self._segmentation_selector.itemData(current_index)

    def update_slice_info(
        self, plane: str, index: int, total_slices: int, position_mm: float = 0.0
    ) -> None:
        """Updates current slice information."""
        self._current_slice_info.update(
            {
                "plane": plane,
                "index": index,
                "total_slices": total_slices,
                "position_mm": position_mm,
            }
        )

        # Update display
        slice_text = f"{plane.title()} {index + 1}/{total_slices}"
        if position_mm != 0.0:
            slice_text += f" ({position_mm:.1f}mm)"

        # Update both labels if they exist
        if hasattr(self, "_measurements_slice_info_label"):
            self._measurements_slice_info_label.setText(slice_text)
        if hasattr(self, "_slice_info_label"):
            self._slice_info_label.setText(slice_text)

        self._refresh_table_for_current_slice()

    def update_measurements_for_slice(
        self, measurements_data: Dict[str, List[Dict]]
    ) -> None:
        """Merge externally provided measurements into the internal store and refresh."""
        for slice_key, measurements in measurements_data.items():
            existing = self._all_measurements.setdefault(slice_key, [])
            for m in measurements:
                if m not in existing:
                    existing.append(m)
        self._refresh_table_for_current_slice()

    def _refresh_table_for_current_slice(self) -> None:
        """Repopulate the table respecting the current slice-filter setting."""
        if (
            hasattr(self, "_show_all_slices_cb")
            and self._show_all_slices_cb.isChecked()
        ):
            all_m: List[Dict] = []
            for measurements in self._all_measurements.values():
                all_m.extend(measurements)
            self._update_slice_measurements_display(all_m)
        else:
            measurements = self._all_measurements.get(self._current_slice_key, [])
            self._update_slice_measurements_display(measurements)

    def _on_slice_filter_changed(self, show_all: bool) -> None:
        """Toggle between current-slice and all-slices view."""
        if show_all:
            all_m: List[Dict] = []
            for measurements in self._all_measurements.values():
                all_m.extend(measurements)
            self._update_slice_measurements_display(all_m)
        else:
            self._refresh_table_for_current_slice()

    def _export_measurements_to_csv(self) -> None:
        """Export all measurements to a CSV file chosen by the user."""
        import csv

        all_measurements: List[Dict] = []
        for measurements in self._all_measurements.values():
            all_measurements.extend(measurements)

        if not all_measurements:
            QMessageBox.information(self, "Export", "No measurements to export.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Measurements",
            "measurements.csv",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path:
            return

        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["Type", "Value", "Unit", "Plane", "Slice Index", "Position (mm)"]
                )

                for m in all_measurements:
                    m_type = m.get("type", "unknown")
                    unit = ""
                    if m_type == "distance":
                        value = f"{m.get('distance_mm', m.get('distance', 0)):.2f}"
                        unit = "mm"
                    elif m_type == "angle":
                        value = f"{m.get('angle', 0):.2f}"
                        unit = "degrees"
                    elif m_type == "roi":
                        value = f"{m.get('area', 0):.2f}"
                        unit = "px²"
                    else:
                        value = str(m.get("value", ""))

                    slice_info = m.get("slice_info", {})
                    plane = slice_info.get("plane", "")
                    slice_idx = slice_info.get("index", "")
                    position = f"{slice_info.get('position_mm', 0):.1f}"

                    writer.writerow([m_type, value, unit, plane, slice_idx, position])

            QMessageBox.information(
                self, self.tr("Export"),
                self.tr("Measurements exported to:\n%1").replace("%1", str(path))
            )
        except Exception as e:
            QMessageBox.critical(
                self, self.tr("Export Error"),
                self.tr("Failed to export measurements:\n%1").replace("%1", str(e))
            )

    def _delete_measurement_from_store(self, measurement: Dict[str, Any]) -> None:
        """Remove a measurement from the internal store and refresh the table."""
        slice_key = self._current_slice_key
        bucket = self._all_measurements.get(slice_key, [])
        try:
            bucket.remove(measurement)
        except ValueError:
            # measurement might not be the same object — try by identity
            self._all_measurements[slice_key] = [
                m for m in bucket if m is not measurement
            ]
        self._refresh_table_for_current_slice()

    def _update_slice_measurements_display(
        self, measurements: Optional[List[Dict]] = None
    ) -> None:
        """Updates the measurement table for the current slice."""
        # Clear table
        self._measurements_table.setRowCount(0)

        if measurements is None or not measurements:
            return

        # Configure table with correct number of rows
        self._measurements_table.setRowCount(len(measurements))

        # Professional medical colors - consistent with viewer
        type_colors = {
            "distance": "#2E7D32",  # Medical green
            "angle": "#0D47A1",  # Deep medical blue
            "roi": "#9C27B0",  # Medical purple
        }

        # Populate table
        for row, measurement in enumerate(measurements):
            m_type = measurement.get("type", "unknown")
            color = type_colors.get(m_type, "#333333")

            # Type Column
            type_item = QTableWidgetItem(m_type.capitalize())
            type_item.setForeground(QBrush(QColor(color)))
            font = type_item.font()
            font.setBold(True)
            type_item.setFont(font)
            self._measurements_table.setItem(row, 0, type_item)

            # Value Column
            if m_type == "distance":
                distance_px = measurement.get("distance", 0)
                distance_mm = measurement.get("distance_mm", 0)
                value_text = f"{distance_px:.1f}px ({distance_mm:.1f}mm)"
            elif m_type == "angle":
                angle = measurement.get("angle", 0)
                value_text = f"{angle:.1f}°"
            elif m_type == "roi":
                area = measurement.get("area", 0)
                value_text = f"Area: {area:.1f}px²"
            else:
                value_text = "Unknown"

            value_item = QTableWidgetItem(value_text)
            value_item.setForeground(QBrush(QColor(color)))
            self._measurements_table.setItem(row, 1, value_item)

            # Unit Column
            unit = measurement.get("unit", "")
            if m_type == "distance":
                unit = "mm/px"
            elif m_type == "angle":
                unit = "degrees"
            elif m_type == "roi":
                unit = "pixels²"

            unit_item = QTableWidgetItem(unit)
            self._measurements_table.setItem(row, 2, unit_item)

            unit_item = QTableWidgetItem(unit)
            self._measurements_table.setItem(row, 2, unit_item)

            # Slice Column
            slice_info = measurement.get("slice_info", {})
            slice_text = slice_info.get("slice_key", "Current")
            slice_item = QTableWidgetItem(slice_text)
            self._measurements_table.setItem(row, 3, slice_item)

        # Save current data for future reference
        self._current_measurements_data = measurements if measurements else []

    def _on_table_selection_changed(self) -> None:
        """Handles selection change in the measurements table."""
        try:
            # Clear previous highlighting
            self._clear_table_highlighting()

            selected_items = self._measurements_table.selectedItems()
            if not selected_items:
                # No selection
                self._selected_measurement_row = -1
                self._selected_measurement_data = None
                return

            # Get selected row
            selected_row = selected_items[0].row()

            # Verify row is valid
            if selected_row < 0 or selected_row >= len(self._current_measurements_data):
                return

            # Update selection state
            self._selected_measurement_row = selected_row
            self._selected_measurement_data = self._current_measurements_data[
                selected_row
            ].copy()

            # Add visual highlighting info
            for col in range(self._measurements_table.columnCount()):
                item = self._measurements_table.item(selected_row, col)
                if item:
                    # Highlight selected row with soft background
                    item.setBackground(QBrush(QColor("#E3F2FD")))  # Very light blue

            # Emit signal to highlight on canvas
            if self._selected_measurement_data:
                self.measurement_selected.emit(self._selected_measurement_data)

        except Exception as e:
            self.logger.error(f"Error in table selection handler: {e}")

    def _clear_table_highlighting(self) -> None:
        """Clears visual highlighting from all table rows."""
        try:
            for row in range(self._measurements_table.rowCount()):
                for col in range(self._measurements_table.columnCount()):
                    item = self._measurements_table.item(row, col)
                    if item:
                        # Restore default background
                        item.setBackground(QBrush(QColor("#FFFFFF")))
        except Exception as e:
            self.logger.error(f"Error clearing table highlighting: {e}")

    def _on_table_key_press(self, event) -> None:
        """Handles keyboard events in the measurements table."""
        try:
            # Check if key is Delete or Backspace
            if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                if self._selected_measurement_data is not None:
                    self.measurement_delete_requested.emit(
                        self._selected_measurement_data
                    )
                    self._delete_measurement_from_store(self._selected_measurement_data)
                    self._selected_measurement_row = -1
                    self._selected_measurement_data = None
                # No measurement selected for deletion
            else:
                # For other keys, call original handler
                super(QTableWidget, self._measurements_table).keyPressEvent(event)

        except Exception as e:
            self.logger.error(f"Error in table key press handler: {e}")
            # Fallback to original handler
            super(QTableWidget, self._measurements_table).keyPressEvent(event)

    def sync_with_image_viewer_segmentation(self, selection: str) -> None:
        """
        Synchronize segmentation tab selector with image viewer dropdown.

        Args:
            selection: Selected segmentation name from image viewer
        """
        if hasattr(self, "_segmentation_selector") and self._segmentation_selector:
            # Block signals to avoid circular updates
            self._segmentation_selector.blockSignals(True)

            # Find and set the matching item
            index = self._segmentation_selector.findText(
                selection, Qt.MatchFlag.MatchContains
            )
            if index >= 0:
                self._segmentation_selector.setCurrentIndex(index)
            else:
                # Default to first item (usually "No segmentation loaded" or "None")
                self._segmentation_selector.setCurrentIndex(0)

            # Re-enable signals
            self._segmentation_selector.blockSignals(False)

    def get_current_segmentation_selection(self) -> str:
        """
        Get current segmentation selection from tab.

        Returns:
            Currently selected segmentation name
        """
        if hasattr(self, "_segmentation_selector") and self._segmentation_selector:
            return self._segmentation_selector.currentText()
        return "None"

    def connect_segmentation_selector_change(self, callback) -> None:
        """
        Connect a callback to segmentation selector changes.

        Args:
            callback: Function to call when selection changes
        """
        if hasattr(self, "_segmentation_selector") and self._segmentation_selector:
            self._segmentation_selector.currentTextChanged.connect(callback)

    # === TAB FUNCTIONALITIES ===

    def _toggle_visibility(self) -> None:
        """Toggle visibility of the currently selected segmentation overlay."""
        overlay_id = self._get_active_overlay_id()
        if not overlay_id:
            return

        is_visible = self._visibility_button.isChecked()

        overlay_service = self._get_overlay_service()
        if overlay_service:
            overlay_service.set_overlay_visibility(overlay_id, is_visible)

        viewer = getattr(self, "_image_viewer_ref", None)
        if viewer and hasattr(viewer, "_update_canvas_for_plane"):
            viewer._update_canvas_for_plane(viewer._active_view_plane)

    def _change_color(self) -> None:
        """Open color picker to change the active segmentation overlay color."""
        from PyQt6.QtGui import QColor

        overlay_id = self._get_active_overlay_id()
        if not overlay_id:
            self.logger.warning("No active overlay selected for color change")
            return

        color = QColorDialog.getColor(
            QColor(0, 220, 100), self, "Choose Segmentation Color"
        )
        if not color.isValid():
            return

        overlay_service = self._get_overlay_service()
        if overlay_service:
            overlay_service.set_overlay_color(overlay_id, color)

        viewer = getattr(self, "_image_viewer_ref", None)
        if viewer and hasattr(viewer, "_update_canvas_for_plane"):
            viewer._update_canvas_for_plane(viewer._active_view_plane)

    def _toggle_tool_activation(self, tool_name: str) -> None:
        """Toggle activation of editing tools."""
        # Deactivate all other tools first
        for name, button in [
            ("brush", getattr(self, "_brush_button", None)),
            ("eraser", getattr(self, "_eraser_button", None)),
            ("fill", getattr(self, "_fill_button", None)),
        ]:
            if button and name != tool_name:
                button.setChecked(False)

        # Get the tool and activate/deactivate
        tool = self._segmentation_tools.get(tool_name)
        if tool:
            button = getattr(self, f"_{tool_name}_button", None)
            if button and button.isChecked():
                self._active_segmentation_tool = tool_name
                tool.activate()

                # Save current state to history before first tool action
                self._save_current_state_to_history()

                # Apply current size if applicable
                current_size = 5
                if tool_name in ["brush", "eraser"] and hasattr(self, "_size_slider"):
                    current_size = self._size_slider.value()
                    if hasattr(tool, "set_brush_size"):
                        tool.set_brush_size(current_size)

                # Emit signal to connect with canvas
                self.segmentation_tool_changed.emit(tool_name)
                if hasattr(self, "_size_slider"):
                    self.brush_size_changed.emit(self._size_slider.value())

            else:
                self._active_segmentation_tool = None
                tool.deactivate()
                # Emit empty signal to deactivate
                self.segmentation_tool_changed.emit("")

    def _apply_changes(self) -> None:
        """Commit current edits as the new baseline (in-memory only, no file I/O)."""
        active_overlay_id = self._get_active_overlay_id()
        if not active_overlay_id:
            QMessageBox.warning(
                self,
                "No Active Segmentation",
                "Please select an active segmentation to apply changes to.",
            )
            return

        try:
            overlay_service = self._get_overlay_service()
            if not overlay_service:
                raise Exception("Cannot access overlay service")

            # Take a snapshot of the current mask as the new "original" baseline
            mask_data = overlay_service.get_overlay_mask_data(active_overlay_id)
            if mask_data is not None:
                self._original_segmentation_data = {"mask_data": mask_data.copy()}

            # Clear history — current state IS the new baseline
            self._clear_history()
            self._update_action_buttons()
            self._force_canvas_update()

            current_selection = self.get_current_segmentation_selection()
            self.logger.info(
                f"Changes applied as new baseline for: {current_selection}"
            )
            QMessageBox.information(
                self,
                "Applied",
                f"Changes committed as new baseline for:\n{current_selection}",
            )

        except Exception as e:
            self.logger.error(f"Error applying changes: {e}")
            QMessageBox.critical(self, "Error", f"Failed to apply changes: {str(e)}")

    def _cancel_changes(self) -> None:
        """Cancel all current editing changes and revert to original."""

        # Get the active overlay ID
        active_overlay_id = self._get_active_overlay_id()
        if not active_overlay_id:
            QMessageBox.warning(
                self,
                "No Active Segmentation",
                "Please select an active segmentation to cancel changes.",
            )
            return

        try:
            # Get overlay service
            overlay_service = self._get_overlay_service()
            if not overlay_service:
                raise Exception("Cannot access overlay service")

            # Revert to original segmentation data
            if self._original_segmentation_data:
                success = overlay_service.restore_segmentation_data(
                    active_overlay_id, self._original_segmentation_data
                )

                if success:
                    # Clear history
                    self._clear_history()

                    # Update UI state
                    self._update_action_buttons()

                    # Force canvas update
                    self._force_canvas_update()

                    current_selection = self.get_current_segmentation_selection()
                    self.logger.info(
                        f"Successfully cancelled changes for {current_selection}"
                    )

                    # Show cancellation feedback
                    QMessageBox.information(
                        self,
                        "Changes Cancelled",
                        f"Changes cancelled for {current_selection}",
                    )
                else:
                    raise Exception("Failed to restore original segmentation data")
            else:
                QMessageBox.information(
                    self,
                    "No Changes",
                    "No original data found to restore. There may be no changes to cancel.",
                )

        except Exception as e:
            self.logger.error(f"Error cancelling changes: {e}")
            QMessageBox.critical(self, "Error", f"Failed to cancel changes: {str(e)}")

    def _undo_action(self) -> None:
        """Undo the last editing action."""
        self.logger.debug("UNDO: Undo button clicked")
        if not self._can_undo():
            self.logger.error("Cannot undo: no actions in history")
            return

        try:
            # Move back in history
            self._history_index -= 1

            # Get the state to restore
            state_to_restore = self._history_stack[self._history_index]

            # Apply the state
            success = self._apply_history_state(state_to_restore)

            if not success:
                # Revert history index on failure
                self._history_index += 1
                raise Exception("Failed to apply undo state")

        except Exception as e:
            self.logger.error(f"Error during undo: {e}")

        # Update button states
        self._update_action_buttons()

    def _redo_action(self) -> None:
        """Redo the last undone action."""
        self.logger.debug("REDO: Redo button clicked")
        if not self._can_redo():
            self.logger.error("Cannot redo: no actions to redo")
            return

        try:
            # Move forward in history
            self._history_index += 1

            # Get the state to restore
            state_to_restore = self._history_stack[self._history_index]

            # Apply the state
            success = self._apply_history_state(state_to_restore)

            if not success:
                # Revert history index on failure
                self._history_index -= 1
                raise Exception("Failed to apply redo state")

        except Exception as e:
            self.logger.error(f"Error during redo: {e}")

        # Update button states
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        """Update the enabled state of action buttons based on history."""
        self._undo_button.setEnabled(self._can_undo())
        self._redo_button.setEnabled(self._can_redo())

        # Enable apply/cancel only if there are changes
        has_changes = len(self._history_stack) > 0
        self._apply_button.setEnabled(has_changes)
        self._cancel_button.setEnabled(has_changes)

    def _can_undo(self) -> bool:
        """Check if undo is possible."""
        return self._history_index >= 0

    def _can_redo(self) -> bool:
        """Check if redo is possible."""
        return self._history_index < len(self._history_stack) - 1

    def _add_to_history(self, state_data: Dict[str, Any]) -> None:
        """IMPROVED: Add a new state to the history stack with real mask data."""
        try:
            # Remove any states after current index (when new action after undo)
            if self._history_index < len(self._history_stack) - 1:
                self._history_stack = self._history_stack[: self._history_index + 1]

            # NEW: Ensure we have real mask data
            if "mask_data" not in state_data:
                # Get real data if not included
                overlay_id = (
                    state_data.get("overlay_id") or self._get_active_overlay_id()
                )
                if overlay_id:
                    overlay_service = self._get_overlay_service()
                    if overlay_service:
                        mask_data = overlay_service.get_overlay_mask_data(overlay_id)
                        if mask_data is not None:
                            state_data = state_data.copy()
                            state_data["mask_data"] = mask_data.copy()
                            state_data["overlay_id"] = overlay_id

            # Add new state with deep copy
            state_copy = {
                "overlay_id": state_data.get("overlay_id"),
                "mask_data": (
                    state_data.get("mask_data").copy()
                    if state_data.get("mask_data") is not None
                    else None
                ),
                "timestamp": state_data.get("timestamp", self._get_current_timestamp()),
                "action": state_data.get("action", "user_action"),
            }

            self._history_stack.append(state_copy)
            self._history_index = len(self._history_stack) - 1

            # Limit history size
            max_history = 20
            if len(self._history_stack) > max_history:
                self._history_stack.pop(0)
                self._history_index -= 1

            # Update buttons
            self._update_action_buttons()

        except Exception as e:
            self.logger.error(f"Error adding to history: {e}")

    def _apply_history_state(self, state_data: Dict[str, Any]) -> bool:
        """IMPROVED: Apply a history state to the current segmentation using real mask data."""
        try:
            overlay_service = self._get_overlay_service()
            if not overlay_service:
                self.logger.error(
                    "No overlay service available for applying history state"
                )
                return False

            # Get overlay_id from state or use active one
            overlay_id = state_data.get("overlay_id") or self._get_active_overlay_id()
            if not overlay_id:
                self.logger.error("No overlay ID available for applying history state")
                return False

            # NEW: Apply real mask data
            if "mask_data" in state_data and state_data["mask_data"] is not None:
                # Restore mask directly
                try:
                    overlay_service._segmentation_overlays[overlay_id] = state_data[
                        "mask_data"
                    ].copy()

                    # Force visualization update
                    self._force_canvas_update()

                    # Update real-time metrics
                    self._update_live_metrics(overlay_id)

                    return True

                except Exception as restore_error:
                    self.logger.error(
                        f"Error directly restoring mask data: {restore_error}"
                    )
                    # Fallback to original method
                    pass

            # Fallback: Use original overlay service method
            current_selection = self.get_current_segmentation_selection()
            success = overlay_service.apply_segmentation_state(
                current_selection, state_data
            )

            if success:
                # Force update
                self._force_canvas_update()
                self._update_live_metrics(overlay_id)

            return success

        except Exception as e:
            self.logger.error(f"Error applying history state: {e}")
            return False

    def _save_current_state_to_history(self) -> None:
        """Save the current segmentation state to history before making changes."""
        try:
            # Get overlay service with fallback
            overlay_service = self._get_overlay_service()
            if not overlay_service:
                return

            # Get active overlay ID using same logic as editing tools
            active_overlay_id = self._get_active_overlay_id()
            if not active_overlay_id:
                return

            # Get current state using active overlay ID
            current_state = overlay_service.get_segmentation_state(active_overlay_id)

            if current_state:
                # Save as original data if first time
                if self._original_segmentation_data is None:
                    self._original_segmentation_data = current_state.copy()

                # Add to history
                self._add_to_history(current_state)

        except Exception as e:
            self.logger.error(f"Error saving state to history: {e}")

    def _get_active_overlay_id(self):
        """
        IMPROVED: Get the currently active overlay ID using synchronized state.

        Returns:
            Active overlay ID or None if not available
        """
        # NEW STRATEGY: Use synchronized state first
        if self._active_overlay_id:
            return self._active_overlay_id

        # Fallback to manual resolution if no synchronized state
        try:
            current_selection = self.get_current_segmentation_selection()
            if (
                not current_selection
                or current_selection == "None"
                or current_selection == "No segmentation loaded"
            ):
                return None

            # Use improved resolution method
            overlay_id = self._resolve_overlay_id_for_selection(current_selection)
            if overlay_id:
                # Update synchronized state for future calls
                self._active_overlay_id = overlay_id
                self._active_segmentation_name = current_selection

            return overlay_id

        except Exception as e:
            self.logger.error(f"Error getting active overlay ID: {e}")
            return None

    def _get_overlay_service(self):
        """
        Get overlay service with multiple fallback strategies.

        Returns:
            Overlay service instance or None if not found
        """
        try:
            # Strategy 1: Through main window
            main_window = self.window()
            if main_window and hasattr(main_window, "_ui_components"):
                # Try standard path
                if hasattr(main_window._ui_components, "central_viewer"):
                    image_viewer = main_window._ui_components.central_viewer
                    if image_viewer and hasattr(image_viewer, "_overlay_service"):
                        return image_viewer._overlay_service

                # Try right panel path
                if hasattr(main_window._ui_components, "right_panel"):
                    right_panel = main_window._ui_components.right_panel
                    if hasattr(right_panel, "_panels"):
                        manual_panel = right_panel._panels.get("manual_editing")
                        if manual_panel and hasattr(
                            manual_panel, "_overlay_service_ref"
                        ):
                            return manual_panel._overlay_service_ref

            # Strategy 2: Check if stored as instance variable
            if hasattr(self, "_overlay_service_ref"):
                return self._overlay_service_ref

            # Strategy 3: Global reference (if available)
            if hasattr(self, "_parent_image_viewer"):
                if hasattr(self._parent_image_viewer, "_overlay_service"):
                    return self._parent_image_viewer._overlay_service

            self.logger.error(
                "Could not access overlay service - actions may not work correctly"
            )
            return None

        except Exception as e:
            self.logger.error(f"Error getting overlay service: {e}")
            return None

    def set_overlay_service_reference(self, overlay_service):
        """
        Set a reference to the overlay service for fallback access.
        This should be called during setup to ensure actions work.

        Args:
            overlay_service: The overlay service instance
        """
        self._overlay_service_ref = overlay_service

    def _get_current_timestamp(self) -> str:
        """Get current timestamp for history tracking."""
        import datetime

        return datetime.datetime.now().isoformat()

    def _on_segmentation_selection_changed(self, selection_text: str) -> None:
        """
        Handles segmentation selection change and synchronizes with viewer.

        This is the critical method that resolves Panel ↔ Viewer communication.
        """
        try:

            # Clear previous selection
            self._active_segmentation_name = None
            self._active_overlay_id = None

            # Validate selection
            if (
                not selection_text
                or selection_text == "No segmentation loaded"
                or selection_text == "None"
            ):
                # Emit signal with empty values to deactivate
                self.logger.debug(f"No segmentation selected: '{selection_text}'")
                self.active_segmentation_changed.emit("", "")
                return

            # Get selection data
            current_index = self._segmentation_selector.currentIndex()
            segmentation_data = None
            if current_index >= 0:
                segmentation_data = self._segmentation_selector.itemData(current_index)

            # Resolve overlay ID using multiple strategies
            overlay_id = self._resolve_overlay_id_for_selection(
                selection_text, segmentation_data
            )

            if overlay_id:
                self._active_segmentation_name = selection_text
                self._active_overlay_id = overlay_id

                self.active_segmentation_changed.emit(selection_text, overlay_id)
                self._update_live_metrics(overlay_id)

                # Sync opacity slider and contour button to the newly selected overlay
                overlay_service = self._get_overlay_service()
                if overlay_service:
                    if hasattr(self, "_overlay_opacity_slider") and hasattr(
                        overlay_service, "get_overlay_opacity"
                    ):
                        opacity_pct = int(
                            overlay_service.get_overlay_opacity(overlay_id) * 100
                        )
                        self._overlay_opacity_slider.blockSignals(True)
                        self._overlay_opacity_slider.setValue(opacity_pct)
                        self._opacity_value_label.setText(f"{opacity_pct}%")
                        self._overlay_opacity_slider.blockSignals(False)
                    if hasattr(self, "_contour_button") and hasattr(
                        overlay_service, "get_contour_mode"
                    ):
                        self._contour_button.blockSignals(True)
                        self._contour_button.setChecked(
                            overlay_service.get_contour_mode(overlay_id)
                        )
                        self._contour_button.blockSignals(False)
            else:
                self.logger.error(
                    f"Could not resolve overlay ID for selection: {selection_text}"
                )
                # Emit empty signal as fallback
                self.active_segmentation_changed.emit("", "")

        except Exception as e:
            self.logger.error(f"Error handling segmentation selection change: {e}")

    def _resolve_overlay_id_for_selection(
        self, selection_text: str, segmentation_data: dict = None
    ) -> Optional[str]:
        """
        Resolves the overlay ID for a specific selection using multiple strategies.

        Args:
            selection_text: Current selection text
            segmentation_data: Additional data of the selected item

        Returns:
            Corresponding Overlay ID or None if not found
        """
        try:
            # Direct mapping for Region_ masks
            if "_Region_" in selection_text:
                # Extract base name and region number
                parts = selection_text.split("_Region_")
                base_name = parts[0]
                region_num = parts[1]

                # Direct mapping: Region_1 -> _0, Region_2 -> _1
                if region_num == "1":
                    overlay_suffix = "_0"
                elif region_num == "2":
                    overlay_suffix = "_1"
                else:
                    overlay_suffix = f"_{int(region_num) - 1}"

                target_overlay_id = f"auto_mask_{base_name}{overlay_suffix}"
                self.logger.debug(
                    f"DIRECT SIMPLE MAPPING: '{selection_text}' -> '{target_overlay_id}'"
                )
                return target_overlay_id

            overlay_service = self._get_overlay_service()
            if not overlay_service:
                return None

            available_overlays = overlay_service.get_all_overlay_ids()
            if not available_overlays:
                return None

            # Clean selection text
            clean_selection = selection_text.split(" (")[0].strip()

            # Strategy 1: Use item data if available
            if segmentation_data and isinstance(segmentation_data, dict):
                if "overlay_id" in segmentation_data:
                    return segmentation_data["overlay_id"]
                if "path" in segmentation_data:
                    # Attempt to construct overlay_id from path
                    for overlay_id in available_overlays:
                        if (
                            segmentation_data["path"] in overlay_id
                            or overlay_id in segmentation_data["path"]
                        ):
                            return overlay_id

            # Strategy 2: Exact match
            for overlay_id in available_overlays:
                if overlay_id == clean_selection:
                    return overlay_id

            # Strategy 3: Match containing text (case insensitive)
            for overlay_id in available_overlays:
                if (
                    clean_selection.lower() in overlay_id.lower()
                    or overlay_id.lower() in clean_selection.lower()
                ):
                    return overlay_id

            # Strategy 4: Partial match with common patterns
            for overlay_id in available_overlays:
                # Remove common prefixes for comparison
                clean_overlay = overlay_id.replace("auto_mask_", "").replace(
                    "segmentation_", ""
                )
                if clean_selection.lower() in clean_overlay.lower():
                    return overlay_id

            # Strategy 5: Fallback to first available overlay with warning
            if available_overlays:
                self.logger.warning(
                    f"No specific match for '{clean_selection}', using first available: {available_overlays[0]}"
                )
                return available_overlays[0]

            return None

        except Exception as e:
            self.logger.error(f"Error resolving overlay ID: {e}")
            return None

    def _update_live_metrics(self, overlay_id: str) -> None:
        """
        Updates real-time metrics for the active segmentation.

        Args:
            overlay_id: Overlay ID for calculating metrics
        """
        try:
            if not (hasattr(self, "_volume_label") and hasattr(self, "_voxels_label")):
                return

            overlay_service = self._get_overlay_service()
            if not overlay_service:
                return

            # Get full 3D mask data
            mask_data = overlay_service.get_overlay_mask_data(overlay_id)
            if mask_data is None:
                return

            # Get current slice info from panel's own state
            current_slice = self._current_slice_info.get("index", 0)
            current_plane = self._current_slice_info.get("plane", "axial")

            # Extract 2D slice from 3D mask based on plane
            # Mask shape is (depth, height, width) = (z, y, x)
            if len(mask_data.shape) == 3:
                if current_plane == "axial":
                    slice_mask = (
                        mask_data[current_slice, :, :]
                        if current_slice < mask_data.shape[0]
                        else None
                    )
                elif current_plane == "sagittal":
                    slice_mask = (
                        mask_data[:, :, current_slice]
                        if current_slice < mask_data.shape[2]
                        else None
                    )
                elif current_plane == "coronal":
                    slice_mask = (
                        mask_data[:, current_slice, :]
                        if current_slice < mask_data.shape[1]
                        else None
                    )
                else:
                    slice_mask = None
            else:
                slice_mask = mask_data

            if slice_mask is not None:
                # Count voxels in current slice only
                slice_voxels = (
                    int(slice_mask.sum()) if hasattr(slice_mask, "sum") else 0
                )

                # Calculate total volume (for reference)
                total_voxels = int(mask_data.sum()) if hasattr(mask_data, "sum") else 0
                total_volume = total_voxels * 0.001  # mm³ to cm³

                # Update labels
                self._volume_label.setText(
                    self.tr("Vol: %1 cm³").replace("%1", f"{total_volume:.1f}")
                )
                self._voxels_label.setText(
                    self.tr("Voxels: %1").replace("%1", str(slice_voxels))
                )
                if hasattr(self, "_changes_label"):
                    self._changes_label.setText(self.tr("Current"))

        except Exception as e:
            self.logger.warning(f"Could not update live metrics: {e}")

    def _on_slice_changed_from_viewer(self, _slice_index: int) -> None:
        """
        Handler for slice changes from the image viewer.
        Updates live metrics when the slice changes.

        Args:
            slice_index: Index of the new slice
        """
        try:
            # Update metrics if there's an active segmentation
            if self._active_overlay_id:
                self._update_live_metrics(self._active_overlay_id)
        except Exception as e:
            self.logger.warning(f"Error updating metrics on slice change: {e}")

    def _clear_history(self) -> None:
        """Clear the undo/redo history."""
        self._history_stack.clear()
        self._history_index = -1
        self._original_segmentation_data = None

    def _force_canvas_update(self) -> None:
        """Force update of the image canvas."""
        try:
            # Get main window and image viewer
            main_window = self.window()
            if main_window and hasattr(main_window, "_ui_components"):
                image_viewer = main_window._ui_components.central_viewer
                if image_viewer and hasattr(image_viewer, "_update_canvas_for_plane"):
                    # Update canvas for current plane
                    if hasattr(image_viewer, "_active_view_plane"):
                        image_viewer._update_canvas_for_plane(
                            image_viewer._active_view_plane
                        )
                    else:
                        # Fallback: update all canvases
                        if hasattr(image_viewer, "_update_all_canvases"):
                            image_viewer._update_all_canvases()
        except Exception as e:
            self.logger.error(f"Could not force canvas update: {e}")

    def _create_new_annotation(self) -> None:
        """Create a blank mask for the current image and make it the active overlay."""
        import numpy as np
        from datetime import datetime
        from PyQt6.QtGui import QColor

        viewer = getattr(self, "_image_viewer_ref", None)
        if not viewer:
            QMessageBox.warning(
                self, "No viewer", "Panel is not connected to the image viewer."
            )
            return

        current_image = getattr(viewer, "_current_image", None)
        if current_image is None:
            QMessageBox.warning(
                self, "No image", "Load a medical image before creating an annotation."
            )
            return

        # Unique name / id
        ts = datetime.now().strftime("%H%M%S")
        name = f"Annotation_{ts}"
        overlay_id = f"manual_{ts}"

        # Assign the next color from the palette (cycles if more than len(palette))
        annotation_count = sum(
            1
            for i in range(self._segmentation_selector.count())
            if self._segmentation_selector.itemText(i).startswith("Annotation_")
        )
        palette = [
            (0, 200, 100),  # green
            (100, 150, 255),  # blue
            (255, 140, 50),  # orange
            (220, 60, 60),  # red
            (160, 60, 220),  # purple
            (50, 210, 210),  # cyan
            (240, 210, 50),  # yellow
        ]
        color = palette[annotation_count % len(palette)]

        # Empty mask — same shape as the loaded volume (Z, Y, X)
        image_shape = current_image.image_data.shape
        empty_mask = np.zeros(image_shape, dtype=np.uint8)

        # Register overlay — viewer wrapper adds to domain service + canvas update
        viewer.add_segmentation_overlay(
            overlay_data=empty_mask,
            overlay_id=overlay_id,
            color=color,
        )

        # Make it the active overlay so the painting tool writes to it
        viewer._overlay_manager.set_active_overlay(overlay_id, name)

        # Sync panel state immediately — signals are blocked below so
        # _on_segmentation_selection_changed won't fire to do this automatically.
        # Must happen before _toggle_tool_activation which reads _active_overlay_id.
        self._active_overlay_id = overlay_id
        self._active_segmentation_name = name
        self._original_segmentation_data = None  # fresh history for this annotation

        # Add to the panel selector and select it (without triggering handlers)
        self._segmentation_selector.blockSignals(True)
        if (
            self._segmentation_selector.count() == 1
            and self._segmentation_selector.itemText(0) == "No segmentation loaded"
        ):
            self._segmentation_selector.clear()
        self._segmentation_selector.addItem(name)
        idx = self._segmentation_selector.count() - 1
        self._segmentation_selector.setItemData(
            idx,
            {
                "name": name,
                "overlay_id": overlay_id,
                "type": "Manual",
                "confidence": 1.0,
            },
            Qt.ItemDataRole.UserRole,
        )
        self._segmentation_selector.setCurrentIndex(idx)
        self._segmentation_selector.blockSignals(False)

        # Refresh canvas
        self._force_canvas_update()

        # 6. Auto-activate the brush so the user can start painting immediately.
        # The button must be set to checked before _toggle_tool_activation reads it.
        if hasattr(self, "_brush_button"):
            self._brush_button.setChecked(True)
        self._toggle_tool_activation("brush")

        self.logger.info(
            f"Created new annotation '{name}' with overlay id '{overlay_id}'"
        )

    def connect_to_image_viewer(self, image_viewer) -> None:
        """
        Connect this panel to the image viewer for full functionality.

        Args:
            image_viewer: The ImageViewer2D instance to connect to
        """
        try:
            # Store reference for future use
            self._image_viewer_ref = image_viewer

            # Connect segmentation tool signals
            self.segmentation_tool_changed.connect(
                self._on_segmentation_tool_selected_by_viewer
            )
            self.brush_size_changed.connect(self._on_brush_size_changed_by_viewer)

            # Set overlay service reference if available
            if hasattr(image_viewer, "_overlay_service"):
                self.set_overlay_service_reference(image_viewer._overlay_service)

            # Connect tool activation signals
            for tool_name, tool in self._segmentation_tools.items():
                tool.tool_activated.connect(
                    lambda name=tool_name: self._activate_tool_in_viewer(name)
                )
                tool.tool_deactivated.connect(
                    lambda name=tool_name: self._deactivate_tool_in_viewer(name)
                )

        except Exception as e:
            self.logger.error(f"Error connecting to image viewer: {e}")

    def _on_segmentation_tool_selected_by_viewer(self, tool_name: str) -> None:
        """Handle segmentation tool selection from viewer."""
        try:
            if hasattr(self, "_image_viewer_ref") and self._image_viewer_ref:
                # Activate the tool in the image viewer
                if hasattr(self._image_viewer_ref, "_on_segmentation_tool_changed"):
                    self._image_viewer_ref._on_segmentation_tool_changed(tool_name)
        except Exception as e:
            self.logger.error(f"Could not activate tool {tool_name} in viewer: {e}")

    def _on_brush_size_changed_by_viewer(self, size: int) -> None:
        """Handle brush size change from viewer."""
        try:
            if hasattr(self, "_image_viewer_ref") and self._image_viewer_ref:
                # Update brush size in the image viewer
                if hasattr(self._image_viewer_ref, "_on_brush_size_changed"):
                    self._image_viewer_ref._on_brush_size_changed(size)
        except Exception as e:
            self.logger.error(f"Could not update brush size in viewer: {e}")

    def _activate_tool_in_viewer(self, tool_name: str) -> None:
        """Activate a tool in the connected image viewer."""
        try:
            if hasattr(self, "_image_viewer_ref") and self._image_viewer_ref:
                # Set active tool in viewer
                if hasattr(self._image_viewer_ref, "set_active_segmentation_tool"):
                    self._image_viewer_ref.set_active_segmentation_tool(tool_name)
        except Exception as e:
            self.logger.error(f"Could not activate {tool_name} in image viewer: {e}")

    def _deactivate_tool_in_viewer(self, tool_name: str) -> None:
        """Deactivate a tool in the connected image viewer."""
        try:
            if hasattr(self, "_image_viewer_ref") and self._image_viewer_ref:
                # Deactivate tool in viewer
                if hasattr(self._image_viewer_ref, "set_active_segmentation_tool"):
                    self._image_viewer_ref.set_active_segmentation_tool("")
        except Exception as e:
            self.logger.error(f"Could not deactivate {tool_name} in image viewer: {e}")

    def clear_user_edits_only(self) -> bool:
        """
        Clears only user edits, preserving original segmentations.

        This restores edited masks to their original state, removing only modifications made with editing tools (brush, eraser, fill).

        Returns:
            bool: True if edits were successfully cleared, False if there were no edits or an error occurred
        """
        try:
            # Only proceed if there is edit history
            if not self._history_stack:
                return True

            overlay_service = self._get_overlay_service()
            if not overlay_service:
                self.logger.error("Cannot access overlay service for clearing edits")
                return False

            # If we have saved original data, restore to that state
            if self._original_segmentation_data:
                active_overlay_id = self._get_active_overlay_id()
                if active_overlay_id:
                    success = overlay_service.restore_segmentation_data(
                        active_overlay_id, self._original_segmentation_data
                    )
                    if not success:
                        self.logger.error(f"Failed to restore {active_overlay_id}")
                        return False
                else:
                    self.logger.error("No active overlay found for restoration")
                    return False
            else:
                self.logger.error(
                    "No original segmentation data found - cannot restore to original state"
                )
                return False

            # Clear only edit history, but keep original data
            self._history_stack.clear()
            self._history_index = -1

            # DO NOT reset _original_segmentation_data - keep it for future restorations

            # Update buttons and UI
            self._update_action_buttons()

            # Force canvas update
            self._force_canvas_update()

            return True

        except Exception as e:
            self.logger.error(f"Error clearing user edits: {e}")
            return False

    def get_sections(self) -> dict:
        return {
            "measurements": self.tr("📏 Measurements"),
            "segmentation": self.tr("🎨 Segmentation"),
        }

    def set_section_visible(self, section_id: str, visible: bool) -> None:
        tab_indices = {"measurements": 0, "segmentation": 1}
        if section_id in tab_indices:
            self._tab_widget.tabBar().setTabVisible(tab_indices[section_id], visible)

    def retranslate_ui(self) -> None:
        """Re-apply translatable strings on language change."""
        if hasattr(self, "_title_label"):
            self._title_label.setText(self.tr("🛠️ Manual Editing Tools"))
        if hasattr(self, "_tab_widget"):
            self._tab_widget.setTabText(0, self.tr("📏 Measurements"))
            self._tab_widget.setTabText(1, self.tr("🎨 Segmentation"))
        for attr, text in (
            ("_distance_radio",         "📏 Distance"),
            ("_angle_radio",            "📐 Angle"),
            ("_roi_radio",              "⬛ ROI"),
            ("_dynamic_status_label",   "Select a measurement tool above"),
            ("_show_all_slices_cb",     "Show all slices"),
            ("_export_measurements_btn","⬇ Export CSV"),
            ("_deactivate_all_button",  "⏹️ Deactivate All"),
            ("_clear_all_button",       "🗑️ Clear All"),
            ("_new_annotation_btn",     "➕ New Annotation"),
            ("_brush_button",           "🖌️ Brush"),
            ("_eraser_button",          "🧽 Eraser"),
            ("_fill_button",            "🪣 Fill"),
            ("_contour_button",         "◯ Contour"),
            ("_apply_button",           "✓ Apply"),
            ("_cancel_button",          "✗ Cancel"),
            ("_save_segmentation_button","💾 Save"),
        ):
            w = getattr(self, attr, None)
            if w: w.setText(self.tr(text))
        for attr, title in (
            ("_grp_edit_target",    "✏️ Edit Target"),
            ("_grp_editing_tools",  "🛠️ Editing Tools"),
            ("_grp_tool_settings",  "⚙️ Tool Settings"),
            ("_grp_actions",        "🔄 Actions"),
            ("_grp_live_info",      "📊 Live Info"),
        ):
            w = getattr(self, attr, None)
            if w: w.setTitle(self.tr(title))
        for attr, text in (
            ("_lbl_size",    "Size:"),
            ("_lbl_opacity", "Opacity:"),
        ):
            w = getattr(self, attr, None)
            if w: w.setText(self.tr(text))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
        super().changeEvent(event)
