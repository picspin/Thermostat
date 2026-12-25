from PyQt5.QtWidgets import (
    QMainWindow, QPushButton, QFileDialog, QLabel,
    QVBoxLayout, QWidget, QCheckBox, QComboBox, QErrorMessage, QLineEdit,
    QHBoxLayout, QSplitter, QTextEdit, QStatusBar, QGroupBox,
    QFormLayout, QDoubleSpinBox, QPushButton, QMenu, QAction, QInputDialog,
    QDialog, QListWidget, QAbstractItemView, QDialogButtonBox,
    QProgressBar, QSlider, QScrollArea, QSizePolicy, QFrame, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QTimer
from PyQt5.QtGui import QPainter, QPen, QColor, QCursor, QIcon, QTextCursor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import os
import sys
from datetime import datetime
from mvc.controllers.app_phase import apply_button_tooltip
from mvc.views.log_level import LogLevel
from mvc.models.app_state import (
    Action,
    AppState,
    Phase,
    block_reason,
    enabled_actions,
)
from mvc.models.registration import (
    coarse_liver_checkbox_transition,
    registration_site_from_label,
)


def stylesheet_path():
    """QSS next to this file, or beside the frozen bundle."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        return os.path.join(frozen_root, "thermometry.qss")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermometry.qss")


def load_stylesheet():
    """Read the QSS. A missing file prints a note and returns empty.

    Same rule as the window icon: startup still opens. An empty sheet
    leaves the platform style in place.
    """
    path = stylesheet_path()
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        print(f"Stylesheet not found at: {path}")
        return ""


# The processing log keeps this many lines. Older lines are dropped.
LOG_RECORD_LIMIT = 400


def unify_layout(layout):
    """One margin and gap on Windows and macOS. Fonts live in the QSS."""
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)


class ROIManager:
    """Manages ROI drawing and stats calculation."""
    def __init__(self, parent_view):
        self.parent_view = parent_view
        self.roi_points = []
        self.roi_polygon = None
        self.drawing = False
        self.mask = None
        self.stats = None
        
    def start_drawing(self, event):
        """Start drawing ROI at the given event position."""
        if event.button == 3:  # Right mouse button
            self.drawing = True
            self.roi_points = [(event.xdata, event.ydata)]
            self.update_roi()
            
    def continue_drawing(self, event):
        """Continue drawing ROI by adding new point."""
        if self.drawing and event.xdata is not None and event.ydata is not None:
            self.roi_points.append((event.xdata, event.ydata))
            self.update_roi()
            
    def finish_drawing(self, event):
        """Finish drawing ROI and calculate stats."""
        if self.drawing:
            self.drawing = False
            if len(self.roi_points) > 2:  # Ensure we have a valid polygon
                self.calculate_mask()
                self.parent_view.calculate_roi_stats_signal.emit()
            
    def update_roi(self):
        """Update ROI display."""
        # Remove previous polygon if it exists
        if self.roi_polygon is not None:
            self.roi_polygon.remove()
            
        # Draw new polygon if we have at least 2 points
        if len(self.roi_points) >= 2:
            self.roi_polygon = Polygon(self.roi_points, fill=False, edgecolor='r', linewidth=2)
            self.parent_view.ax.add_patch(self.roi_polygon)
            
        self.parent_view.canvas.draw()
        
    def calculate_mask(self):
        """Calculate binary mask for the ROI."""
        if not self.roi_points or len(self.roi_points) < 3:
            self.mask = None
            return
            
        # Get current temperature map dimensions
        if self.parent_view.temperature_map is not None:
            height, width = self.parent_view.temperature_map.shape
            
            # Create a mask array
            import matplotlib.path as mpath
            path = mpath.Path(self.roi_points)
            x, y = np.meshgrid(np.arange(width), np.arange(height))
            x, y = x.flatten(), y.flatten()
            points = np.vstack((x, y)).T
            mask = path.contains_points(points)
            self.mask = mask.reshape(height, width)
        else:
            self.mask = None
            
    def clear(self):
        """Clear ROI data."""
        self.roi_points = []
        if self.roi_polygon is not None:
            try:
                self.roi_polygon.remove()
            except NotImplementedError:
                # 处理matplotlib的已知问题
                pass
            self.roi_polygon = None
        self.drawing = False
        self.mask = None
        self.stats = None
        self.parent_view.canvas.draw()


class ThermometryView(QMainWindow):
    # Define signals for UI events.  Real/imag frames arrive through the
    # baseline and sequence imports, not four single-file signals.
    load_b0_map_signal = pyqtSignal(str)
    calculate_signal = pyqtSignal(float, bool, bool, bool)  # Added motion correction
    reset_signal = pyqtSignal()
    save_temperature_map_signal = pyqtSignal(str)
    save_temperature_data_signal = pyqtSignal(str)
    mouse_move_signal = pyqtSignal(float, float)
    calculate_roi_stats_signal = pyqtSignal()
    save_roi_stats_signal = pyqtSignal(str)
    save_roi_mask_signal = pyqtSignal(str, object)  # 新增: 保存ROI mask
    get_saved_rois_signal = pyqtSignal()  # 新增: 获取保存的ROI列表
    load_roi_mask_signal = pyqtSignal(str)  # 新增: 加载ROI mask
    batch_load_dicom_signal = pyqtSignal(list)  # 新增: 批量加载DICOM文件
    generate_cinema_signal = pyqtSignal()  # 新增: 生成温度图电影
    generate_thermostat_signal = pyqtSignal()  # 新增: 生成温度-时间曲线

    def __init__(self):
        super().__init__()
        self.initUI()
        self.colorbar = None
        self.temperature_map = None
        self.roi_manager = ROIManager(self)
        
        # 初始化窗宽窗位
        self.window_center = 37.0
        self.window_width = 10.0
        
        # 设置程序图标 - 使用绝对路径
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'icon.png')
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
            print(f"Icon loaded from: {icon_path}")
        else:
            print(f"Icon not found at: {icon_path}")
        
        # Cinema uses the sequence lists.  Two-frame temperature prefers the
        # baseline lists when the user imported a separate reference.
        # sequence_busy is derived from app_state (see the property).  It is
        # not an instance attribute.
        self.all_real_files = []
        self.all_imag_files = []
        self.app_state = AppState()
        self._frame_counts = None
        self._gated_actions = {}
        self.baseline_real_files = []
        self.baseline_imag_files = []
        self.import_role = "sequence"
        self.import_component_pair = None
        self.temperature_sequence = []
        
        self.setup_connections()
        self.create_menu_bar()
        self.apply_app_state(self.app_state)

    @property
    def sequence_busy(self):
        """True while Cinema is running.  Derived from the phase, not stored."""
        return self.app_state.phase is Phase.CINEMA_RUNNING

    def apply_app_state(self, state):
        """Refresh gated controls from ``state``.

        Load, Calculate, and Cinema are enabled only here.  Other controls
        (window level, the coarse-liver checkbox) are not part of this phase.
        A disabled control's tooltip says why, so the user does not have to
        click it and read an error.
        """
        self.app_state = state
        enabled = enabled_actions(state)
        buttons = {
            Action.LOAD_BASELINE: self.load_baseline_button,
            Action.LOAD_SEQUENCE: self.load_sequence_button,
            Action.LOAD_B0: self.load_b0_button,
            Action.CALCULATE: self.calc_button,
            Action.CINEMA: self.cinema_button,
            Action.THERMOSTAT: self.thermostat_button,
        }
        for action, widget in buttons.items():
            self._apply_gated_widget(widget, action, enabled)
        for action, widgets in self._gated_actions.items():
            for widget in widgets:
                self._apply_gated_widget(widget, action, enabled)
        self._render_sequence_next()

    def _apply_gated_widget(self, widget, action, enabled):
        widget.setEnabled(action in enabled)
        if hasattr(widget, "setToolTip"):
            apply_button_tooltip(widget, block_reason(self.app_state, action))

    def _sequence_next_text(self):
        """Hint under the sequence buttons, from the phase and frame counts.

        Cinema does not snapshot the previous sentence.  Leaving Cinema
        renders this again from the counts ``set_frame_counts`` stored.
        """
        # A half-built QWidget raises from getattr before __init__.  Tests
        # that only need the label read the instance dict.
        state = self.__dict__.get("app_state")
        phase = getattr(state, "phase", None)
        if phase is Phase.CINEMA_RUNNING:
            return (
                "A temperature sequence is already running. "
                "Wait for it to finish or cancel it before loading another "
                "sequence or calculating a temperature."
            )
        counts = getattr(self, "_frame_counts", None)
        if not counts:
            return "Next: Load Sequence, then Generate Cinema."
        real_count, imag_count, _b0_count = counts
        missing = []
        if real_count <= 0:
            missing.append("real")
        if imag_count <= 0:
            missing.append("imag")
        if missing:
            named = " and ".join(missing)
            return (
                f"Sequence loaded, but {named} frames are missing. "
                "Generate Cinema needs both real and imaginary frames."
            )
        if real_count < 2 or imag_count < 2:
            return (
                "Sequence loaded. Next: Load Sequence with at least "
                "2 real and 2 imaginary frames, then Generate Cinema."
            )
        return (
            "Next: Generate Cinema. CEM43 is shown only if Apply Motion "
            "Correction is checked; otherwise that window explains why "
            "and does not show a dose. Then draw an ROI and Generate "
            "Thermostat for the temperature curve."
        )

    def _render_sequence_next(self):
        label = getattr(self, "sequence_next_label", None)
        if label is None:
            return
        label.setText(self._sequence_next_text())

    def initUI(self):
        self.setWindowTitle('MR Thermometry GUI')
        self.setGeometry(100, 100, 1200, 800)
        self._log_records = []
        self.setStyleSheet(load_stylesheet())

        # Create status bar for cursor position
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.cursor_label = QLabel("Position: N/A")
        self.value_label = QLabel("Value: N/A")
        self.frame_count_label = QLabel("Sequence: not loaded")
        self.statusBar.addPermanentWidget(self.cursor_label)
        self.statusBar.addPermanentWidget(self.value_label)
        self.statusBar.addPermanentWidget(self.frame_count_label)

        # --- Central Widget and Main Splitter ---
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        unify_layout(main_layout)

        # --- Left column: 1 Load, 2 Process, 3 Results ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        unify_layout(left_layout)

        load_group = QGroupBox("1 Load", left_panel)
        load_layout = QVBoxLayout()
        unify_layout(load_layout)
        load_hint = QLabel(
            "Load Baseline Sequence is the reference frame. Load Sequence "
            "is the series to compare or play: two-frame temperature uses "
            "the first frame of each, and Cinema uses every sequence frame "
            "with the first as the reference. A sequence loaded alone uses "
            "its own first frame as the baseline. B0 is optional.",
            load_group,
        )
        load_hint.setObjectName("loadHint")
        load_hint.setWordWrap(True)
        load_layout.addWidget(load_hint)

        self.load_baseline_button = QPushButton('Load Baseline Sequence', load_group)
        self.load_baseline_button.setToolTip(
            'Reference series (the old first frame). DICOM folders, '
            'extensionless DICOM, and .nii/.nii.gz.'
        )
        self.load_baseline_button.clicked.connect(self.on_load_baseline)
        load_layout.addWidget(self.load_baseline_button)

        self.load_sequence_button = QPushButton('Load Sequence', load_group)
        self.load_sequence_button.setToolTip(
            'Series to compare or play. Two-frame uses its first frame. '
            'Cinema and CEM43 use every frame in time order; the first is '
            'the reference. Same files as the baseline import.'
        )
        self.load_sequence_button.clicked.connect(self.on_load_sequence)
        load_layout.addWidget(self.load_sequence_button)

        self.load_b0_button = QPushButton('Load B0 Map DICOM', load_group)
        self.load_b0_button.clicked.connect(self.on_load_b0_map)
        load_layout.addWidget(self.load_b0_button)

        load_group.setLayout(load_layout)
        left_layout.addWidget(load_group)

        process_group = QGroupBox("2 Process", left_panel)
        process_layout = QVBoxLayout()
        unify_layout(process_layout)

        temp_layout = QFormLayout()
        unify_layout(temp_layout)
        self.original_temp_input = QDoubleSpinBox(process_group)
        self.original_temp_input.setRange(20, 45)
        self.original_temp_input.setValue(37.0)
        self.original_temp_input.setSingleStep(0.1)
        self.original_temp_input.setDecimals(1)
        self.original_temp_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.original_temp_input.setMinimumHeight(24)
        temp_layout.addRow("Baseline Temperature (°C):", self.original_temp_input)
        process_layout.addLayout(temp_layout)

        self.gaussian_filter_checkbox = QCheckBox('Apply Gaussian Filter', process_group)
        process_layout.addWidget(self.gaussian_filter_checkbox)

        self.b0_correction_checkbox = QCheckBox('Apply B0 Correction', process_group)
        process_layout.addWidget(self.b0_correction_checkbox)

        self.motion_correction_checkbox = QCheckBox('Apply Motion Correction', process_group)
        self.motion_correction_checkbox.setToolTip(
            'Uses elastic registration with the 1st real image as reference. '
            'For a Cinema sequence, every later frame is registered to the first frame. '
            'The mask stays the Otsu tissue mask unless "Use coarse liver ROI" is also checked.'
        )
        process_layout.addWidget(self.motion_correction_checkbox)

        # Default is Abdomen, which keeps liver_respiratory(). Head and
        # Joint switch to rigid-only. This combo is not a phase gate.
        site_layout = QHBoxLayout()
        unify_layout(site_layout)
        site_layout.addWidget(QLabel("Body part:", process_group))
        self.registration_site_combo = QComboBox(process_group)
        self.registration_site_combo.addItems(["Abdomen", "Head", "Joint"])
        self.registration_site_combo.setToolTip(
            'Abdomen: rigid + 40 mm B-spline (liver respiratory). '
            'Head / Joint: rigid only, no coarse liver ROI. '
            'Default is Abdomen.'
        )
        self.registration_site_combo.currentTextChanged.connect(
            self._on_registration_site_changed
        )
        site_layout.addWidget(self.registration_site_combo)
        site_layout.addStretch()
        process_layout.addLayout(site_layout)

        self.coarse_liver_checkbox = QCheckBox('Use coarse liver ROI', process_group)
        self.coarse_liver_checkbox.setToolTip(
            'Off by default. When motion correction is also on, the metric '
            'uses a coarse liver interior instead of the Otsu tissue mask: '
            'tissue above the corner air estimate, with about 20 mm of body '
            'wall removed. The ROI is taken from the magnitude image, not '
            'the real component. This is not a liver segmentation. It does '
            'nothing unless motion correction is checked. '
            'Only available for Abdomen body part.'
        )
        process_layout.addWidget(self.coarse_liver_checkbox)
        self._coarse_liver_for_abdomen = None

        self.calc_button = QPushButton('Calculate Temperature Change', process_group)
        self.calc_button.setToolTip(
            'Two-frame temperature: first baseline frame versus first sequence frame.'
        )
        self.calc_button.clicked.connect(self.on_calculate)
        process_layout.addWidget(self.calc_button)

        self.sequence_next_label = QLabel(
            "Next: Load Sequence, then Generate Cinema.",
            process_group,
        )
        self.sequence_next_label.setWordWrap(True)
        process_layout.addWidget(self.sequence_next_label)

        self.cinema_button = QPushButton('Generate Cinema', process_group)
        self.cinema_button.setToolTip(
            'Play back the loaded temperature sequence. CEM43 is shown '
            'afterwards only when Apply Motion Correction is checked.'
        )
        process_layout.addWidget(self.cinema_button)

        process_group.setLayout(process_layout)
        left_layout.addWidget(process_group)

        results_group = QGroupBox("3 Results", left_panel)
        results_layout = QVBoxLayout()
        unify_layout(results_layout)

        self.roi_instructions = QLabel("Right-click and drag to draw ROI", results_group)
        results_layout.addWidget(self.roi_instructions)

        self.roi_results = QTextEdit()
        self.roi_results.setReadOnly(True)
        self.roi_results.setMaximumHeight(100)
        results_layout.addWidget(self.roi_results)

        roi_buttons_layout = QHBoxLayout()
        unify_layout(roi_buttons_layout)
        self.clear_roi_button = QPushButton("Clear ROI")
        self.clear_roi_button.clicked.connect(self.on_clear_roi)
        roi_buttons_layout.addWidget(self.clear_roi_button)

        self.save_roi_button = QPushButton("Save ROI Stats")
        self.save_roi_button.clicked.connect(self.on_save_roi_stats)
        roi_buttons_layout.addWidget(self.save_roi_button)
        results_layout.addLayout(roi_buttons_layout)

        self.thermostat_button = QPushButton('Generate Thermostat', results_group)
        self.thermostat_button.setToolTip(
            'ROI temperature–time curve for the current ROI across the '
            'Cinema sequence. Draw the ROI on the main window first.'
        )
        results_layout.addWidget(self.thermostat_button)

        self.save_button = QPushButton('Save Temperature Map', results_group)
        self.save_button.clicked.connect(self.on_save_temperature_map)
        results_layout.addWidget(self.save_button)

        self.save_data_button = QPushButton('Save Temperature Data', results_group)
        self.save_data_button.clicked.connect(self.on_save_temperature_data)
        results_layout.addWidget(self.save_data_button)

        self.clear_button = QPushButton('Reset All', results_group)
        self.clear_button.clicked.connect(self.on_reset)
        results_layout.addWidget(self.clear_button)

        results_group.setLayout(results_layout)
        left_layout.addWidget(results_group)

        left_layout.addStretch()

        # Do not pre-set a minimum size on the inner panel. QScrollArea with
        # widgetResizable shrinks the child down to its minimumSize; the floor
        # is applied after the layout is filled (see _freeze_left_panel_minimum).
        self.left_panel = left_panel
        left_scroll = QScrollArea()
        left_scroll.setObjectName("left_panel_scroll")
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_scroll.setWidget(left_panel)
        # Placeholder until _freeze_left_panel_minimum sizes the column to
        # the widest row. 340 is not wide enough for the load buttons, and
        # a narrower viewport clips them.
        left_scroll.setMinimumWidth(340)
        self.left_panel_scroll = left_scroll

        # --- Right column: window/level above the image, then info and log ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        unify_layout(right_layout)

        self.figure, self.ax = plt.subplots()
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumWidth(600)

        self.canvas.mpl_connect('button_press_event', self.on_canvas_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_canvas_motion)
        self.canvas.mpl_connect('button_release_event', self.on_canvas_release)

        self.toolbar = NavigationToolbar(self.canvas, self)

        window_group = QGroupBox("Window", right_panel)
        window_group.setObjectName("windowLevel")
        window_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        window_layout = QHBoxLayout()
        unify_layout(window_layout)
        center_label = QLabel("Window Center (°C):", window_group)
        center_label.setWordWrap(False)
        self.window_center_input = QDoubleSpinBox(window_group)
        self.window_center_input.setRange(-100, 100)
        self.window_center_input.setValue(37.0)
        self.window_center_input.setSingleStep(0.5)
        self.window_center_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.window_center_input.setMinimumHeight(24)
        self.window_center_input.valueChanged.connect(self.on_window_level_changed)
        center_label.setBuddy(self.window_center_input)
        width_label = QLabel("Window Width (°C):", window_group)
        width_label.setWordWrap(False)
        self.window_width_input = QDoubleSpinBox(window_group)
        self.window_width_input.setRange(0.1, 100)
        self.window_width_input.setValue(10.0)
        self.window_width_input.setSingleStep(0.5)
        self.window_width_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.window_width_input.setMinimumHeight(24)
        self.window_width_input.valueChanged.connect(self.on_window_level_changed)
        width_label.setBuddy(self.window_width_input)
        self.auto_window_button = QPushButton("Auto Window", window_group)
        self.auto_window_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.auto_window_button.setMinimumHeight(28)
        self.auto_window_button.clicked.connect(self.on_auto_window_level)
        window_layout.addWidget(center_label)
        window_layout.addWidget(self.window_center_input, 1)
        window_layout.addWidget(width_label)
        window_layout.addWidget(self.window_width_input, 1)
        window_layout.addWidget(self.auto_window_button)
        window_group.setLayout(window_layout)

        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(window_group)
        right_layout.addWidget(self.canvas, 1)

        self.dicom_info = QTextEdit()
        self.dicom_info.setReadOnly(True)
        self.dicom_info.setMaximumHeight(150)
        right_layout.addWidget(QLabel("DICOM Information:"))
        right_layout.addWidget(self.dicom_info)

        log_header = QWidget(right_panel)
        log_header_layout = QHBoxLayout(log_header)
        log_header_layout.setContentsMargins(0, 0, 0, 0)
        log_header_layout.setSpacing(6)
        log_header_layout.addWidget(QLabel("Processing Log:", log_header))
        self.log_level_combo = QComboBox(log_header)
        self.log_level_combo.addItem("Debug", LogLevel.DEBUG)
        self.log_level_combo.addItem("Info", LogLevel.INFO)
        self.log_level_combo.addItem("Warning", LogLevel.WARNING)
        self.log_level_combo.addItem("Error", LogLevel.ERROR)
        self.log_level_combo.setCurrentIndex(1)
        self.log_level_combo.setToolTip(
            "Show log lines at this level or higher. "
            "The log does not match words in the message."
        )
        self.log_level_combo.currentIndexChanged.connect(self._on_log_level_changed)
        log_header_layout.addWidget(self.log_level_combo)
        log_header_layout.addStretch()
        self.log_header = log_header
        right_layout.addWidget(log_header)

        self.log_area = QTextEdit()
        self.log_area.setObjectName("processingLog")
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumHeight(150)
        self.log_area.setVisible(False)
        right_layout.addWidget(self.log_area)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        # Keep only the control column from being dragged to size 0.
        # setChildrenCollapsible(False) would also freeze the image pane;
        # setCollapsible is per index, so the right pane can still collapse.
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, True)
        splitter.setSizes([340, 860])
        main_layout.addWidget(splitter)
        self._freeze_left_panel_minimum()


    def _freeze_left_panel_minimum(self):
        """Floor the inner column so a short viewport scrolls instead of flattening rows.

        The minimum height is a snapshot of the layout's totalMinimumSize.
        Nothing adds widgets to this column after the window is shown.
        showEvent refreshes the floor on show only. If controls are added
        to the left column later, call this again after they are in the
        layout; otherwise the new rows stay clipped until the next show.

        The scroll area is widened to the layout's minimum width plus the
        vertical scrollbar, so a row of buttons is fully visible instead of
        sitting under a horizontal scrollbar. Growing wider is still allowed.
        Do not call this before the left layout is filled.
        """
        lay = self.left_panel.layout()
        if lay is None:
            return
        hint = lay.totalMinimumSize()
        self.left_panel.setMinimumHeight(hint.height())
        self.left_panel.setMinimumWidth(max(hint.width(), 320))

        scroll = self.left_panel_scroll
        bar_w = scroll.verticalScrollBar().sizeHint().width()
        if bar_w <= 0:
            bar_w = 16
        # A couple of pixels of slack stops an off-by-one from bringing the
        # horizontal bar back and shrinking the viewport again.
        needed = max(hint.width(), 320) + bar_w + 2 * scroll.frameWidth() + 4
        scroll.setMinimumWidth(needed)
        splitter = scroll.parentWidget()
        if isinstance(splitter, QSplitter):
            sizes = splitter.sizes()
            if len(sizes) >= 2 and sizes[0] < needed:
                extra = needed - sizes[0]
                sizes[0] = needed
                sizes[1] = max(0, sizes[1] - extra)
                splitter.setSizes(sizes)

    def showEvent(self, event):
        super().showEvent(event)
        self._freeze_left_panel_minimum()
        
    def setup_connections(self):
        """Set up internal signal connections."""
        self.mouse_move_signal.connect(self.update_cursor_info)
        # Connect Cinema and Thermostat buttons
        self.cinema_button.clicked.connect(self.generate_cinema_signal.emit)    # 新增: 生成温度图电影按钮
        self.thermostat_button.clicked.connect(self.generate_thermostat_signal.emit)    # 新增: 生成温度-时间曲线按钮
        
    # UI Event Handlers
    def on_load_baseline(self):
        """Import the reference series (old first frame)."""
        self._choose_sequence_import("baseline")

    def on_load_sequence(self):
        """Import the series to compare or play."""
        self._choose_sequence_import("sequence")

    def on_load_b0_map(self):
        if Action.LOAD_B0 not in enabled_actions(self.app_state):
            reason = block_reason(self.app_state, Action.LOAD_B0)
            if reason:
                self.show_error(reason)
            return
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Select B0 Map DICOM",
            "",
            "DICOM (*.dcm *);;All files (*)",
        )
        if file:
            self.load_b0_map_signal.emit(file)
            self.b0_correction_checkbox.setChecked(True)
                
    def on_calculate(self):
        try:
            original_temperature = self.original_temp_input.value()
            apply_gaussian = self.gaussian_filter_checkbox.isChecked()
            apply_b0_correction = self.b0_correction_checkbox.isChecked()
            apply_motion_correction = self.motion_correction_checkbox.isChecked()
            self.calculate_signal.emit(original_temperature, apply_gaussian, apply_b0_correction, apply_motion_correction)
        except ValueError:
            self.show_error("Please enter a valid number for temperature.")
            
    def on_reset(self):
        if Action.RESET not in enabled_actions(self.app_state):
            reason = block_reason(self.app_state, Action.RESET)
            if reason:
                self.show_error(reason)
            return
        # The controller clears the model, resets the widgets once, and sets
        # the status line.  A second reset_ui here replaced "All data reset"
        # with "Ready" and cleared the canvas twice.
        self.reset_signal.emit()

    def _on_registration_site_changed(self, text):
        """Enable the coarse liver checkbox only for the abdomen site.

        Leaving abdomen remembers the check.  Coming back restores it,
        including a switch Head -> Joint -> Abdomen.
        """
        site = registration_site_from_label(text)
        checked, enabled, remembered = coarse_liver_checkbox_transition(
            site,
            self.coarse_liver_checkbox.isChecked(),
            self._coarse_liver_for_abdomen,
        )
        self._coarse_liver_for_abdomen = remembered
        self.coarse_liver_checkbox.setEnabled(enabled)
        self.coarse_liver_checkbox.setChecked(checked)
        
    def on_save_temperature_map(self):
        file, _ = QFileDialog.getSaveFileName(self, "Save Temperature Map", "", "JPEG Files (*.jpg);;PNG Files (*.png)")
        if file:
            self.save_temperature_map_signal.emit(file)
            
    def on_save_temperature_data(self):
        file, _ = QFileDialog.getSaveFileName(self, "Save Temperature Data", "", 
                                              "CSV Files (*.csv);;NumPy Files (*.npy)")
        if file:
            self.save_temperature_data_signal.emit(file)
            
    def on_clear_roi(self):
        self.roi_manager.clear()
        self.roi_results.clear()
        
    def on_save_roi_stats(self):
        if self.roi_manager.stats is not None:
            file, _ = QFileDialog.getSaveFileName(self, "Save ROI Statistics", "", "Text Files (*.txt);;CSV Files (*.csv)")
            if file:
                self.save_roi_stats_signal.emit(file)
                
    # Canvas Event Handlers
    def on_canvas_press(self, event):
        if event.inaxes == self.ax:
            self.roi_manager.start_drawing(event)
            
    def on_canvas_motion(self, event):
        if event.inaxes == self.ax:
            x, y = event.xdata, event.ydata
            if x is not None and y is not None:
                self.mouse_move_signal.emit(x, y)
            if self.roi_manager.drawing:
                self.roi_manager.continue_drawing(event)
                
    def on_canvas_release(self, event):
        if event.inaxes == self.ax and event.button == 3:  # Right mouse button
            self.roi_manager.finish_drawing(event)
            
    # Display Update Methods
    def update_cursor_info(self, x, y):
        """Update cursor position and value display."""
        x_int, y_int = int(round(x)), int(round(y))
        self.cursor_label.setText(f"Position: ({x_int}, {y_int})")
        
        if self.temperature_map is not None:
            # Ensure coordinates are within bounds
            if (0 <= y_int < self.temperature_map.shape[0] and 
                0 <= x_int < self.temperature_map.shape[1]):
                value = self.temperature_map[y_int, x_int]
                self.value_label.setText(f"Temperature: {value:.2f}°C")
            else:
                self.value_label.setText("Temperature: Out of bounds")
        else:
            self.value_label.setText("Temperature: N/A")
            
    def update_temperature_display(self, temperature_map):
        """Update the temperature map display."""
        self.temperature_map = temperature_map
        
        # Clear the current figure completely
        self.figure.clear()
        
        # Create new axes
        self.ax = self.figure.add_subplot(111)
        
        try:
            # 使用窗宽窗位设置
            window_center = self.window_center_input.value()
            window_width = self.window_width_input.value()
            vmin = window_center - window_width / 2
            vmax = window_center + window_width / 2
            
            # Display temperature map with proper scaling
            im = self.ax.imshow(temperature_map, cmap='jet', vmin=vmin, vmax=vmax)
            
            # Add new colorbar with appropriate ticks
            self.colorbar = self.figure.colorbar(im, ax=self.ax)
            self.colorbar.set_label('Temperature (°C)')
            
            # Set title and labels
            self.ax.set_title('Temperature Map')
            
            # 移除坐标轴刻度，只保留图像
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            
            # Add timestamp
            time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.figure.text(0.01, 0.01, f"Generated: {time_str}", fontsize=8)
            
            # Redraw canvas
            self.canvas.draw()
            
            # Status bar only. Window edits call this again, so it is not a
            # log line. The controller records the calculation itself.
            mean_temp = np.mean(temperature_map)
            self.update_status(f"Temperature calculation complete. Mean temperature: {mean_temp:.2f}°C")
            
        except Exception as e:
            print(f"Error updating temperature display: {e}")
            self.show_error("Error updating temperature display")
        
    def update_dicom_info(self, info_text):
        """Update DICOM information display."""
        self.dicom_info.setText(info_text)
        
    def update_roi_display(self, points):
        """Update the ROI display with the given points."""
        if points is not None:
            # Clear existing ROI if any
            self.roi_manager.clear()
            
            # Set the new points
            self.roi_manager.roi_points = points
            
            # Update the display
            self.roi_manager.update_roi()
            
            # Calculate and display ROI stats if temperature map is available
            if self.temperature_map is not None:
                self.calculate_roi_stats_signal.emit()
        else:
            self.roi_manager.clear()
            
    def update_roi_stats(self, stats):
        """Update ROI statistics display."""
        self.roi_manager.stats = stats
        if stats is not None:
            text = (f"ROI Statistics:\n"
                   f"Average: {stats['average']:.2f}°C ± {stats['std_dev']:.2f}°C\n"
                   f"Min: {stats['min']:.2f}°C, Max: {stats['max']:.2f}°C\n"
                   f"Pixels: {stats['count']}")
            self.roi_results.setText(text)
        else:
            self.roi_results.clear()

    def set_frame_counts(self, real_count, imag_count, b0_count=0):
        """Keep real/imag frame counts in the status bar after a sequence load.

        Counts stay visible after the transient status message times out.
        A kind with no frames is named in ``missing``, so Cinema can be
        started only after the user can see which half of the pair is absent.
        B0 is optional and is listed only when a map was found.
        """
        real_count = int(real_count)
        imag_count = int(imag_count)
        b0_count = int(b0_count)
        parts = [f"{real_count} real", f"{imag_count} imag"]
        if b0_count > 0:
            parts.append(f"{b0_count} B0")
        missing = []
        if real_count <= 0:
            missing.append("real")
        if imag_count <= 0:
            missing.append("imag")
        text = ", ".join(parts)
        if missing:
            text += " (missing: " + ", ".join(missing) + ")"
        self.frame_count_label.setText(f"Sequence: {text}")
        self._frame_counts = (real_count, imag_count, b0_count)
        self._render_sequence_next()
        
    def update_status(self, message, timeout_ms=5000, level=None):
        """Update the status bar, and optionally the processing log.

        ``timeout_ms`` is how long the message stays visible.  ``0`` keeps it
        until the next status update, which is used for a registration warning
        that must not disappear behind "Temperature calculation complete".

        ``level`` is ``None`` or a ``LogLevel`` constant. ``None`` stays on
        the status bar only. The log does not inspect words inside
        ``message``. A bad level raises before the status bar changes.
        Progress is ``DEBUG``, finished loads, calculations, and saves are
        ``INFO``, quality warnings are ``WARNING``. Errors go through
        ``show_error``, which records ``ERROR`` without replacing the
        status line.
        """
        level = LogLevel.coerce(level)
        self.statusBar.showMessage(message, timeout_ms)
        if level is None:
            return
        self._record_log(level, message)

    def _log_threshold(self):
        combo = getattr(self, "log_level_combo", None)
        if combo is None:
            return LogLevel.INFO
        data = combo.currentData()
        if data is None:
            return LogLevel.INFO
        return LogLevel.coerce(data)

    def _record_log(self, level, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        if getattr(self, "_log_records", None) is None:
            self._log_records = []
        self._log_records.append((int(level), timestamp, message))
        dropped = []
        while len(self._log_records) > LOG_RECORD_LIMIT:
            dropped.append(self._log_records.pop(0))
        area = getattr(self, "log_area", None)
        if area is None:
            return
        threshold = self._log_threshold()
        # Drop only lines the pane was showing, from the top, and keep a
        # selection that sat in a line we kept. A full rewrite jumps the
        # cursor to the end on every later line once the cap stays full.
        for old_level, old_timestamp, old_message in dropped:
            if old_level >= threshold:
                self._drop_rendered_prefix(
                    self._format_log_line(old_level, old_timestamp, old_message)
                )
        if level < threshold:
            return
        self._append_log_line(self._format_log_line(level, timestamp, message))

    def _append_log_line(self, line):
        """Add one visible line without wiping a selection in the middle."""
        area = self.log_area
        cursor = area.textCursor()
        position = cursor.position()
        anchor = cursor.anchor()
        end_pos = max(0, area.document().characterCount() - 1)
        follow_end = position == anchor == end_pos
        writer = QTextCursor(area.document())
        writer.movePosition(QTextCursor.End)
        if area.toPlainText():
            writer.insertText("\n" + line)
        else:
            writer.insertText(line)
        if follow_end:
            area.moveCursor(QTextCursor.End)
            scrollbar = area.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        else:
            restored = area.textCursor()
            restored.setPosition(min(anchor, position))
            restored.setPosition(max(anchor, position), QTextCursor.KeepAnchor)
            area.setTextCursor(restored)
        area.setVisible(True)

    def _format_log_line(self, level, timestamp, message):
        return f"[{timestamp}] {LogLevel.name(level)}: {message}"

    def _drop_rendered_prefix(self, rendered):
        """Remove one whole log record, including any newlines inside it.

        A record such as an error with several problem lines is one entry.
        Cutting at the first newline would leave the rest of that record
        in the pane after ``_log_records`` has already forgotten it.

        A selection that stays inside a record we kept is shifted by the
        same number of characters. A selection that crossed into the
        dropped record collapses to a caret at the end that was kept, so
        it does not grow to cover the start of the next record.
        """
        area = self.log_area
        plain = area.toPlainText()
        if not plain:
            return
        if not plain.startswith(rendered):
            self._refresh_log()
            return
        remove = len(rendered)
        if len(plain) > remove and plain[remove] == "\n":
            remove += 1
        cursor = area.textCursor()
        anchor = cursor.anchor()
        position = cursor.position()
        writer = QTextCursor(area.document())
        writer.setPosition(0)
        writer.setPosition(remove, QTextCursor.KeepAnchor)
        writer.removeSelectedText()

        def kept(pos):
            if pos >= remove:
                return pos - remove
            return None

        start = kept(min(anchor, position))
        end = kept(max(anchor, position))
        if start is None and end is None:
            start = end = 0
        elif start is None:
            start = end
        elif end is None:
            end = start
        restored = area.textCursor()
        restored.setPosition(start)
        restored.setPosition(end, QTextCursor.KeepAnchor)
        area.setTextCursor(restored)
        if not area.toPlainText():
            area.setVisible(False)

    def _refresh_log(self):
        """Rebuild the pane after the filter changes or old lines are dropped."""
        area = getattr(self, "log_area", None)
        if area is None:
            return
        threshold = self._log_threshold()
        lines = [
            f"[{timestamp}] {LogLevel.name(level)}: {message}"
            for level, timestamp, message in self._log_records
            if level >= threshold
        ]
        area.setVisible(bool(lines))
        area.setPlainText("\n".join(lines))
        if lines:
            area.moveCursor(QTextCursor.End)
            scrollbar = area.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _clear_log(self):
        self._log_records = []
        area = getattr(self, "log_area", None)
        if area is None:
            return
        area.clear()
        area.setVisible(False)

    def _on_log_level_changed(self, _index=None):
        self._refresh_log()

    def show_about(self):
        """Author credit lives here, not on the main window."""
        QMessageBox.about(
            self,
            "About MR Thermometry",
            "MR Thermometry\n\n"
            "Authored by Xiaolei Zhu, zxl1412@gmail.com\n\n"
            "Not a treatment endpoint.",
        )

    def show_error(self, message):
        """Show an error message and keep it in the log at ERROR.

        The status bar is left alone so a pinned warning is not replaced
        by the dialog text.
        """
        self._record_log(LogLevel.ERROR, message)
        error_dialog = QErrorMessage(self)
        error_dialog.showMessage(message)
        
    def create_menu_bar(self):
        """Create the application menu bar."""
        menubar = self.menuBar()
        
        # File Menu
        file_menu = menubar.addMenu('File')
        
        load_menu = file_menu.addMenu('Load')
        load_baseline_action = QAction('Load Baseline Sequence', self)
        load_baseline_action.triggered.connect(self.on_load_baseline)
        load_sequence_action = QAction('Load Sequence', self)
        load_sequence_action.triggered.connect(self.on_load_sequence)
        load_b0_action = QAction('Load B0 Map DICOM', self)
        load_b0_action.triggered.connect(self.on_load_b0_map)

        load_menu.addAction(load_baseline_action)
        load_menu.addAction(load_sequence_action)
        load_menu.addAction(load_b0_action)

        # Cinema and Thermostat are not a second Load menu. File → Load is
        # the only load entry; these two live under Tools.
        cinema_action = QAction('Cinema', self)
        cinema_action.triggered.connect(self.on_cinema)
        cinema_action.setToolTip('Generate temperature map sequence movie')
        thermostat_action = QAction('Thermostat', self)
        thermostat_action.triggered.connect(self.on_thermostat)
        thermostat_action.setToolTip('Generate time-temperature curve for ROI')

        save_menu = file_menu.addMenu('Save')
        save_img_action = QAction('Save Temperature Map', self)
        save_img_action.triggered.connect(self.on_save_temperature_map)
        save_data_action = QAction('Save Temperature Data', self)
        save_data_action.triggered.connect(self.on_save_temperature_data)
        save_roi_action = QAction('Save ROI Statistics', self)
        save_roi_action.triggered.connect(self.on_save_roi_stats)
        
        save_menu.addAction(save_img_action)
        save_menu.addAction(save_data_action)
        save_menu.addAction(save_roi_action)
        
        file_menu.addSeparator()
        close_action = QAction('Close', self)
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)
        
        # Tools Menu
        tools_menu = menubar.addMenu('Tools')
        tools_menu.addAction(cinema_action)
        tools_menu.addAction(thermostat_action)
        tools_menu.addSeparator()

        roi_action = QAction('Draw ROI', self)
        roi_action.triggered.connect(lambda: self.roi_instructions.setText("Right-click and drag to draw ROI"))
        tools_menu.addAction(roi_action)
        
        clear_roi_action = QAction('Clear ROI', self)
        clear_roi_action.triggered.connect(self.on_clear_roi)
        tools_menu.addAction(clear_roi_action)
        
        # 添加ROI保存/加载子菜单
        roi_menu = tools_menu.addMenu('ROI Management')
        
        save_roi_mask_action = QAction('Save ROI Mask', self)
        save_roi_mask_action.triggered.connect(self.on_save_roi_mask)
        roi_menu.addAction(save_roi_mask_action)
        
        load_roi_mask_action = QAction('Load ROI Mask', self)
        load_roi_mask_action.triggered.connect(self.on_load_roi_mask)
        roi_menu.addAction(load_roi_mask_action)
        
        tools_menu.addSeparator()
        
        reset_action = QAction('Reset All', self)
        reset_action.triggered.connect(self.on_reset)
        tools_menu.addAction(reset_action)

        help_menu = menubar.addMenu('Help')
        about_action = QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        # One menu widget per action. Enablement still comes from the phase
        # in apply_app_state; this dict is only the list of widgets to refresh.
        self._gated_actions = {
            Action.LOAD_BASELINE: [load_baseline_action],
            Action.LOAD_SEQUENCE: [load_sequence_action],
            Action.LOAD_B0: [load_b0_action],
            Action.CINEMA: [cinema_action],
            Action.THERMOSTAT: [thermostat_action],
            Action.RESET: [reset_action],
        }

    def reset_ui(self):
        """Reset the UI elements."""
        self.original_temp_input.setValue(37.0)
        self.gaussian_filter_checkbox.setChecked(False)
        self.b0_correction_checkbox.setChecked(False)
        self.motion_correction_checkbox.setChecked(False)
        # Drop any remembered abdomen check before the combo signal runs.
        self._coarse_liver_for_abdomen = None
        self.coarse_liver_checkbox.setEnabled(True)
        self.coarse_liver_checkbox.setChecked(False)
        self.registration_site_combo.blockSignals(True)
        self.registration_site_combo.setCurrentIndex(0)  # Abdomen
        self.registration_site_combo.blockSignals(False)
        self.dicom_info.clear()
        self.roi_results.clear()
        self.temperature_map = None
        
        # Clear plot
        self.ax.clear()
        if self.colorbar is not None:
            try:
                self.colorbar.remove()
            except:
                pass
            self.colorbar = None
        self.canvas.draw()
        
        # Clear ROI - 修改这部分以避免错误
        try:
            self.roi_manager.clear()
        except Exception as e:
            print(f"Warning: Could not clear ROI: {e}")
            # 手动重置ROI管理器
            self.roi_manager = ROIManager(self)
        
        # Clear cursor info.  The sequence frame counts stay: Reset All
        # clears the two-frame images, not the loaded sequence paths.
        self.cursor_label.setText("Position: N/A")
        self.value_label.setText("Value: N/A")
        # Drop the previous study's log. The controller then records
        # "All data reset" at INFO, so the pane matches the status line.
        self._clear_log()
        self.update_status("Ready")

    def on_save_roi_mask(self):
        """Save current ROI as a mask file."""
        if not self.roi_manager.roi_points or len(self.roi_manager.roi_points) < 3:
            self.show_error("No valid ROI to save")
            return
            
        name, ok = QInputDialog.getText(self, "Save ROI", "Enter ROI name:")
        if ok and name:
            self.save_roi_mask_signal.emit(name, self.roi_manager.roi_points)
            self.update_status(f"ROI saved as '{name}'", level=LogLevel.INFO)
    
    def on_load_roi_mask(self):
        """Load a saved ROI mask."""
        # Get list of saved ROIs
        self.get_saved_rois_signal.emit()
        
    def show_roi_list(self, roi_names):
        """Display a dialog with saved ROI names and let user select one to load."""
        if not roi_names:
            self.show_error("No saved ROIs found")
            return
            
        name, ok = QInputDialog.getItem(self, "Load ROI", 
                                        "Select a saved ROI:", 
                                        roi_names, 0, False)
        if ok and name:
            self.load_roi_mask_signal.emit(name)
            
    def on_batch_load_folders(self):
        """Sequence import.  Kept so older callers still open the same dialog."""
        self._choose_sequence_import("sequence")

    def _choose_sequence_import(self, role):
        """Pick files or folders for the baseline or the sequence."""
        action = (
            Action.LOAD_BASELINE if role == "baseline" else Action.LOAD_SEQUENCE
        )
        if action not in enabled_actions(self.app_state):
            reason = block_reason(self.app_state, action)
            if reason:
                self.show_error(reason)
            return
        title = (
            "Select baseline sequence"
            if role == "baseline"
            else "Select sequence"
        )
        dialog = FolderSelectionDialog(self, title)
        if dialog.exec_() == QDialog.Accepted:
            selected_folders = dialog.get_selected_folders()
            if selected_folders:
                self.import_role = role
                self.import_component_pair = dialog.component_pair()
                self.batch_load_dicom_signal.emit(selected_folders)
                self.update_status(
                    f"Scanning {len(selected_folders)} path(s) for DICOM and NIfTI...",
                    level=LogLevel.DEBUG,
                )
            else:
                self.show_error("No folders or files selected")

    def on_window_level_changed(self):
        """Handle window/level change for temperature map display."""
        if self.temperature_map is not None:
            self.update_temperature_display(self.temperature_map)
            
    def on_auto_window_level(self):
        """Automatically set window/level based on temperature map statistics."""
        if self.temperature_map is not None:
            # Calculate appropriate window center and width based on data
            vmin, vmax = np.percentile(self.temperature_map, [2, 98])
            window_center = (vmax + vmin) / 2
            window_width = vmax - vmin
            
            # Ensure minimum width of 10°C for better visualization
            if window_width < 10:
                window_width = 10
                
            # Update window/level spinboxes
            self.window_center_input.setValue(window_center)
            self.window_width_input.setValue(window_width)
            
            # Update display
            self.update_temperature_display(self.temperature_map)
            self.update_status(
                f"Auto window: Center={window_center:.1f}°C, Width={window_width:.1f}°C",
                level=LogLevel.DEBUG,
            )
        else:
            self.show_error("No temperature map available")

    def on_batch_load_dicom(self):
        """Redirect to folder loading."""
        self.on_batch_load_folders()

    def on_cinema(self):
        """生成温度图变化电影。"""
        if not self._sequence_ready_for_cinema():
            return
            
        # 发送信号到控制器
        self.generate_cinema_signal.emit()

    def _sequence_ready_for_cinema(self):
        """Report a missing sequence, naming the kind that was not loaded."""
        real_files = getattr(self, "all_real_files", None) or []
        imag_files = getattr(self, "all_imag_files", None) or []
        if not real_files or not imag_files:
            missing = []
            if not real_files:
                missing.append("real")
            if not imag_files:
                missing.append("imag")
            self.show_error(
                "No sequence data available. Please use 'Load Sequence' first. "
                "Missing: " + ", ".join(missing) + "."
            )
            return False
        if len(real_files) < 2 or len(imag_files) < 2:
            self.show_error(
                "Need at least 2 real and 2 imaginary files for Cinema feature. "
                f"Have {len(real_files)} real and {len(imag_files)} imaginary."
            )
            return False
        return True
        
    def on_thermostat(self):
        """生成ROI温度-时间曲线。"""
        # 检查是否有温度图和ROI
        if not hasattr(self, 'temperature_sequence') or not self.roi_manager.roi_points:
            if not hasattr(self, 'temperature_sequence'):
                self.show_error("No temperature sequence available. Please run 'Cinema' first.")
            elif not self.roi_manager.roi_points:
                self.show_error("No ROI defined. Please draw an ROI first.")
            return
            
        # 发送信号到控制器
        self.generate_thermostat_signal.emit()

class FolderSelectionDialog(QDialog):
    """Pick folders and files for one baseline or sequence import."""
    def __init__(self, parent=None, title="Select sequence"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(700)
        self.setMinimumHeight(500)
        
        layout = QVBoxLayout()
        unify_layout(layout)

        hint = QLabel(
            "Add Folder or Add Files (.dcm, extensionless DICOM, .nii, "
            ".nii.gz). Hold Ctrl to select multiple paths, then OK. "
            "Folders are scanned recursively."
        )
        hint.setObjectName("dialogHint")
        hint.setWordWrap(True)
        hint.setToolTip(
            "Add Folder or Add Files (.dcm, extensionless DICOM, .nii, "
            ".nii.gz). Hold Ctrl to select multiple paths. OK imports the "
            "selection. Folders are scanned recursively; a missing .dcm "
            "suffix is still read."
        )
        layout.addWidget(hint)

        self.component_combo = QComboBox(self)
        self.component_combo.addItem("Auto (DICOM tags or filename)", None)
        self.component_combo.addItem("Real + imaginary", "real_imag")
        self.component_combo.addItem("Magnitude + phase", "magnitude_phase")
        self.component_combo.setToolTip(
            "Used when NIfTI names do not say real/imag or magnitude/phase. "
            "Two unnamed volumes are sorted by filename: first is real or "
            "magnitude, second is imaginary or phase."
        )
        layout.addWidget(self.component_combo)
        
        # 增加间距
        layout.addSpacing(10)
        
        # 文件夹列表与按钮的水平布局
        folders_layout = QHBoxLayout()
        
        # 创建文件夹列表控件
        self.folder_list = QListWidget()
        self.folder_list.setSelectionMode(QAbstractItemView.MultiSelection)
        folders_layout.addWidget(self.folder_list, 3)  # 文件夹列表占3/4宽度
        
        # 按钮的垂直布局
        buttons_layout = QVBoxLayout()
        
        # 添加文件夹按钮
        add_button = QPushButton("Add Folder")
        add_button.clicked.connect(self.add_folder)
        buttons_layout.addWidget(add_button)

        add_files_button = QPushButton("Add Files")
        add_files_button.clicked.connect(self.add_files)
        buttons_layout.addWidget(add_files_button)
        
        # 添加删除文件夹按钮
        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(self.remove_folder)
        buttons_layout.addWidget(remove_button)
        
        # 添加全选按钮
        select_all_button = QPushButton("Select All")
        select_all_button.clicked.connect(self.select_all_folders)
        buttons_layout.addWidget(select_all_button)
        
        # 添加清除选择按钮
        clear_selection_button = QPushButton("Clear Selection")
        clear_selection_button.clicked.connect(self.clear_selection)
        buttons_layout.addWidget(clear_selection_button)
        
        # 添加按钮布局到文件夹布局
        folders_layout.addLayout(buttons_layout, 1)  # 按钮占1/4宽度
        
        # 添加文件夹布局到主布局
        layout.addLayout(folders_layout)
        
        # 状态标签
        self.status_label = QLabel("Ready to select folders or files")
        layout.addWidget(self.status_label)
        
        # 确认和取消按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.validate_and_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
        self.setLayout(layout)
        
    def add_folder(self):
        """添加单个文件夹到列表"""
        folder = QFileDialog.getExistingDirectory(self, "Select DICOM Folder")
        if folder:
            # 检查是否已在列表中
            items = [self.folder_list.item(i).text() for i in range(self.folder_list.count())]
            if folder not in items:
                self.folder_list.addItem(folder)
                self.status_label.setText(f"Added folder: {folder}")
                # 自动选择新添加的文件夹
                self.folder_list.item(self.folder_list.count() - 1).setSelected(True)

    def add_files(self):
        """Add DICOM or NIfTI files.  DICOM does not need a .dcm suffix."""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select DICOM or NIfTI files",
            "",
            "Images (*.dcm *.nii *.nii.gz *);;All files (*)",
        )
        items = [self.folder_list.item(i).text() for i in range(self.folder_list.count())]
        added = 0
        for path in files:
            if path not in items:
                self.folder_list.addItem(path)
                self.folder_list.item(self.folder_list.count() - 1).setSelected(True)
                items.append(path)
                added += 1
        if added:
            self.status_label.setText(f"Added {added} file(s)")
    
    def remove_folder(self):
        """从列表中删除选定的文件夹"""
        selected_items = self.folder_list.selectedItems()
        if not selected_items:
            self.status_label.setText("No folders selected to remove")
            return
            
        for item in selected_items:
            row = self.folder_list.row(item)
            self.folder_list.takeItem(row)
            
        self.status_label.setText(f"Removed {len(selected_items)} folder(s)")
    
    def select_all_folders(self):
        """选择列表中的所有文件夹"""
        for i in range(self.folder_list.count()):
            self.folder_list.item(i).setSelected(True)
        
        self.status_label.setText(f"Selected all {self.folder_list.count()} folder(s)")
    
    def clear_selection(self):
        """清除所有选择"""
        for i in range(self.folder_list.count()):
            self.folder_list.item(i).setSelected(False)
            
        self.status_label.setText("Cleared all selections")
    
    def validate_and_accept(self):
        """验证选择并接受对话框"""
        selected_folders = self.get_selected_folders()
        if not selected_folders:
            self.status_label.setText("Please select at least one folder or file")
            return
            
        self.accept()

    def component_pair(self):
        """NIfTI pair choice, or None to follow tags and filenames."""
        return self.component_combo.currentData()
    
    def get_selected_folders(self):
        """获取所有选择的文件夹和文件"""
        return [self.folder_list.item(i).text() for i in range(self.folder_list.count()) 
                if self.folder_list.item(i).isSelected()]
