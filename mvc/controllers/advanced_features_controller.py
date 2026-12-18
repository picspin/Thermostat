 # mvc/controllers/advanced_features_controller.py

import os
import threading
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QLabel,
    QFileDialog, QProgressBar, QMessageBox, QWidget,
)
from PyQt5.QtCore import Qt, QTimer
from mvc.controllers.app_phase import commit, current_state, refuse
from mvc.controllers.background_work import BackgroundCall
from mvc.models.app_state import Action, Event, allows, block_reason
from mvc.models.registration import (
    RegistrationConfig,
    body_part_from_view,
    coarse_liver_available,
    coarse_liver_requested,
    config_for_body_part,
    with_coarse_liver_mask,
)
from mvc.models.thermal_dose import (
    CONSECUTIVE_PAIR_DOSE_MESSAGE,
    ThermalDoseError,
    calculate_cinema_cem43,
)
from mvc.views.thermal_dose_dialog import create_thermal_dose_dialog, roi_mask_from_points
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
import matplotlib.animation as animation

class _DialogStillOpen(RuntimeError):
    """This attempt already logged a close that left the dialog open.

    The handler retries that close without logging it again.  The type,
    not the message text, is what marks the retry.
    """


class AdvancedFeaturesController:
    """Controller for advanced features like Cinema and Thermostat."""
    
    def __init__(self, view, cinema_model, thermostat_model, registrar=None,
                 registration_config=None):
        """Initialize with references to view and models.

        ``registrar`` and ``registration_config`` are optional.  The GUI
        passes the thermometry controller's registrar and its
        liver-respiratory config, so a checked motion-correction box
        registers every later frame to the first frame with that preset.
        If the caller omits the registrar, ``CinemaModel`` creates one and,
        when no config was passed either, uses the same preset.  The
        sequence still does not register unless that checkbox is checked.
        "Use coarse liver ROI" is a second checkbox.  It stays off by
        default and, when checked, replaces only the mask.
        """
        self.view = view
        self.cinema_model = cinema_model
        self.thermostat_model = thermostat_model
        self.registrar = registrar
        self.registration_config = registration_config
        self._cinema_job = None
        self._cinema_stop = None
        
        # Connect signals
        self.connect_signals()
    
    def connect_signals(self):
        """Connect view signals to controller methods."""
        self.view.generate_cinema_signal.connect(self.generate_cinema)
        self.view.generate_thermostat_signal.connect(self.generate_thermostat)
        
        # Connect model signals
        self.cinema_model.calculation_progress.connect(self.update_cinema_progress)
        self.cinema_model.calculation_complete.connect(self.show_cinema_dialog)
        self.cinema_model.error_occurred.connect(self.view.show_error)
        
        self.thermostat_model.calculation_complete.connect(self.show_thermostat_dialog)
        self.thermostat_model.error_occurred.connect(self.view.show_error)
    
    def generate_cinema(self):
        """Generate a temperature map movie from sequence data."""
        # Only this call's successful CINEMA_STARTED may be finished here.
        # allows(CINEMA_FINISHED) is also true for a Cinema that was already
        # running, and an error before this call enters must not end that one.
        entered = False
        try:
            # Check if we have sequence files from Load Sequence.
            real_files = getattr(self.view, "all_real_files", None) or []
            imag_files = getattr(self.view, "all_imag_files", None) or []
            if not real_files or not imag_files:
                missing = []
                if not real_files:
                    missing.append("real")
                if not imag_files:
                    missing.append("imag")
                self.view.show_error(
                    "No sequence data available. Please use 'Load Sequence' first. "
                    "Missing: " + ", ".join(missing) + "."
                )
                return
            
            if len(real_files) < 2 or len(imag_files) < 2:
                self.view.show_error(
                    "Need at least 2 real and 2 imaginary files for Cinema feature. "
                    f"Have {len(real_files)} real and {len(imag_files)} imaginary."
                )
                return
                
            # Get processing options from view
            original_temperature = self.view.original_temp_input.value()
            apply_gaussian = self.view.gaussian_filter_checkbox.isChecked()
            apply_b0_correction = self.view.b0_correction_checkbox.isChecked()
            apply_motion_correction = self.view.motion_correction_checkbox.isChecked()
            
            phase = current_state(self.view)
            if (
                (self._cinema_job is not None and self._cinema_job.running())
                or not allows(phase, Event.CINEMA_STARTED)
            ):
                self.view.show_error(
                    block_reason(phase, Action.CINEMA)
                    or "A temperature sequence is already running"
                )
                return

            # The progress dialog is non-modal, so the old WindowModal lock
            # no longer blocks the main window.  The phase, not a button
            # snapshot, refuses a second sequence load or a two-frame
            # calculation until this worker finishes.  Cancel still only
            # drops frames that have not been stored.  Do not start the
            # worker unless the phase actually entered CINEMA_RUNNING.
            # Set before commit so a later error in this call still finishes
            # a Cinema that really started.  If the refresh itself raises,
            # commit rolls the phase back and this except's CINEMA_FINISHED
            # is a no-op; the rollback is what clears the stuck phase.
            # Nothing between the allows() check above and commit re-enters.
            entered = True
            started = commit(self.view, Event.CINEMA_STARTED)
            if not started.applied:
                entered = False
                self.view.show_error("A temperature sequence is already running")
                return

            # A previous close() may have left the dialog open.  Close that
            # one before replacing the reference.  If it still will not
            # close, keep it: assigning a new dialog would orphan it.
            # First try logs.  A retry in the handler below stays quiet.
            self._close_cinema_progress(log=True)
            if getattr(self, "progress_dialog", None) is not None:
                raise _DialogStillOpen(
                    "Could not close the previous Cinema progress dialog"
                )
            # Create progress dialog.  The sequence itself runs on a worker,
            # so this dialog can paint and its Cancel button can be clicked.
            # Cancel stops before the next frame; it does not change a frame
            # that was already registered.
            self.progress_dialog = QDialog(self.view)
            self.progress_dialog.setWindowTitle("Generating Temperature Sequence")
            self.progress_dialog.setFixedSize(400, 140)
            # Non-modal: registration and the sequence stay on the worker,
            # and the main window can still be used.  Cancel stops before
            # the next frame and does not rewrite frames already stored.
            self.progress_dialog.setWindowModality(Qt.NonModal)
            self.progress_dialog.setModal(False)
            
            layout = QVBoxLayout(self.progress_dialog)
            
            self.progress_label = QLabel("Processing temperature maps...")
            layout.addWidget(self.progress_label)
            
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, len(real_files) - 1)
            self.progress_bar.setValue(0)
            layout.addWidget(self.progress_bar)

            cancel_button = QPushButton("Cancel")
            cancel_button.clicked.connect(self._request_cinema_cancel)
            layout.addWidget(cancel_button)
            self.progress_dialog.rejected.connect(self._request_cinema_cancel)
            
            # Show progress dialog
            self.progress_dialog.show()
            
            # Calculate temperature maps for the sequence
            self.view.update_status("Generating temperature map sequence...")
            self._cinema_stop = threading.Event()
            if self._cinema_job is None:
                self._cinema_job = BackgroundCall()

            # The checkbox is read on this thread.  The worker only receives
            # the resulting config, and the stored preset is not mutated.
            registration_config = self._registration_config_for_run()

            def work():
                return self.cinema_model.calculate_temperature_sequence(
                    real_files,
                    imag_files,
                    original_temperature,
                    apply_gaussian,
                    apply_b0_correction,
                    apply_motion_correction=apply_motion_correction,
                    registrar=self.registrar,
                    registration_config=registration_config,
                    stop_event=self._cinema_stop,
                )

            self._cinema_job.start(
                work,
                self._cinema_finished,
                self._cinema_failed,
            )
            
        except Exception as e:
            import traceback
            # The dialog-still-open error was already traced by that close.
            # Any other failure is traced here, and its close is a first try.
            retry = isinstance(e, _DialogStillOpen)
            if not retry:
                traceback.print_exc()
            # An error before this call entered Cinema must not finish a
            # sequence that was already running.
            if entered:
                commit(self.view, Event.CINEMA_FINISHED)
                self._close_cinema_progress(log=not retry)
            self.view.show_error(f"Error generating cinema: {str(e)}")

    def _registration_config_for_run(self):
        """Config for this sequence.

        The body part combo selects the preset.  The coarse liver
        checkbox is only honored for abdomen.  A missing config uses
        the fallback CinemaModel would have built: the liver preset
        when this controller also has no registrar, and the historical
        Mattes B-spline when the caller brought a registrar but no
        config.  Passing that object in means CinemaModel does not
        replace it.
        """
        body = body_part_from_view(self.view)
        requested = (
            coarse_liver_requested(self.view) and coarse_liver_available(body)
        )
        if not requested:
            return config_for_body_part(self.registration_config, body)
        if self.registration_config is not None:
            return with_coarse_liver_mask(self.registration_config, True)
        # ``requested`` is true only when the site is abdomen, so a
        # missing config uses the abdomen fallback.  Head and joint
        # return above, from ``config_for_body_part``.
        return with_coarse_liver_mask(
            None, True, fallback=self._abdomen_fallback()
        )

    def _abdomen_fallback(self):
        """Abdomen config used when the coarse liver mask was requested
        and nothing was stored.

        No registrar means the liver preset.  A registrar without a
        config means the historical Mattes B-spline, which is what
        ``CinemaModel`` would have used.
        """
        if self.registrar is None:
            return RegistrationConfig.liver_respiratory()
        return RegistrationConfig()

    def _request_cinema_cancel(self):
        """Stop before the next frame.  The current frame is left as it is."""
        if self._cinema_stop is not None:
            self._cinema_stop.set()
        if getattr(self, "progress_label", None) is not None:
            self.progress_label.setText("Cancelling after the current frame...")

    def _cinema_finished(self, sequence):
        """Close the progress dialog if the sequence did not open the player.

        ``calculation_complete`` already opens the player when the model
        returns a list.  An early ``None`` does not emit that signal.
        """
        commit(self.view, Event.CINEMA_FINISHED)
        if sequence is None:
            self._close_cinema_progress()

    def _cinema_failed(self, message):
        commit(self.view, Event.CINEMA_FINISHED)
        try:
            self._close_cinema_progress()
        except Exception:
            import traceback
            traceback.print_exc()
        self.view.show_error(f"Error generating cinema: {message}")

    def _close_cinema_progress(self, log=True):
        dialog = getattr(self, "progress_dialog", None)
        if dialog is None:
            return
        try:
            dialog.blockSignals(True)
        except Exception:
            if log:
                import traceback
                traceback.print_exc(chain=False)
        try:
            dialog.close()
        except Exception:
            if log:
                import traceback
                traceback.print_exc(chain=False)
            # Leave the reference so a later finish or failure can try again.
            return
        self.progress_dialog = None
    
    def update_cinema_progress(self, current, total):
        """Update progress dialog."""
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setValue(current)
            self.progress_label.setText(f"Processing temperature maps... ({current+1}/{total})")
    
    def show_cinema_dialog(self, temperature_sequence):
        """Show cinema dialog with the calculated temperature sequence."""
        # Same close path as cancel and failure, including a dialog whose
        # previous close() raised and is still referenced.
        self._close_cinema_progress()
        
        # Store the temperature sequence in the view for later use by thermostat
        self.view.temperature_sequence = temperature_sequence
        
        # Check if we have valid data
        if not temperature_sequence or all(t is None for t in temperature_sequence):
            self.view.show_error("Failed to generate temperature maps for the sequence.")
            return

        # This run now owns the stored sequence.  A dose warning below is
        # modal, and the user can close the previous player while it is up.
        # That close must not clear the sequence this run just calculated.
        # An all-missing sequence returned above and did not take ownership.
        self._cinema_generation = getattr(self, "_cinema_generation", 0) + 1
        generation = self._cinema_generation

        # CEM43 uses the finished sequence.  A missing AcquisitionTime is
        # reported and does not block the temperature cinema that follows.
        self._show_thermal_dose(temperature_sequence)
        
        # Create dialog for cinema display
        cinema_dialog = QDialog(self.view)
        cinema_dialog.setWindowTitle("Temperature Map Cinema")
        cinema_dialog.setMinimumSize(800, 600)
        
        # Create layout
        layout = QVBoxLayout(cinema_dialog)
        
        # Create matplotlib figure for animation
        fig, ax = plt.subplots()
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        
        # Add navigation toolbar
        toolbar = NavigationToolbar(canvas, cinema_dialog)
        layout.addWidget(toolbar)
        
        # Add slider controls
        slider_layout = QHBoxLayout()
        
        # Frame slider
        frame_slider = QSlider(Qt.Horizontal)
        frame_slider.setMinimum(0)
        frame_slider.setMaximum(len(temperature_sequence) - 1)
        frame_slider.setValue(0)
        frame_slider.setTickPosition(QSlider.TicksBelow)
        frame_slider.setTickInterval(1)
        
        # Frame counter label
        frame_label = QLabel(f"Frame: 1/{len(temperature_sequence)}")
        
        slider_layout.addWidget(QLabel("Frame:"))
        slider_layout.addWidget(frame_slider)
        slider_layout.addWidget(frame_label)
        
        layout.addLayout(slider_layout)
        
        # Add control buttons
        button_layout = QHBoxLayout()
        
        play_button = QPushButton("Play")
        stop_button = QPushButton("Stop")
        save_button = QPushButton("Save Video")
        
        button_layout.addWidget(play_button)
        button_layout.addWidget(stop_button)
        button_layout.addWidget(save_button)
        
        layout.addLayout(button_layout)
        
        # Get window/level settings from main view
        window_center = self.view.window_center_input.value()
        window_width = self.view.window_width_input.value()
        vmin = window_center - window_width / 2
        vmax = window_center + window_width / 2
        
        # Initialize the plot with first frame
        im = ax.imshow(temperature_sequence[0], cmap='jet', vmin=vmin, vmax=vmax)
        colorbar = fig.colorbar(im, ax=ax)
        colorbar.set_label('Temperature (°C)')
        ax.set_title(f'Temperature Map - Frame 1/{len(temperature_sequence)}')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Animation control variables
        animation_running = False
        current_frame = 0
        
        # Function to update frame
        def update_frame(frame_idx):
            if frame_idx < len(temperature_sequence):
                im.set_array(temperature_sequence[frame_idx])
                ax.set_title(f'Temperature Map - Frame {frame_idx+1}/{len(temperature_sequence)}')
                frame_slider.setValue(frame_idx)
                frame_label.setText(f"Frame: {frame_idx+1}/{len(temperature_sequence)}")
                canvas.draw_idle()
                return [im]
            return []
        
        # Timer for manual animation
        timer = QTimer()
        timer.setInterval(500)  # 500ms interval (2 fps)
        
        def timer_update():
            nonlocal current_frame
            current_frame = (current_frame + 1) % len(temperature_sequence)
            update_frame(current_frame)
        
        timer.timeout.connect(timer_update)
        
        # Slider change event
        def on_slider_change():
            nonlocal current_frame
            current_frame = frame_slider.value()
            update_frame(current_frame)
        
        # Connect slider
        frame_slider.valueChanged.connect(on_slider_change)
        
        # Play/Stop functions
        def start_animation():
            nonlocal animation_running
            if not animation_running:
                animation_running = True
                timer.start()
                play_button.setText("Pause")
        
        def stop_animation():
            nonlocal animation_running
            if animation_running:
                animation_running = False
                timer.stop()
                play_button.setText("Play")
        
        # Toggle play/pause
        def toggle_play():
            nonlocal animation_running
            if animation_running:
                stop_animation()
            else:
                start_animation()
        
        # Save video function
        def save_video():
            file_path, _ = QFileDialog.getSaveFileName(
                cinema_dialog, "Save Video", "", "MP4 Files (*.mp4);;GIF Files (*.gif)"
            )
            
            if file_path:
                # Stop any running animation
                stop_animation()
                
                # Get current window/level settings
                window_center = self.view.window_center_input.value()
                window_width = self.view.window_width_input.value()
                vmin = window_center - window_width / 2
                vmax = window_center + window_width / 2
                
                # Save video using model
                success = self.cinema_model.save_sequence_video(
                    file_path, fps=2, vmin=vmin, vmax=vmax
                )
                
                if success:
                    self.view.update_status(f"Video saved to {file_path}")
                else:
                    self.view.show_error("Failed to save video")
        
        # Connect buttons
        play_button.clicked.connect(toggle_play)
        stop_button.clicked.connect(stop_animation)
        save_button.clicked.connect(save_video)
        
        # Memory management - clear sequence data when dialog is closed.
        # Only the player from the latest run may clear.  An older modeless
        # player can close after a new sequence has already been stored.
        def on_cinema_dialog_close():
            stop_animation()
            plt.close(fig)
            if getattr(self, "_cinema_generation", None) != generation:
                return
            self.cinema_model.clear_sequence()
            if getattr(self, "_cinema_dialog", None) is cinema_dialog:
                self._cinema_dialog = None
            
        cinema_dialog.finished.connect(on_cinema_dialog_close)

        # show(), not exec_().  exec_() is application-modal, so it would
        # block the CEM43 dialog and the main view.  The dose window is
        # modeless on purpose: an ROI can be drawn and its curves refreshed
        # while the player is open.  Keep a Python reference; show() returns.
        previous_player = getattr(self, "_cinema_dialog", None)
        self._cinema_dialog = cinema_dialog
        cinema_dialog.setWindowModality(Qt.NonModal)
        if previous_player is not None and previous_player is not cinema_dialog:
            previous_player.close()
        cinema_dialog.show()
        cinema_dialog.raise_()
        cinema_dialog.activateWindow()

    def _show_thermal_dose(self, temperature_sequence):
        """Show the CEM43 map, ROI temperature, and cumulative dose.

        The calculation is the independent thermal-dose module.  Failure
        stops that display and says why; it does not invent equal spacing
        and it does not change the temperature sequence.
        """
        # Drop a dose window from an earlier sequence before deciding.  A
        # refusal must not leave the previous numbers on screen.
        self._close_thermal_dose_dialog()
        # Consecutive-pair maps are baseline plus the adjacent change.
        # CEM43(T) is exponential in T, so displaying that number is not a
        # small bias.  Refuse it instead of warning next to a wrong dose.
        if not getattr(self.cinema_model, "motion_correction_applied", False):
            self._report_dose_failure(CONSECUTIVE_PAIR_DOSE_MESSAGE)
            return
        masks = getattr(self.cinema_model, "validity_sequence", None)
        if masks is not None and len(masks) != len(temperature_sequence):
            self._report_dose_failure(
                "The low-signal masks do not match the temperature sequence. "
                "CEM43 was not calculated, and equal spacing was not assumed."
            )
            return
        # Cinema clears its own lists when the player closes.  Keep the maps
        # and masks here so "Update ROI curves" still works afterwards.
        held_maps = list(temperature_sequence)
        held_masks = None if masks is None else list(masks)

        def calculate():
            return calculate_cinema_cem43(
                real_sources=getattr(self.view, "all_real_files", None),
                imag_sources=getattr(self.view, "all_imag_files", None),
                temperature_maps=held_maps,
                valid_masks=held_masks,
                roi_mask=self._roi_mask_for_sequence(held_maps),
            )

        try:
            result = calculate()
        except ThermalDoseError as exc:
            self._report_dose_failure(str(exc))
            return
        except Exception as exc:
            self._report_dose_failure(f"CEM43 was not calculated: {exc}")
            return
        self.view.update_status(
            f"CEM43 calculated from AcquisitionTime. {self._dose_status(result)}",
            timeout_ms=0,
        )
        try:
            dialog = create_thermal_dose_dialog(
                self.view,
                result,
                recalculate=calculate,
            )
            # Modeless, and the cinema player is modeless too.  An ROI can
            # be drawn on the main view and these curves refreshed while
            # the player is open.  The maps here are copies, so closing the
            # player (which clears the cinema sequence) does not blank them.
            dialog.setWindowModality(Qt.NonModal)
            self._thermal_dose_dialog = dialog
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            self._report_dose_failure(f"CEM43 was not displayed: {exc}")

    def _roi_mask_for_sequence(self, temperature_sequence):
        shape = None
        for temperature in temperature_sequence:
            if temperature is not None:
                shape = np.shape(temperature)
                break
        if shape is None or len(shape) != 2:
            return None
        manager = getattr(self.view, "roi_manager", None)
        if manager is None:
            return None
        mask = getattr(manager, "mask", None)
        if mask is not None and np.shape(mask) == shape:
            mask = np.asarray(mask, dtype=bool)
            # An empty raster is "no ROI", not a failed dose.  The map can
            # still be shown, and the curves stay absent.
            if not np.any(mask):
                return None
            return mask
        points = getattr(manager, "roi_points", None) or []
        if len(points) < 3:
            return None
        raster = roi_mask_from_points(points, shape)
        if raster is None or not np.any(raster):
            return None
        return raster

    def _close_thermal_dose_dialog(self):
        previous = getattr(self, "_thermal_dose_dialog", None)
        if previous is not None:
            previous.close()
            self._thermal_dose_dialog = None

    def _report_dose_failure(self, message):
        """Report a dose failure without inventing a CEM43 map.

        A real window gets a modal warning so the cinema player cannot cover
        it.  Tests that use a plain fake view only record the message.
        """
        self.view.update_status(message, timeout_ms=0)
        if isinstance(self.view, QWidget):
            QMessageBox.warning(self.view, "CEM43 thermal dose", message)
            return
        show_error = getattr(self.view, "show_error", None)
        if show_error is not None:
            show_error(message)

    @staticmethod
    def _dose_status(result):
        if np.isfinite(result.map_max_cem43):
            return f"Map maximum {result.map_max_cem43:.3f} CEM43."
        return "No valid voxels were accumulated."
    
    def generate_thermostat(self):
        """Generate time-temperature curve for the selected ROI.

        Refused while Cinema is running.  The curve reads the sequence this
        run is still filling; opening it mid-run would mix a previous
        sequence with the one in progress.
        """
        if refuse(self.view, Action.THERMOSTAT):
            return
        try:
            # Check if we have temperature sequence data
            if not hasattr(self.view, 'temperature_sequence') or not self.view.temperature_sequence:
                self.view.show_error("No temperature sequence available. Please run Cinema first.")
                return
                
            # Check if we have a valid ROI
            if not self.view.roi_manager.roi_points or len(self.view.roi_manager.roi_points) < 3:
                self.view.show_error("No valid ROI defined. Please draw an ROI first.")
                return
                
            # Make sure ROI mask is calculated
            self.view.roi_manager.calculate_mask()
            if self.view.roi_manager.mask is None:
                self.view.show_error("Failed to create ROI mask.")
                return
                
            # Calculate temperature curve for ROI
            self.view.update_status("Calculating ROI temperature curve...")
            self.thermostat_model.calculate_roi_temperature_curve(
                self.view.temperature_sequence,
                self.view.roi_manager.mask
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.show_error(f"Error generating thermostat: {str(e)}")
    
    def show_thermostat_dialog(self, roi_temp_data):
        """Show thermostat dialog with the calculated temperature curve."""
        if not roi_temp_data:
            self.view.show_error("Failed to calculate temperature curve.")
            return
            
        # Create dialog
        thermostat_dialog = QDialog(self.view)
        thermostat_dialog.setWindowTitle("ROI Temperature-Time Curve")
        thermostat_dialog.setMinimumSize(800, 600)
        
        # Create layout
        layout = QVBoxLayout(thermostat_dialog)
        
        # Create matplotlib figure
        fig, ax = plt.subplots()
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        
        # Add navigation toolbar
        toolbar = NavigationToolbar(canvas, thermostat_dialog)
        layout.addWidget(toolbar)
        
        # Add save button
        button_layout = QHBoxLayout()
        save_button = QPushButton("Save Data")
        button_layout.addWidget(save_button)
        layout.addLayout(button_layout)
        
        # Plot temperature curve with error bars
        time_points = roi_temp_data['time_points']
        mean_temps = roi_temp_data['mean_temps']
        std_devs = roi_temp_data['std_devs']
        min_temps = roi_temp_data['min_temps']
        max_temps = roi_temp_data['max_temps']
        
        # Plot mean temperature with error bars
        ax.errorbar(time_points, mean_temps, yerr=std_devs, fmt='o-', 
                   capsize=5, label='Mean ± Std Dev', color='blue')
        
        # Plot min/max as shaded area
        ax.fill_between(time_points, min_temps, max_temps, alpha=0.2, 
                       color='blue', label='Min-Max Range')
        
        # Set labels and title
        ax.set_xlabel('Frame Number')
        ax.set_ylabel('Temperature (°C)')
        ax.set_title('ROI Temperature vs. Time')
        ax.grid(True)
        ax.legend()
        
        # Function to save data
        def save_data():
            file_path, _ = QFileDialog.getSaveFileName(
                thermostat_dialog, "Save Temperature Data", "", "CSV Files (*.csv)"
            )
            
            if file_path:
                success = self.thermostat_model.save_temperature_curve_data(file_path)
                if success:
                    self.view.update_status(f"Temperature curve data saved to {file_path}")
                else:
                    self.view.show_error("Failed to save temperature curve data")
        
        # Connect save button
        save_button.clicked.connect(save_data)
        
        # Memory management - clear data when this dialog is still current.
        def on_thermostat_dialog_close():
            # Only the dialog that still owns the curve may drop it.  A
            # newer non-modal curve can open while this one is closing.
            if getattr(self, "_thermostat_dialog", None) is not thermostat_dialog:
                return
            self.thermostat_model.clear_data()
            self._thermostat_dialog = None
            
        thermostat_dialog.finished.connect(on_thermostat_dialog_close)

        # show(), not exec_().  exec_() would block the main window, the
        # Cinema player, and CEM43 ROI refresh.  The parent keeps the dialog
        # alive; the attribute covers a view that is not a QObject parent.
        previous = getattr(self, "_thermostat_dialog", None)
        self._thermostat_dialog = thermostat_dialog
        if previous is not None and previous is not thermostat_dialog:
            previous.blockSignals(True)
            previous.close()
            # close() only hides a non-modal dialog.  Drop it so repeated
            # curve refreshes do not keep every previous window alive.
            delete_later = getattr(previous, "deleteLater", None)
            if callable(delete_later):
                delete_later()
        thermostat_dialog.setWindowModality(Qt.NonModal)
        thermostat_dialog.setModal(False)
        thermostat_dialog.show()
 