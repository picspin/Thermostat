# mvc/models/cinema_model.py

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import os
import cv2
from datetime import datetime
import gc
from mvc.models.registration import RegistrationConfig, SimpleITKRegistrar
from mvc.models.thermometry_model import load_echo_stack

def _frame_was_corrected(note):
    """True when a polynomial was actually subtracted on that frame.

    A fat attempt that failed and then fell back to the tissue reference
    still says "not applied" for the fat step.  That frame counts as
    corrected because the tissue polynomial was subtracted.
    """

    return "polynomial subtracted" in (note or "")


def _summarize_drift_notes(notes, frame_count):
    """One status line for a cinema run.

    Only frames that kept their original phase count as not applied.
    Order changes and uniform-phase removals are counted across the run,
    so an early warning is not dropped when the last frame is quiet.
    A run that subtracted on every frame with no warning keeps the last
    frame's note.  Options that were off produce no notes, and the
    summary stays empty.
    """

    if not notes or frame_count <= 0:
        return ""
    refused = [note for note in notes if not _frame_was_corrected(note)]
    lowered = sum("lowered from 2 to 1" in note for note in notes)
    uniform = sum("uniform phase" in note for note in notes)
    parts = []
    if refused:
        parts.append(
            "Drift or water–fat calibration was not applied on "
            f"{len(refused)}/{frame_count} frames. {refused[0]}"
        )
    if lowered:
        parts.append(
            f"Order lowered from 2 to 1 on {lowered}/{frame_count} frames."
        )
    if uniform:
        parts.append(
            "A uniform reference phase was removed on "
            f"{uniform}/{frame_count} frames."
        )
    if parts:
        return " ".join(parts)
    return notes[-1]


def drift_summary_timeout_ms(summary):
    """0 keeps a refusal or a warning on screen.  A plain success uses 5 s."""

    text = summary or ""
    sticky = (
        "not applied on" in text
        or "not subtracted" in text
        or "lowered from 2 to 1 on" in text
        or "uniform reference phase" in text
    )
    return 0 if sticky else 5000


def _echo_stack_at(echo_stacks, index):
    if not echo_stacks or index is None or index < 0 or index >= len(echo_stacks):
        return None
    return load_echo_stack(echo_stacks[index])


def _reject_registration(result):
    """Return a short reason to drop a frame, or None to keep the warp.

    A warning that still increases the error, or a folded warp, is not a
    usable correction.  The raw ITK text stays in the log, not the signal.
    """
    if result.status == "failed" or result.warped_real is None:
        return _short_registration_failure(result.message)
    if (
        np.isfinite(result.mae_before)
        and np.isfinite(result.mae_after)
        and result.mae_after > result.mae_before
    ):
        return "the warp increased the image error"
    if np.isfinite(result.folding_ratio) and result.folding_ratio > 0.05:
        return "the warp folded the image"
    return None


def _short_registration_failure(message):
    text = message or "registration failed"
    if "physical space" in text:
        return "the overlap check saw inconsistent image spacing"
    if "VirtualSampledPointSet" in text:
        return "the similarity metric had no usable samples"
    if "ITK ERROR" in text or "/tmp/" in text or len(text) > 160:
        return "registration failed"
    return text


class CinemaModel(QObject):
    """Model for generating temperature map sequence movies."""
    
    # Define signals
    calculation_progress = pyqtSignal(int, int)  # Signal to emit progress (current, total)
    calculation_complete = pyqtSignal(list)      # Signal to emit when sequence calculation is complete
    error_occurred = pyqtSignal(str)             # Signal to emit when an error occurs
    
    def __init__(self, thermometry_model):
        """Initialize with reference to the main thermometry model."""
        super().__init__()
        self.thermometry_model = thermometry_model
        self.temperature_sequence = []
        # Parallel to temperature_sequence.  True where that frame's voxel
        # had enough signal to be accumulated into CEM43.  This does not
        # change the temperature values or the registration.
        self.validity_sequence = []
        # Set for the run that produced temperature_sequence.  False means
        # the maps are consecutive-pair changes, not absolute temperature.
        self.motion_correction_applied = False
        # Empty when drift and fat reference were off.  A run that
        # subtracted a polynomial on every frame keeps the last frame's
        # note, plus counts if any frame lowered the order or removed a
        # uniform phase.
        self.drift_summary = ""
        
    def calculate_temperature_sequence(self, real_files, imag_files, original_temperature=37.0, 
                                      apply_gaussian=False, apply_b0_correction=False,
                                      apply_drift_correction=False,
                                      apply_motion_correction=False, registrar=None,
                                      registration_config=None, stop_event=None,
                                      drift_order=2, apply_fat_reference=False,
                                      drift_exclude_mask=None, echo_stacks=None):
        """Calculate temperature maps for a sequence of real/imaginary file pairs.

        Motion correction is off unless ``apply_motion_correction`` is passed.
        When it is on, every later frame is registered to the first frame and
        the corrected copy is used for that pair only.  Consecutive-pair
        registration is intentionally not the default: its error would
        accumulate along the sequence.  A frame whose images fail to load, or
        whose registration fails or makes the image worse, is stored as
        ``None``.  The previous frame is not reused, and earlier results are
        left unchanged.

        If ``registrar`` is omitted, a ``SimpleITKRegistrar`` is created here.
        If ``registration_config`` is also omitted, that registrar uses
        ``RegistrationConfig.liver_respiratory()``, the same preset as the
        single-case checkbox.  A caller that passes its own registrar and no
        config still gets the historical single-stage Mattes MI B-spline,
        because that default lives on ``register_complex``.

        ``stop_event`` is optional.  When it is set, the loop stops before
        the next frame.  The frame already in progress finishes, and frames
        already stored are kept.  Leaving it unset does not change the result.

        Each stored frame also keeps a copy of ``valid_temperature_mask``
        when the thermometry model has one.  CEM43 uses that mask to skip
        low-signal voxels.  The mask is not used by registration, and the
        temperature values themselves are not changed.
        """
        if len(real_files) < 2 or len(imag_files) < 2:
            self.error_occurred.emit("Need at least 2 real and 2 imaginary files for sequence calculation")
            return None
        
        # Clear previous sequence.  The validity masks are bookkeeping for
        # CEM43; they are not part of the registration.
        self.temperature_sequence = []
        self.validity_sequence = []
        # True only when every later frame is compared with the first phase.
        # Consecutive-pair maps stay as they are; CEM43 must not treat them
        # as absolute temperature.  This flag does not change the warp.
        self.motion_correction_applied = bool(apply_motion_correction)
        self.drift_summary = ""
        drift_notes = []
        
        # Calculate total number of pairs
        total_pairs = len(real_files) - 1
        
        if apply_motion_correction and registrar is None:
            registrar = SimpleITKRegistrar()
            if registration_config is None:
                registration_config = RegistrationConfig.liver_respiratory()

        # With motion correction the fixed image is always the first frame.
        # It is loaded once.  Registering each frame to the previous frame
        # would let the correction error accumulate, so that is not done.
        if apply_motion_correction:
            if not self.thermometry_model.load_real1_dicom(real_files[0]):
                self.error_occurred.emit("Failed to load the baseline real frame")
                return None
            if not self.thermometry_model.load_imag1_dicom(imag_files[0]):
                self.error_occurred.emit("Failed to load the baseline imaginary frame")
                return None

        for i in range(total_pairs):
            if stop_event is not None and stop_event.is_set():
                self.error_occurred.emit("Sequence calculation cancelled")
                break
            # Emit progress
            self.calculation_progress.emit(i, total_pairs)
            fixed_index = 0 if apply_motion_correction else i
            moving_index = i + 1
            
            try:
                if not apply_motion_correction:
                    if not self._load_sequence_image(
                        self.thermometry_model.load_real1_dicom,
                        real_files[fixed_index],
                        f"Failed to load real frame {fixed_index + 1}",
                    ):
                        continue
                    if not self._load_sequence_image(
                        self.thermometry_model.load_imag1_dicom,
                        imag_files[fixed_index],
                        f"Failed to load imaginary frame {fixed_index + 1}",
                    ):
                        continue

                # Load the moving pair.  This also clears a correction that
                # belonged to the previous frame.  A failed load leaves the
                # previous arrays in place, so it must not fall through into
                # registration or temperature calculation.
                if not self._load_sequence_image(
                    self.thermometry_model.load_real2_dicom,
                    real_files[moving_index],
                    f"Failed to load real frame {moving_index + 1}",
                ):
                    continue
                if not self._load_sequence_image(
                    self.thermometry_model.load_imag2_dicom,
                    imag_files[moving_index],
                    f"Failed to load imaginary frame {moving_index + 1}",
                ):
                    continue

                use_registration = False
                if apply_motion_correction:
                    result = registrar.register_complex(
                        fixed_real=self.thermometry_model.real1,
                        fixed_imag=self.thermometry_model.imag1,
                        moving_real=self.thermometry_model.real2,
                        moving_imag=self.thermometry_model.imag2,
                        config=registration_config,
                        spacing_mm=getattr(
                            self.thermometry_model, "pixel_spacing_mm", None
                        ),
                    )
                    rejection = _reject_registration(result)
                    if rejection is not None:
                        self._record_frame(None)
                        print(
                            "Motion correction failed for frame "
                            f"{moving_index + 1}: {result.message}"
                        )
                        self.error_occurred.emit(
                            f"Motion correction failed for frame {moving_index + 1}: "
                            f"{rejection}"
                        )
                        continue
                    self.thermometry_model.registration_result = result
                    use_registration = True
                
                # Calculate temperature
                self._set_frame_echoes(echo_stacks, fixed_index, moving_index)
                success = self.thermometry_model.calculate_temperature(
                    original_temperature=original_temperature,
                    apply_gaussian_filter=apply_gaussian,
                    apply_b0_correction=apply_b0_correction,
                    apply_drift_correction=apply_drift_correction,
                    use_registration=use_registration,
                    drift_order=drift_order,
                    apply_fat_reference=apply_fat_reference,
                    drift_exclude_mask=drift_exclude_mask,
                )
                
                if success and self.thermometry_model.temperature_map is not None:
                    note = getattr(self.thermometry_model, "drift_note", "") or ""
                    if note:
                        drift_notes.append(note)
                    self._record_frame(self.thermometry_model.temperature_map)
                else:
                    # If calculation fails, add None to maintain sequence
                    self._record_frame(None)
                    self.error_occurred.emit(f"Failed to calculate temperature for pair {i+1}")
            
            except Exception as e:
                self.error_occurred.emit(f"Error processing pair {i+1}: {str(e)}")
                self._record_frame(None)
        
        self.drift_summary = _summarize_drift_notes(
            drift_notes, len(self.temperature_sequence)
        )
        # Emit completion signal with the sequence
        self.calculation_complete.emit(self.temperature_sequence)
        return self.temperature_sequence

    def _set_frame_echoes(self, echo_stacks, fixed_index, moving_index):
        """Attach this pair's extra echoes.  Single-echo frames clear them."""

        model = self.thermometry_model
        model.baseline_echoes = _echo_stack_at(echo_stacks, fixed_index)
        model.current_echoes = _echo_stack_at(echo_stacks, moving_index)

    def _load_sequence_image(self, load, path, message):
        """Load one sequence image.  Failure records this frame as missing."""
        if load(path):
            return True
        self._record_frame(None)
        self.error_occurred.emit(message)
        return False

    def _record_frame(self, temperature_map):
        """Store one frame and the voxels CEM43 is allowed to accumulate.

        Temperature values are copied through unchanged.  The low-signal
        mask is copied too, because the thermometry model overwrites it on
        the next frame.  A missing mask is stored as None.
        """
        if temperature_map is None:
            self.temperature_sequence.append(None)
            self.validity_sequence.append(None)
            return
        self.temperature_sequence.append(np.array(temperature_map, copy=True))
        mask = getattr(self.thermometry_model, "valid_temperature_mask", None)
        if mask is None:
            self.validity_sequence.append(None)
        else:
            self.validity_sequence.append(np.array(mask, dtype=bool, copy=True))
    
    def save_sequence_video(self, file_path, fps=2, vmin=None, vmax=None):
        """Save temperature sequence as a video file."""
        if not self.temperature_sequence or len(self.temperature_sequence) == 0:
            self.error_occurred.emit("No temperature sequence to save")
            return False
        
        try:
            # Determine file format
            if file_path.lower().endswith('.mp4'):
                # Use OpenCV for MP4
                return self._save_mp4_video(file_path, fps, vmin, vmax)
            elif file_path.lower().endswith('.gif'):
                # Use matplotlib animation for GIF
                return self._save_gif_video(file_path, fps, vmin, vmax)
            else:
                self.error_occurred.emit("Unsupported video format. Use .mp4 or .gif")
                return False
        
        except Exception as e:
            self.error_occurred.emit(f"Error saving video: {str(e)}")
            return False
    
    def _save_mp4_video(self, file_path, fps=2, vmin=None, vmax=None):
        """Save temperature sequence as MP4 using OpenCV."""
        # Get dimensions from first frame
        first_frame = self.temperature_sequence[0]
        if first_frame is None:
            self.error_occurred.emit("First frame is invalid")
            return False
        
        height, width = first_frame.shape
        
        # Determine color mapping range
        if vmin is None or vmax is None:
            # Calculate appropriate min/max across all frames
            all_temps = np.concatenate([temp.flatten() for temp in self.temperature_sequence if temp is not None])
            vmin, vmax = np.percentile(all_temps, [2, 98])
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(file_path, fourcc, fps, (width, height))
        
        # Process each frame
        for i, temp_map in enumerate(self.temperature_sequence):
            if temp_map is None:
                continue
                
            # Normalize temperature to 0-1 range for colormap
            norm_temp = np.clip((temp_map - vmin) / (vmax - vmin), 0, 1)
            
            # Apply jet colormap (similar to matplotlib's jet)
            # Convert to BGR for OpenCV
            colored_frame = cv2.applyColorMap((norm_temp * 255).astype(np.uint8), cv2.COLORMAP_JET)
            
            # Add frame number text
            cv2.putText(colored_frame, f"Frame {i+1}/{len(self.temperature_sequence)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Add timestamp
            time_str = datetime.now().strftime("%Y-%m-%d")
            cv2.putText(colored_frame, time_str, 
                       (width - 200, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Write frame to video
            video.write(colored_frame)
        
        # Release video writer
        video.release()
        return True
    
    def _save_gif_video(self, file_path, fps=2, vmin=None, vmax=None):
        """Save temperature sequence as GIF using matplotlib animation."""
        # Create figure for animation
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Determine color mapping range
        if vmin is None or vmax is None:
            # Calculate appropriate min/max across all frames
            all_temps = np.concatenate([temp.flatten() for temp in self.temperature_sequence if temp is not None])
            vmin, vmax = np.percentile(all_temps, [2, 98])
        
        # Initialize plot with first frame
        im = ax.imshow(self.temperature_sequence[0], cmap='jet', vmin=vmin, vmax=vmax)
        colorbar = fig.colorbar(im, ax=ax)
        colorbar.set_label('Temperature (°C)')
        title = ax.set_title('Temperature Map - Frame 1')
        
        # Function to update frame
        def update_frame(frame_idx):
            if frame_idx < len(self.temperature_sequence) and self.temperature_sequence[frame_idx] is not None:
                im.set_array(self.temperature_sequence[frame_idx])
                title.set_text(f'Temperature Map - Frame {frame_idx+1}')
            return [im, title]
        
        # Create animation
        anim = animation.FuncAnimation(
            fig, update_frame, frames=len(self.temperature_sequence),
            interval=1000/fps, blit=True
        )
        
        # Save animation
        anim.save(file_path, writer='pillow', fps=fps)
        plt.close(fig)
        
        return True 
    
    def clear_sequence(self):
        """Clear temperature sequence to free memory."""
        self.temperature_sequence = []
        self.validity_sequence = []
        gc.collect()  # Force garbage collection
