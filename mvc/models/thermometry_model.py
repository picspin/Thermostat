import numpy as np
import pydicom
import os
import json
from skimage.filters import gaussian
import matplotlib.pyplot as plt
import math
from scipy.ndimage import zoom
from PyQt5.QtCore import QObject, pyqtSignal
from mvc.models.sequence_import import LoadedFrame

# Fat is about 3.5 ppm below water.  This is only used to recognise
# fat voxels for a drift reference.  It is not a Dixon reconstruction
# and it does not enter the PRF formula.
_FAT_CHEMICAL_SHIFT_PPM = -3.5
_MIN_REFERENCE_PIXELS = 12
# Outer high-signal band, as a fraction of the shorter image side.
# 0.15 keeps a focal hot spot in the middle out of an unguided fit.
_BORDER_FRACTION = 0.15
# Above this, lstsq is subsampled.  8000 is enough for a stable 2nd-order
# surface and stays fast on a 512² ring.  The draw is fixed with seed 0.
_MAX_FIT_PIXELS = 8000
# A reference pixel this close to ±π is treated as wrapped.  The polynomial
# is then refused: a drift that has crossed π is not a polynomial of the
# wrapped values, and this code does not unwrap.
_WRAP_MARGIN_RAD = 0.4
# RMS of the fit on the reference.  A clean ramp is ~0.  A wrapped ramp is
# well above this, so the note must not claim the polynomial was removed.
_MAX_FIT_RMS_RAD = 0.35
# x_norm and y_norm each run about [-1, 1].  Order 2 needs both axes to
# cover most of that range.  A one-sided fat strip fails this and is
# lowered to order 1, which extrapolates a plane instead of a quadratic.
_MIN_ORDER2_SPAN = 0.8
# Column-normalized condition number.  A line of pixels makes the basis
# singular; a thin strip makes order 2 explode off to the other side.
_MAX_BASIS_CONDITION = 1.0e3
# |constant term| above this is called out.  A uniform phase on the
# reference is indistinguishable from a temperature change that covers it.
_UNIFORM_WARN_RAD = 0.3
# Two-point fat test.  The chemical-shift step has to be large enough to
# beat noise and far enough from ±π that a small B0 offset cannot flip the
# label.  0.7 rad is the absolute tolerance; 0.15 rad is how much closer
# to fat than to water a voxel must be.  At 3 T and ΔTE ≈ 0.8 ms, a B0
# offset near −2.6 ppm can still push water across that line.
_FAT_SEPARATION_MIN_RAD = 0.4
_FAT_SEPARATION_MAX_RAD = 2.6
_FAT_MARGIN_RAD = 0.15
_FAT_MAX_ERROR_RAD = 0.7


def read_component_array(source):
    """Real or imaginary pixels from a DICOM path or a LoadedFrame."""

    if isinstance(source, LoadedFrame):
        return np.array(source.array, dtype=float, copy=True)
    dataset = pydicom.dcmread(source)
    return np.asarray(dataset.pixel_array, dtype=float)


def load_echo_stack(stack):
    """Decode one time point's echoes.  None unless at least two echoes load.

    Each item is ``(te_ms, real_source, imag_source)``.  A failure drops
    the whole stack so a partial echo pair cannot be treated as fat/water.
    """

    if not stack or len(stack) < 2:
        return None
    loaded = []
    for item in stack:
        te, real_source, imag_source = item
        try:
            real = read_component_array(real_source)
            imag = read_component_array(imag_source)
        except Exception:
            return None
        if real.shape != imag.shape:
            return None
        loaded.append((None if te is None else float(te), real, imag))
    if len(loaded) < 2:
        return None
    return loaded


def _minimum_reference_pixels(order):
    coefficients = 3 if int(order) == 1 else 6
    return max(_MIN_REFERENCE_PIXELS, 3 * coefficients)


def _wrap_phase(phase):
    return np.angle(np.exp(1j * np.asarray(phase, dtype=float)))


def drift_reference_mask(signal_mask, exclude=None, border_fraction=_BORDER_FRACTION):
    """High-signal tissue that is assumed not to be the heated target.

    Returns ``(mask or None, mode)``.  ``mode`` is ``roi`` when a same-shaped
    ROI was excluded, ``band`` when the outer high-signal band was used,
    ``roi-mismatch`` when an ROI was passed but its shape did not match,
    or ``too-small`` / ``none`` when nothing was fitted.

    A drawn ROI is the heated region and is left out of the fit.  With no
    usable ROI, the outer high-signal band is used (peripheral tissue, which
    is also where an edge water phantom usually sits).  The whole tissue
    mask is not the reference: a fit there subtracts real heating.
    """

    from scipy.ndimage import binary_erosion

    signal = np.asarray(signal_mask, dtype=bool)
    if signal.ndim != 2 or not np.any(signal):
        return None, "none"
    mode = "band"
    excluded = None
    if exclude is not None:
        excluded = np.asarray(exclude, dtype=bool)
        if excluded.shape != signal.shape:
            mode = "roi-mismatch"
            excluded = None
        elif not np.any(excluded):
            excluded = None
        else:
            mode = "roi"
    if excluded is not None:
        reference = signal & ~excluded
    else:
        radius = max(1, int(round(border_fraction * min(signal.shape))))
        reference = signal & ~binary_erosion(signal, iterations=radius)
    if np.count_nonzero(reference) < _MIN_REFERENCE_PIXELS:
        return None, "too-small"
    return reference, mode


def _basis_condition(basis):
    scale = np.linalg.norm(basis, axis=0)
    if np.any(scale < 1e-8):
        return float("inf")
    return float(np.linalg.cond(basis / scale))


def _polynomial_columns(x_norm, y_norm, order):
    columns = [np.ones_like(x_norm), x_norm, y_norm]
    if order == 2:
        columns.extend([x_norm ** 2, x_norm * y_norm, y_norm ** 2])
    return columns


def subtract_polynomial_drift(phase_diff, mask, order, weights=None):
    """Subtract a 1st or 2nd order polynomial fitted only on ``mask``.

    Returns ``(phase or None, note)``.  None keeps the caller's phase.
    The note is empty on a plain success, or explains a lowered order, a
    removed uniform component, or why the fit was refused.  Wrapped
    reference phase and a one-sided order-2 basis are refused or lowered
    here.  The PRF conversion is not done here.
    """

    try:
        requested = 1 if int(order) == 1 else 2
    except (TypeError, ValueError):
        requested = 2
    phase = np.asarray(phase_diff, dtype=float)
    reference = np.asarray(mask, dtype=bool)
    if phase.ndim != 2 or reference.shape != phase.shape:
        return None, "the reference shape does not match the phase image."
    rows, cols = phase.shape
    y_idx, x_idx = np.mgrid[0:rows, 0:cols]
    x_norm = (x_idx - (cols - 1) / 2.0) / (cols / 2.0)
    y_norm = (y_idx - (rows - 1) / 2.0) / (rows / 2.0)
    x_ref = x_norm[reference]
    y_ref = y_norm[reference]
    observed = np.asarray(phase[reference], dtype=float)
    if observed.size < _minimum_reference_pixels(1):
        return None, "the constant-temperature reference is too small."
    near_wrap = np.abs(np.abs(observed) - np.pi) < _WRAP_MARGIN_RAD
    if np.count_nonzero(near_wrap) >= max(3, int(0.02 * observed.size)):
        return None, (
            "the reference phase is too close to ±π to tell a wrapped "
            "phase from a large drift, so the polynomial was not subtracted. "
            "Unwrap is not applied."
        )
    order = requested
    span_x = float(np.ptp(x_ref)) if x_ref.size else 0.0
    span_y = float(np.ptp(y_ref)) if y_ref.size else 0.0
    lowered = False
    if order == 2 and (span_x < _MIN_ORDER2_SPAN or span_y < _MIN_ORDER2_SPAN):
        order = 1
        lowered = True
    if observed.size < _minimum_reference_pixels(order):
        return None, "the constant-temperature reference is too small."
    weight_scale = None
    if weights is not None:
        sample_weight = np.asarray(weights, dtype=float)[reference]
        sample_weight = np.clip(sample_weight, 0.0, None)
        positive = sample_weight > 0.0
        if np.count_nonzero(positive) >= _minimum_reference_pixels(order):
            # Phase noise scales as 1/magnitude, so the least-squares row
            # scale is the magnitude itself (weight ∝ magnitude²).  Dividing
            # by the median keeps the basis condition number unchanged when
            # every pixel is equally bright.
            sample_weight = sample_weight / np.median(sample_weight[positive])
            weight_scale = sample_weight
    try:
        basis = np.column_stack(_polynomial_columns(x_ref, y_ref, order))
        fit_observed = observed
        if weight_scale is not None:
            basis = basis * weight_scale[:, None]
            fit_observed = observed * weight_scale
        if _basis_condition(basis) > _MAX_BASIS_CONDITION:
            return None, (
                "the reference does not span both image directions, "
                "so the polynomial was not subtracted."
            )
        if fit_observed.size > _MAX_FIT_PIXELS:
            picked = np.random.default_rng(0).choice(
                fit_observed.size, _MAX_FIT_PIXELS, replace=False
            )
            basis = basis[picked]
            fit_observed = fit_observed[picked]
        coefficients, _, _, _ = np.linalg.lstsq(basis, fit_observed, rcond=None)
        full = _polynomial_columns(x_norm, y_norm, order)
        surface = np.zeros(phase.shape, dtype=float)
        for coefficient, column in zip(coefficients, full):
            surface = surface + coefficient * column
        residual = observed - surface[reference]
        if weight_scale is None:
            rms = float(np.sqrt(np.mean(residual ** 2)))
        else:
            # Same weights as the fit.  An unweighted RMS would reject a
            # fit that correctly ignored the dim, noisy pixels.
            weighted = weight_scale ** 2
            rms = float(np.sqrt(np.sum(weighted * residual ** 2) / np.sum(weighted)))
    except Exception:
        return None, "the polynomial fit failed and was not subtracted."
    if not np.isfinite(rms) or rms > _MAX_FIT_RMS_RAD:
        return None, (
            f"the reference fit residual is {rms:.2f} rad, so the "
            "polynomial was not subtracted."
        )
    parts = []
    if lowered:
        parts.append(
            "Order lowered from 2 to 1 because the reference does not "
            "cover both image axes."
        )
    if abs(float(coefficients[0])) >= _UNIFORM_WARN_RAD:
        parts.append(
            "A uniform phase on the reference was removed; a temperature "
            "change that covers the whole reference is not kept."
        )
    return phase - surface, " ".join(parts)


def _fat_echo_pair(echoes, b0, gamma_mhz_per_t):
    """Two echoes whose fat/water phase step is usable, or None.

    The step has to be large enough to tell fat from water and far enough
    from ±π that noise does not flip the label.  This is not IDEAL.
    """

    usable = []
    for te, real, imag in echoes:
        if te is None:
            continue
        real = np.asarray(real, dtype=float)
        imag = np.asarray(imag, dtype=float)
        if real.shape != imag.shape:
            continue
        usable.append((float(te), real + 1j * imag))
    if len(usable) < 2 or b0 is None:
        return None
    frequency_hz = (
        _FAT_CHEMICAL_SHIFT_PPM * 1e-6 * float(gamma_mhz_per_t) * 1e6 * float(b0)
    )
    best = None
    for index in range(len(usable)):
        for other in range(index + 1, len(usable)):
            te_a, image_a = usable[index]
            te_b, image_b = usable[other]
            if te_b < te_a:
                te_a, image_a, te_b, image_b = te_b, image_b, te_a, image_a
            delta_te_s = (te_b - te_a) / 1000.0
            if delta_te_s <= 0.0:
                continue
            expected = float(_wrap_phase(2.0 * np.pi * frequency_hz * delta_te_s))
            separation = abs(expected)
            if (
                separation < _FAT_SEPARATION_MIN_RAD
                or separation > _FAT_SEPARATION_MAX_RAD
            ):
                continue
            if best is None or separation > best[0]:
                best = (separation, image_a, image_b, expected)
    if best is None:
        return None
    _, image_a, image_b, expected = best
    return image_a, image_b, expected


def fat_reference_mask(echoes, b0, signal_mask, gamma_mhz_per_t=42.58):
    """Fat voxels to use as a drift reference, or ``(None, reason)``.

    Fat is where the inter-echo phase is closer to the −3.5 ppm step than
    to zero.  A B0 offset of a few ppm can move water onto that step; the
    mask is not a water image and is not a temperature.  Low-signal voxels
    are down-weighted later, in the polynomial fit, not here.
    """

    if not echoes or len(echoes) < 2:
        return None, (
            "Water–fat calibration was not applied: "
            "a multi-echo series with at least two echoes is required."
        )
    pair = _fat_echo_pair(echoes, b0, gamma_mhz_per_t)
    if pair is None:
        return None, (
            "Water–fat calibration was not applied: "
            "echo times are missing or their spacing does not separate fat from water."
        )
    image_a, image_b, expected = pair
    signal = np.asarray(signal_mask, dtype=bool)
    if image_a.shape != signal.shape or image_b.shape != signal.shape:
        return None, (
            "Water–fat calibration was not applied: the echo images differ in shape."
        )
    delta_phase = np.angle(image_b * np.conj(image_a))
    fat_error = np.abs(_wrap_phase(delta_phase - expected))
    water_error = np.abs(_wrap_phase(delta_phase))
    fat = signal & (fat_error + _FAT_MARGIN_RAD < water_error) & (
        fat_error < _FAT_MAX_ERROR_RAD
    )
    if np.count_nonzero(fat) < _MIN_REFERENCE_PIXELS:
        return None, (
            "Water–fat calibration was not applied: too few fat-reference voxels."
        )
    return fat, None


class ThermometryModel(QObject):
    # Define signals
    temperature_updated = pyqtSignal(object)  # Signal to emit when temperature map is updated
    roi_stats_updated = pyqtSignal(object)    # Signal to emit when ROI stats are updated
    error_occurred = pyqtSignal(str)          # Signal to emit when an error occurs
    roi_loaded = pyqtSignal(object)           # Signal to emit when ROI is loaded
    
    def __init__(self):
        super().__init__()
        self.real1 = None
        self.imag1 = None
        self.real2 = None
        self.imag2 = None
        self.te = None  # Echo time in milliseconds
        self.b0 = None  # Magnetic field strength (T)
        self.dem_b0_map = None
        self.flip_angle = None
        self.temperature_change = None
        self.dicom_header_info = ""
        self.phase1 = None
        self.phase2 = None
        self.phase_diff = None
        self.gyromagnetic_ratio = 42.58  # MHz/T
        self.alpha = -0.01  # ppm/°C, PRF temperature sensitivity coefficient
        self.roi_points = None  # Store ROI points
        self.roi_name = None    # Store ROI name
        # Corrected copy of the second time point (see mvc.models.registration).
        # The acquired real2/imag2 arrays are kept intact.
        self.registration_result = None
        # SimpleITK order (column mm, row mm).  DICOM stores row first.
        self.pixel_spacing_mm = None
        # Voxels CEM43 may accumulate.  Not a change to the temperature map:
        # low-signal voxels are still present there, and this mask only marks
        # them.  None until a calculation succeeds.
        self.valid_temperature_mask = None
        # Extra echoes of the reference and comparison time points.
        # None, or a list of (te_ms, real, imag).  Single-echo leaves these
        # empty.  They are not used unless fat-reference calibration is on.
        self.baseline_echoes = None
        self.current_echoes = None
        self.drift_note = ""
        
        # 创建ROI保存目录
        self.roi_save_dir = os.path.join(os.path.expanduser("~"), ".mr_thermometry", "rois")
        os.makedirs(self.roi_save_dir, exist_ok=True)

    def _invalidate_registration(self):
        """Drop a correction that no longer matches the loaded images."""
        self.registration_result = None

    def _extract_dicom_parameters(self, ds):
        """Extract relevant parameters from DICOM header.
        
        Parameters extracted:
        - EchoTime (TE): Time between excitation and echo in milliseconds
        - MagneticFieldStrength (B0): Static magnetic field strength in Tesla
        - FlipAngle: RF excitation flip angle in degrees
        """
        try:
            # Extract Echo Time (TE) in milliseconds
            if hasattr(ds, 'EchoTime'):
                self.te = float(ds.EchoTime)
                print(f"Extracted TE: {self.te} ms")
            else:
                print("Warning: EchoTime not found in DICOM header")
            
            # Extract Magnetic Field Strength (B0) in Tesla
            if hasattr(ds, 'MagneticFieldStrength'):
                self.b0 = float(ds.MagneticFieldStrength)
                print(f"Extracted B0: {self.b0} T")
            else:
                print("Warning: MagneticFieldStrength not found in DICOM header")
            
            # Extract Flip Angle in degrees
            if hasattr(ds, 'FlipAngle'):
                self.flip_angle = float(ds.FlipAngle)
                print(f"Extracted Flip Angle: {self.flip_angle}°")
            else:
                print("Warning: FlipAngle not found in DICOM header")
                
            # Check if we have the minimum required parameters
            self._remember_pixel_spacing(ds)
            if self.te is None or self.b0 is None:
                error_msg = "Missing required DICOM parameters: "
                if self.te is None:
                    error_msg += "EchoTime "
                if self.b0 is None:
                    error_msg += "MagneticFieldStrength"
                self.error_occurred.emit(error_msg)
                return False
                
            return True
        except Exception as e:
            error_msg = f"Error extracting DICOM parameters: {e}"
            print(error_msg)
            self.error_occurred.emit(error_msg)
            return False

    def _remember_pixel_spacing(self, ds):
        """Store spacing for the registration grid, in SimpleITK (x, y) order."""
        spacing = getattr(ds, "PixelSpacing", None)
        if spacing is None or len(spacing) < 2:
            return
        row_mm = float(spacing[0])
        col_mm = float(spacing[1])
        if row_mm <= 0.0 or col_mm <= 0.0:
            return
        self.pixel_spacing_mm = (col_mm, row_mm)

    def _update_header_info(self, dicom_dataset, image_type):
        """Update DICOM header information with detailed parameter information."""
        info = f"\n--- {image_type} DICOM Info ---\n"
        
        # Basic patient and study information
        basic_info = ['PatientName', 'PatientID', 'StudyDate', 'SeriesDescription']
        for tag in basic_info:
            if hasattr(dicom_dataset, tag):
                info += f"{tag}: {getattr(dicom_dataset, tag)}\n"
        
        # MR-specific parameters
        mr_params = {
            'EchoTime': ('TE', 'ms'),
            'MagneticFieldStrength': ('B0', 'T'),
            'FlipAngle': ('Flip Angle', '°'),
            'RepetitionTime': ('TR', 'ms'),
            'SliceThickness': ('Slice Thickness', 'mm'),
            'PixelSpacing': ('Pixel Spacing', 'mm'),
            'Rows': ('Image Rows', ''),
            'Columns': ('Image Columns', '')
        }
        
        info += "\nMR Parameters:\n"
        for tag, (name, unit) in mr_params.items():
            if hasattr(dicom_dataset, tag):
                value = getattr(dicom_dataset, tag)
                if isinstance(value, (list, tuple)):
                    value = f"{value[0]} x {value[1]}" if len(value) == 2 else str(value)
                info += f"{name}: {value} {unit}\n"
        
        self.dicom_header_info += info

    def load_real1_dicom(self, file_path):
        """Load first real image.  A path is DICOM; a LoadedFrame is already decoded."""
        return self._load_component("real1", file_path, "Real 1")

    def load_imag1_dicom(self, file_path):
        """Load first imaginary image.  A path is DICOM; a LoadedFrame is already decoded."""
        return self._load_component("imag1", file_path, "Imaginary 1")

    def load_real2_dicom(self, file_path):
        """Load second real image.  A path is DICOM; a LoadedFrame is already decoded."""
        return self._load_component("real2", file_path, "Real 2")

    def load_imag2_dicom(self, file_path):
        """Load second imaginary image.  A path is DICOM; a LoadedFrame is already decoded."""
        return self._load_component("imag2", file_path, "Imaginary 2")

    def _load_component(self, attr, source, label):
        """Store one complex component and refresh TE / B0 when the header has them."""
        try:
            if isinstance(source, LoadedFrame):
                setattr(self, attr, np.array(source.array, dtype=float, copy=True))
                self._invalidate_registration()
                header = source.dataset
                if header is not None and (
                    getattr(header, "EchoTime", None) is not None
                    or getattr(header, "MagneticFieldStrength", None) is not None
                ):
                    self._extract_dicom_parameters(header)
                    self._update_header_info(header, label)
                elif header is not None and getattr(header, "PixelSpacing", None) is not None:
                    self._remember_pixel_spacing(header)
                return True
            ds = pydicom.dcmread(source)
            setattr(self, attr, ds.pixel_array.astype(float))
            self._invalidate_registration()
            self._extract_dicom_parameters(ds)
            self._update_header_info(ds, label)
            return True
        except Exception as e:
            print(f"Error loading {label} DICOM: {e}")
            return False

    def load_b0_map(self, file_path):
        """Load B0 map DICOM image."""
        try:
            ds = pydicom.dcmread(file_path)
            self.dem_b0_map = ds.pixel_array.astype(float)
            self._update_header_info(ds, "B0 Map")
            return True
        except Exception as e:
            print(f"Error loading B0 Map DICOM: {e}")
            return False

    def calculate_temperature(self, original_temperature, apply_gaussian_filter=False, apply_b0_correction=False, apply_drift_correction=False, use_registration=False, sigma=1.0, drift_order=2, apply_fat_reference=False, drift_exclude_mask=None):
        """Calculate temperature changes using PRF thermometry with improved filtering."""
        # A failed attempt must not leave the previous frame's low-signal mask.
        self.valid_temperature_mask = None
        if self.real1 is None or self.imag1 is None or self.real2 is None or self.imag2 is None:
            self.error_occurred.emit("Missing required DICOM data")
            return False
        
        if self.te is None or self.b0 is None:
            self.error_occurred.emit("Missing required DICOM parameters (TE or B0)")
            return False

        try:
            # Use the registered copy when requested; the acquired originals
            # are never overwritten by motion correction.
            real2 = self.real2
            imag2 = self.imag2
            if (use_registration and self.registration_result is not None
                    and self.registration_result.warped_real is not None):
                real2 = self.registration_result.warped_real
                if self.registration_result.warped_imag is not None:
                    imag2 = self.registration_result.warped_imag

            # Normalize complex data
            complex1 = self.real1 + 1j * self.imag1
            complex2 = real2 + 1j * imag2
            
            # Calculate magnitude for normalization
            magnitude1 = np.abs(complex1)
            magnitude2 = np.abs(complex2)
            
            # Create binary masks for regions with signal
            signal_mask1 = magnitude1 > 0.1 * np.max(magnitude1)
            signal_mask2 = magnitude2 > 0.1 * np.max(magnitude2)
            valid_signal_mask = signal_mask1 & signal_mask2
            
            # Normalize complex data to reduce noise
            complex1_norm = complex1 / (magnitude1 + np.finfo(float).eps)
            complex2_norm = complex2 / (magnitude2 + np.finfo(float).eps)
            
            # Calculate phase difference
            self.phase_diff = np.angle(complex2_norm * np.conj(complex1_norm))
            
            # Drift (or the fat reference) is removed before the optional
            # B0-map correction.  The polynomial is the scanner's slow
            # field.  The B0 map is a separate acquired field image, and
            # applying it second keeps that map from being asked to absorb
            # a ramp the polynomial is meant to remove.  The PRF formula,
            # alpha, TE and B0 are not changed.
            self.drift_note = ""
            if apply_fat_reference or apply_drift_correction:
                self.phase_diff = self._subtract_drift(
                    self.phase_diff,
                    valid_signal_mask,
                    order=drift_order,
                    apply_drift_correction=apply_drift_correction,
                    apply_fat_reference=apply_fat_reference,
                    exclude_mask=drift_exclude_mask,
                    use_registration=use_registration,
                    reference_weights=np.minimum(magnitude1, magnitude2),
                )

            # Apply advanced Gaussian filtering if requested
            if apply_gaussian_filter:
                self.phase_diff = self._apply_advanced_gaussian_filter(
                    self.phase_diff, valid_signal_mask, sigma=sigma)
            
            # Apply B0 correction if requested and available
            if apply_b0_correction and self.dem_b0_map is not None:
                self.phase_diff = self._apply_improved_b0_correction(
                    self.phase_diff, valid_signal_mask)
            
            # Convert units for temperature calculation
            te_seconds = self.te / 1000.0  # Convert ms to s
            gamma_hz_per_tesla = self.gyromagnetic_ratio * 1e6  # Convert MHz/T to Hz/T
            alpha_per_celsius = self.alpha * 1e-6  # Convert ppm/°C to 1/°C
            
            # Calculate temperature change
            # ΔT = Δφ / (2π * γ * α * B0 * TE)
            denominator = 2 * np.pi * gamma_hz_per_tesla * abs(alpha_per_celsius) * self.b0 * te_seconds
            self.temperature_change = self.phase_diff / denominator
            
            # Apply post-processing to remove outliers
            self._remove_temperature_outliers(valid_signal_mask)
            
            # Calculate absolute temperature from temperature change (add baseline)
            self.temperature_map = original_temperature + self.temperature_change
            # Same 10% magnitude mask as above.  The temperature values are
            # left as they were; CEM43 uses this mask to skip low signal.
            self.valid_temperature_mask = (
                valid_signal_mask & np.isfinite(self.temperature_map)
            )

            # Emit signal to notify view
            self.temperature_updated.emit(self.temperature_map)
            
            return True
        except Exception as e:
            error_msg = f"Error calculating temperature: {e}"
            print(error_msg)
            self.error_occurred.emit(error_msg)
            return False
    
    def save_temperature_jpg(self, file_path):
        """Save temperature map as JPG image."""
        if self.temperature_change is None:
            print("No temperature map to save")
            return False
        
        try:
            plt.figure(figsize=(10, 8))
            plt.imshow(self.temperature_map, cmap='jet')
            plt.colorbar(label='Temperature (°C)')
            plt.title('Temperature Map')
            plt.savefig(file_path)
            plt.close()
            return True
        except Exception as e:
            print(f"Error saving temperature map: {e}")
            return False
    
    def save_temperature_data(self, file_path):
        """Save temperature map as raw data."""
        if self.temperature_map is None:
            print("No temperature map to save")
            return False
        
        try:
            np.save(file_path, self.temperature_map)
            return True
        except Exception as e:
            print(f"Error saving temperature data: {e}")
            return False
    
    def get_roi_stats(self, mask):
        """Calculate statistics for the given ROI mask."""
        if self.temperature_map is None or mask is None:
            return None
            
        try:
            # Apply mask to temperature map
            roi_temps = self.temperature_map[mask]
            
            if roi_temps.size == 0:
                return None
                
            # Calculate statistics
            stats = {
                'average': np.mean(roi_temps),
                'std_dev': np.std(roi_temps),
                'variance': np.var(roi_temps),
                'min': np.min(roi_temps),
                'max': np.max(roi_temps),
                'count': roi_temps.size
            }
            
            # Emit signal with the statistics
            self.roi_stats_updated.emit(stats)
            
            return stats
        except Exception as e:
            print(f"Error calculating ROI statistics: {e}")
            return None
            
    def get_pixel_value(self, x, y):
        """Get temperature value at a specific pixel coordinate."""
        if self.temperature_map is None:
            return None
            
        try:
            # Ensure coordinates are within bounds
            if (0 <= y < self.temperature_map.shape[0] and 
                0 <= x < self.temperature_map.shape[1]):
                return self.temperature_map[y, x]
            else:
                return None
        except Exception as e:
            print(f"Error getting pixel value: {e}")
            return None
    
    def clear_data(self):
        """Reset all loaded data."""
        self.real1 = None
        self.imag1 = None
        self.real2 = None
        self.imag2 = None
        self.registration_result = None
        self.dem_b0_map = None
        self.temperature_change = None
        self.temperature_map = None
        self.valid_temperature_mask = None
        self.phase1 = None
        self.phase2 = None
        self.phase_diff = None
        self.baseline_echoes = None
        self.current_echoes = None
        self.drift_note = ""
        self.dicom_header_info = ""

    def save_roi(self, name, points):
        """Save ROI to disk."""
        try:
            # Create ROI save directory if it doesn't exist
            os.makedirs(self.roi_save_dir, exist_ok=True)
            
            # Save ROI points to JSON file
            roi_data = {
                'name': name,
                'points': points
            }
            
            # 生成文件名
            filename = os.path.join(self.roi_save_dir, f"{name}.json")
            
            with open(filename, 'w') as f:
                json.dump(roi_data, f)
                
            self.roi_name = name
            self.roi_points = points
            return True
        except Exception as e:
            print(f"Error saving ROI: {e}")
            self.error_occurred.emit(f"Error saving ROI: {str(e)}")
            return False
            
    def load_roi(self, name):
        """Load ROI from disk."""
        try:
            # Generate filename
            filename = os.path.join(self.roi_save_dir, f"{name}.json")
            
            # Check if file exists
            if not os.path.exists(filename):
                self.error_occurred.emit(f"ROI file not found: {name}")
                return False
                
            # Load ROI data
            with open(filename, 'r') as f:
                roi_data = json.load(f)
                
            self.roi_name = roi_data['name']
            self.roi_points = roi_data['points']
            
            # Emit signal to update view
            self.roi_loaded.emit(self.roi_points)
            return True
        except Exception as e:
            print(f"Error loading ROI: {e}")
            self.error_occurred.emit(f"Error loading ROI: {str(e)}")
            return False
            
    def get_saved_roi_names(self):
        """Get list of saved ROI names."""
        try:
            # 确保目录存在
            os.makedirs(self.roi_save_dir, exist_ok=True)
            
            # 获取所有JSON文件
            roi_files = [f for f in os.listdir(self.roi_save_dir) if f.endswith('.json')]
            
            # 提取ROI名称（去掉.json后缀）
            roi_names = [os.path.splitext(f)[0] for f in roi_files]
            
            return roi_names
        except Exception as e:
            print(f"Error getting saved ROI names: {e}")
            self.error_occurred.emit(f"Error getting saved ROI names: {str(e)}")
            return []

    def _apply_advanced_gaussian_filter(self, phase_diff, mask, sigma=1.0):
        """Apply multi-scale Gaussian filtering with edge preservation."""
        try:
            from scipy.ndimage import gaussian_filter
            
            # Make a copy of the phase difference
            filtered_phase = np.copy(phase_diff)
            
            # Step 1: Apply noise estimation in local regions
            patch_size = 7
            noise_map = np.zeros_like(phase_diff)
            
            # Calculate local noise estimates
            for i in range(0, phase_diff.shape[0], patch_size):
                for j in range(0, phase_diff.shape[1], patch_size):
                    i_end = min(i + patch_size, phase_diff.shape[0])
                    j_end = min(j + patch_size, phase_diff.shape[1])
                    
                    patch = phase_diff[i:i_end, j:j_end]
                    patch_mask = mask[i:i_end, j:j_end]
                    
                    if np.sum(patch_mask) > patch_size:  # Enough valid pixels
                        # Use robust estimator (MAD) for noise
                        patch_values = patch[patch_mask]
                        median_val = np.median(patch_values)
                        mad = np.median(np.abs(patch_values - median_val))
                        # MAD to standard deviation conversion factor is 1.4826
                        noise_estimate = 1.4826 * mad
                        noise_map[i:i_end, j:j_end] = noise_estimate
                    else:
                        # Default moderate noise estimate for regions with insufficient data
                        noise_map[i:i_end, j:j_end] = 0.05
            
            # Step 2: Apply multi-scale Gaussian filtering
            # Scale 1: Fine details - small sigma for low-noise regions
            sigma_min = max(0.5, sigma * 0.5)
            # Scale 2: Medium details
            sigma_med = max(1.0, sigma)
            # Scale 3: Coarse filtering for high-noise regions
            sigma_max = max(1.5, sigma * 1.5)
            
            # Normalize noise map to range [0, 1] for adaptive filtering
            if np.max(noise_map) > np.min(noise_map):
                norm_noise = (noise_map - np.min(noise_map)) / (np.max(noise_map) - np.min(noise_map))
            else:
                norm_noise = np.zeros_like(noise_map)
            
            # Apply different levels of Gaussian filtering
            fine_filter = gaussian_filter(phase_diff, sigma=sigma_min, mode='nearest')
            medium_filter = gaussian_filter(phase_diff, sigma=sigma_med, mode='nearest')
            coarse_filter = gaussian_filter(phase_diff, sigma=sigma_max, mode='nearest')
            
            # Combine filters based on local noise level
            for i in range(phase_diff.shape[0]):
                for j in range(phase_diff.shape[1]):
                    if mask[i, j]:
                        noise_level = norm_noise[i, j]
                        
                        # Low noise: mostly fine filter
                        # High noise: mostly coarse filter
                        if noise_level < 0.3:
                            # Low noise regions - minimal filtering
                            weight_fine = 0.7
                            weight_medium = 0.3
                            weight_coarse = 0.0
                        elif noise_level < 0.7:
                            # Medium noise regions - balanced filtering
                            weight_fine = 0.3
                            weight_medium = 0.6
                            weight_coarse = 0.1
                        else:
                            # High noise regions - aggressive filtering
                            weight_fine = 0.1
                            weight_medium = 0.3
                            weight_coarse = 0.6
                        
                        # Weighted combination
                        filtered_phase[i, j] = (
                            weight_fine * fine_filter[i, j] +
                            weight_medium * medium_filter[i, j] +
                            weight_coarse * coarse_filter[i, j]
                        )
            
            # Step 3: Apply edge-preserving regularization
            # Find edges in the magnitude image
            magnitude = np.abs(self.real1 + 1j * self.imag1)
            from scipy.ndimage import sobel
            edge_h = sobel(magnitude, axis=0)
            edge_v = sobel(magnitude, axis=1)
            edge_magnitude = np.sqrt(edge_h**2 + edge_v**2)
            
            # Normalize edge magnitude to [0, 1]
            if np.max(edge_magnitude) > 0:
                edge_magnitude = edge_magnitude / np.max(edge_magnitude)
            
            # Apply less filtering near edges
            for i in range(phase_diff.shape[0]):
                for j in range(phase_diff.shape[1]):
                    if mask[i, j] and edge_magnitude[i, j] > 0.3:  # Strong edge
                        # Reduce filtering effect at edges by blending with original
                        edge_weight = min(1.0, edge_magnitude[i, j] * 2)  # Scale up edge importance
                        filtered_phase[i, j] = (
                            edge_weight * phase_diff[i, j] + 
                            (1 - edge_weight) * filtered_phase[i, j]
                        )
            
            return filtered_phase
            
        except Exception as e:
            print(f"Error in advanced Gaussian filtering: {e}")
            # Fall back to basic Gaussian filter if advanced filtering fails
            from skimage.filters import gaussian
            return gaussian(phase_diff, sigma=sigma, preserve_range=True)

    def _apply_improved_b0_correction(self, phase_diff, mask):
        """Apply improved B0 field correction with spatial regularization."""
        try:
            # Ensure B0 map exists
            if self.dem_b0_map is None:
                return phase_diff
                
            # Resize B0 map if needed
            if self.dem_b0_map.shape != phase_diff.shape:
                from scipy.ndimage import zoom
                zoom_factors = (phase_diff.shape[0] / self.dem_b0_map.shape[0],
                            phase_diff.shape[1] / self.dem_b0_map.shape[1])
                resized_b0_map = zoom(self.dem_b0_map, zoom_factors, order=3)
            else:
                resized_b0_map = self.dem_b0_map.copy()
                
            # Step 1: Denoise the B0 map
            from scipy.ndimage import gaussian_filter
            b0_smoothed = gaussian_filter(resized_b0_map, sigma=2.0)
            
            # Step 2: Calculate robust percentile range for B0 and phase
            # Use only pixels in the mask for better statistics
            masked_phase = phase_diff[mask]
            masked_b0 = b0_smoothed[mask]
            
            if len(masked_phase) == 0 or len(masked_b0) == 0:
                return phase_diff  # No valid pixels
            
            # Use robust range (10-90 percentile instead of 5-95)
            phase_low, phase_high = np.percentile(masked_phase, [10, 90])
            b0_low, b0_high = np.percentile(masked_b0, [10, 90])
            
            phase_range = phase_high - phase_low
            b0_range = b0_high - b0_low
            
            # Avoid division by zero
            if b0_range < 1e-6:
                return phase_diff
                
            # Step 3: Polynomial fitting for better B0-phase relationship
            # Reshape for polynomial fitting
            x = masked_b0.flatten()
            y = masked_phase.flatten()
            
            # Use 2nd-degree polynomial fit for more accurate modeling
            from numpy.polynomial.polynomial import polyfit
            
            # If there are too many points, sample to speed up calculation
            max_points = 10000
            if len(x) > max_points:
                indices = np.random.choice(len(x), max_points, replace=False)
                x_sample = x[indices]
                y_sample = y[indices]
            else:
                x_sample = x
                y_sample = y
                
            # Fit polynomial of degree 2
            coeffs = polyfit(x_sample, y_sample, 2)
            
            # Step 4: Apply correction based on polynomial relationship
            # Create polynomial correction map
            correction_map = np.zeros_like(phase_diff)
            for i in range(len(coeffs)):
                correction_map += coeffs[i] * (b0_smoothed ** i)
            
            # Step 5: Apply spatial regularization to the correction
            correction_smooth = gaussian_filter(correction_map, sigma=1.5)
            
            # Step 6: Apply weighted correction
            # Initialize corrected phase map
            corrected_phase = np.copy(phase_diff)
            
            # Apply different correction weights based on signal quality
            magnitude = np.abs(self.real1 + 1j * self.imag1)
            normalized_magnitude = magnitude / np.max(magnitude + np.finfo(float).eps)
            
            # Scale correction by signal strength - less correction in low signal areas
            for i in range(phase_diff.shape[0]):
                for j in range(phase_diff.shape[1]):
                    if mask[i, j]:
                        # Higher weight in high signal regions
                        correction_weight = min(1.0, normalized_magnitude[i, j] * 1.5)
                        corrected_phase[i, j] -= correction_smooth[i, j] * correction_weight
            
            return corrected_phase
            
        except Exception as e:
            print(f"Error in improved B0 correction: {e}")
            return phase_diff  # Return uncorrected phase if correction fails

    def _subtract_drift(
        self,
        phase_diff,
        signal_mask,
        order,
        apply_drift_correction,
        apply_fat_reference,
        exclude_mask,
        use_registration,
        reference_weights=None,
    ):
        """Subtract one polynomial.  Fat reference wins over the tissue ring.

        Both options describe the same B0 drift.  Applying both would
        subtract it twice, so a usable fat mask replaces the peripheral
        fit.  A failed fat mask does not fall through onto the heated
        voxels; drift correction may still use the constant-temperature
        reference.
        """

        reference = None
        fat_note = None
        if apply_fat_reference:
            reference, fat_note = self._fat_reference_mask(
                signal_mask, use_registration
            )
        if reference is not None:
            corrected, detail = subtract_polynomial_drift(
                phase_diff, reference, order, weights=reference_weights
            )
            if corrected is None:
                fat_note = (
                    "Water–fat calibration was not applied: "
                    + (detail or "the fat reference was too small for the polynomial.")
                )
                # A rejected fat fit is not a temperature.  If drift
                # correction is also on, the tissue reference is still tried.
                # Fat alone keeps the original phase.
                if not apply_drift_correction:
                    self.drift_note = fat_note
                    return phase_diff
                reference = None
            else:
                if "lowered from 2 to 1" in detail:
                    order_label = 1
                else:
                    order_label = 1 if int(order) == 1 else 2
                self.drift_note = (
                    f"Fat internal reference: order-{order_label} polynomial "
                    "subtracted. The PRF formula was not changed."
                )
                if detail:
                    self.drift_note = self.drift_note + " " + detail
                return corrected
        if apply_fat_reference and not apply_drift_correction:
            self.drift_note = fat_note or (
                "Water–fat calibration was not applied."
            )
            return phase_diff
        if not apply_drift_correction:
            return phase_diff
        reference, mode = drift_reference_mask(signal_mask, exclude_mask)
        corrected = None
        detail = ""
        if reference is not None:
            corrected, detail = subtract_polynomial_drift(
                phase_diff, reference, order, weights=reference_weights
            )
        if corrected is None:
            reason = detail or "the constant-temperature reference is too small."
            self.drift_note = "Background drift was not subtracted: " + reason
            if fat_note:
                self.drift_note = fat_note + " " + self.drift_note
            return phase_diff
        order_label = 1 if "lowered from 2 to 1" in detail else (
            1 if int(order) == 1 else 2
        )
        if mode == "roi":
            where = "outside the drawn ROI"
        elif mode == "roi-mismatch":
            where = (
                "on the outer high-signal band "
                "(the drawn ROI did not match the image shape)"
            )
        else:
            where = "on the outer high-signal band"
        self.drift_note = (
            f"Background drift: order-{order_label} polynomial subtracted "
            f"{where}. The PRF formula was not changed."
        )
        if detail:
            self.drift_note = self.drift_note + " " + detail
        if fat_note:
            self.drift_note = fat_note + " " + self.drift_note
        return corrected

    def _fat_reference_mask(self, signal_mask, use_registration):
        """Fat mask from the baseline echoes, else the comparison echoes.

        Motion correction warps only the primary comparison image.  A fat
        mask taken from unwarged comparison echoes would not line up with
        that phase, so it is refused.
        """

        if self.baseline_echoes and len(self.baseline_echoes) >= 2:
            return fat_reference_mask(
                self.baseline_echoes,
                self.b0,
                signal_mask,
                self.gyromagnetic_ratio,
            )
        if use_registration:
            return None, (
                "Water–fat calibration was not applied: motion correction "
                "moved the comparison frame, and the baseline is not multi-echo."
            )
        if self.current_echoes and len(self.current_echoes) >= 2:
            return fat_reference_mask(
                self.current_echoes,
                self.b0,
                signal_mask,
                self.gyromagnetic_ratio,
            )
        return None, (
            "Water–fat calibration was not applied: no multi-echo frames are loaded."
        )

    def _remove_temperature_outliers(self, mask, percentile_threshold=99.5):
        """Remove extreme temperature outliers while preserving anatomical features."""
        try:
            if self.temperature_change is None:
                return
                
            # Only consider pixels within the mask
            valid_temps = self.temperature_change[mask]
            
            if len(valid_temps) == 0:
                return
                
            # Get valid temperature range (more robust than simple min/max)
            lower_bound, upper_bound = np.percentile(valid_temps, [0.5, percentile_threshold])
            
            # Calculate IQR-based threshold for outlier detection
            q1, q3 = np.percentile(valid_temps, [25, 75])
            iqr = q3 - q1
            iqr_lower = q1 - 1.5 * iqr
            iqr_upper = q3 + 1.5 * iqr
            
            # Use the more conservative bound
            min_valid = max(lower_bound, iqr_lower)
            max_valid = min(upper_bound, iqr_upper)
            
            # Create outlier mask
            outlier_mask = (self.temperature_change < min_valid) | (self.temperature_change > max_valid)
            outlier_mask = outlier_mask & mask  # Only within signal mask
            
            # Replace outliers with local median
            window_size = 5
            padded_temp = np.pad(self.temperature_change, window_size//2, mode='reflect')
            
            for i, j in zip(*np.where(outlier_mask)):
                # Extract neighborhood
                neighborhood = padded_temp[
                    i:i+window_size,
                    j:j+window_size
                ]
                # Compute median of valid neighbors
                self.temperature_change[i, j] = np.median(neighborhood)
                
        except Exception as e:
            print(f"Error removing temperature outliers: {e}")
