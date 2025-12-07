import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any
from PyQt6.QtGui import QPixmap, QImage, QColor
from PyQt6.QtCore import QPointF, QSize

from deepprostate.core.domain.entities.medical_image import MedicalImage


class ImageRenderingService:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        
        self._current_series_uid = None
        self._sequence_window_levels = {}
        self._default_window = 400
        self._default_level = 40
        
        self.logger.debug("ImageRenderingService initialized with per-sequence W/L support")
    
    def set_window_level(self, window: float, level: float, series_uid: str = None) -> None:
        window = max(1, window) 
        
        if series_uid is None:
            series_uid = self._current_series_uid
        
        if series_uid:
            self._sequence_window_levels[series_uid] = {
                'window': window,
                'level': level
            }
            self.logger.debug(f"Window/Level set for {series_uid}: {window}/{level}")
        else:
            self._default_window = window
            self._default_level = level
            self.logger.debug(f"Default Window/Level set to: {window}/{level}")
    
    def get_window_level(self, series_uid: str = None) -> Tuple[float, float]:
        if series_uid is None:
            series_uid = self._current_series_uid
        
        if series_uid and series_uid in self._sequence_window_levels:
            wl = self._sequence_window_levels[series_uid]
            return wl['window'], wl['level']
        else:
            return self._default_window, self._default_level
    
    def set_current_series(self, series_uid: str, image_data: np.ndarray = None) -> None:
        if self._current_series_uid == series_uid:
            return
        
        self._current_series_uid = series_uid
        
        if series_uid not in self._sequence_window_levels and image_data is not None:
            optimal_window, optimal_level = self._calculate_optimal_window_level_by_modality(
                image_data, series_uid
            )
            self.set_window_level(optimal_window, optimal_level, series_uid)
            self.logger.info(f"Auto-calculated W/L for {series_uid}: {optimal_window:.1f}/{optimal_level:.1f}")
    
    def set_zoom_factor(self, zoom_factor: float) -> None:
        self._zoom_factor = max(0.1, min(10.0, zoom_factor))
        self.logger.debug(f"Zoom factor set to: {self._zoom_factor}")
    
    def get_zoom_factor(self) -> float:
        return self._zoom_factor
    
    def set_pan_offset(self, offset: QPointF) -> None:
        self._pan_offset = offset
    
    def get_pan_offset(self) -> QPointF:
        return self._pan_offset
    
    def apply_windowing(self, image_data: np.ndarray, series_uid: str = None) -> np.ndarray:
        if image_data is None or image_data.size == 0:
            return np.zeros((100, 100), dtype=np.uint8)
        
        window, level = self.get_window_level(series_uid)
        
        lower_bound = level - window / 2
        upper_bound = level + window / 2
        
        windowed = np.clip(image_data, lower_bound, upper_bound)
        
        if upper_bound > lower_bound:
            windowed = (windowed - lower_bound) / (upper_bound - lower_bound) * 255
        else:
            windowed = np.zeros_like(windowed)
        
        return windowed.astype(np.uint8)
    
    def convert_to_qpixmap(
        self,
        image_data: np.ndarray,
        apply_windowing: bool = True,
        series_uid: str = None,
        spacing: Optional[Tuple[float, float]] = None,
        plane: str = "axial"
    ) -> Optional[QPixmap]:
        try:
            if image_data is None or image_data.size == 0:
                return None

            # Check cache
            current_params = (
                id(image_data), 
                apply_windowing, 
                series_uid, 
                spacing, 
                plane, 
                self._zoom_factor, 
                self.get_window_level(series_uid)
            )
            
            if hasattr(self, '_last_render_params') and self._last_render_params == current_params:
                if hasattr(self, '_last_pixmap') and self._last_pixmap:
                    return self._last_pixmap

            if len(image_data.shape) > 2:
                image_data = image_data[:, :, 0] if image_data.shape[2] == 1 else image_data

            if apply_windowing:
                processed_data = self.apply_windowing(image_data, series_uid)
            else:
                min_val, max_val = image_data.min(), image_data.max()
                if max_val > min_val:
                    processed_data = ((image_data - min_val) / (max_val - min_val) * 255).astype(np.uint8)
                else:
                    processed_data = np.zeros_like(image_data, dtype=np.uint8)
            
            height, width = processed_data.shape
            bytes_per_line = width
            
            qimage = QImage(
                processed_data.data.tobytes(),
                width,
                height,
                bytes_per_line,
                QImage.Format.Format_Grayscale8
            )
            
            pixmap = QPixmap.fromImage(qimage)
            
            # Calculate target size with aspect ratio correction
            target_size = self._calculate_corrected_size(
                QSize(width, height), 
                spacing, 
                plane, 
                series_uid
            )
            
            # Apply zoom factor to the target size
            if abs(self._zoom_factor - 1.0) > 0.01:
                target_size = target_size * self._zoom_factor
            
            # Create pixmap
            pixmap = QPixmap.fromImage(qimage)
            
            # Single scaling operation if needed
            if target_size != pixmap.size():
                from PyQt6.QtCore import Qt
                # Use FastTransformation (Nearest Neighbor) for performance and medical accuracy
                # SmoothTransformation can be too slow for high-res and introduces blurring
                pixmap = pixmap.scaled(
                    target_size,
                    aspectRatioMode=Qt.AspectRatioMode.IgnoreAspectRatio,
                    transformMode=Qt.TransformationMode.FastTransformation
                )
            
            # Update cache
            self._last_render_params = current_params
            self._last_pixmap = pixmap
            
            return pixmap
            
        except Exception as e:
            self.logger.error(f"Error converting to QPixmap: {e}")
            return None
    
    def zoom_in(self, factor: float = 1.2) -> None:
        new_zoom = self._zoom_factor * factor
        self.set_zoom_factor(new_zoom)
    
    def zoom_out(self, factor: float = 1.2) -> None:
        new_zoom = self._zoom_factor / factor
        self.set_zoom_factor(new_zoom)
    
    def reset_zoom(self) -> None:
        self.set_zoom_factor(1.0)
        self.set_pan_offset(QPointF(0, 0))
    
    def adjust_pan(self, delta: QPointF) -> None:
        new_offset = self._pan_offset + delta
        self.set_pan_offset(new_offset)
    
    def get_rendering_state(self) -> Dict[str, Any]:
        current_window, current_level = self.get_window_level()
        return {
            'zoom_factor': self._zoom_factor,
            'pan_offset': {'x': self._pan_offset.x(), 'y': self._pan_offset.y()},
            'window': current_window,
            'level': current_level,
            'current_series': self._current_series_uid
        }
    
    def set_rendering_state(self, state: Dict[str, Any]) -> None:
        if 'zoom_factor' in state:
            self.set_zoom_factor(state['zoom_factor'])
        
        if 'pan_offset' in state:
            offset_data = state['pan_offset']
            self.set_pan_offset(QPointF(offset_data['x'], offset_data['y']))
        
        if 'window' in state and 'level' in state:
            series_uid = state.get('current_series', self._current_series_uid)
            self.set_window_level(state['window'], state['level'], series_uid)
        
        self.logger.debug("Rendering state restored")
    
    def get_corrected_image_size(
        self, 
        original_size: QSize, 
        spacing: Optional[Tuple[float, float]], 
        plane: str,
        series_uid: Optional[str] = None
    ) -> QSize:
        """Public wrapper to calculate corrected size without rendering."""
        return self._calculate_corrected_size(original_size, spacing, plane, series_uid)

    def _calculate_corrected_size(
        self, 
        original_size: QSize, 
        spacing: Optional[Tuple[float, float]], 
        plane: str,
        series_uid: Optional[str] = None
    ) -> QSize:
        """Calculate the target size after aspect ratio correction without scaling yet."""
        original_spacing = self._get_original_image_spacing(series_uid)
        if original_spacing is None or len(original_spacing) != 2:
            return original_size
        
        spacing_x, spacing_y = original_spacing
        
        if spacing_x <= 0 or spacing_y <= 0:
            return original_size
        
        raw_aspect_ratio = spacing_y / spacing_x 
        
        if abs(raw_aspect_ratio - 1.0) < 0.02:
            return original_size
        
        from deepprostate.core.domain.utils.image_orientation_detector import detect_image_orientation
        
        dicom_metadata = None
        if series_uid and hasattr(self, '_series_data') and series_uid in self._series_data:
            image_data = self._series_data[series_uid]
            if hasattr(image_data, '_dicom_metadata'):
                dicom_metadata = image_data._dicom_metadata
        
        original_orientation = detect_image_orientation(dicom_metadata, series_uid)
        
        # Correction logic (same as before)
        if original_orientation != plane:
            if original_orientation in ["sagittal", "coronal"] or plane in ["sagittal", "coronal"]:
                max_correction_factor = 6.0  
                correction_strength = 1.0 
            else:
                max_correction_factor = 5.0 
                correction_strength = 0.9 
        else:
            if plane in ["sagittal", "coronal"]:
                max_correction_factor = 6.0 
                correction_strength = 1.0 
            else:
                max_correction_factor = 4.0
                correction_strength = 0.8
        
        if raw_aspect_ratio > max_correction_factor:
            excess_factor = raw_aspect_ratio / max_correction_factor
            aspect_ratio = max_correction_factor * (1.0 + 0.3 * np.log(excess_factor))
        elif raw_aspect_ratio < (1.0 / max_correction_factor):
            min_threshold = (1.0 / max_correction_factor)
            
            if original_orientation != plane and (original_orientation in ["sagittal", "coronal"] or plane in ["sagittal", "coronal"]):
                if raw_aspect_ratio < 0.3:  
                    target_ratio = 0.8 
                    correction_power = 1.0
                else:
                    target_ratio = 0.6
                    correction_power = 0.8
            else:
                correction_power = 0.3
                target_ratio = min_threshold
                
            if raw_aspect_ratio < 0.3:
                aspect_ratio = max(0.6, min(0.9, raw_aspect_ratio * 6.0))
            else:
                excess_factor = target_ratio / raw_aspect_ratio
                aspect_ratio = target_ratio / (1.0 + correction_power * np.log(excess_factor))
        else:
            aspect_ratio = raw_aspect_ratio
        
        if correction_strength < 1.0:
            aspect_ratio = 1.0 + (aspect_ratio - 1.0) * correction_strength
        
        # Calculate new dimensions
        if aspect_ratio > 1.0:
            new_width = int(original_size.width() * aspect_ratio)
            new_height = original_size.height()
        else:
            new_width = original_size.width()
            new_height = int(original_size.height() / aspect_ratio)
            
        return QSize(new_width, new_height)
    
    def _get_original_image_spacing(self, series_uid: Optional[str]) -> Optional[Tuple[float, float]]:
        if not series_uid or not hasattr(self, '_series_data') or series_uid not in self._series_data:
            return None
            
        try:
            image_data = self._series_data[series_uid]
            if hasattr(image_data, 'spacing'):
                original_spacing = (image_data.spacing.x, image_data.spacing.y)
                return original_spacing
        except Exception as e:
            self.logger.debug(f"Could not get original spacing for {series_uid}: {e}")
        
        return None
    
    def _calculate_optimal_window_level_by_modality(
        self, 
        image_data: np.ndarray,
        series_uid: str
    ) -> Tuple[float, float]:
        try:
            if image_data is None or image_data.size == 0:
                return self._default_window, self._default_level
            
            modality = self._detect_modality_from_series_uid(series_uid)
            
            filtered_data = self._filter_outliers_for_wl_calculation(image_data)
            
            # Optimization: Use a subsample for large datasets to speed up percentile calculation
            # For 3D volumes, this is critical.
            sample_size = 100000  # Max pixels to consider
            if filtered_data.size > sample_size:
                # Random sampling is better than striding to avoid aliasing artifacts
                indices = np.random.choice(filtered_data.size, sample_size, replace=False)
                calculation_data = filtered_data.flat[indices]
            else:
                calculation_data = filtered_data

            min_val = float(np.min(calculation_data))
            max_val = float(np.max(calculation_data))
            mean_val = float(np.mean(calculation_data))
            # std_val = float(np.std(calculation_data)) # Unused
            
            # Calculate all percentiles in one call for efficiency
            percentiles = np.percentile(calculation_data, [0.5, 2, 15, 25, 75, 85, 98, 99.5])
            p0_5, p2, p15, p25, p75, p85, p98, p99_5 = percentiles
            
            if modality == 'T2W':
                optimal_window = max(400, p99_5 - p0_5)
                optimal_level = (p75 + p25) / 2
                
            elif modality == 'ADC':
                optimal_window = min(4000, max(2000, p98 - p2))
                optimal_level = max(p15, min(p85, mean_val))
                
            elif modality == 'HBV' or modality == 'DWI':
                optimal_window = max(500, p98 - p2)
                optimal_level = max(p15, min(p85, p75))
                
            else:
                optimal_window = max(300, p99_5 - p0_5)
                optimal_level = (p25 + p75) / 2
            
            optimal_window = max(10, min(optimal_window, max_val - min_val))
            optimal_level = max(min_val, min(optimal_level, max_val))
            
            level_min = optimal_level - optimal_window / 2
            level_max = optimal_level + optimal_window / 2
            
            if level_max > max_val:
                optimal_level = max_val - optimal_window / 2
            elif level_min < min_val:
                optimal_level = min_val + optimal_window / 2
            
            self.logger.info(
                f"Global W/L for {modality}: range({min_val:.1f}-{max_val:.1f}) "
                f"-> W/L({optimal_window:.1f}/{optimal_level:.1f}) "
                f"[covers {level_min:.1f} to {level_max:.1f}]"
            )
            
            return optimal_window, optimal_level
            
        except Exception as e:
            self.logger.error(f"Error calculating global W/L: {e}")
            return self._default_window, self._default_level
    
    def _filter_outliers_for_wl_calculation(self, image_data: np.ndarray) -> np.ndarray:
        try:
            # Optimization: Use subsample for percentile calculation
            if image_data.size > 100000:
                indices = np.random.choice(image_data.size, 100000, replace=False)
                sample_data = image_data.flat[indices]
            else:
                sample_data = image_data

            p0_1 = np.percentile(sample_data, 0.1)
            p99_9 = np.percentile(sample_data, 99.9)
            
            # We still need to filter the *original* data to get valid stats, 
            # but we can just clip it to avoid creating a copy if possible, 
            # or just return the clipped version for calculation.
            # Actually, for W/L we just want the distribution of "valid" pixels.
            # So we can return the filtered SAMPLE if we are only using it for stats.
            # But the original code returns 'filtered_data' which is then used for min/max/mean.
            
            # Let's return the filtered SAMPLE. It's an approximation but good enough for W/L.
            filtered_sample = sample_data[(sample_data >= p0_1) & (sample_data <= p99_9)]
            
            if filtered_sample.size < sample_data.size * 0.8:
                self.logger.warning("Outlier filtering removed too much data, using original sample")
                return sample_data
            
            return filtered_sample
            
        except Exception as e:
            self.logger.error(f"Error filtering outliers: {e}")
            return image_data
    
    def _detect_modality_from_series_uid(self, series_uid: str) -> str:
        if not series_uid:
            return 'UNKNOWN'
        
        series_upper = series_uid.upper()
        
        if 'T2W' in series_upper or 'T2-W' in series_upper:
            return 'T2W'
        elif 'ADC' in series_upper:
            return 'ADC'
        elif 'HBV' in series_upper or 'HIGH_B' in series_upper or 'HIGHB' in series_upper:
            return 'HBV'
        elif 'DWI' in series_upper or 'DIFFUSION' in series_upper:
            return 'DWI'
        else:
            return 'UNKNOWN'