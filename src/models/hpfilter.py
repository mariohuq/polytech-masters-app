import numpy as np
from numpy.typing import NDArray
from scipy import signal

from infer.types import Transformer


def high_pass_filter_window(
    window: NDArray[np.float32],
    cutoff_freq: float,
    sample_rate: float,
    order: int
) -> NDArray[np.float32]:
    """
    Apply high-pass filter to all sensors.
    
    Parameters:
    - window: Input object
    - cutoff_freq: Cutoff frequency in Hz (default: 0.1)
    - sample_rate: Sampling rate in Hz (default: 1.0)
    - order: Filter order (default: 4)
    
    Returns:
    - Filtered Window object with same structure
    """
    
    # Design Butterworth high-pass filter
    nyquist = sample_rate / 2
    normalized_cutoff = cutoff_freq / nyquist
    
    # Ensure cutoff is within valid range
    if normalized_cutoff >= 1.0:
        normalized_cutoff = 0.99
    elif normalized_cutoff <= 0:
        return window
    
    b, a = signal.butter(order, normalized_cutoff, btype='high', analog=False)
    
    # Apply filter to each sensor column
    filtered_values = np.zeros_like(window, dtype=np.float32)
    
    for col_idx in range(window.shape[1]):
        sensor_data = window[:, col_idx]
        
        # Handle NaN values if present
        if np.any(np.isnan(sensor_data)):
            # Linear interpolate to fill NaNs before filtering
            mask = ~np.isnan(sensor_data)
            if np.sum(mask) > 1:
                x = np.arange(len(sensor_data))
                sensor_data_interp = np.interp(x, x[mask], sensor_data[mask])
            else:
                filtered_values[:, col_idx] = sensor_data
                continue
        else:
            sensor_data_interp = sensor_data
        
        # Apply filter
        filtered = signal.filtfilt(b, a, sensor_data_interp)
        filtered_values[:, col_idx] = filtered.astype(np.float32)
    
    return filtered_values

# Optional: Wrapper class with parameter support
class HighPassFilterTransformer(Transformer):
    """
    Scikit-learn style transformer for high-pass filtering of Window objects.
    """
    
    def __init__(
        self,
        cutoff_freq: float = 0.1,
        sample_rate: float = 1.0,
        order: int = 4
    ):
        self.cutoff_freq = cutoff_freq
        self.sample_rate = sample_rate
        self.order = order
    
    def fit(self, X: NDArray, y=None):
        return self
    
    def transform(self, X: NDArray) -> NDArray:
        return high_pass_filter_window(
            X,
            cutoff_freq=self.cutoff_freq,
            sample_rate=self.sample_rate,
            order=self.order
        )
    
    def fit_transform(self, X: NDArray, y=None) -> NDArray:
        return self.transform(X)