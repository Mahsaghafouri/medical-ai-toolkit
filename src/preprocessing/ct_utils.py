import numpy as np

def window_ct(volume: np.ndarray,
              level: int = -300, 
              width: int = 1400) -> np.ndarray:

    """Apply CT windowing."""
    lower = level - width // 2
    upper = level + width // 2
    


    return np.clip(volume, lower, upper)

def normalize(volume: np.ndarray) -> np.ndarray: 
    """Normalize to [0, 1]."""

    volume = volume.astype(np.float32)

    return (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)

