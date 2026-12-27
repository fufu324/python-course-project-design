"""OpenCV image loading for Windows paths containing non-ASCII characters."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int) -> np.ndarray | None:
    """Let Python open the file, keeping imread's None result for missing files."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
