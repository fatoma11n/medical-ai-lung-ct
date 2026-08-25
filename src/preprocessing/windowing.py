import numpy as np

def apply_window(image, center, width):
    """
    Apply a generic HU window and normalize to [0, 1].
    """
    if width <= 0:
        raise ValueError("width must be positive")

    low = center - width / 2.0
    high = center + width / 2.0

    x = np.asarray(image, dtype=np.float32)
    x = np.clip(x, low, high)

    return (x - low) / (high - low)


def lung_window(image):
    """
    Example lung window.
    """
    return apply_window(
        image,
        center=-600.0,
        width=1500.0
    )
