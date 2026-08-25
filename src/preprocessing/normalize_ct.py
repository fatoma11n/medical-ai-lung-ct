import numpy as np

def clip_and_normalize(volume, hu_min=-1000.0, hu_max=400.0):
    """
    Clip CT-like intensity values to a HU range
    and scale them to [0, 1].

    Generic portfolio example only.
    """
    if hu_max <= hu_min:
        raise ValueError("hu_max must be greater than hu_min")

    x = np.asarray(volume, dtype=np.float32)
    x = np.clip(x, hu_min, hu_max)

    return (x - hu_min) / (hu_max - hu_min)
