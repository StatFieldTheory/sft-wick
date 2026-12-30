"""White noise with a spatially varying amplitude and one common driver."""

import numpy as np


def sigma2(x, t, y):
    return np.array([[(1.0 + x) * (1.0 + y)]])
