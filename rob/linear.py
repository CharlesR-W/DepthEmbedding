"""Shifted linear affinity on unit activation vectors, before Sinkhorn scaling."""

import numpy as np


def shifted_cosine(cosine):
    """Use the same shift on every training and held-out row, including split fits."""
    return 1.0 + np.clip(cosine, -1.0, 1.0)
