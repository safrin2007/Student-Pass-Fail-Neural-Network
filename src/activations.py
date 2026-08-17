"""Activation functions implemented with NumPy."""

import numpy as np


def relu(values):
    """Return max(0, x) for every value in an array."""
    return np.maximum(0, values)


def relu_derivative(values):
    """Return the gradient of ReLU: 1 for positive inputs, otherwise 0."""
    return (values > 0).astype(float)


def sigmoid(values):
    """Map values to probabilities between 0 and 1."""
    clipped_values = np.clip(values, -500, 500)
    return 1 / (1 + np.exp(-clipped_values))

