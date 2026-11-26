"""Losses shared by the standalone Gain-HiP experiments."""

import math


def gaussian_nll(target, mean, variance):
    """Mean negative log likelihood with a diagonal Gaussian covariance."""
    stable_variance = variance + 1e-12
    standardized_square = (target - mean).square() / stable_variance
    per_component = (stable_variance.log() + math.log(2.0 * math.pi) + standardized_square) / 2.0
    return per_component.sum(dim=-1).mean()
