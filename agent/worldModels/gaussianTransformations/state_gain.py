"""State-only Kalman correction for the packed HiP-RSSM state covariance."""

import torch
from torch import nn

from agent.worldModels.gaussianTransformations.joint_kalman import condition_gaussian


def covariance_features(covariance):
    """Pack the state covariance for the existing HiP-RSSM decoder."""
    upper, lower, side = covariance
    return torch.cat((upper, lower, side.expand_as(upper)), dim=-1)


class StateGainUpdate(nn.Module):
    """Apply K^z and a Joseph update with H selecting the observed state coordinates."""

    def forward(self, prior_mean, prior_cov, obs_mean, obs_var, obs_valid):
        upper, lower, side = prior_cov
        side = side.expand_as(upper)
        observed_size = upper.shape[-1]

        side_matrix = torch.diag_embed(side)
        upper_row = torch.cat((torch.diag_embed(upper), side_matrix), dim=-1)
        lower_row = torch.cat((side_matrix, torch.diag_embed(lower)), dim=-1)
        covariance = torch.cat((upper_row, lower_row), dim=-2)

        valid = obs_valid.squeeze(-2)
        expected = prior_mean[..., :observed_size]
        measurement = torch.where(valid, obs_mean.squeeze(-2), expected)
        variance = torch.where(valid, obs_var.squeeze(-2), 1.0).clamp_min(1e-6)
        observation_matrix = torch.eye(
            observed_size, prior_mean.shape[-1], dtype=prior_mean.dtype, device=prior_mean.device
        )
        posterior_mean, posterior_covariance, _ = condition_gaussian(
            prior_mean, covariance, measurement, observation_matrix, torch.diag_embed(variance)
        )
        posterior_mean = torch.where(valid, posterior_mean, prior_mean)

        posterior_parts = (
            posterior_covariance[..., :observed_size, :observed_size],
            posterior_covariance[..., observed_size:, observed_size:],
            posterior_covariance[..., :observed_size, observed_size:],
        )
        posterior_cov = [
            torch.where(valid, part.diagonal(dim1=-2, dim2=-1), prior_part)
            for part, prior_part in zip(posterior_parts, (upper, lower, side))
        ]
        return posterior_mean, posterior_cov
