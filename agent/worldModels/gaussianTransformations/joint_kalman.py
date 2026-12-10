"""Dense Gaussian prediction and conditioning for the joint state [z, l]."""

import torch
from torch.nn.functional import pad


def condition_gaussian(
    prior_mean, prior_covariance, measurement, observation_matrix, observation_noise, *, gain_row_scale=None
):
    """Condition one dense Gaussian, or a batch, and return the full gain."""
    cross_covariance = prior_covariance @ observation_matrix.transpose(-1, -2)
    innovation_covariance = observation_matrix @ cross_covariance + observation_noise
    if innovation_covariance.shape[-1] == 1:
        gain = cross_covariance / innovation_covariance
    else:
        gain = torch.linalg.solve(
            innovation_covariance, cross_covariance.transpose(-1, -2)
        ).transpose(-1, -2)
    if gain_row_scale is not None:
        gain = gain * gain_row_scale.unsqueeze(-1)

    predicted_measurement = (observation_matrix @ prior_mean.unsqueeze(-1)).squeeze(-1)
    innovation = measurement - predicted_measurement
    posterior_mean = prior_mean + (gain @ innovation.unsqueeze(-1)).squeeze(-1)

    identity = torch.eye(prior_mean.shape[-1], dtype=prior_mean.dtype, device=prior_mean.device)
    residual = identity - gain @ observation_matrix
    posterior_covariance = (
        residual @ prior_covariance @ residual.transpose(-1, -2)
        + gain @ observation_noise @ gain.transpose(-1, -2)
    )
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.transpose(-1, -2))
    return posterior_mean, posterior_covariance, gain


def predict_joint(
    mean, covariance, next_state_mean, state_jacobian, dynamics_jacobian, state_noise, *, dynamics_noise=None,
):
    """Propagate [z, l] with independent state noise and optional latent random-walk covariance."""
    state_size = next_state_mean.shape[-1]
    joint_size = mean.shape[-1]
    dynamics_size = joint_size - state_size
    upper = torch.cat((state_jacobian, dynamics_jacobian), dim=-1)
    identity = torch.eye(joint_size, dtype=mean.dtype, device=mean.device)
    lower = identity[state_size:].expand(*upper.shape[:-2], dynamics_size, joint_size)
    transition = torch.cat((upper, lower), dim=-2)
    noise = pad(state_noise, (0, dynamics_size, 0, dynamics_size))
    if dynamics_noise is not None:
        noise = noise + pad(dynamics_noise, (state_size, 0, state_size, 0))

    prior_mean = torch.cat((next_state_mean, mean[..., state_size:]), dim=-1)
    prior_covariance = transition @ covariance @ transition.transpose(-1, -2) + noise
    prior_covariance = 0.5 * (prior_covariance + prior_covariance.transpose(-1, -2))
    return prior_mean, prior_covariance


def update_joint(
    prior_mean, prior_covariance, measurement, state_observation, observation_noise, *, update_dynamics=True
):
    """Condition on a state observation with H_joint = [H, 0] and return both gain blocks."""
    state_size = state_observation.shape[-1]
    dynamics_size = prior_mean.shape[-1] - state_size
    observation_matrix = pad(state_observation, (0, dynamics_size))
    gain_row_scale = None
    if not update_dynamics:
        gain_row_scale = pad(prior_mean.new_ones(state_size), (0, dynamics_size))
    mean, covariance, gain = condition_gaussian(
        prior_mean, prior_covariance, measurement, observation_matrix, observation_noise,
        gain_row_scale=gain_row_scale,
    )
    return mean, covariance, gain[..., :state_size, :], gain[..., state_size:, :]
