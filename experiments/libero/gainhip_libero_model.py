"""Joint state/dynamics filtering for fixed-start LIBERO action queries."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn.functional import pad

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint, update_joint


@dataclass
class HistoryTrace:
    """Normalized quantities after each issued action, excluding the initial frame."""

    prior_covariance: torch.Tensor
    posterior_mean: torch.Tensor
    posterior_covariance: torch.Tensor
    state_gain: torch.Tensor
    dynamics_gain: torch.Tensor
    innovation: torch.Tensor


@dataclass
class HistoryResult:
    """Final joint posterior and the one-step observation predictions along the history."""

    mean: torch.Tensor
    covariance: torch.Tensor
    predicted_mean: torch.Tensor
    predicted_variance: torch.Tensor
    trace: HistoryTrace | None = None


class LiberoJointFilter(nn.Module):
    """A learned EKF with nine observed coordinates, nine displacements and a 2D context.

    The displacement state is in normalized position units per control step. Training
    and inference use issued actions and measured positions, plus a known task ID.
    Returned observation moments are normalized and include the known sensor variance.
    The context is constant by default. A positive dynamics_process_noise_std allows
    random-walk uncertainty in normalized context units per control step.
    """

    observation_size = 9
    state_size = 18
    dynamics_size = 2
    action_size = 7

    def __init__(self, observation_location, observation_scale, observation_noise_std, *, hidden_size=48,
                 dynamics_process_noise_std=0.0):
        super().__init__()
        location = torch.as_tensor(observation_location, dtype=torch.float32)
        scale = torch.as_tensor(observation_scale, dtype=torch.float32)
        noise = torch.as_tensor(observation_noise_std, dtype=torch.float32)
        self.dynamics_process_noise_std = float(dynamics_process_noise_std)
        dynamics_variance = self.dynamics_process_noise_std * self.dynamics_process_noise_std
        if (not isfinite(self.dynamics_process_noise_std) or self.dynamics_process_noise_std < 0
                or dynamics_variance > torch.finfo(location.dtype).max):
            raise ValueError("Dynamics process noise requires a nonnegative finite standard deviation and finite variance")
        if (location.ndim != 2 or location.shape[-1] != self.observation_size
                or location.shape != scale.shape or noise.shape not in (scale.shape, scale.shape[-1:])):
            raise ValueError("Expected per-task locations/scales and physical sensor noise for nine observations")
        if not torch.isfinite(location).all() or not torch.isfinite(scale).all() or not torch.isfinite(noise).all():
            raise ValueError("Observation normalization and noise must be finite")
        if (scale <= 0).any() or (noise < 0).any():
            raise ValueError("Observation scales must be positive and sensor noise nonnegative")
        self.task_count = len(location)
        self.register_buffer("observation_location", location.clone())
        self.register_buffer("observation_scale", scale.clone())
        self.register_buffer("_measurement_variance", (noise / scale).square().clamp_min(1e-8))
        observation_matrix = torch.eye(self.observation_size, self.state_size)
        self.register_buffer("observation_matrix", observation_matrix)
        self.register_buffer("_displacement_matrix", observation_matrix.roll(self.observation_size, dims=1))
        self.register_buffer("_task_encoding", torch.eye(self.task_count))
        self.register_buffer("_context_covariance", torch.eye(self.dynamics_size))
        self.register_buffer(
            "_dynamics_process_covariance",
            self._context_covariance * dynamics_variance if dynamics_variance else None,
            persistent=False,
        )
        self.register_buffer("_cross_mask", torch.block_diag(
            torch.ones(self.state_size, self.state_size), torch.ones(self.dynamics_size, self.dynamics_size),
        ))

        condition_size = self.observation_size + self.task_count
        self.input_layer = nn.Linear(self.state_size + self.action_size + condition_size, hidden_size)
        self.hidden_layer = nn.Linear(hidden_size, hidden_size)
        self.residual = nn.Linear(hidden_size, self.observation_size * (1 + self.dynamics_size))
        self.initial_displacement = nn.Linear(condition_size, self.observation_size)
        self.displacement_carry = nn.Parameter(torch.full((self.observation_size,), 0.25))

        # Learn model uncertainty while keeping the sensor noise at the injected level.
        self.process_log_std = nn.Parameter(torch.tensor([0.004] * 9 + [0.025] * 9).log().repeat(self.task_count, 1))
        self.initial_displacement_log_std = nn.Parameter(torch.full(scale.shape, 0.04).log())
        with torch.no_grad():
            self.residual.weight.mul_(0.10)
            self.residual.bias.zero_()
            self.initial_displacement.weight.zero_()
            self.initial_displacement.bias.zero_()

    def _normalization(self, observation, task):
        extra_dims = (1,) * (observation.ndim - 2)
        shape = (len(task), *extra_dims, self.observation_size)
        location = self.observation_location[task].reshape(shape)
        scale = self.observation_scale[task].reshape(shape)
        return location, scale

    def normalize(self, observation, task):
        """Convert [batch, ..., coordinate] positions from meters to model units."""
        location, scale = self._normalization(observation, task)
        return (observation.to(location.dtype) - location) / scale

    def denormalize(self, observation, task):
        """Convert normalized observation means from the model to meters."""
        location, scale = self._normalization(observation, task)
        return observation * scale + location

    def measurement_variance(self, task):
        """Known diagonal sensor variance in normalized coordinates."""
        return self._measurement_variance[task]

    def conditioning(self, reference_obs, task):
        return torch.cat((self.normalize(reference_obs, task), self._task_encoding[task]), dim=-1)

    def _initial_belief(self, conditioning, task, context_prior):
        pose = conditioning[..., :self.observation_size]
        displacement = 0.3 * self.initial_displacement(conditioning).tanh()
        displacement_std = self.initial_displacement_log_std[task].clamp(-7.0, 0.0).exp()
        state_covariance = torch.diag_embed(torch.cat((self.measurement_variance(task), displacement_std.square()), dim=-1))
        if context_prior is None:
            context_mean = pose.new_zeros((len(pose), self.dynamics_size))
            context_covariance = self._context_covariance.expand(len(pose), -1, -1)
        else:
            context_mean, context_covariance = context_prior
        mean = torch.cat((pose, displacement, context_mean), dim=-1)
        covariance = (
            pad(state_covariance, (0, self.dynamics_size, 0, self.dynamics_size))
            + pad(context_covariance, (self.state_size, 0, self.state_size, 0))
        )
        return mean, covariance

    def _process_covariance(self, task):
        process_std = self.process_log_std[task].clamp(-8.0, -0.7).exp()
        return torch.diag_embed(process_std.square())

    def transition_linearization(self, state, context, issued_action, conditioning):
        """Evaluate f0 + B*l and its exact, differentiable local state and context Jacobians."""
        pose, displacement = state.split(self.observation_size, dim=-1)
        h1 = self.input_layer(torch.cat((state, issued_action, conditioning), dim=-1)).tanh()
        h2 = self.hidden_layer(h1).tanh()
        residual = self.residual(h2).unflatten(-1, (self.observation_size, 1 + self.dynamics_size))
        nominal, sensitivity = residual[..., 0], residual[..., 1:]
        carry = 0.95 * self.displacement_carry.sigmoid()
        next_displacement = carry * displacement + nominal + (sensitivity @ context.unsqueeze(-1)).squeeze(-1)
        next_state = torch.cat((pose + next_displacement, next_displacement), dim=-1)

        # Derivative of both the nominal term and the state-dependent sensitivity B(z,a)*l.
        output_weights = self.residual.weight.unflatten(0, (self.observation_size, 1 + self.dynamics_size))
        output_jacobian = output_weights[:, 0] + torch.einsum("...l,olh->...oh", context, output_weights[:, 1:])
        state_jacobian = (output_jacobian * (1.0 - h2.square()).unsqueeze(-2)) @ self.hidden_layer.weight
        state_jacobian = (state_jacobian * (1.0 - h1.square()).unsqueeze(-2)) @ self.input_layer.weight[:, :self.state_size]
        displacement_jacobian = state_jacobian + carry.unsqueeze(-1) * self._displacement_matrix
        a = torch.cat((self.observation_matrix + displacement_jacobian, displacement_jacobian), dim=-2)
        b = torch.cat((sensitivity, sensitivity), dim=-2)
        return next_state, a, b

    def _project_position(self, state, next_state, a, b, limit):
        coordinate, lower, upper = limit
        displacement = self.observation_size + coordinate
        raw = next_state[..., coordinate]
        position = torch.clamp(raw, min=lower, max=upper)
        interior = ((raw >= lower) & (raw <= upper)).unsqueeze(-1)
        state_row = a[..., coordinate, :] * interior
        context_row = b[..., coordinate, :] * interior

        projected, a, b = next_state.clone(), a.clone(), b.clone()
        projected[..., coordinate] = position
        projected[..., displacement] = position - state[..., coordinate]
        a[..., coordinate, :] = state_row
        a[..., displacement, :] = state_row - self.observation_matrix[coordinate]
        b[..., coordinate, :] = context_row
        b[..., displacement, :] = context_row
        return projected, a, b

    def _predict(self, mean, covariance, action, conditioning, process_covariance, *, position_limit=None):
        state, context = mean.split((self.state_size, self.dynamics_size), dim=-1)
        next_state, a, b = self.transition_linearization(state, context, action, conditioning)
        if position_limit is not None:
            next_state, a, b = self._project_position(state, next_state, a, b, position_limit)
        return predict_joint(mean, covariance, next_state, a, b, process_covariance,
                             dynamics_noise=self._dynamics_process_covariance)

    def _observation_moments(self, mean, covariance, sensor_variance):
        prediction = mean[..., :self.observation_size]
        variance = covariance.diagonal(dim1=-2, dim2=-1)[..., :self.observation_size] + sensor_variance
        return prediction, variance

    def filter_history(self, reference_obs, history_action, history_observation, mask, task, mode="full", *,
                       diagnostics=False, context_prior=None, initial_joint=None, noise_scale=1.0):
        """Filter T issued actions and T+1 observations. The time-zero frame is shared reference.

        Masked controls still propagate the joint prior. A shared T+1 mask or a batch
        of masks selects which later measurements enter each Joseph update. In
        `clear_cross`, cross covariance is cleared just after each actual update;
        the next prediction may rebuild its direct action term B P_ll.
        An explicit joint prior resumes an existing history from its boundary.
        The noise scale applies to feedback standard deviation.
        """
        if mode not in ("full", "kl_zero", "clear_cross"):
            raise ValueError(f"Unknown joint filter mode: {mode}")
        batch, steps, action_size = history_action.shape
        expected_observations = (batch, steps + 1, self.observation_size)
        if (steps < 1 or action_size != self.action_size or history_observation.shape != expected_observations
                or mask.shape not in ((steps + 1,), (batch, steps + 1))):
            raise ValueError("History must have T issued actions, T+1 observation frames and a matching mask")
        common_mask = mask.to(torch.bool).tolist() if mask.ndim == 1 else None
        conditioning = self.conditioning(reference_obs, task)
        actions = history_action.to(conditioning.dtype)
        observations = self.normalize(history_observation, task)
        sensor_variance = self.measurement_variance(task) * (noise_scale ** 2)
        sensor_covariance = torch.diag_embed(sensor_variance)
        process_covariance = self._process_covariance(task)
        if initial_joint is None:
            mean, covariance = self._initial_belief(conditioning, task, context_prior)
        else:
            if context_prior is not None:
                raise ValueError("Pass either a joint prior or a context prior")
            mean, covariance = initial_joint
        predicted_means, predicted_variances = [], []
        trace = []

        for step, action in enumerate(actions.unbind(dim=1), start=1):
            prior_mean, prior_covariance = self._predict(mean, covariance, action, conditioning, process_covariance)
            predicted, variance = self._observation_moments(prior_mean, prior_covariance, sensor_variance)
            predicted_means.append(predicted)
            predicted_variances.append(variance)

            if common_mask is not None and not common_mask[step]:
                mean, covariance = prior_mean, prior_covariance
                if diagnostics:
                    state_gain = mean.new_zeros((batch, self.state_size, self.observation_size))
                    dynamics_gain = mean.new_zeros((batch, self.dynamics_size, self.observation_size))
                    innovation = torch.zeros_like(predicted)
            else:
                valid = None if common_mask is not None else mask[:, step].to(torch.bool).unsqueeze(-1)
                reading = observations[:, step]
                # Missing values stay outside even the computed branch, so NaNs cannot enter gradients.
                if valid is not None:
                    reading = torch.where(valid, reading, predicted)
                mean, covariance, state_gain, dynamics_gain = update_joint(
                    prior_mean, prior_covariance, reading, self.observation_matrix, sensor_covariance,
                    update_dynamics=mode != "kl_zero",
                )
                if mode == "clear_cross":
                    covariance = covariance * self._cross_mask
                if valid is not None:
                    mean = torch.where(valid, mean, prior_mean)
                    covariance = torch.where(valid.unsqueeze(-1), covariance, prior_covariance)
                    state_gain = torch.where(valid.unsqueeze(-1), state_gain, 0.0)
                    dynamics_gain = torch.where(valid.unsqueeze(-1), dynamics_gain, 0.0)
                if diagnostics:
                    innovation = reading - predicted
            if diagnostics:
                trace.append((prior_covariance, mean, covariance, state_gain, dynamics_gain, innovation))

        diagnostics_trace = HistoryTrace(*(torch.stack(items, dim=1) for items in zip(*trace))) if diagnostics else None
        return HistoryResult(
            mean, covariance, torch.stack(predicted_means, dim=1), torch.stack(predicted_variances, dim=1),
            diagnostics_trace,
        )

    def query_predictions(self, reference_obs, posterior, query_action, task, *,
                          joint_start=False, include_sensor=True, position_limit=None):
        """Roll out fixed-start queries from the inferred q(l), restarting pose and displacement.

        `posterior` accepts a HistoryResult, a `(mean, covariance)` tuple containing the
        joint state or the context marginal, or None for the model's prior. Action
        shapes [batch, query, time, action] and [batch, time, action] are supported.
        For a continuation use the complete joint posterior and set joint_start.
        Set include_sensor=False to return uncertainty of physical outcomes.
        An optional (coordinate, lower_m, upper_m) clamps the query position on
        each step and updates its displacement and propagation Jacobians.
        """
        single_query = query_action.ndim == 3
        if single_query:
            query_action = query_action.unsqueeze(1)
        batch, queries, steps, action_size = query_action.shape
        if action_size != self.action_size or queries < 1 or steps < 1:
            raise ValueError("Query must contain at least one sequence of issued actions")
        task = task.repeat_interleave(queries)
        conditioning = self.conditioning(reference_obs.repeat_interleave(queries, dim=0), task)
        context_prior = None
        if posterior is not None:
            mean, covariance = (posterior.mean, posterior.covariance) if isinstance(posterior, HistoryResult) else posterior
            context_prior = (
                mean[..., -self.dynamics_size:].repeat_interleave(queries, dim=0),
                covariance[..., -self.dynamics_size:, -self.dynamics_size:].repeat_interleave(queries, dim=0),
            )
        if joint_start:
            if posterior is None or mean.shape[-1] != self.state_size + self.dynamics_size:
                raise ValueError("A continuation requires a complete joint posterior")
            mean = mean.repeat_interleave(queries, dim=0)
            covariance = covariance.repeat_interleave(queries, dim=0)
        else:
            mean, covariance = self._initial_belief(conditioning, task, context_prior)
        sensor_variance = self.measurement_variance(task) if include_sensor else 0.0
        process_covariance = self._process_covariance(task)
        if position_limit is not None:
            coordinate, lower, upper = position_limit
            if not (0 <= coordinate < self.observation_size and isfinite(lower) and isfinite(upper) and lower < upper):
                raise ValueError("Expected a query coordinate and increasing finite position limits")
            location = self.observation_location[task, coordinate]
            scale = self.observation_scale[task, coordinate]
            position_limit = (coordinate, (lower - location) / scale, (upper - location) / scale)
        actions = query_action.to(conditioning.dtype).reshape(batch * queries, steps, action_size)
        predicted_means, predicted_variances = [], []
        for action in actions.unbind(dim=1):
            mean, covariance = self._predict(mean, covariance, action, conditioning, process_covariance,
                                             position_limit=position_limit)
            predicted, variance = self._observation_moments(mean, covariance, sensor_variance)
            predicted_means.append(predicted)
            predicted_variances.append(variance)
        shape = (batch, steps, self.observation_size) if single_query else (batch, queries, steps, self.observation_size)
        return torch.stack(predicted_means, dim=1).reshape(shape), torch.stack(predicted_variances, dim=1).reshape(shape)


def predictor_from_checkpoint(saved, device):
    """Restore a Gain-HiP filter, including its configured latent process noise."""
    if saved.get("predictor_kind", "gainhip") != "gainhip":
        raise ValueError("Expected a Gain-HiP checkpoint")
    model = LiberoJointFilter(
        saved["observation_location"], saved["observation_scale"], saved["observation_noise_std"],
        hidden_size=saved["hidden_size"], dynamics_process_noise_std=saved.get("dynamics_process_noise_std", 0.0),
    )
    model.load_state_dict(saved["state_dict"])
    return model.to(device)
