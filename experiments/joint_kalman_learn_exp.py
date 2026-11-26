"""Train Gain-HiP on simulated positions, then compare fixed-reset action queries."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import pad

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint, update_joint
from experiments.joint_kalman_exp import (
    ACTION_DIRECTION,
    OBSERVATION_NOISE,
    STATE_NOISE,
    STATE_OBSERVATION,
    STATE_TRANSITION,
)
from gainhip.losses import gaussian_nll


ROOT = Path(__file__).resolve().parents[1]
STATE_SIZE = 2
DYNAMICS_SIZE = 2
ACTION_SIZE = 3
SUPPORT_STEPS = 12
QUERY_STEPS = 8
VELOCITY_SCALE = 2.0


class LearnedDynamics(nn.Module):
    """Learn f^0(z,a) and a dense B(z,a) with action and velocity interactions."""

    def __init__(
        self,
        action_size=ACTION_SIZE,
        dynamics_size=DYNAMICS_SIZE,
        *,
        state_noise=STATE_NOISE,
        observation_noise=OBSERVATION_NOISE,
        passive_sensitivity=False,
        initial_state_variance=(1.0, 1.0),
        velocity_scale=VELOCITY_SCALE,
    ):
        super().__init__()
        self.state_size = STATE_SIZE
        self.dynamics_size = dynamics_size
        self.initial_state_variance = initial_state_variance
        self.velocity_scale = velocity_scale
        self.position_coupling = nn.Parameter(torch.tensor(0.8))
        self.decay_logit = nn.Parameter(torch.logit(torch.tensor(0.75)))
        self.control = nn.Parameter(0.1 * torch.randn(action_size, STATE_SIZE))
        self.sensitivity_bias = nn.Parameter(torch.zeros(STATE_SIZE, dynamics_size))
        self.action_sensitivity = nn.Parameter(0.2 * torch.randn(action_size, STATE_SIZE * dynamics_size))
        self.velocity_sensitivity = nn.Parameter(0.02 * torch.randn(action_size, STATE_SIZE * dynamics_size))
        if passive_sensitivity:
            self.passive_sensitivity = nn.Parameter(0.1 * torch.randn(STATE_SIZE, dynamics_size))
            self.nominal_velocity_term = nn.Parameter(torch.zeros(STATE_SIZE))
        else:
            self.register_parameter("passive_sensitivity", None)
            self.register_parameter("nominal_velocity_term", None)
        self.register_buffer("state_noise", state_noise.float())
        self.register_buffer("observation_matrix", STATE_OBSERVATION.float())
        self.register_buffer("observation_noise", observation_noise.float())

    def forward(self, state, dynamics, action):
        one = self.position_coupling.new_ones(())
        zero = self.position_coupling.new_zeros(())
        state_matrix = torch.stack(
            (one, self.position_coupling, zero, self.decay_logit.sigmoid())
        ).reshape(STATE_SIZE, STATE_SIZE)
        velocity_feature = torch.tanh(state[..., 1:2] / self.velocity_scale)
        shape = (self.state_size, self.dynamics_size)
        action_term = (action @ self.action_sensitivity).unflatten(-1, shape)
        interaction_term = (action @ self.velocity_sensitivity).unflatten(-1, shape)
        dynamics_jacobian = self.sensitivity_bias + action_term + velocity_feature.unsqueeze(-1) * interaction_term
        if self.passive_sensitivity is not None:
            dynamics_jacobian = dynamics_jacobian + state[..., 1:2].unsqueeze(-1) * self.passive_sensitivity
        nominal = state @ state_matrix.T + action @ self.control
        if self.nominal_velocity_term is not None:
            nominal = nominal + velocity_feature * self.nominal_velocity_term
        next_state = nominal + (dynamics_jacobian @ dynamics.unsqueeze(-1)).squeeze(-1)

        # d_z [f^0(z,a) + B(z,a) l] includes the velocity derivative of B.
        feature_derivative = (1.0 - velocity_feature.square()) / self.velocity_scale
        velocity_column = (interaction_term @ dynamics.unsqueeze(-1)).squeeze(-1)
        if self.nominal_velocity_term is not None:
            velocity_column = velocity_column + self.nominal_velocity_term
        velocity_column = velocity_column * feature_derivative
        if self.passive_sensitivity is not None:
            velocity_column = velocity_column + (self.passive_sensitivity @ dynamics.unsqueeze(-1)).squeeze(-1)
        state_jacobian = state_matrix + torch.stack((torch.zeros_like(velocity_column), velocity_column), dim=-1)
        return next_state, state_jacobian, dynamics_jacobian

    def predict(self, mean, covariance, action):
        state, dynamics = mean.split((self.state_size, self.dynamics_size), dim=-1)
        next_state, state_jacobian, dynamics_jacobian = self(state, dynamics, action)
        return predict_joint(
            mean, covariance, next_state, state_jacobian, dynamics_jacobian, self.state_noise
        )

    def observation_distribution(self, mean, covariance):
        return mean[..., :1], covariance[..., 0, 0].unsqueeze(-1) + self.observation_noise[0, 0]


def simulate(actions, initial_state, true_dynamics, process_draws, measurement_draws):
    """Generate positions under a fixed latent parameter, with known simulator weights."""
    transition = STATE_TRANSITION.float()
    direction = ACTION_DIRECTION.float()
    modulation = torch.tensor([0.14, -0.11])
    state_std = STATE_NOISE.diagonal().float().sqrt()
    observation_std = OBSERVATION_NOISE.float().sqrt().item()
    state = initial_state
    observations = []
    for step in range(actions.shape[-2]):
        action = actions[..., step, :]
        velocity_feature = torch.tanh(state[..., 1:2] / VELOCITY_SCALE)
        sensitivity = action[..., 1:] * (1.0 + velocity_feature * modulation)
        acceleration = action[..., 0] + (sensitivity * true_dynamics).sum(dim=-1)
        state = state @ transition.T + acceleration.unsqueeze(-1) * direction
        state = state + state_std * process_draws[..., step, :]
        observations.append(state[..., :1] + observation_std * measurement_draws[..., step, :])
    return torch.stack(observations, dim=-2)


def signed_excitation(count, steps, generator):
    magnitude = 0.55 + 0.9 * torch.rand((count, steps, DYNAMICS_SIZE), generator=generator)
    sign = torch.where(
        torch.rand((count, 1, DYNAMICS_SIZE), generator=generator) < 0.5, -1.0, 1.0
    )
    return magnitude * sign


def make_episodes(history_gates, seed, *, excitation_steps=SUPPORT_STEPS, coast_steps=0):
    """Pair histories and queries on the same physical system while resetting query z."""
    generator = torch.Generator().manual_seed(seed)
    count, histories, _ = history_gates.shape
    dynamics = torch.randn((count, 1, DYNAMICS_SIZE), generator=generator)
    initial_state = torch.randn((count, 1, STATE_SIZE), generator=generator)
    support_steps = excitation_steps + coast_steps
    support_control = 0.35 * torch.randn((count, 1, support_steps, 1), generator=generator)
    support_excitation = signed_excitation(count, support_steps, generator)
    support_actions = torch.cat((
        support_control.expand(-1, histories, -1, -1),
        support_excitation[:, None] * history_gates[:, :, None, :],
    ), dim=-1)
    support_actions[:, :, excitation_steps:] = 0.0
    support_observations = simulate(
        support_actions, initial_state, dynamics,
        torch.randn((count, 1, support_steps, STATE_SIZE), generator=generator),
        torch.randn((count, 1, support_steps, 1), generator=generator),
    )

    query_gates = torch.eye(DYNAMICS_SIZE)[None, :, None, :]
    # Query chunks include a brief reversal absent from the support excitation pattern.
    query_profile = torch.tensor([0.8, 1.1, 1.0, -0.5, -0.3, 0.9, 1.0, 0.85])
    query_excitation = signed_excitation(count, QUERY_STEPS, generator) * query_profile[:, None]
    query_control = 0.35 * torch.randn((count, DYNAMICS_SIZE, QUERY_STEPS, 1), generator=generator)
    query_actions = torch.cat((query_control, query_excitation[:, None] * query_gates), dim=-1)
    query_observations = simulate(
        query_actions, torch.zeros((count, DYNAMICS_SIZE, STATE_SIZE)), dynamics,
        torch.randn((count, DYNAMICS_SIZE, QUERY_STEPS, STATE_SIZE), generator=generator),
        torch.randn((count, DYNAMICS_SIZE, QUERY_STEPS, 1), generator=generator),
    )
    return support_actions, support_observations, query_actions, query_observations


def filter_history(
    model, actions, observations, *, update_dynamics=True, clear_cross_covariance=False,
    on_update=None, context_prior=None, observe_after=0,
):
    """Filter a history, optionally predicting through an unobserved prefix."""
    batch_size = actions.shape[0]
    if context_prior is None:
        context_prior = actions.new_zeros(model.dynamics_size), actions.new_ones(model.dynamics_size)
    context_mean, context_variance = context_prior
    mean = torch.cat((actions.new_zeros(model.state_size), context_mean)).expand(batch_size, -1)
    initial_variance = torch.cat((actions.new_tensor(model.initial_state_variance), context_variance))
    covariance = torch.diag(initial_variance).expand(batch_size, -1, -1)
    block_mask = None
    if clear_cross_covariance:
        block_mask = torch.block_diag(
            actions.new_ones((model.state_size, model.state_size)),
            actions.new_ones((model.dynamics_size, model.dynamics_size)),
        )
    means, variances = [], []
    for step, (action, observation) in enumerate(zip(actions.unbind(1), observations.unbind(1))):
        prior_mean, prior_covariance = model.predict(mean, covariance, action)
        predicted, variance = model.observation_distribution(prior_mean, prior_covariance)
        means.append(predicted)
        variances.append(variance)
        if step < observe_after:
            mean, covariance = prior_mean, prior_covariance
            continue
        mean, covariance, state_gain, dynamics_gain = update_joint(
            prior_mean, prior_covariance, observation, model.observation_matrix, model.observation_noise,
            update_dynamics=update_dynamics,
        )
        if block_mask is not None:
            covariance = covariance * block_mask
        if on_update is not None:
            on_update(prior_mean, prior_covariance, mean, covariance, state_gain, dynamics_gain, observation - predicted)
    return mean, covariance, torch.stack(means, dim=1), torch.stack(variances, dim=1)


def forecast_from_belief(model, mean, covariance, actions):
    predicted, variances = [], []
    for action in actions.unbind(-2):
        mean, covariance = model.predict(mean, covariance, action)
        observed, variance = model.observation_distribution(mean, covariance)
        predicted.append(observed)
        variances.append(variance)
    return torch.stack(predicted, dim=-2), torch.stack(variances, dim=-2)


def query_predictions(model, history_mean, history_covariance, actions):
    # The simulator sets z to (0,0), so the reset belief is delta(z) times q(l|history).
    branches = actions.shape[1]
    state_size = model.state_size
    mean = pad(history_mean[..., state_size:], (state_size, 0)).repeat_interleave(branches, dim=0)
    covariance = pad(
        history_covariance[..., state_size:, state_size:],
        (state_size, 0, state_size, 0),
    ).repeat_interleave(branches, dim=0)
    predicted, variances = forecast_from_belief(model, mean, covariance, actions.flatten(0, 1))
    shape = (*actions.shape[:3], 1)
    return predicted.reshape(shape), variances.reshape(shape)


def train(model, data, epochs, batch_size, shuffle_seed):
    support_actions, support_observations, query_actions, query_observations = data
    count = support_actions.shape[0]
    generator = torch.Generator().manual_seed(shuffle_seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0007)
    losses = []
    for epoch in range(epochs):
        support_total = 0.0
        query_total = 0.0
        for indices in torch.randperm(count, generator=generator).split(batch_size):
            posterior_mean, posterior_covariance, support_mean, support_variance = filter_history(
                model, support_actions[indices, 0], support_observations[indices, 0]
            )
            query_mean, query_variance = query_predictions(
                model, posterior_mean, posterior_covariance, query_actions[indices]
            )
            support_loss = gaussian_nll(support_observations[indices, 0], support_mean, support_variance.clone())
            query_loss = gaussian_nll(query_observations[indices], query_mean, query_variance.clone())
            optimizer.zero_grad(set_to_none=True)
            (support_loss + query_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            support_total += support_loss.item() * len(indices)
            query_total += query_loss.item() * len(indices)
        scheduler.step()
        losses.append({"support_nll": support_total / count, "query_nll": query_total / count})
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            print(
                f"Epoch {epoch + 1}/{epochs}: support NLL {losses[-1]['support_nll']:.4f}, "
                f"open-loop query NLL {losses[-1]['query_nll']:.4f}",
                flush=True,
            )
    return losses


def endpoint_metrics(mean, variance, reference):
    error = mean - reference
    return {
        "rmse": error.square().mean().sqrt().item(),
        "nll": gaussian_nll(reference, mean, variance.clone()).item(),
        "rms_predictive_std": variance.mean().sqrt().item(),
        "coverage_95": (error.abs() <= 1.959963984540054 * variance.sqrt()).float().mean().item(),
    }


@torch.no_grad()
def evaluate(model, data):
    support_actions, support_observations, query_actions, query_observations = data
    results = {}
    for history_direction in range(DYNAMICS_SIZE):
        forecasts = {}
        for label, update_dynamics in (("full", True), ("kl_zero", False)):
            mean, covariance, _, _ = filter_history(
                model, support_actions[:, history_direction], support_observations[:, history_direction],
                update_dynamics=update_dynamics,
            )
            forecasts[label] = query_predictions(model, mean, covariance, query_actions)
        results[f"history_l{history_direction + 1}"] = {
            f"query_l{query_direction + 1}": {
                label: endpoint_metrics(
                    mean[:, query_direction, -1], variance[:, query_direction, -1],
                    query_observations[:, query_direction, -1],
                )
                for label, (mean, variance) in forecasts.items()
            }
            for query_direction in range(DYNAMICS_SIZE)
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--train-count", type=int, default=2048)
    parser.add_argument("--test-count", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "joint_kalman" / "learned")
    args = parser.parse_args()
    if min(args.epochs, args.train_count, args.test_count, args.batch_size) < 1:
        parser.error("epochs, trajectory counts, and batch size must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train_patterns = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    train_gates = train_patterns[torch.arange(args.train_count) % len(train_patterns)][:, None, :]
    test_gates = torch.eye(DYNAMICS_SIZE).expand(args.test_count, -1, -1)
    training = make_episodes(train_gates, args.seed + 1)
    testing = make_episodes(test_gates, args.seed + 2)
    model = LearnedDynamics()
    print(
        f"Training {args.train_count} histories for {args.epochs} epochs; "
        f"held-out {args.test_count} paired systems per history direction",
        flush=True,
    )
    losses = train(model, training, args.epochs, args.batch_size, args.seed + 3)
    model.eval()
    results = {
        "run": {
            "seed": args.seed,
            "train_histories": args.train_count,
            "test_systems": args.test_count,
            "support_steps": SUPPORT_STEPS,
            "query_steps": QUERY_STEPS,
            "fixed_query_state": [0.0, 0.0],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
        },
        "training_losses": losses,
        "endpoint_observation_metrics": evaluate(model, testing),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(results, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "run": results["run"]}, args.output_dir / "model.ckpt")
    print(json.dumps(results["endpoint_observation_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
