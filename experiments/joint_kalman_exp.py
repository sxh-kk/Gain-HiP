"""Verify Gain-HiP joint belief recursion against exact batch Gaussian conditioning."""

import argparse
import json
from pathlib import Path

import torch

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint, update_joint


ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64
STATE_TRANSITION = torch.tensor([[1.0, 1.0], [0.0, 0.9]], dtype=DTYPE)
ACTION_DIRECTION = torch.tensor([0.5, 1.0], dtype=DTYPE)
STATE_OBSERVATION = torch.tensor([[1.0, 0.0]], dtype=DTYPE)
STATE_NOISE = 0.001 * torch.eye(2, dtype=DTYPE)
OBSERVATION_NOISE = torch.tensor([[0.02]], dtype=DTYPE)
TOLERANCE = 1e-8


def action_schedule(excitation_scales=(1.0, 1.0)):
    phases = (
        ("no_excitation", 4, (0.0, 0.0)),
        ("excite_l1", 7, (1.0, 0.0)),
        ("carry_history", 1, (0.0, 0.0)),
        ("excite_l2", 12, (0.0, 1.0)),
    )
    phase_names = []
    excitations = []
    for phase, length, direction in phases:
        phase_names.extend([phase] * length)
        excitations.extend([direction] * length)
    nominal = 0.2 * torch.sin(0.35 * torch.arange(1, len(phase_names) + 1, dtype=DTYPE))
    excitation = torch.tensor(excitations, dtype=DTYPE) * torch.tensor(excitation_scales, dtype=DTYPE)
    actions = torch.cat((nominal[:, None], excitation), dim=1)
    return phase_names, actions


def trajectory_gaussian(initial_mean, initial_covariance, actions):
    """Express every state and observation as an affine map of independent standard normals."""
    state_size = STATE_TRANSITION.shape[0]
    observation_size = STATE_OBSERVATION.shape[0]
    joint_size = initial_mean.numel()
    noise_per_step = state_size + observation_size
    source_count = joint_size + len(actions) * noise_per_step
    initial_loading = initial_mean.new_zeros((joint_size, source_count))
    initial_loading[:, :joint_size] = torch.linalg.cholesky(initial_covariance)
    state_mean, dynamics_mean = initial_mean.split(state_size)
    state_loading, dynamics_loading = initial_loading.split(state_size)
    state_noise_loading = torch.linalg.cholesky(STATE_NOISE)
    observation_noise_loading = torch.linalg.cholesky(OBSERVATION_NOISE)

    joint_means, joint_loadings = [], []
    observation_means, observation_loadings = [], []
    for step, action in enumerate(actions):
        excitation = action[1:]
        acceleration = action[0] + excitation @ dynamics_mean
        state_mean = STATE_TRANSITION @ state_mean + ACTION_DIRECTION * acceleration
        state_loading = (
            STATE_TRANSITION @ state_loading + torch.outer(ACTION_DIRECTION, excitation @ dynamics_loading)
        )
        start = joint_size + step * noise_per_step
        state_loading[:, start:start + state_size] += state_noise_loading

        measurement_loading = STATE_OBSERVATION @ state_loading
        measurement_loading[:, start + state_size:start + noise_per_step] += observation_noise_loading
        joint_means.append(torch.cat((state_mean, dynamics_mean)))
        joint_loadings.append(torch.cat((state_loading, dynamics_loading)))
        observation_means.append(STATE_OBSERVATION @ state_mean)
        observation_loadings.append(measurement_loading)

    return (
        torch.stack(joint_means),
        torch.stack(joint_loadings),
        torch.stack(observation_means),
        torch.stack(observation_loadings),
    )


def batch_conditional(state_mean, state_loading, obs_means, obs_loadings, measurements):
    """Condition on the entire observation prefix directly, without using the filter recursion."""
    if measurements.numel() == 0:
        covariance = state_loading @ state_loading.T
        return state_mean, covariance, state_loading[:, :0]

    observations = obs_loadings.flatten(0, 1)
    weights = torch.linalg.solve(
        observations @ observations.T, observations @ state_loading.T
    ).T
    mean = state_mean + weights @ (measurements - obs_means).reshape(-1)
    residual_loading = state_loading - weights @ observations
    covariance = residual_loading @ residual_loading.T
    return mean, covariance, weights


def run(seed, excitation_scales=(1.0, 1.0)):
    phase_names, actions = action_schedule(excitation_scales)
    state_size = STATE_TRANSITION.shape[0]
    observation_size = STATE_OBSERVATION.shape[0]
    initial_mean = torch.zeros(state_size + actions.shape[1] - 1, dtype=DTYPE)
    initial_covariance = torch.eye(initial_mean.numel(), dtype=DTYPE)
    joint_means, joint_loadings, obs_means, obs_loadings = trajectory_gaussian(
        initial_mean, initial_covariance, actions
    )
    sources = torch.randn(
        joint_loadings.shape[-1], generator=torch.Generator().manual_seed(seed), dtype=DTYPE
    )
    truth = joint_means + joint_loadings @ sources
    measurements = obs_means + obs_loadings @ sources

    mean, covariance = initial_mean, initial_covariance
    max_errors = {}
    trace = []
    for step, action in enumerate(actions):
        state, dynamics = mean.split(state_size)
        dynamics_jacobian = torch.outer(ACTION_DIRECTION, action[1:])
        previous_dynamics_covariance = covariance[state_size:, state_size:]
        historical_cross = STATE_TRANSITION @ covariance[:state_size, state_size:]
        action_cross = dynamics_jacobian @ previous_dynamics_covariance
        next_state = STATE_TRANSITION @ state + ACTION_DIRECTION * action[0] + dynamics_jacobian @ dynamics
        prior_mean, prior_covariance = predict_joint(
            mean, covariance, next_state, STATE_TRANSITION, dynamics_jacobian, STATE_NOISE
        )
        prior_reference_mean, prior_reference_cov, _ = batch_conditional(
            joint_means[step], joint_loadings[step], obs_means[:step], obs_loadings[:step],
            measurements[:step],
        )

        mean, covariance, state_gain, dynamics_gain = update_joint(
            prior_mean, prior_covariance, measurements[step], STATE_OBSERVATION, OBSERVATION_NOISE
        )
        posterior_reference_mean, posterior_reference_cov, batch_weights = batch_conditional(
            joint_means[step], joint_loadings[step], obs_means[:step + 1], obs_loadings[:step + 1],
            measurements[:step + 1],
        )
        # The batch coefficient for the newest observation equals its gain given all earlier observations.
        reference_gain = batch_weights[:, -observation_size:]
        innovation = measurements[step] - STATE_OBSERVATION @ prior_mean[:state_size]
        innovation_covariance = (
            STATE_OBSERVATION @ prior_covariance[:state_size, :state_size] @ STATE_OBSERVATION.T
            + OBSERVATION_NOISE
        )
        dynamics_gain_from_terms = torch.linalg.solve(
            innovation_covariance, STATE_OBSERVATION @ (historical_cross + action_cross)
        ).T
        joint_gain = torch.cat((state_gain, dynamics_gain))
        covariance_reduction = joint_gain @ innovation_covariance @ joint_gain.T
        pairs = {
            "cross_covariance_time_update": (
                prior_covariance[:state_size, state_size:], historical_cross + action_cross,
            ),
            "static_dynamics_prior_mean": (prior_mean[state_size:], dynamics),
            "static_dynamics_prior_covariance": (
                prior_covariance[state_size:, state_size:], previous_dynamics_covariance,
            ),
            "Kl_from_time_update_terms": (dynamics_gain, dynamics_gain_from_terms),
            "joint_mean_update": (mean, prior_mean + joint_gain @ innovation),
            "joseph_and_compact_posterior": (covariance, prior_covariance - covariance_reduction),
            "dynamics_covariance_update": (
                covariance[state_size:, state_size:],
                previous_dynamics_covariance - dynamics_gain @ innovation_covariance @ dynamics_gain.T,
            ),
            "prior_mean": (prior_mean, prior_reference_mean),
            "prior_covariance": (prior_covariance, prior_reference_cov),
            "posterior_mean": (mean, posterior_reference_mean),
            "posterior_covariance": (covariance, posterior_reference_cov),
            "Kz": (state_gain, reference_gain[:state_size]),
            "Kl": (dynamics_gain, reference_gain[state_size:]),
        }
        step_errors = {}
        for name, (actual, expected) in pairs.items():
            torch.testing.assert_close(actual, expected, atol=TOLERANCE, rtol=0.0,
                                       msg=lambda msg: f"Step {step + 1}, {name}: {msg}")
            error = (actual - expected).abs().max().item()
            max_errors[name] = max(max_errors.get(name, 0.0), error)
            step_errors[name] = error

        trace.append({
            "step": step + 1,
            "phase": phase_names[step],
            "action": action.tolist(),
            "true_state_and_dynamics": truth[step].tolist(),
            "observation": measurements[step].tolist(),
            "B": dynamics_jacobian.tolist(),
            "historical_cross_covariance_term": historical_cross.tolist(),
            "action_cross_covariance_term": action_cross.tolist(),
            "innovation": innovation.tolist(),
            "innovation_covariance": innovation_covariance.tolist(),
            "dynamics_mean_correction": (dynamics_gain @ innovation).tolist(),
            "prior_mean": prior_mean.tolist(),
            "prior_covariance": prior_covariance.tolist(),
            "Kz": state_gain.tolist(),
            "Kl": dynamics_gain.tolist(),
            "exact_Kz": reference_gain[:state_size].tolist(),
            "exact_Kl": reference_gain[state_size:].tolist(),
            "posterior_mean": mean.tolist(),
            "posterior_covariance": covariance.tolist(),
            "exact_posterior_covariance": posterior_reference_cov.tolist(),
            "absolute_errors": step_errors,
        })

    summary = {
        "seed": seed,
        "dtype": str(DTYPE),
        "excitation_scales": list(excitation_scales),
        "steps": len(actions),
        "joint_coordinates": ["position", "velocity", "l1", "l2"],
        "absolute_tolerance": TOLERANCE,
        "max_absolute_errors": max_errors,
        "true_dynamics": truth[-1, state_size:].tolist(),
        "final_dynamics_posterior_mean": mean[state_size:].tolist(),
        "final_dynamics_posterior_std": covariance.diagonal()[state_size:].sqrt().tolist(),
    }
    return summary, trace


def run_many(seed, count):
    """Summarize independent trajectories with randomized known action sensitivities."""
    amplitude_generator = torch.Generator().manual_seed(seed)
    scales = 0.5 + torch.rand((count, 2), generator=amplitude_generator, dtype=DTYPE)
    state_size = STATE_TRANSITION.shape[0]
    max_errors = {}
    records = []

    for index, amplitude in enumerate(scales.tolist()):
        summary, trace = run(seed + index + 1, amplitude)
        for name, error in summary["max_absolute_errors"].items():
            max_errors[name] = max(max_errors.get(name, 0.0), error)
        truth = torch.tensor([step["true_state_and_dynamics"] for step in trace], dtype=DTYPE)
        priors = torch.tensor([step["prior_mean"] for step in trace], dtype=DTYPE)
        posteriors = torch.tensor([step["posterior_mean"] for step in trace], dtype=DTYPE)
        phase_variance = {
            step["phase"]: [step["posterior_covariance"][i][i] for i in range(state_size, truth.shape[-1])]
            for step in trace
        }
        history_gain = next(step["Kl"] for step in trace if step["phase"] == "carry_history")
        records.append({
            **summary,
            "state_prior_mse": (priors[:, :state_size] - truth[:, :state_size]).square().mean(0).tolist(),
            "state_posterior_mse": (posteriors[:, :state_size] - truth[:, :state_size]).square().mean(0).tolist(),
            "dynamics_posterior_variance_by_phase": phase_variance,
            "Kl_with_history_only": [row[0] for row in history_gain],
        })
        if index == 0:
            example_trace = trace

    prior_rmse = torch.tensor([row["state_prior_mse"] for row in records], dtype=DTYPE).mean(0).sqrt()
    posterior_rmse = torch.tensor([row["state_posterior_mse"] for row in records], dtype=DTYPE).mean(0).sqrt()
    dynamics_truth = torch.tensor([row["true_dynamics"] for row in records], dtype=DTYPE)
    dynamics_mean = torch.tensor([row["final_dynamics_posterior_mean"] for row in records], dtype=DTYPE)
    dynamics_std = torch.tensor([row["final_dynamics_posterior_std"] for row in records], dtype=DTYPE)
    dynamics_error = dynamics_mean - dynamics_truth
    coverage = (dynamics_error.abs() <= 1.959963984540054 * dynamics_std).to(DTYPE).mean(0)

    phase_variance = {
        phase: torch.tensor(
            [row["dynamics_posterior_variance_by_phase"][phase] for row in records], dtype=DTYPE
        ).mean(0).tolist()
        for phase in records[0]["dynamics_posterior_variance_by_phase"]
    }
    history_gain = torch.tensor([row["Kl_with_history_only"] for row in records], dtype=DTYPE)
    summary = {
        "seed": seed,
        "trajectories": count,
        "steps_per_trajectory": records[0]["steps"],
        "total_updates": sum(row["steps"] for row in records),
        "absolute_tolerance": TOLERANCE,
        "max_absolute_errors": max_errors,
        "excitation_scale_sampling_range": [0.5, 1.5],
        "state_rmse": {
            "position": {"prior": prior_rmse[0].item(), "posterior": posterior_rmse[0].item()},
            "velocity": {"prior": prior_rmse[1].item(), "posterior": posterior_rmse[1].item()},
        },
        "initial_dynamics_rmse": dynamics_truth.square().mean(0).sqrt().tolist(),
        "final_dynamics_rmse": dynamics_error.square().mean(0).sqrt().tolist(),
        "final_dynamics_rms_posterior_std": dynamics_std.square().mean(0).sqrt().tolist(),
        "final_dynamics_95_percent_coverage": coverage.tolist(),
        "mean_dynamics_posterior_variance_by_phase": phase_variance,
        "mean_absolute_Kl_with_history_only": history_gain.abs().mean(0).tolist(),
    }
    return {"summary": summary, "trajectories": records, "example_trace": example_trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectories", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trajectories < 1:
        parser.error("--trajectories must be positive")

    if args.trajectories == 1:
        summary, trace = run(args.seed)
        results = {"summary": summary, "trace": trace}
        default_name = "metrics.json"
    else:
        torch.set_num_threads(1)
        results = run_many(args.seed, args.trajectories)
        default_name = "batch_metrics.json"

    output = args.output or ROOT / "outputs" / "joint_kalman" / default_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
