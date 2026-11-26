"""Evaluate full Gain-HiP on paired hidden-speed and damping interventions in Kitchen."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    ARC_TARGET,
    CLOSURE,
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_MODEL,
    DEFAULT_RESET_SOURCE,
    KitchenContactDynamics,
    OBSERVATION_STD,
    OPEN_GOAL_RAD,
    PULL_END,
    PULL_START,
    PULL_STEPS,
    ROOT,
    STEPS,
    TEST_DAMPING_MULTIPLIERS,
    TRAIN_DAMPING_MULTIPLIERS,
    command_features,
)
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import (
    endpoint_metrics,
    filter_history,
    forecast_from_belief,
    query_predictions,
    train,
)


REFERENCE_DAMPING_MULTIPLIER = 1.05
SPEED_RANGE = (-1.35, -0.80)
LOW_INFORMATION_STEPS = PULL_START - 1
RECOVERY_STEPS = 6
CONTINUATION_START = PULL_START + 6
CONTINUATION_LENGTH = 6


class KitchenBeliefDynamics(KitchenContactDynamics):
    """Condition sensitivity on the planned pull and estimated free door motion."""

    def __init__(self):
        super().__init__()
        self.initial_state_variance = (0.0, 0.022 ** 2)
        self.release_logit = nn.Parameter(torch.zeros(()))
        self.quiet_velocity = 0.006

    def forward(self, state, dynamics, action):
        driven_next, driven_a, driven_b = super().forward(state, dynamics, action)
        free_next, free_a, _ = super().forward(state, torch.zeros_like(dynamics), torch.zeros_like(action))

        velocity = state[..., 1:2]
        speed_squared = velocity.square()
        quiet_squared = self.quiet_velocity ** 2
        denominator = speed_squared + quiet_squared
        moving_velocity = velocity * speed_squared / denominator
        motion_derivative = speed_squared * (speed_squared + 3 * quiet_squared) / denominator.square()
        free_b = moving_velocity.unsqueeze(-1) * self.passive_sensitivity
        velocity_effect = (self.passive_sensitivity @ dynamics.unsqueeze(-1)).squeeze(-1)
        free_next = free_next + moving_velocity * velocity_effect
        free_a = free_a + torch.stack(
            (torch.zeros_like(velocity_effect), motion_derivative * velocity_effect), dim=-1
        )

        # Scheduled grip and arc targets are available during an open-loop query.
        closure = action[..., CLOSURE:CLOSURE + 1]
        pull_reached = action[..., ARC_TARGET:ARC_TARGET + 1] < 0.0
        coupling = pull_reached * (closure + (1.0 - closure) * self.release_logit.sigmoid())
        matrix_coupling = coupling.unsqueeze(-1)
        next_state = torch.lerp(free_next, driven_next, coupling)
        state_jacobian = torch.lerp(free_a, driven_a, matrix_coupling)
        dynamics_jacobian = torch.lerp(free_b, driven_b, matrix_coupling)
        return next_state, state_jacobian, dynamics_jacobian


def make_paired_trajectories(sim, controller, reset, damping_levels, repeats, seed, split):
    """Use one command and sensor-noise draw per profile across all physical conditions."""
    rng = np.random.default_rng(seed)
    profiles = rng.uniform(
        [[0.86, -0.40], [0.86, -0.38], [0.92, 0.08]],
        [[0.99, 0.40], [0.92, -0.08], [0.99, 0.38]],
        size=(repeats, 3, 2),
    )
    velocities = np.column_stack((np.zeros(repeats), rng.uniform(*SPEED_RANGE, size=repeats)))
    damping_labels = np.repeat(damping_levels, repeats)
    profile_indices = np.tile(np.arange(repeats), len(damping_levels))
    noise = rng.normal(scale=OBSERVATION_STD, size=(repeats, 3, STEPS))[profile_indices]
    commands = np.empty((repeats, 3, STEPS, sim.model.nu))
    arc_targets = np.empty((repeats, 3, STEPS))
    for profile, branches in enumerate(profiles):
        for branch, (opening, tempo) in enumerate(branches):
            commands[profile, branch], arc_targets[profile, branch] = sim.commands(
                *controller, opening, PULL_STEPS, tempo
            )
    commands = commands[profile_indices]
    arc_targets = arc_targets[profile_indices]
    initial_speeds = velocities[profile_indices]

    shape = (len(damping_labels), 2, STEPS)
    history_angles = np.empty(shape)
    history_velocities = np.empty(shape)
    history_forces = np.empty(shape)
    history_arm = np.empty((*shape, sim.model.nu))
    query_angles = np.empty(shape)
    query_forces = np.empty(shape)
    for i, damping in enumerate(damping_labels):
        for state_variant, speed in enumerate(initial_speeds[i]):
            angles, arm, force, velocity = sim.trace_joint_commands(
                damping, reset, commands[i, 0], initial_door_velocity=speed
            )
            history_angles[i, state_variant] = angles
            history_velocities[i, state_variant] = velocity
            history_forces[i, state_variant] = force
            history_arm[i, state_variant] = arm
        for branch, query_command in enumerate(commands[i, 1:]):
            query_angles[i, branch], _, query_forces[i, branch] = sim.run_joint_commands(damping, reset, query_command)
        if (i + 1) % repeats == 0:
            print(f"{split}: simulated {2 * (i + 1)}/{2 * len(damping_labels)} histories", flush=True)
    return {
        "damping_nm_s_per_rad": damping_labels,
        "profile_index": profile_indices,
        "initial_door_velocity_rad_s": initial_speeds,
        "commands_rad_and_m": commands,
        "arc_targets_rad": arc_targets,
        "history_actual_actuator_positions_rad_and_m": history_arm,
        "history_door_angles_rad": history_angles,
        "history_door_velocities_rad_s": history_velocities,
        "history_finger_force_n": history_forces,
        "history_observed_angles_rad": history_angles + noise[:, :1],
        "query_door_angles_rad": query_angles,
        "query_finger_force_n": query_forces,
        "query_observed_angles_rad": query_angles + noise[:, 1:],
    }


def make_tensors(data, reset_commands, command_scale, closed_angle, open_finger, closed_finger):
    actions = command_features(
        data["commands_rad_and_m"], data["arc_targets_rad"],
        reset_commands, command_scale, open_finger, closed_finger,
    ).repeat_interleave(2, dim=0)
    history_observations = torch.as_tensor(
        data["history_observed_angles_rad"].reshape(-1, 1, STEPS, 1) - closed_angle, dtype=torch.float32
    )
    query_observations = torch.as_tensor(
        data["query_observed_angles_rad"][..., None] - closed_angle, dtype=torch.float32
    ).repeat_interleave(2, dim=0)
    return actions[:, :1], history_observations, actions[:, 1:], query_observations


def physical_summary(data, closed_angle):
    history_angles = data["history_door_angles_rad"]
    query_angles = data["query_door_angles_rad"]
    history_contact = data["history_finger_force_n"] > CONTACT_THRESHOLD_NEWTON
    query_contact = data["query_finger_force_n"] > CONTACT_THRESHOLD_NEWTON
    nominal = history_angles[:, 0]
    pulse = np.diff(history_angles, axis=1).squeeze(1)
    return {
        "histories": int(history_angles.shape[0] * 2),
        "histories_open_with_finger_contact": int(
            (history_contact.any(axis=-1) & (closed_angle - history_angles[..., -1] >= OPEN_GOAL_RAD)).sum()
        ),
        "unique_queries": int(query_angles.shape[0] * query_angles.shape[1]),
        "queries_open_with_finger_contact": int(
            (query_contact.any(axis=-1) & (closed_angle - query_angles[..., -1] >= OPEN_GOAL_RAD)).sum()
        ),
        "nominal_histories_in_contact_before_pull": int(
            history_contact[:, 0, :LOW_INFORMATION_STEPS].any(axis=-1).sum()
        ),
        "nominal_max_precontact_angle_excursion_rad": float(
            np.max(np.abs(nominal[:, :LOW_INFORMATION_STEPS] - closed_angle))
        ),
        "first_sample_hidden_speed_angle_effect_rms_rad": float(np.sqrt(np.mean(pulse[:, 0] ** 2))),
        "first_pull_step_hidden_speed_angle_effect_rms_rad": float(np.sqrt(np.mean(pulse[:, PULL_START] ** 2))),
    }


def rmse(values):
    return values.square().mean().sqrt().item()


def correlation(values, labels):
    return float(np.corrcoef(values, labels)[0, 1]) if np.ptp(values) and np.ptp(labels) else None


@torch.no_grad()
def fit_context_prior(model, training_tensors):
    actions, observations, _, _ = training_tensors
    mean, covariance, _, _ = filter_history(model, actions[:, 0], observations[:, 0])
    context_mean = mean[:, -1:]
    context_variance = covariance[:, -1, -1:]
    # Match the marginal moments of the training histories' context posteriors.
    return context_mean.mean(dim=0), context_mean.var(dim=0, unbiased=False) + context_variance.mean(dim=0)


@torch.no_grad()
def evaluate(model, data, tensors, closed_angle, reference_damping, context_prior):
    history_actions, history_observations, query_actions, _ = tensors
    history_actions = history_actions[:, 0]
    history_observations = history_observations[:, 0]
    history_truth = torch.as_tensor(data["history_door_angles_rad"][..., None], dtype=torch.float32)
    query_truth = torch.as_tensor(data["query_door_angles_rad"][..., None], dtype=torch.float32)
    labels = data["damping_nm_s_per_rad"]
    reference = torch.as_tensor(np.isclose(labels, reference_damping))
    trace = []

    def record_update(prior_mean, prior_covariance, mean, covariance, state_gain, dynamics_gain, innovation):
        trace.append((
            prior_mean, prior_covariance, mean, covariance,
            state_gain.squeeze(-1), dynamics_gain.squeeze(-1), innovation,
        ))

    filter_history(
        model, history_actions, history_observations, on_update=record_update, context_prior=context_prior
    )
    prior_mu, prior_cov, posterior_mu, posterior_cov, kz, kl, innovation = (
        torch.stack(sequence, dim=1).unflatten(0, (-1, 2)) for sequence in zip(*trace)
    )
    history_prior = prior_mu[..., :1] + closed_angle
    history_posterior = posterior_mu[..., :1] + closed_angle
    history_variance = posterior_cov[..., 0, 0].unsqueeze(-1)
    context_std = posterior_cov[..., -1, -1].sqrt()

    continuation_cut = CONTINUATION_START - 1
    continuation_steps = slice(CONTINUATION_START, CONTINUATION_START + CONTINUATION_LENGTH)
    continuation_mean, continuation_var = forecast_from_belief(
        model,
        posterior_mu[:, :, continuation_cut].flatten(0, 1),
        posterior_cov[:, :, continuation_cut].flatten(0, 1),
        history_actions[:, continuation_steps],
    )
    continuation_mean = continuation_mean.unflatten(0, (-1, 2)) + closed_angle
    continuation_var = continuation_var.unflatten(0, (-1, 2)) - model.observation_noise[0, 0]
    continuation_truth = history_truth[:, :, continuation_steps]

    record = {
        "history_prior_mean": prior_mu.numpy(),
        "history_prior_covariance": prior_cov.numpy(),
        "history_joint_posterior_mean": posterior_mu.numpy(),
        "history_joint_posterior_covariance": posterior_cov.numpy(),
        "history_state_gain": kz.numpy(),
        "history_dynamics_gain": kl.numpy(),
        "history_innovation": innovation.numpy(),
        "history_state_correction": (kz * innovation).numpy(),
        "history_dynamics_correction": (kl * innovation).numpy(),
        "continuation_mean_rad": continuation_mean.numpy(),
        "continuation_variance_rad2": continuation_var.numpy(),
    }
    stages = {}
    for stage, steps in (("before_contact", LOW_INFORMATION_STEPS), ("after_pull", PULL_END), ("after_release", STEPS)):
        mean = posterior_mu[:, :, steps - 1].flatten(0, 1)
        covariance = posterior_cov[:, :, steps - 1].flatten(0, 1)
        forecasts, variance = query_predictions(model, mean, covariance, query_actions)
        forecasts = forecasts.unflatten(0, (-1, 2)) + closed_angle
        variance = variance.unflatten(0, (-1, 2)) - model.observation_noise[0, 0]
        endpoint, terminal_var = forecasts[..., -1, :], variance[..., -1, :]
        target = query_truth[:, None, :, -1, :].expand_as(endpoint)
        context = posterior_mu[:, :, steps - 1, -1]
        pull = slice(PULL_START, PULL_END)
        stages[stage] = {
            "endpoint": endpoint_metrics(endpoint, terminal_var, target),
            "pull_rmse_rad": rmse(forecasts[..., pull, :] - query_truth[:, None, :, pull, :]),
            "latent_median_std_nominal": context_std[:, 0, steps - 1].median().item(),
            "latent_median_std_perturbed": context_std[:, 1, steps - 1].median().item(),
            "context_damping_correlation_nominal": correlation(context[:, 0].numpy(), labels),
            "context_damping_correlation_perturbed": correlation(context[:, 1].numpy(), labels),
            "paired_speed_only_endpoint_shift_rms_rad": rmse(endpoint[:, 1] - endpoint[:, 0]),
            "paired_speed_only_pull_shift_rms_rad": rmse(forecasts[:, 1, :, pull] - forecasts[:, 0, :, pull]),
        }
        record[f"{stage}_query_mean_rad"] = forecasts.numpy()
        record[f"{stage}_query_variance_rad2"] = variance.numpy()
    final_mean = torch.from_numpy(record["after_release_query_mean_rad"])
    final_var = torch.from_numpy(record["after_release_query_variance_rad2"])

    conditions = {}
    for name, mask, speed in (
        ("reference", reference, 0), ("state_only", reference, 1),
        ("damping_only", ~reference, 0), ("both", ~reference, 1),
    ):
        early = slice(0, RECOVERY_STEPS)
        prior_error = history_prior[mask, speed] - history_truth[mask, speed]
        posterior_error = history_posterior[mask, speed] - history_truth[mask, speed]
        score = endpoint_metrics(
            final_mean[mask, speed, :, -1], final_var[mask, speed, :, -1], query_truth[mask, :, -1]
        )
        conditions[name] = {
            "histories": int(mask.sum()),
            "early_prior_rmse_rad": rmse(prior_error[:, early]),
            "early_posterior_rmse_rad": rmse(posterior_error[:, early]),
            "history_prior_rmse_rad": rmse(prior_error),
            "history_posterior_rmse_rad": rmse(posterior_error),
            "history_posterior_95_coverage": endpoint_metrics(
                history_posterior[mask, speed], history_variance[mask, speed], history_truth[mask, speed]
            )["coverage_95"],
            "unreset_continuation": endpoint_metrics(
                continuation_mean[mask, speed], continuation_var[mask, speed], continuation_truth[mask, speed]
            ),
            "fixed_query_endpoint": score,
        }

    low = labels == labels.min()
    high = labels == labels.max()
    phase = {}
    for name, sample in (("last_pull_step", PULL_END - 1), ("endpoint", STEPS - 1)):
        actual_gap = query_truth[high, :, sample] - query_truth[low, :, sample]
        predicted_gap = final_mean[high, :, :, sample] - final_mean[low, :, :, sample]
        phase[name] = {
            "true_mean_low_minus_high_opening_rad": actual_gap.mean().item(),
            "predicted_mean_low_minus_high_opening_nominal_rad": predicted_gap[:, 0].mean().item(),
            "predicted_mean_low_minus_high_opening_perturbed_rad": predicted_gap[:, 1].mean().item(),
            "matched_contrast_rmse_rad": rmse(predicted_gap - actual_gap[:, None]),
        }
    joint_trace = {
        "stationary_precontact_context_correction_rms": rmse(kl[:, 0, :LOW_INFORMATION_STEPS] * innovation[:, 0, :LOW_INFORMATION_STEPS]),
        "pull_context_correction_rms": rmse(kl[:, :, PULL_START:PULL_END] * innovation[:, :, PULL_START:PULL_END]),
        "stationary_precontact_median_crosscov_norm": posterior_cov[:, 0, LOW_INFORMATION_STEPS - 1, :-1, -1].norm(dim=-1).median().item(),
        "last_pull_step_median_crosscov_norm": posterior_cov[:, :, PULL_END - 1, :-1, -1].norm(dim=-1).median().item(),
    }
    return {"conditions": conditions, "stages": stages, "damping_contrast": phase, "joint_trace": joint_trace}, record


def save_evaluation(model, training_tensors, testing, testing_tensors, result, output_dir):
    model.eval()
    run = result["run"]
    context_prior = fit_context_prior(model, training_tensors)
    run["initial_context_mean"] = context_prior[0].item()
    run["initial_context_std"] = context_prior[1].sqrt().item()
    run["context_prior_fit"] = "aggregate posterior moments on training histories only"
    metrics, record = evaluate(
        model, testing, testing_tensors, run["fixed_reset_door_angle_rad"],
        run["reference_damping_nm_s_per_rad"], context_prior,
    )
    result["heldout"] = metrics
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "run": run}, output_dir / "model.ckpt")
    np.savez_compressed(output_dir / "joint_belief_trace.npz", **record)
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-profiles", type=int, default=32)
    parser.add_argument("--test-profiles", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "joint_kalman" / "kitchen_joint_belief")
    args = parser.parse_args()
    if min(args.epochs, args.train_profiles, args.test_profiles, args.batch_size) < 1:
        parser.error("epochs, counts, and batch size must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    sim = FrankaMicrowaveContact(args.model, args.reset_source)
    controller = sim.build_controller()
    reset = sim.reset_positions(controller[2])
    reset_commands = reset[sim.actuator_qpos]
    training_damping = sim.default_damping * TRAIN_DAMPING_MULTIPLIERS
    testing_damping = sim.default_damping * TEST_DAMPING_MULTIPLIERS
    reference_damping = sim.default_damping * REFERENCE_DAMPING_MULTIPLIER
    training = make_paired_trajectories(
        sim, controller, reset, training_damping, args.train_profiles, args.seed + 1, "train"
    )
    testing = make_paired_trajectories(
        sim, controller, reset, testing_damping, args.test_profiles, args.seed + 2, "test"
    )
    physical = {
        "train": physical_summary(training, sim.reference_angle),
        "test": physical_summary(testing, sim.reference_angle),
    }
    print(json.dumps(physical, indent=2), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "trajectories.npz", fixed_reset_qpos=reset, fixed_reset_qvel=np.zeros(sim.model.nv),
        **{f"{split}_{name}": value for split, data in (("train", training), ("test", testing))
           for name, value in data.items()},
    )
    command_scale = np.maximum(
        np.max(np.abs(training["commands_rad_and_m"] - reset_commands), axis=(0, 1, 2)), 0.005
    )
    features_setup = (reset_commands, command_scale, sim.reference_angle, sim.open_fingers, sim.closed_fingers)
    model = KitchenBeliefDynamics()
    training_tensors = make_tensors(training, *features_setup)
    losses = train(model, training_tensors, args.epochs, args.batch_size, args.seed + 3)
    run = {
        "mjcf": str(args.model.resolve()),
        "mujoco_version": mujoco.__version__,
        "step_seconds": sim.step_seconds,
        "frictionloss_nm": sim.frictionloss,
        "seed": args.seed,
        "train_profiles": args.train_profiles,
        "test_profiles": args.test_profiles,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_damping_nm_s_per_rad": training_damping.tolist(),
        "test_damping_nm_s_per_rad": testing_damping.tolist(),
        "reference_damping_nm_s_per_rad": reference_damping,
        "perturbed_initial_door_velocity_rad_s": list(SPEED_RANGE),
        "command_scale_rad_and_m": command_scale.tolist(),
        "fixed_reset_actuator_positions_rad_and_m": reset_commands.tolist(),
        "fixed_reset_door_angle_rad": sim.reference_angle,
        "sensor_noise_std_rad": OBSERVATION_STD,
        "initial_state_variance": list(model.initial_state_variance),
        "training_context_prior_std": 1.0,
        "quiet_velocity_scale": model.quiet_velocity,
        "low_information_steps": LOW_INFORMATION_STEPS,
        "early_recovery_metric_steps": RECOVERY_STEPS,
        "pull_start_before_observation": PULL_START,
        "pull_end_after_observation": PULL_END,
        "continuation_start_after_observation": CONTINUATION_START,
        "continuation_steps": CONTINUATION_LENGTH,
        "steps": STEPS,
    }
    result = {"run": run, "physical": physical, "training_losses": losses}
    save_evaluation(model, training_tensors, testing, make_tensors(testing, *features_setup), result, args.output_dir)


if __name__ == "__main__":
    main()
