"""Evaluate frozen Gain-HiP on fixed-start pause-and-resume pulls in Kitchen."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics, rmse
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OPEN_GOAL_RAD,
    ROOT,
    command_features,
)
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import endpoint_metrics, filter_history, query_predictions


PAUSE_STEPS = 8
PAUSE_AFTER_PULL_STEPS = (10, 20)
SHORT_CONTACT_PULL_STEPS = 6
RESUME_METRIC_STEPS = 6
OUTPUT_ROOT = ROOT / "outputs" / "joint_kalman"


def insert_pause(sequence, after):
    hold = np.repeat(sequence[:, after - 1:after], PAUSE_STEPS, axis=1)
    return np.concatenate((sequence[:, :after], hold, sequence[:, after:]), axis=1)


def simulate_queries(sim, reset, base_commands, base_arc, labels, pause_starts):
    commands = np.stack(
        [insert_pause(base_commands[:, i], after) for i, after in enumerate(pause_starts)], axis=1
    )
    arc = np.stack([insert_pause(base_arc[:, i], after) for i, after in enumerate(pause_starts)], axis=1)
    angles = np.empty(commands.shape[:-1])
    velocities = np.empty_like(angles)
    forces = np.empty_like(angles)
    actual_arm = np.empty_like(commands)
    for i, (damping, branches) in enumerate(zip(labels, commands)):
        for branch, targets in enumerate(branches):
            angles[i, branch], actual_arm[i, branch], forces[i, branch], velocities[i, branch] = (
                sim.trace_joint_commands(damping, reset, targets)
            )
        if i + 1 == len(labels) or labels[i + 1] != damping:
            print(f"Simulated {i + 1}/{len(labels)} paired command sets through damping {damping:g}", flush=True)
    return {
        "commands_rad_and_m": commands,
        "arc_targets_rad": arc,
        "actual_arm_positions_rad_and_m": actual_arm,
        "door_angle_rad": angles,
        "door_velocity_rad_s": velocities,
        "finger_contact_force_n": forces,
    }


def physical_summary(queries, closed_angle, pause_starts):
    opening = closed_angle - queries["door_angle_rad"]
    contact = queries["finger_contact_force_n"] > CONTACT_THRESHOLD_NEWTON
    held_contact = np.stack(
        [contact[:, i, start:start + PAUSE_STEPS] for i, start in enumerate(pause_starts)], axis=1
    )
    return {
        "queries": opening.shape[0] * opening.shape[1],
        "queries_with_finger_contact": int(contact.any(axis=-1).sum()),
        "queries_with_contact_during_every_pause_sample": int(held_contact.all(axis=-1).sum()),
        "queries_open_at_endpoint": int((opening[..., -1] >= OPEN_GOAL_RAD).sum()),
        "endpoint_opening_range_rad": [float(opening[..., -1].min()), float(opening[..., -1].max())],
    }


def paired_effects(mean, truth, labels, reference_damping, pull):
    reference = labels == reference_damping
    predicted_speed_effect = mean[:, 1] - mean[:, 0]
    effects = {}
    for damping in np.unique(labels):
        if damping == reference_damping:
            continue
        selected = labels == damping
        true_effect = (truth[selected] - truth[reference])[:, None]
        predicted_effect = mean[selected] - mean[reference]
        effect_error = predicted_effect - true_effect
        effects[f"{damping:.6g}"] = {
            "true_endpoint_effect_rms_rad": rmse(true_effect[..., -1, :]),
            "true_pull_effect_rms_rad": rmse(true_effect[..., pull, :]),
            "predicted_endpoint_effect_rms_rad": rmse(predicted_effect[..., -1, :]),
            "endpoint_effect_rmse_rad": rmse(effect_error[..., -1, :]),
            "pull_effect_rmse_rad": rmse(effect_error[..., pull, :]),
        }
    return {
        "speed_only_endpoint_shift_rms_rad": rmse(predicted_speed_effect[..., -1, :]),
        "speed_only_reference_endpoint_shift_rms_rad": rmse(predicted_speed_effect[reference, ..., -1, :]),
        "speed_only_pull_shift_rms_rad": rmse(predicted_speed_effect[..., pull, :]),
        "damping_changes_from_reference": effects,
    }


@torch.no_grad()
def evaluate(model, histories, forecasts, run, labels, pause_starts=(), *, phase_masks=None, pull_end=None):
    history_actions, history_observations, query_actions = histories
    closed_angle = run["fixed_reset_door_angle_rad"]
    prior = (
        history_actions.new_tensor([run["initial_context_mean"]]),
        history_actions.new_tensor([run["initial_context_std"] ** 2]),
    )
    truth = torch.as_tensor(forecasts["door_angle_rad"][..., None], dtype=torch.float32)
    target = truth.unsqueeze(1).expand(-1, 2, -1, -1, -1)
    pull_start = run["pull_start_before_observation"]
    if pull_end is None:
        pull_end = run["pull_end_after_observation"] + PAUSE_STEPS
    pull = slice(pull_start, pull_end)
    reference = run["reference_damping_nm_s_per_rad"]
    if phase_masks is None:
        phase_masks = {}
        for name, offset, length in (("pause", 0, PAUSE_STEPS), ("early_resume", PAUSE_STEPS, RESUME_METRIC_STEPS)):
            mask = torch.zeros(truth.shape[1:3], dtype=torch.bool)
            for branch, start in enumerate(pause_starts):
                mask[branch, start + offset:start + offset + length] = True
            phase_masks[name] = mask
    phase_selections = {
        name: torch.as_tensor(mask, dtype=torch.bool).expand_as(target[..., 0])
        for name, mask in phase_masks.items()
    }

    metrics = {}
    recorded = {}
    for stage, steps in (
        ("low_information", run["low_information_steps"]),
        ("short_contact", pull_start + SHORT_CONTACT_PULL_STEPS),
    ):
        posterior_mean, posterior_cov, _, _ = filter_history(
            model, history_actions[:, :steps], history_observations[:, :steps], context_prior=prior,
        )
        prediction, observation_var = query_predictions(model, posterior_mean, posterior_cov, query_actions)
        mean = prediction.unflatten(0, (-1, 2)) + closed_angle
        variance = observation_var.unflatten(0, (-1, 2)) - model.observation_noise[0, 0]
        stages = {"pull_including_pause": pull, "endpoint": -1}
        measurements = {
            name: endpoint_metrics(mean[..., region, :], variance[..., region, :], target[..., region, :])
            for name, region in stages.items()
        }
        for name, selected in phase_selections.items():
            measurements[name] = endpoint_metrics(
                mean[selected], variance[selected], target[selected],
            )
        metrics[stage] = {
            "history_observations": steps,
            "median_context_std": posterior_cov[:, -1, -1].sqrt().median().item(),
            "predictive_metrics_rad": measurements,
            "endpoint_by_damping_rad": {
                f"{damping:.6g}": endpoint_metrics(
                    mean[labels == damping, ..., -1, :], variance[labels == damping, ..., -1, :],
                    target[labels == damping, ..., -1, :],
                )
                for damping in np.unique(labels)
            },
            "matched_effects": paired_effects(mean, truth, labels, reference, pull),
        }
        recorded.update({
            f"{stage}_joint_posterior_mean": posterior_mean.unflatten(0, (-1, 2)).numpy(),
            f"{stage}_joint_posterior_covariance": posterior_cov.unflatten(0, (-1, 2)).numpy(),
            f"{stage}_prediction_mean_rad": mean.numpy(),
            f"{stage}_prediction_variance_rad2": variance.numpy(),
        })
    return metrics, recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--belief-dir", type=Path, default=OUTPUT_ROOT / "kitchen_joint_belief")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_heldout_action")
    args = parser.parse_args()
    torch.set_num_threads(1)

    model_path = args.belief_dir / "model.ckpt"
    trajectory_path = args.belief_dir / "trajectories.npz"
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    pull_start = run["pull_start_before_observation"]
    pull_end = run["pull_end_after_observation"]
    pause_starts = tuple(pull_start + offset for offset in PAUSE_AFTER_PULL_STEPS)
    with np.load(trajectory_path) as data:
        reset = data["fixed_reset_qpos"]
        labels = data["test_damping_nm_s_per_rad"]
        profile = data["test_profile_index"]
        commands = data["test_commands_rad_and_m"]
        arc = data["test_arc_targets_rad"]
        history_angles = data["test_history_observed_angles_rad"]
        history_force = data["test_history_finger_force_n"]
        training_arc = data["train_arc_targets_rad"]
    min_training_arc_step = float(np.min(-np.diff(training_arc[..., pull_start - 1:pull_end], axis=-1)))
    if min_training_arc_step <= 0:
        raise ValueError("The source training pulls are not strictly advancing through the pull phase")
    profiles = profile[labels == run["reference_damping_nm_s_per_rad"]]
    if any(not np.array_equal(profile[labels == damping], profiles) for damping in np.unique(labels)):
        raise ValueError("Damping effects require aligned command profiles at every test level")

    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    sim = FrankaMicrowaveContact(Path(run["mjcf"]), args.reset_source)
    setup = (reset[sim.actuator_qpos], np.asarray(run["command_scale_rad_and_m"]), sim.open_fingers, sim.closed_fingers)
    history_actions = command_features(commands[:, 0], arc[:, 0], *setup).repeat_interleave(2, dim=0)
    history_observations = torch.as_tensor(
        history_angles.reshape(-1, run["steps"], 1) - run["fixed_reset_door_angle_rad"], dtype=torch.float32
    )
    queries = simulate_queries(sim, reset, commands[:, 1:], arc[:, 1:], labels, pause_starts)
    query_actions = command_features(queries["commands_rad_and_m"], queries["arc_targets_rad"], *setup)
    query_actions = query_actions.repeat_interleave(2, dim=0)
    physical = physical_summary(queries, sim.reference_angle, pause_starts)
    contact = history_force > CONTACT_THRESHOLD_NEWTON
    low_cut = run["low_information_steps"]
    short_cut = pull_start + SHORT_CONTACT_PULL_STEPS
    physical.update({
        "histories": int(np.prod(history_force.shape[:2])),
        "histories_with_contact_at_low_cut": int(contact[..., :low_cut].any(axis=-1).sum()),
        "histories_with_contact_at_short_cut": int(contact[..., :short_cut].any(axis=-1).sum()),
    })
    metrics, predictions = evaluate(
        model, (history_actions, history_observations, query_actions), queries, run, labels, pause_starts,
    )
    result = {
        "run": {
            "source_checkpoint": str(model_path.resolve()),
            "source_checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "source_histories": str(trajectory_path.resolve()),
            "mjcf": run["mjcf"],
            "mujoco_version": mujoco.__version__,
            "step_seconds": sim.step_seconds,
            "test_damping_nm_s_per_rad": run["test_damping_nm_s_per_rad"],
            "reference_damping_nm_s_per_rad": run["reference_damping_nm_s_per_rad"],
            "min_training_opening_command_step_during_pull_rad": min_training_arc_step,
            "pause_steps": PAUSE_STEPS,
            "pause_time_s": PAUSE_STEPS * sim.step_seconds,
            "pause_after_pull_steps": list(PAUSE_AFTER_PULL_STEPS),
            "query_steps": int(queries["door_angle_rad"].shape[-1]),
            "query_start_door_angle_rad": sim.reference_angle,
            "query_start_door_velocity_rad_s": 0.0,
        },
        "physical": physical,
        "heldout": metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output_dir / "queries.npz",
        fixed_reset_qpos=reset, fixed_reset_qvel=np.zeros(sim.model.nv),
        damping_nm_s_per_rad=labels, profile_index=profile, **queries, **predictions,
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
