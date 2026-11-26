"""Train the joint Gain-HiP filter on physical Franka microwave-opening rollouts."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from experiments.frankaKitchen.joint_kalman_kitchen_exp import (
    DEFAULT_MODEL,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    ROOT,
    TEST_DAMPING_MULTIPLIERS,
    TRAIN_DAMPING_MULTIPLIERS,
)
from experiments.frankaKitchen.kitchen_contact_control import (
    APPROACH_STEPS,
    GRIP_STEPS,
    RELEASE_STEPS,
    FrankaMicrowaveContact,
)
from experiments.joint_kalman_learn_exp import (
    LearnedDynamics,
    endpoint_metrics,
    filter_history,
    query_predictions,
    train,
)


PULL_STEPS = 30
PULL_START = APPROACH_STEPS + GRIP_STEPS
PULL_END = PULL_START + PULL_STEPS
STEPS = PULL_END + RELEASE_STEPS
ACTUATORS = 9
ARC_TARGET = 2 * ACTUATORS
ARC_STEP = ARC_TARGET + 1
CLOSURE = ARC_TARGET + 2
OPEN_GOAL_RAD = 0.75
CONTACT_THRESHOLD_NEWTON = 0.1


class KitchenContactDynamics(LearnedDynamics):
    """Use a commanded door arc as a reference for the learned nominal dynamics."""

    def __init__(self):
        super().__init__(
            action_size=CLOSURE + 1,
            dynamics_size=1,
            state_noise=torch.diag(torch.tensor([0.003 ** 2, 0.004 ** 2])),
            observation_noise=torch.tensor([[OBSERVATION_STD ** 2]]),
            passive_sensitivity=True,
            initial_state_variance=(0.0, 0.0),
            velocity_scale=0.04,
        )
        self.tracking_logits = nn.Parameter(torch.logit(torch.tensor([0.30, 0.025])))
        with torch.no_grad():
            self.control.zero_()
            self.control[ARC_STEP] = torch.tensor([0.015, 0.006])
            self.action_sensitivity.mul_(0.012)
            self.velocity_sensitivity.mul_(0.08)
            self.passive_sensitivity.mul_(0.05)

    def forward(self, state, dynamics, action):
        next_state, state_jacobian, dynamics_jacobian = super().forward(state, dynamics, action)
        tracking_gain = action[..., CLOSURE:CLOSURE + 1] * self.tracking_logits.sigmoid()
        tracking_error = action[..., ARC_TARGET:ARC_TARGET + 1] - state[..., :1]
        next_state = next_state + tracking_gain * tracking_error
        feedback_jacobian = torch.stack((tracking_gain, torch.zeros_like(tracking_gain)), dim=-1)
        return next_state, state_jacobian - feedback_jacobian, dynamics_jacobian


def make_trajectories(sim, controller, reset, damping_levels, repeats, seed, split):
    """Simulate matched commands across damping levels, with independent sensor noise."""
    rng = np.random.default_rng(seed)
    # History, slower query, and faster query. Jitter opening and the shape of the pull.
    profiles = rng.uniform(
        [[0.86, -0.40], [0.86, -0.38], [0.92, 0.08]],
        [[0.99, 0.40], [0.92, -0.08], [0.99, 0.38]],
        size=(repeats, 3, 2),
    )
    damping_labels = np.repeat(damping_levels, repeats)
    shape = (len(damping_labels), 3, STEPS)
    commands = np.empty((*shape, ACTUATORS), dtype=np.float64)
    actual = np.empty_like(commands)
    true_angles = np.empty(shape)
    arc_targets = np.empty_like(true_angles)
    finger_forces = np.empty_like(true_angles)
    for episode, damping in enumerate(damping_labels):
        for branch, (opening, tempo) in enumerate(profiles[episode % repeats]):
            command, target_angle = sim.commands(*controller, opening, PULL_STEPS, tempo)
            angle, actual_arm, force = sim.run_joint_commands(damping, reset, command)
            commands[episode, branch] = command
            actual[episode, branch] = actual_arm
            true_angles[episode, branch] = angle
            arc_targets[episode, branch] = target_angle
            finger_forces[episode, branch] = force
        if (episode + 1) % repeats == 0:
            print(f"{split}: simulated {episode + 1}/{len(damping_labels)} histories and paired queries", flush=True)
    return {
        "damping": damping_labels,
        "commands_rad_and_m": commands,
        "actual_actuator_positions_rad_and_m": actual,
        "door_angles_rad": true_angles,
        "observed_door_angles_rad": true_angles + rng.normal(scale=OBSERVATION_STD, size=shape),
        "arc_targets_rad": arc_targets,
        "finger_door_peak_normal_force_n": finger_forces,
    }


def command_features(commands, arc_targets, reset_commands, command_scale, open_finger, closed_finger):
    normalized = (commands - reset_commands) / command_scale
    initial_command = np.zeros_like(normalized[..., :1, :])
    command_steps = np.diff(normalized, axis=-2, prepend=initial_command)
    target = arc_targets[..., None]
    arc_steps = np.diff(target, axis=-2, prepend=np.zeros_like(target[..., :1, :]))
    closure = (open_finger - commands[..., 7:8]) / (open_finger - closed_finger)
    features = np.concatenate((normalized, 8.0 * command_steps, target, 25.0 * arc_steps, closure), axis=-1)
    return torch.as_tensor(features, dtype=torch.float32)


def make_tensors(data, reset_commands, command_scale, closed_angle, open_finger, closed_finger):
    actions = command_features(
        data["commands_rad_and_m"], data["arc_targets_rad"],
        reset_commands, command_scale, open_finger, closed_finger,
    )
    observations = torch.as_tensor(data["observed_door_angles_rad"][..., None] - closed_angle, dtype=torch.float32)
    return actions[:, :1], observations[:, :1], actions[:, 1:], observations[:, 1:]


def physical_summary(data, closed_angle):
    opening = closed_angle - data["door_angles_rad"]
    contact = data["finger_door_peak_normal_force_n"] > CONTACT_THRESHOLD_NEWTON
    reached_open_goal = opening[..., -1] >= OPEN_GOAL_RAD
    test_queries = opening[:, 1:]
    damping_levels = np.unique(data["damping"])
    paired_queries = test_queries.reshape(len(damping_levels), -1, 2, STEPS)
    return {
        "rollouts": opening.size // STEPS,
        "rollouts_with_finger_door_contact": int(contact.any(axis=-1).sum()),
        "rollouts_open_at_endpoint": int(reached_open_goal.sum()),
        "query_rollouts": test_queries.size // STEPS,
        "queries_with_finger_door_contact": int(contact[:, 1:].any(axis=-1).sum()),
        "queries_open_at_endpoint": int(reached_open_goal[:, 1:].sum()),
        "query_endpoint_opening_range_rad": [float(test_queries[..., -1].min()), float(test_queries[..., -1].max())],
        "median_peak_finger_door_force_n": float(np.median(data["finger_door_peak_normal_force_n"].max(axis=-1))),
        "median_matched_query_endpoint_damping_span_rad": float(np.median(np.ptp(paired_queries[..., -1], axis=0))),
        "median_matched_query_peak_damping_span_rad": float(np.median(np.ptp(paired_queries, axis=0).max(axis=-1))),
    }


@torch.no_grad()
def evaluate(model, data, tensors, closed_angle):
    support_actions, support_observations, query_actions, _ = tensors
    reference = torch.as_tensor(data["door_angles_rad"][:, 1:, :, None], dtype=torch.float32)
    labels = data["damping"]
    results = {}
    predictions = {}
    for stage, steps in (("after_pull", PULL_END), ("after_release", STEPS)):
        mean, covariance, _, _ = filter_history(
            model, support_actions[:, 0, :steps], support_observations[:, 0, :steps]
        )
        forecast, observed_variance = query_predictions(model, mean, covariance, query_actions)
        forecast = forecast + closed_angle
        angle_variance = observed_variance - model.observation_noise[0, 0]
        predictions[f"{stage}_query_mean_rad"] = forecast.numpy()
        predictions[f"{stage}_query_angle_variance_rad2"] = angle_variance.numpy()
        predictions[f"{stage}_joint_posterior_mean"] = mean.numpy()
        predictions[f"{stage}_joint_posterior_covariance"] = covariance.numpy()

        def score(selection):
            predicted = forecast[selection]
            variance = angle_variance[selection]
            truth = reference[selection]
            pull = slice(PULL_START, PULL_END)
            return {
                "endpoint": endpoint_metrics(predicted[:, :, -1], variance[:, :, -1], truth[:, :, -1]),
                "during_pull": endpoint_metrics(predicted[:, :, pull], variance[:, :, pull], truth[:, :, pull]),
            }

        context_mean = mean[:, -1].numpy().astype(np.float64)
        correlations = np.corrcoef(context_mean, labels)
        results[stage] = {
            "pooled": score(slice(None)),
            "by_damping": {
                f"{damping:.6g}": score(torch.from_numpy(labels == damping))
                for damping in np.unique(labels)
            },
            "context_mean_pearson_with_damping": float(correlations[0, 1]) if np.ptp(context_mean) > 0 else None,
            "median_context_posterior_std": covariance[:, -1, -1].sqrt().median().item(),
            "median_state_context_cross_covariance_norm": covariance[:, :-1, -1].norm(dim=-1).median().item(),
        }
    return results, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--train-per-damping", type=int, default=48)
    parser.add_argument("--test-per-damping", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "joint_kalman" / "kitchen_contact")
    args = parser.parse_args()
    if min(args.epochs, args.train_per_damping, args.test_per_damping, args.batch_size) < 1:
        parser.error("epochs, trajectory counts, and batch size must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    sim = FrankaMicrowaveContact(args.model, args.reset_source)
    controller = sim.build_controller()
    reset = sim.reset_positions(controller[2])
    reset_commands = reset[sim.actuator_qpos]
    train_damping = sim.default_damping * TRAIN_DAMPING_MULTIPLIERS
    test_damping = sim.default_damping * TEST_DAMPING_MULTIPLIERS
    training = make_trajectories(sim, controller, reset, train_damping, args.train_per_damping, args.seed + 1, "train")
    testing = make_trajectories(sim, controller, reset, test_damping, args.test_per_damping, args.seed + 2, "test")
    physical = {
        "train": physical_summary(training, sim.reference_angle),
        "test": physical_summary(testing, sim.reference_angle),
    }
    print(json.dumps(physical, indent=2), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "trajectories.npz",
        fixed_reset_qpos=reset,
        fixed_reset_qvel=np.zeros(sim.model.nv),
        **{f"{prefix}_{key}": value for prefix, data in (("train", training), ("test", testing))
           for key, value in data.items()},
    )
    command_scale = np.maximum(
        np.max(np.abs(training["commands_rad_and_m"] - reset_commands), axis=(0, 1, 2)), 0.005
    )
    input_setup = (reset_commands, command_scale, sim.reference_angle, sim.open_fingers, sim.closed_fingers)
    model = KitchenContactDynamics()
    losses = train(model, make_tensors(training, *input_setup), args.epochs, args.batch_size, args.seed + 3)
    model.eval()
    metrics, predictions = evaluate(model, testing, make_tensors(testing, *input_setup), sim.reference_angle)
    run = {
        "mjcf": str(args.model.resolve()),
        "mujoco_version": mujoco.__version__,
        "hinge_joint": sim.joint_name,
        "actuation": "seven native Franka joint-position targets and two gripper-position targets",
        "actuator_names": [sim.model.actuator(index).name for index in range(sim.model.nu)],
        "command_scale_rad_and_m": command_scale.tolist(),
        "seed": args.seed,
        "train_histories": len(training["damping"]),
        "test_histories": len(testing["damping"]),
        "train_damping_nm_s_per_rad": train_damping.tolist(),
        "test_damping_nm_s_per_rad": test_damping.tolist(),
        "default_damping_nm_s_per_rad": sim.default_damping,
        "frictionloss_nm": sim.frictionloss,
        "approach_steps": APPROACH_STEPS,
        "grip_steps": GRIP_STEPS,
        "pull_steps": PULL_STEPS,
        "release_steps": RELEASE_STEPS,
        "step_seconds": sim.step_seconds,
        "queries_per_history": 2,
        "open_goal_rad": OPEN_GOAL_RAD,
        "contact_threshold_n": CONTACT_THRESHOLD_NEWTON,
        "fixed_query_start_actuator_positions_rad_and_m": reset_commands.tolist(),
        "fixed_query_start_door_angle_rad": sim.reference_angle,
        "fixed_query_start_door_velocity_rad_per_s": 0.0,
        "sensor_noise_std_rad": OBSERVATION_STD,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
    }
    results = {"run": run, "physical": physical, "training_losses": losses, "heldout_metrics_rad": metrics}
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "run": run}, args.output_dir / "model.ckpt")
    np.savez_compressed(args.output_dir / "heldout_predictions.npz", **predictions)
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
