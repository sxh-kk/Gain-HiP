"""Train full Gain-HiP on single holds and test two-hold opening commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics, make_tensors
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OPEN_GOAL_RAD,
    command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import (
    OUTPUT_ROOT,
    RESUME_METRIC_STEPS,
    evaluate,
)
from experiments.frankaKitchen.joint_kalman_kitchen_short_feedback_exp import (
    evaluate_cached_queries,
    fine_tune,
    load_split,
    profile_batches,
)
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact


TRAIN_HOLD_POSITIONS = (6, 9, 12, 15, 18, 21, 24)
TRAIN_HOLD_STEPS = 8
TEST_HOLDS = (((8, 6), (20, 8)), ((12, 8), (24, 6)))
LEARNING_RATE = 0.0006


def hold_schedule(steps, pull_start, holds):
    source_indices = []
    windows = []
    previous = 0
    elapsed_hold_steps = 0
    for pull_step, duration in holds:
        after = pull_start + pull_step
        source_indices += list(range(previous, after)) + [after - 1] * duration
        start = after + elapsed_hold_steps
        windows.append((start, start + duration))
        elapsed_hold_steps += duration
        previous = after
    source_indices += list(range(previous, steps))
    return source_indices, windows


def simulate_hold_queries(sim, reset, data, run, schedules, split):
    base_commands = data["commands_rad_and_m"][:, 1:]
    base_arc = data["arc_targets_rad"][:, 1:]
    profiles = data["profile_index"]
    labels = data["damping_nm_s_per_rad"]
    hold_count = len(schedules[0][0])
    extra_steps = sum(duration for _, duration in schedules[0][0])
    shape = (*base_commands.shape[:2], run["steps"] + extra_steps)
    commands = np.empty((*shape, sim.model.nu))
    arm = np.empty_like(commands)
    arc = np.empty(shape)
    angle = np.empty(shape)
    velocity = np.empty(shape)
    force = np.empty(shape)
    windows = np.empty((*shape[:2], hold_count, 2), dtype=np.int64)
    for episode, (profile, damping) in enumerate(zip(profiles, labels)):
        for branch, holds in enumerate(schedules[profile]):
            index, windows[episode, branch] = hold_schedule(
                run["steps"], run["pull_start_before_observation"], holds,
            )
            commands[episode, branch] = base_commands[episode, branch, index]
            arc[episode, branch] = base_arc[episode, branch, index]
            angle[episode, branch], arm[episode, branch], force[episode, branch], velocity[episode, branch] = (
                sim.trace_joint_commands(damping, reset, commands[episode, branch])
            )
        if episode + 1 == len(labels) or labels[episode + 1] != damping:
            print(f"{split}: simulated {2 * (episode + 1)}/{2 * len(labels)} queries", flush=True)
    return {
        "commands_rad_and_m": commands,
        "arc_targets_rad": arc,
        "door_angle_rad": angle,
        "door_velocity_rad_s": velocity,
        "finger_contact_force_n": force,
        "actual_actuator_positions_rad_and_m": arm,
        "damping_nm_s_per_rad": labels,
        "profile_index": profiles,
        "hold_windows": windows,
    }


def phase_masks(queries):
    time = np.arange(queries["door_angle_rad"].shape[-1])
    starts, ends = np.moveaxis(queries["hold_windows"], -1, 0)
    paused = (starts[..., None] <= time) & (time < ends[..., None])
    resuming = (ends[..., None] <= time) & (time < ends[..., None] + RESUME_METRIC_STEPS)
    return {"pause": paused.any(axis=-2), "early_resume": resuming.any(axis=-2)}


def physical_summary(queries, closed_angle):
    positions = queries["door_angle_rad"]
    contact = queries["finger_contact_force_n"] > CONTACT_THRESHOLD_NEWTON
    paused = phase_masks(queries)["pause"]
    return {
        "physical_queries": positions.shape[0] * positions.shape[1],
        "with_finger_contact": int(contact.any(axis=-1).sum()),
        "open_at_endpoint": int((closed_angle - positions[..., -1] >= OPEN_GOAL_RAD).sum()),
        "with_contact_in_every_hold_sample": int((contact | ~paused).all(axis=-1).sum()),
    }


def action_tensor(queries, setup):
    start, scale, _closed_angle, open_finger, closed_finger = setup
    actions = command_features(
        queries["commands_rad_and_m"], queries["arc_targets_rad"], start, scale, open_finger, closed_finger,
    )
    return actions.repeat_interleave(2, dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--belief-dir", type=Path, default=OUTPUT_ROOT / "kitchen_joint_belief")
    parser.add_argument("--short-feedback-dir", type=Path, default=OUTPUT_ROOT / "kitchen_short_feedback")
    parser.add_argument("--single-hold-dir", type=Path, default=OUTPUT_ROOT / "kitchen_heldout_action")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_transition")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-profiles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()
    if min(args.epochs, args.batch_profiles) < 1:
        parser.error("epochs and batch profiles must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    source = args.short_feedback_dir / "model.ckpt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    source_data = args.belief_dir / "trajectories.npz"
    training = load_split(source_data, "train")
    with np.load(source_data) as stored:
        reset = stored["fixed_reset_qpos"]
    sim = FrankaMicrowaveContact(Path(run["mjcf"]), args.reset_source)
    setup = (
        reset[sim.actuator_qpos], np.asarray(run["command_scale_rad_and_m"]), run["fixed_reset_door_angle_rad"],
        sim.open_fingers, sim.closed_fingers,
    )
    closed_angle = setup[2]
    training_profiles = int(training["profile_index"].max()) + 1
    train_schedules = [
        tuple(
            ((TRAIN_HOLD_POSITIONS[(profile + 3 * branch) % len(TRAIN_HOLD_POSITIONS)], TRAIN_HOLD_STEPS),)
            for branch in range(2)
        )
        for profile in range(training_profiles)
    ]
    single_holds = simulate_hold_queries(sim, reset, training, run, train_schedules, "train-single-hold")
    train_masks = phase_masks(single_holds)
    rng = np.random.default_rng(args.seed + 1)
    noise = rng.normal(scale=run["sensor_noise_std_rad"], size=(training_profiles, *single_holds["door_angle_rad"].shape[1:]))
    noisy_opening = single_holds["door_angle_rad"] + noise[single_holds["profile_index"]]
    extra_targets = torch.as_tensor(noisy_opening[..., None] - closed_angle, dtype=torch.float32)
    extra_batch = (
        action_tensor(single_holds, setup),
        extra_targets.repeat_interleave(2, dim=0),
        torch.from_numpy(train_masks["pause"] | train_masks["early_resume"]).repeat_interleave(2, dim=0),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "training_single_hold_queries.npz", **single_holds)

    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    tensors = make_tensors(training, *setup)
    prior = (
        tensors[0].new_tensor([run["initial_context_mean"]]),
        tensors[0].new_tensor([run["initial_context_std"] ** 2]),
    )
    groups = profile_batches(training)
    losses, _ = fine_tune(
        model, tensors, groups, prior, run, args.epochs, args.batch_profiles, args.seed,
        additional_queries=(extra_batch,), learning_rate=LEARNING_RATE,
    )
    training_setup = {
        "source_checkpoint": str(source.resolve()),
        "base_trajectories": str(source_data.resolve()),
        "epochs": args.epochs,
        "seed": args.seed,
        "batch_profiles": args.batch_profiles,
        "learning_rate": LEARNING_RATE,
        "matched_training_histories": groups.numel(),
        "single_hold_positions_after_pull_steps": TRAIN_HOLD_POSITIONS,
        "single_hold_steps": TRAIN_HOLD_STEPS,
        "heldout_two_hold_schedules": TEST_HOLDS,
        "test_damping_nm_s_per_rad": run["test_damping_nm_s_per_rad"],
        "reference_damping_nm_s_per_rad": run["reference_damping_nm_s_per_rad"],
    }
    torch.save(
        {"model_state_dict": model.state_dict(), "run": run, "transition_training": training_setup},
        args.output_dir / "model.ckpt",
    )

    testing = load_split(source_data, "test")
    test_profiles = int(testing["profile_index"].max()) + 1
    double_holds = simulate_hold_queries(sim, reset, testing, run, [TEST_HOLDS] * test_profiles, "test-double-hold")
    test_pause_masks = {name: mask[0] for name, mask in phase_masks(double_holds).items()}
    history_actions, history_observations, _, _ = make_tensors(testing, *setup)
    inputs = history_actions[:, 0], history_observations[:, 0], action_tensor(double_holds, setup)
    pull_end = run["pull_end_after_observation"] + sum(duration for _, duration in TEST_HOLDS[0])
    previous_model = KitchenBeliefDynamics()
    previous_model.load_state_dict(checkpoint["model_state_dict"])
    result = {
        "run": training_setup,
        "training_losses": losses,
        "physical": {
            "training_single_hold": physical_summary(single_holds, closed_angle),
            "test_double_hold": physical_summary(double_holds, closed_angle),
        },
    }
    for label, fitted in (("before_transition_training", previous_model), ("after_transition_training", model)):
        fitted.eval()
        metrics, predictions = evaluate(
            fitted, inputs, double_holds, run, double_holds["damping_nm_s_per_rad"],
            phase_masks=test_pause_masks, pull_end=pull_end,
        )
        result.setdefault("heldout_double_hold", {})[label] = metrics
        np.savez_compressed(args.output_dir / f"{label}_predictions.npz", **predictions)
    np.savez_compressed(
        args.output_dir / "heldout_double_hold_queries.npz",
        fixed_reset_qpos=reset, fixed_reset_qvel=np.zeros(sim.model.nv), **double_holds,
    )
    metrics, _ = evaluate_cached_queries(model, run, setup, source_data, args.single_hold_dir)
    result["prior_single_hold_regression"] = metrics
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "training_losses"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
