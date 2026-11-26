"""Compare six early observations in live closed-loop Gain-HiP Kitchen control."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from agent.worldModels.gaussianTransformations.joint_kalman import update_joint
from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_END,
    PULL_START,
    STEPS,
    command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import FEEDBACK, PROBE_END
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.joint_kalman_kitchen_six_observation_exp import context_setup
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact, RELEASE_STEPS
from experiments.joint_kalman_learn_exp import filter_history, forecast_from_belief


BRANCHES = ("prior_only", "six_feedback")
REPLAN_EVERY = 6
NOISE_SEED = 53147
INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def load_histories(path, pilot):
    with np.load(path) as saved:
        level = saved["damping_nm_s_per_rad"]
        profile = saved["profile_index"]
        keep = np.ones(len(level), dtype=bool)
        if pilot:
            keep = ((level == level.min()) | (level == level.max())) & (profile < 3)
        count = int(keep.sum()) * 2
        return {
            "damping": np.repeat(level[keep], 2),
            "profile": np.repeat(profile[keep], 2),
            "initial_speed": saved["initial_door_velocity_rad_s"][keep].reshape(count),
            "commands": np.repeat(saved["uniform_commands_rad_and_m"][keep], 2, axis=0),
            "arcs": np.repeat(saved["uniform_arc_targets_rad"][keep], 2, axis=0),
            "recorded_angles": saved["uniform_door_angle_rad"][keep].reshape(count, PROBE_END),
            "observations": saved["uniform_observed_door_angle_rad"][keep].reshape(count, PROBE_END),
        }


def replay_prefix(sim, reset, histories):
    count = len(histories["damping"])
    snapshots = np.empty((count, mujoco.mj_stateSize(sim.model, INTEGRATION_STATE)))
    prefix_angles = np.empty((count, PROBE_END))
    prefix_forces = np.empty_like(prefix_angles)
    for row, (damping, speed, commands) in enumerate(zip(
        histories["damping"], histories["initial_speed"], histories["commands"],
    )):
        prefix_angles[row], _, prefix_forces[row], _ = sim.trace_joint_commands(
            damping, reset, commands, initial_door_velocity=speed,
        )
        mujoco.mj_getState(sim.model, sim.data, snapshots[row], INTEGRATION_STATE)
    np.testing.assert_allclose(prefix_angles, histories["recorded_angles"], atol=1e-10, rtol=0)
    if not (prefix_forces[:, -FEEDBACK:] >= CONTACT_THRESHOLD_NEWTON).all():
        raise ValueError("The paired prefix lacks finger-door contact during feedback")
    return snapshots, prefix_angles, prefix_forces


def continuation_targets(sim, controller, previous_arc, endpoints, pull_steps):
    grid, path, _ = controller
    fractions = np.linspace(0.0, 1.0, pull_steps + 1)[1:]
    endpoints = np.asarray(endpoints)
    if endpoints.ndim == 1:
        endpoints = np.broadcast_to(endpoints, (len(previous_arc), len(endpoints)))
    pull = -previous_arc[:, None, None] * (1.0 - fractions) + endpoints[..., None] * fractions
    opening = np.concatenate((pull, np.repeat(pull[..., -1:], RELEASE_STEPS, axis=-1)), axis=-1)
    arm = np.stack([np.interp(opening, grid, path[:, joint]) for joint in range(7)], axis=-1)
    finger = np.r_[
        np.full(pull_steps, sim.closed_fingers),
        np.linspace(sim.closed_fingers, sim.open_fingers, RELEASE_STEPS),
    ]
    commands = np.empty((*opening.shape, sim.model.nu))
    commands[..., :7] = arm
    commands[..., 7:] = finger[:, None]
    return commands, -opening


def continuation_features(commands, arcs, previous_command, previous_arc, setup):
    start, scale, _, open_finger, closed_finger = setup
    count, candidates, steps, joints = commands.shape
    # Use the last issued command when calculating the first command and arc increments.
    prepended_commands = np.broadcast_to(previous_command[:, None, None, :], (count, candidates, 1, joints))
    prepended_arcs = np.broadcast_to(previous_arc[:, None, None], (count, candidates, 1))
    actions = command_features(
        np.concatenate((prepended_commands, commands), axis=-2),
        np.concatenate((prepended_arcs, arcs), axis=-1), start, scale, open_finger, closed_finger,
    )[..., 1:, :]
    return actions.reshape(count * candidates, steps, -1)


def advance_batch(sim, damping, snapshots, targets):
    angles = np.empty(targets.shape[:2])
    forces = np.empty_like(angles)
    for row, (level, controls) in enumerate(zip(damping, targets)):
        sim.model.dof_damping[sim.velocity_index] = level
        mujoco.mj_setState(sim.model, sim.data, snapshots[row], INTEGRATION_STATE)
        angles[row], _, forces[row], _ = sim.advance_joint_targets(controls)
        mujoco.mj_getState(sim.model, sim.data, snapshots[row], INTEGRATION_STATE)
    return angles, forces


@torch.no_grad()
def run_closed_loop(sim, controller, histories, snapshots, model, initial_belief, setup, goal, offsets, noise):
    count = len(snapshots)
    rows = np.arange(count)
    damping = histories["damping"]
    snapshots = snapshots.copy()
    previous_command = histories["commands"][:, -1]
    previous_arc = histories["arcs"][:, -1]
    mean, covariance = initial_belief
    _, _, closed, _, _ = setup
    endpoints = goal + offsets
    candidate_count = endpoints.shape[-1]
    extension_steps = STEPS - PROBE_END
    angles = np.empty((count, extension_steps))
    observed = np.empty_like(angles)
    forces = np.empty_like(angles)
    executed_arc = np.empty_like(angles)
    decision_steps = tuple(range(PROBE_END, PULL_END, REPLAN_EVERY))
    selected = np.empty((len(decision_steps), count), dtype=np.int64)
    expected_costs = np.empty((len(decision_steps), count, candidate_count))
    belief_means, belief_covariances = [mean.numpy()], [covariance.numpy()]
    gain_z, gain_l = [], []
    step_start = 0
    for phase, step in enumerate(decision_steps):
        commands, arcs = continuation_targets(sim, controller, previous_arc, endpoints, PULL_END - step)
        actions = continuation_features(commands, arcs, previous_command, previous_arc, setup)
        predictions, variances = forecast_from_belief(
            model, mean.repeat_interleave(candidate_count, dim=0),
            covariance.repeat_interleave(candidate_count, dim=0), actions,
        )
        final_opening = -predictions[:, -1, 0].reshape(count, candidate_count)
        terminal_variance = (variances[:, -1, 0] - model.observation_noise[0, 0]).reshape(count, candidate_count)
        cost = (final_opening - goal).square() + terminal_variance
        if not torch.isfinite(cost).all() or (terminal_variance < 0).any():
            raise FloatingPointError("Invalid live-belief candidate cost")
        choices = cost.argmin(dim=-1).numpy()
        selected[phase], expected_costs[phase] = choices, cost.numpy()

        # Execute the winning prefix. The final prefix includes the common gripper release.
        length = commands.shape[-2] if phase == len(decision_steps) - 1 else REPLAN_EVERY
        used = slice(step_start, step_start + length)
        controls = commands[rows, choices, :length]
        angles[:, used], forces[:, used] = advance_batch(sim, damping, snapshots, controls)
        observed[:, used] = angles[:, used] + noise[:, used]
        executed_arc[:, used] = arcs[rows, choices, :length]
        actions = actions.reshape(count, candidate_count, commands.shape[-2], -1)[rows, choices, :length]
        measurements = torch.as_tensor(observed[:, used] - closed, dtype=mean.dtype)
        for action, measurement in zip(actions.unbind(1), measurements.unbind(1)):
            mean, covariance = model.predict(mean, covariance, action)
            mean, covariance, kz, kl = update_joint(
                mean, covariance, measurement.unsqueeze(-1), model.observation_matrix, model.observation_noise,
            )
            gain_z.append(kz.numpy())
            gain_l.append(kl.numpy())
        belief_means.append(mean.numpy())
        belief_covariances.append(covariance.numpy())
        previous_command = controls[:, -1]
        previous_arc = executed_arc[:, used][:, -1]
        step_start += length
    return {
        "angle_rad": angles, "observed_angle_rad": observed, "finger_contact_force_n": forces,
        "executed_arc_rad": executed_arc, "choice": selected, "expected_cost_rad2": expected_costs,
        "joint_mean": np.stack(belief_means), "joint_covariance": np.stack(belief_covariances),
        "state_gain": np.stack(gain_z, axis=1), "dynamics_gain": np.stack(gain_l, axis=1),
        "final_error_rad": closed - angles[:, -1] - goal,
    }


def paired_scores(errors, profiles):
    before, after = np.moveaxis(np.abs(errors), -2, 0)
    delta = after - before
    profile_delta = np.array([delta[..., profiles == group].mean() for group in np.unique(profiles)])
    rng = np.random.default_rng(NOISE_SEED + 1)
    resampled = rng.choice(profile_delta, size=(4000, len(profile_delta)), replace=True).mean(axis=-1)
    return {
        "paired_trajectories": int(before.size),
        "prior_only_mae_rad": float(before.mean()),
        "six_feedback_mae_rad": float(after.mean()),
        "prior_only_mean_cost_rad2": float(np.square(before).mean()),
        "six_feedback_mean_cost_rad2": float(np.square(after).mean()),
        "paired_mae_change_rad": float(delta.mean()),
        "paired_mae_change_profile_bootstrap_95ci_rad": np.quantile(resampled, [0.025, 0.975]).tolist(),
        "six_feedback_lower_error_fraction": float((delta < -1e-10).mean()),
        "equal_error_fraction": float((np.abs(delta) <= 1e-10).mean()),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_closed_loop")
    args = parser.parse_args()
    start_time = perf_counter()
    torch.set_num_threads(1)
    formal = OUTPUT_ROOT / "kitchen_formal"
    independent = OUTPUT_ROOT / "kitchen_independent_eval"
    weights = OUTPUT_ROOT / "kitchen_six_observation"
    metadata = json.loads((formal / "validation_data.json").read_text(encoding="utf-8"))
    design = json.loads((independent / "design.json").read_text(encoding="utf-8"))
    goal_offsets = {
        float(goal): np.array(config["chosen_offsets_rad"])
        for goal, config in design["validation_candidate_design"].items()
    }
    seeds = FIT_SEEDS[:1] if args.pilot else FIT_SEEDS
    path = (OUTPUT_ROOT / "kitchen_contact_probe" / "validation_probes.npz"
            if args.pilot else independent / "test_histories.npz")
    output = args.output_dir / "pilot" if args.pilot else args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    histories = load_histories(path, args.pilot)
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), DEFAULT_RESET_SOURCE)
    controller = sim.build_controller()
    with np.load(formal / "validation_hold_queries.npz") as saved:
        reset = saved["fixed_reset_qpos"]
    snapshots, prefix_angles, prefix_forces = replay_prefix(sim, reset, histories)
    profiles = histories["profile"]
    noise = np.random.default_rng(NOISE_SEED).normal(
        scale=OBSERVATION_STD, size=(int(profiles.max()) + 1, STEPS - PROBE_END),
    )[profiles]
    disturbed = histories["initial_speed"] != 0
    np.savez_compressed(
        output / "paired_cases.npz", damping_nm_s_per_rad=histories["damping"], profile_index=profiles,
        initial_door_velocity_rad_s=histories["initial_speed"], feedback_noise_rad=noise,
        probe_angle_rad=prefix_angles, probe_observed_angle_rad=histories["observations"],
        probe_finger_contact_force_n=prefix_forces,
    )
    print(f"Replayed {len(snapshots)} paired initial scenes from {path.name}", flush=True)

    errors = np.empty((len(seeds), len(goal_offsets), len(BRANCHES), len(snapshots)))
    choices = {}
    pull_contact = []
    for model_index, seed in enumerate(seeds):
        checkpoint = torch.load(weights / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        model = KitchenBeliefDynamics()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        run = checkpoint["run"]
        setup = context_setup(run, metadata)
        start, scale, closed, open_finger, closed_finger = setup
        actions = command_features(histories["commands"], histories["arcs"], start, scale, open_finger, closed_finger)
        obs = torch.as_tensor(histories["observations"][..., None] - closed, dtype=actions.dtype)
        prior = (actions.new_tensor([run["initial_context_mean"]]),
                 actions.new_tensor([run["initial_context_std"] ** 2]))
        beliefs = [
            filter_history(model, actions, obs, context_prior=prior, observe_after=cut)[:2]
            for cut in (PROBE_END, PULL_START)
        ]
        for goal_index, (goal, offsets) in enumerate(goal_offsets.items()):
            records = {}
            for branch_index, branch in enumerate(BRANCHES):
                print(f"Seed {seed}, goal {goal:.2f}, {branch}", flush=True)
                result = run_closed_loop(
                    sim, controller, histories, snapshots, model, beliefs[branch_index],
                    setup, goal, offsets, noise,
                )
                errors[model_index, goal_index, branch_index] = result["final_error_rad"]
                pull_contact.append((result["finger_contact_force_n"][:, :PULL_END - PROBE_END]
                                     >= CONTACT_THRESHOLD_NEWTON).mean())
                records[branch] = result
            choices[(seed, goal)] = records[BRANCHES[0]]["choice"] != records[BRANCHES[1]]["choice"]
            np.savez_compressed(
                output / f"seed-{seed}_goal-{goal:.2f}.npz",
                **{f"{branch}_{key}": array for branch, record in records.items() for key, array in record.items()},
            )
            scores = paired_scores(errors[model_index, goal_index], profiles)
            print(f"  MAE {scores['prior_only_mae_rad']:.6f} -> {scores['six_feedback_mae_rad']:.6f} rad", flush=True)

    def subset_scores(mask):
        return paired_scores(errors[..., mask], profiles[mask])

    metrics = {
        "design": {
            "weights": str(weights.resolve()), "seeds": list(seeds), "histories": str(path.resolve()),
            "damping_nm_s_per_rad": np.unique(histories["damping"]).tolist(),
            "profiles": int(np.unique(profiles).size), "model_control_step_seconds": sim.step_seconds,
            "preparation_steps": PULL_START, "probe_feedback_steps": FEEDBACK,
            "continuation_observation_steps": STEPS - PROBE_END,
            "replan_after_control_steps": list(range(PROBE_END, PULL_END, REPLAN_EVERY)),
            "candidate_offsets_by_goal_rad": {str(goal): offsets.tolist() for goal, offsets in goal_offsets.items()},
            "continuation_noise_seed": NOISE_SEED, "continuation_observation_std_rad": OBSERVATION_STD,
        },
        "all": subset_scores(np.ones(len(profiles), dtype=bool)),
        "undisturbed": subset_scores(~disturbed),
        "disturbed": subset_scores(disturbed),
        "by_goal": {
            f"{goal:.2f}": {
                "all": paired_scores(errors[:, index], profiles),
                "disturbed": paired_scores(errors[:, index][..., disturbed], profiles[disturbed]),
            } for index, goal in enumerate(goal_offsets)
        },
        "disturbed_by_seed_and_goal": {
            str(seed): {
                f"{goal:.2f}": paired_scores(errors[i, j][:, disturbed], profiles[disturbed])
                for j, goal in enumerate(goal_offsets)
            } for i, seed in enumerate(seeds)
        },
        "disturbed_by_damping": {
            str(level): subset_scores(disturbed & (histories["damping"] == level))
            for level in np.unique(histories["damping"])
        },
        "fraction_branches_choose_differently_by_replan": np.stack(list(choices.values())).mean(axis=(0, 2)).tolist(),
        "pull_step_contact_fraction": float(np.mean(pull_contact)),
        "elapsed_seconds": perf_counter() - start_time,
    }
    write_json(output / "metrics.json", metrics)
    print(json.dumps({key: metrics[key] for key in ("all", "disturbed", "undisturbed")}, indent=2))
    print(f"Saved metrics and trajectories in {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
