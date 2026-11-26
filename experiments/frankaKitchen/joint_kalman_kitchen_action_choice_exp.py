"""Score alternative Franka opening commands from fixed-start full Gain-HiP beliefs."""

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
    PULL_START,
    PULL_STEPS,
    STEPS,
)
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS, load_split
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT, SHORT_CONTACT_PULL_STEPS
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import action_tensor, hold_schedule
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history, query_predictions


TARGET_OFFSETS_RAD = np.array([-0.014, 0.0, 0.014])
SCHEDULES = (((9, 5), (19, 7)), ((13, 7), (22, 5)))
ACTION_SEEDS = {"validation": 41401, "test": 51501}
GOAL_CANDIDATES_RAD = np.linspace(0.865, 0.925, 121)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_candidates(sim, controller, reset, histories, split):
    labels = histories["damping_nm_s_per_rad"]
    profiles = histories["profile_index"]
    count = int(profiles.max()) + 1
    rng = np.random.default_rng(ACTION_SEEDS[split])
    centers = rng.uniform(0.918, 0.934, size=count)
    tempos = rng.uniform(-0.25, 0.25, size=count)
    requested = centers[:, None] + TARGET_OFFSETS_RAD
    steps = STEPS + sum(duration for _, duration in SCHEDULES[0])
    arc = np.empty((count, len(TARGET_OFFSETS_RAD), steps))
    commands = np.empty((*arc.shape, sim.model.nu))
    for profile, (openings, tempo) in enumerate(zip(requested, tempos)):
        index, _ = hold_schedule(STEPS, PULL_START, SCHEDULES[profile % len(SCHEDULES)])
        for action, opening in enumerate(openings):
            base_commands, arc_targets = sim.commands(*controller, opening, PULL_STEPS, tempo)
            commands[profile, action] = base_commands[index]
            arc[profile, action] = arc_targets[index]
    commands = commands[profiles]
    angle = np.empty(commands.shape[:-1])
    force = np.empty_like(angle)
    for row, (damping, alternatives) in enumerate(zip(labels, commands)):
        for action, targets in enumerate(alternatives):
            angle[row, action], _, force[row, action] = sim.run_joint_commands(damping, reset, targets)
        if row + 1 == len(labels) or labels[row + 1] != damping:
            print(f"{split}: executed {len(TARGET_OFFSETS_RAD) * (row + 1)}/{commands.shape[0] * commands.shape[1]} candidates",
                  flush=True)
    return {
        "damping_nm_s_per_rad": labels,
        "profile_index": profiles,
        "commanded_opening_rad": requested[profiles],
        "commands_rad_and_m": commands,
        "arc_targets_rad": arc[profiles],
        "door_angle_rad": angle,
        "finger_contact_force_n": force,
    }


def oracle_choices(openings, target, labels, profiles):
    squared_error = np.square(openings - target)
    best = squared_error.argmin(axis=-1)
    by_damping = np.stack([best[labels == damping] for damping in np.unique(labels)])
    profile_order = profiles[labels == labels[0]]
    if any(not np.array_equal(profiles[labels == damping], profile_order) for damping in np.unique(labels)):
        raise ValueError("The same candidate profiles must be paired across damping levels")
    switching = profile_order[by_damping.max(axis=0) != by_damping.min(axis=0)]
    return squared_error, best, switching


def choose_goal(candidates, closed_angle):
    openings = closed_angle - candidates["door_angle_rad"][..., -1]
    labels, profiles = candidates["damping_nm_s_per_rad"], candidates["profile_index"]
    # Define the task using only validation physics so that damping can affect the ideal choice.
    ranked_goals = []
    for goal in GOAL_CANDIDATES_RAD:
        error, _, switching = oracle_choices(openings, goal, labels, profiles)
        ranked_goals.append((-len(switching), float(error.min(axis=-1).mean()), float(goal)))
    negative_switch_count, validation_cost, goal = min(ranked_goals)
    return goal, -negative_switch_count, validation_cost


def physical_summary(candidates, closed_angle):
    angles = candidates["door_angle_rad"]
    contact = (candidates["finger_contact_force_n"] > CONTACT_THRESHOLD_NEWTON).any(axis=-1)
    return {
        "candidate_rollouts": int(contact.size),
        "with_finger_contact": int(contact.sum()),
        "open_at_endpoint": int((closed_angle - angles[..., -1] >= OPEN_GOAL_RAD).sum()),
    }


def decision_metrics(probable_cost, truth_cost, true_choice, switching):
    selected = probable_cost.argmin(axis=-1)
    selected_cost = np.take_along_axis(truth_cost[:, None, :], selected[..., None], axis=-1)[..., 0]
    best_cost = truth_cost.min(axis=-1)
    regret = selected_cost - best_cost[:, None]
    ties_or_hits = regret <= 1e-12
    pair_a, pair_b = np.triu_indices(probable_cost.shape[-1], k=1)
    target_difference = truth_cost[:, pair_a] - truth_cost[:, pair_b]
    predicted_difference = probable_cost[..., pair_a] - probable_cost[..., pair_b]
    untied = np.abs(target_difference) > 1e-12
    ordered_pairs = (predicted_difference * target_difference[:, None]) > 0
    return selected, {
        "oracle_choice_accuracy": float(ties_or_hits.mean()),
        "pairwise_order_accuracy": float(ordered_pairs.transpose(0, 2, 1)[untied].mean()),
        "choice_accuracy_on_damping_sensitive_profiles":
            float(ties_or_hits[switching].mean()) if switching.any() else None,
        "selected_absolute_goal_error_rad": float(np.sqrt(selected_cost).mean()),
        "selected_squared_goal_error_rad2": float(selected_cost.mean()),
        "squared_cost_regret_rad2": float(regret.mean()),
        "speed_only_choice_flip_rate": float(np.mean(selected[:, 0] != selected[:, 1])),
        "selection_counts": np.bincount(selected.ravel(), minlength=probable_cost.shape[-1]).tolist(),
        "oracle_selection_counts": np.bincount(true_choice, minlength=probable_cost.shape[-1]).tolist(),
    }


@torch.no_grad()
def evaluate_seed(checkpoint, histories, candidates, metadata, goal, truth_cost, true_choice, switching):
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    run = checkpoint["run"]
    closed_angle = metadata["run"]["fixed_reset_door_angle_rad"]
    setup = (
        np.asarray(metadata["reset_actuator_positions_rad_and_m"]),
        np.asarray(run["command_scale_rad_and_m"]), closed_angle,
        metadata["open_finger_target_m"], metadata["closed_finger_target_m"],
    )
    actions, observations, _, _ = make_tensors(histories, *setup)
    query = action_tensor(candidates, setup)
    prior = (
        actions.new_tensor([run["initial_context_mean"]]),
        actions.new_tensor([run["initial_context_std"] ** 2]),
    )
    metrics, recorded = {}, {}
    for phase, cut in (
        ("low_information", run["low_information_steps"]),
        ("short_contact", run["pull_start_before_observation"] + SHORT_CONTACT_PULL_STEPS),
    ):
        mean, covariance, _, _ = filter_history(
            model, actions[:, 0, :cut], observations[:, 0, :cut], context_prior=prior,
        )
        forecast, observation_var = query_predictions(model, mean, covariance, query)
        predicted_opening = -forecast[:, :, -1, 0].unflatten(0, (-1, 2)).numpy()
        var = observation_var[:, :, -1, 0] - model.observation_noise[0, 0]
        opening_variance = var.unflatten(0, (-1, 2)).numpy()
        mean_cost = (predicted_opening - goal) ** 2
        cost = mean_cost + opening_variance
        if not np.isfinite(cost).all() or np.any(opening_variance < 0):
            raise FloatingPointError(f"Invalid predicted costs for seed {checkpoint['seed']} at {phase}")
        selected, scores = decision_metrics(cost, truth_cost, true_choice, switching)
        scores["history_observations"] = cut
        scores["mean_candidate_variance_spread_rad2"] = float(np.ptp(opening_variance, axis=-1).mean())
        scores["mean_candidate_mean_cost_spread_rad2"] = float(np.ptp(mean_cost, axis=-1).mean())
        metrics[phase] = scores
        recorded.update({
            f"{phase}_selected_action": selected,
            f"{phase}_joint_posterior_mean": mean.unflatten(0, (-1, 2)).numpy(),
            f"{phase}_joint_posterior_covariance": covariance.unflatten(0, (-1, 2)).numpy(),
            f"{phase}_predicted_opening_rad": predicted_opening,
            f"{phase}_opening_variance_rad2": opening_variance,
            f"{phase}_expected_squared_cost_rad2": cost,
        })
    return metrics, recorded


def summarize(results):
    aggregate = {}
    for phase in ("low_information", "short_contact"):
        aggregate[phase] = {}
        for name, value in results[0][phase].items():
            if isinstance(value, float):
                values = [result[phase][name] for result in results]
                aggregate[phase][name] = {"mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
    return aggregate


def profile_summary(profiles, truth_cost, recorded_seeds):
    selected_cost = {}
    for phase in ("low_information", "short_contact"):
        choices = np.stack([record[f"{phase}_selected_action"] for record in recorded_seeds])
        selected_cost[phase] = np.take_along_axis(truth_cost[None, :, None, :], choices[..., None], axis=-1)[..., 0]
    best_cost = truth_cost.min(axis=-1)[None, :, None]
    low, short = selected_cost["low_information"], selected_cost["short_contact"]
    low_hit, short_hit = (cost - best_cost <= 1e-12 for cost in (low, short))
    by_profile = np.stack([
        np.stack(((short_hit.astype(float) - low_hit)[:, profiles == profile],
                  (np.sqrt(low) - np.sqrt(short))[:, profiles == profile])).mean(axis=(1, 2, 3))
        for profile in np.unique(profiles)
    ])
    rng = np.random.default_rng(88824)
    draws = rng.integers(0, len(by_profile), size=(10000, len(by_profile)))
    quantiles = np.quantile(by_profile[draws].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        "profile_bootstrap_repeats": len(draws),
        "choice_accuracy_lift_profile_bootstrap_95": quantiles[:, 0].tolist(),
        "absolute_goal_error_reduction_profile_bootstrap_95_rad": quantiles[:, 1].tolist(),
        "short_contact_choice_accuracy_by_initial_speed": short_hit.mean(axis=(0, 1)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=OUTPUT_ROOT / "kitchen_formal")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_action_choice")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    args = parser.parse_args()
    torch.set_num_threads(1)

    validation, val_holds, val_metadata = load_split(args.formal_dir, "validation")
    sim = FrankaMicrowaveContact(Path(val_metadata["mjcf"]), args.reset_source)
    controller = sim.build_controller()
    reset = val_holds["fixed_reset_qpos"]
    if not np.array_equal(sim.reset_positions(controller[2]), reset):
        raise ValueError("The controller does not reproduce the formal experiment query reset")
    closed_angle = val_metadata["run"]["fixed_reset_door_angle_rad"]
    val_candidates = make_candidates(sim, controller, reset, validation, "validation")
    goal, val_switch_count, val_oracle_cost = choose_goal(val_candidates, closed_angle)
    design = {
        "opening_goal_rad": goal,
        "candidate_target_offsets_rad": TARGET_OFFSETS_RAD.tolist(),
        "double_hold_schedules": SCHEDULES,
        "candidate_command_seeds": ACTION_SEEDS,
        "formal_experiment": str(args.formal_dir.resolve()),
        "validation_profiles": val_metadata["command_profiles"],
        "validation_profiles_where_optimal_action_changes_with_damping": val_switch_count,
        "validation_oracle_squared_goal_error_rad2": val_oracle_cost,
        "cost": "expected squared error of endpoint opening relative to the validation-defined goal",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "design.json", design)
    np.savez_compressed(args.output_dir / "validation_candidates.npz", **val_candidates)
    print(f"Fixed goal {goal:.4f} rad from validation physics, {val_switch_count} damping-sensitive validation profiles",
          flush=True)

    testing, test_holds, test_metadata = load_split(args.formal_dir, "test")
    if not np.array_equal(reset, test_holds["fixed_reset_qpos"]):
        raise ValueError("The held-out query reset differs from the validation reset")
    candidates = make_candidates(sim, controller, reset, testing, "test")
    truth_opening = closed_angle - candidates["door_angle_rad"][..., -1]
    truth_cost, true_choice, switching_profiles = oracle_choices(
        truth_opening, goal, candidates["damping_nm_s_per_rad"], candidates["profile_index"],
    )
    switching = np.isin(candidates["profile_index"], switching_profiles)
    rows = []
    recorded_seeds = []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(args.formal_dir / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        metrics, recorded = evaluate_seed(
            checkpoint, testing, candidates, test_metadata, goal, truth_cost, true_choice, switching,
        )
        rows.append({"seed": seed, **metrics})
        recorded_seeds.append(recorded)
        np.savez_compressed(args.output_dir / f"seed-{seed}_choices.npz", **recorded)

    result = {
        "design": design,
        "physical_test": physical_summary(candidates, closed_angle),
        "test_damping_nm_s_per_rad": test_metadata["damping_nm_s_per_rad"],
        "test_command_profiles": test_metadata["command_profiles"],
        "test_profiles_where_optimal_action_changes_with_damping": len(switching_profiles),
        "oracle_mean_absolute_goal_error_rad": float(np.sqrt(truth_cost.min(axis=-1)).mean()),
        "per_seed": rows,
        "aggregate": summarize(rows),
        "paired_profile_summary": profile_summary(candidates["profile_index"], truth_cost, recorded_seeds),
    }
    write_json(args.output_dir / "metrics.json", result)
    np.savez_compressed(
        args.output_dir / "heldout_candidates.npz",
        fixed_reset_qpos=reset, fixed_reset_qvel=test_holds["fixed_reset_qvel"],
        true_squared_cost_rad2=truth_cost, oracle_choice=true_choice, **candidates,
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
