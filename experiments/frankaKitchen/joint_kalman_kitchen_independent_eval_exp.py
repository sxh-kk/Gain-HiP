"""Evaluate frozen six-feedback Gain-HiP on fresh Kitchen goals and damping levels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import decision_metrics, oracle_choices, write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics, SPEED_RANGE
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    OPEN_GOAL_RAD,
    PULL_START,
    PULL_STEPS,
    STEPS,
    command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import FEEDBACK, PROBE_END, save_probes, simulate_probe
from experiments.frankaKitchen.joint_kalman_kitchen_exp import TEST_DAMPING_MULTIPLIERS, TRAIN_DAMPING_MULTIPLIERS
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.joint_kalman_kitchen_six_observation_exp import context_setup
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import action_tensor, hold_schedule
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history, query_predictions


GOALS = (0.88, 0.91)
NEW_DAMPING = np.array([0.77, 1.31, 2.03, 2.57, 3.67, 4.52])
VALIDATION_PROFILES = 12
TEST_PROFILES = 32
VALIDATION_SEED = 78431
TEST_SEED = 88607
OFFSET_GRID = np.array([0.014, 0.026, 0.038, 0.050, 0.062])
STAGE_NAMES = ("prior_only", "six_feedback")


def candidate_profiles(count, seed):
    rng = np.random.default_rng(seed)
    first = rng.choice([8, 11, 14], size=count)
    second = rng.integers(20, 26, size=count)
    hold = rng.choice([4, 6, 8], size=count)
    schedules = [((int(a), int(h)), (int(b), int(12 - h))) for a, b, h in zip(first, second, hold)]
    return rng.uniform(-0.007, 0.007, size=count), rng.uniform(-0.30, 0.30, size=count), schedules


def simulate_candidates(sim, controller, reset, damping, profiles, goal, offsets, split):
    jitter, tempo, schedules = profiles
    labels = np.repeat(damping, len(jitter))
    index = np.tile(np.arange(len(jitter)), len(damping))
    goals = goal + jitter[:, None] + offsets[None, :]
    arc = np.empty((len(jitter), len(offsets), STEPS + 12))
    commands = np.empty((*arc.shape, sim.model.nu))
    hold_windows = np.empty((len(jitter), 2, 2), dtype=np.int64)
    for p, openings in enumerate(goals):
        steps, hold_windows[p] = hold_schedule(STEPS, PULL_START, schedules[p])
        for candidate, opening in enumerate(openings):
            base_cmd, base_arc = sim.commands(*controller, opening, PULL_STEPS, tempo[p])
            commands[p, candidate], arc[p, candidate] = base_cmd[steps], base_arc[steps]
    commands = commands[index]
    angle = np.empty(commands.shape[:-1])
    contact_force = np.empty_like(angle)
    for row, (level, trajectories) in enumerate(zip(labels, commands)):
        for candidate, targets in enumerate(trajectories):
            angle[row, candidate], _, contact_force[row, candidate] = sim.run_joint_commands(level, reset, targets)
        if (row + 1) % len(jitter) == 0:
            print(f"{split} goal {goal:.2f}: {row + 1}/{len(labels)} candidate groups", flush=True)
    return {
        "commands_rad_and_m": commands, "arc_targets_rad": arc[index], "door_angle_rad": angle,
        "finger_contact_force_n": contact_force, "profile_index": index, "damping_nm_s_per_rad": labels,
        "commanded_openings_rad": goals[index], "hold_windows": hold_windows[index],
    }


def choose_offsets(candidates, goal, closed_angle):
    openings = closed_angle - candidates["door_angle_rad"][..., -1]
    trials = []
    for start in range(len(OFFSET_GRID) - 2):
        truth_cost, _, switching = oracle_choices(
            openings[:, start:start + 3], goal, candidates["damping_nm_s_per_rad"], candidates["profile_index"],
        )
        trials.append((-len(switching), float(truth_cost.min(axis=-1).mean()), start))
    negative_switches, oracle_loss, start = min(trials)
    return OFFSET_GRID[start:start + 3], -negative_switches, oracle_loss


def simulate_histories(sim, controller, reset):
    rng = np.random.default_rng(TEST_SEED + 1)
    endpoint = rng.uniform(0.88, 0.98, size=TEST_PROFILES)
    tempo = rng.uniform(-0.38, 0.38, size=TEST_PROFILES)
    speeds = np.column_stack((np.zeros(TEST_PROFILES), rng.uniform(*SPEED_RANGE, size=TEST_PROFILES)))
    labels = np.repeat(NEW_DAMPING, TEST_PROFILES)
    profile = np.tile(np.arange(TEST_PROFILES), len(NEW_DAMPING))
    noise = rng.normal(scale=OBSERVATION_STD, size=(TEST_PROFILES, 1, PROBE_END))
    commands, arcs = zip(*[sim.commands(*controller, a, PULL_STEPS, t) for a, t in zip(endpoint, tempo)])
    data = {
        "commands_rad_and_m": np.stack(commands)[profile, None],
        "arc_targets_rad": np.stack(arcs)[profile, None],
        "damping_nm_s_per_rad": labels,
        "profile_index": profile,
        "initial_door_velocity_rad_s": speeds[profile],
    }
    probe = simulate_probe(sim, controller, reset, data, "uniform", observation_noise=noise[profile])
    return data, probe


def make_truth(candidates, goal, closed):
    openings = closed - candidates["door_angle_rad"][..., -1]
    cost, best, switches = oracle_choices(
        openings, goal, candidates["damping_nm_s_per_rad"], candidates["profile_index"],
    )
    return cost, best, switches


def score_candidates(model, posterior, candidates, setup, goal, truth):
    cost, best, switching_profiles = truth
    query = action_tensor(candidates, setup)
    forecast, observation_var = query_predictions(model, *posterior, query)
    opening = -forecast[:, :, -1, 0].unflatten(0, (-1, 2)).numpy()
    variance = (observation_var[:, :, -1, 0] - model.observation_noise[0, 0]).unflatten(0, (-1, 2)).numpy()
    estimated_cost = np.square(opening - goal) + variance
    if not np.isfinite(estimated_cost).all() or np.any(variance < 0):
        raise FloatingPointError("Non-finite or negative physical query variances")
    chosen, scores = decision_metrics(
        estimated_cost, cost, best, np.isin(candidates["profile_index"], switching_profiles),
    )
    paid = np.take_along_axis(cost[:, None], chosen[..., None], axis=-1)[..., 0]
    scores["perturbed_history_absolute_goal_error_rad"] = float(np.sqrt(paid[:, 1]).mean())
    scores["perturbed_history_squared_goal_error_rad2"] = float(paid[:, 1].mean())
    scores["perturbed_history_oracle_choice_accuracy"] = float((paid[:, 1] - cost.min(axis=-1) <= 1e-12).mean())
    return scores, {"choice": chosen, "realized_cost_rad2": paid, "expected_cost_rad2": estimated_cost,
                    "end_opening_mean_rad": opening, "end_opening_variance_rad2": variance}


@torch.no_grad()
def evaluate_seed(checkpoint, probe, queries, physics, metadata):
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    run = checkpoint["run"]
    setup = context_setup(run, metadata)
    start, scale, closed, open_finger, closed_finger = setup
    commands = command_features(
        probe["commands_rad_and_m"], probe["arc_targets_rad"], start, scale, open_finger, closed_finger,
    ).repeat_interleave(2, dim=0)
    obs = torch.as_tensor(probe["observed_door_angle_rad"].reshape(-1, PROBE_END, 1) - closed, dtype=torch.float32)
    prior = (
        commands.new_tensor([run["initial_context_mean"]]),
        commands.new_tensor([run["initial_context_std"] ** 2]),
    )
    posteriors = {
        phase: filter_history(model, commands, obs, context_prior=prior, observe_after=cut)[:2]
        for phase, cut in zip(STAGE_NAMES, (PROBE_END, PULL_START))
    }
    scores, records = {}, {}
    for phase, (mean, covariance) in posteriors.items():
        records[f"{phase}_joint_mean"] = mean.unflatten(0, (-1, 2)).numpy()
        records[f"{phase}_joint_covariance"] = covariance.unflatten(0, (-1, 2)).numpy()
    for goal, candidates in queries.items():
        scores[goal] = {}
        for phase in STAGE_NAMES:
            summary, arrays = score_candidates(model, posteriors[phase], candidates, setup, goal, physics[goal])
            scores[goal][phase] = summary
            records.update({f"{goal:.2f}_{phase}_{name}": value for name, value in arrays.items()})
    return scores, records


def paired_intervals(records, profiles):
    per_goal = []
    for goal in GOALS:
        realized = [
            np.stack([row[f"{goal:.2f}_{phase}_realized_cost_rad2"][:, 1] for row in records])
            for phase in STAGE_NAMES
        ]
        per_goal.append(np.stack((np.sqrt(realized[0]) - np.sqrt(realized[1]), realized[0] - realized[1]), axis=-1).mean(axis=0))
    rng = np.random.default_rng(44063)
    group_ids = np.unique(profiles)
    bootstrap = rng.integers(0, len(group_ids), (10000, len(group_ids)))
    output = {}
    for label, effects in zip((*[f"{g:.2f}" for g in GOALS], "pooled"), (*per_goal, np.mean(per_goal, axis=0))):
        grouped = np.stack([effects[profiles == p].mean(axis=0) for p in group_ids])
        interval = np.quantile(grouped[bootstrap].mean(axis=1), [0.025, 0.975], axis=0)
        output[label] = {
            "perturbed_goal_mae_reduction_95_rad": interval[:, 0].tolist(),
            "perturbed_goal_mse_reduction_95_rad2": interval[:, 1].tolist(),
        }
    return output


def aggregate(results):
    scores = {}
    for goal in GOALS:
        scores[f"{goal:.2f}"] = {
            phase: {
                name: float(np.mean([row[goal][phase][name] for row in results]))
                for name, value in results[0][goal][phase].items() if isinstance(value, float)
            }
            for phase in STAGE_NAMES
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=OUTPUT_ROOT / "kitchen_formal")
    parser.add_argument("--weights-dir", type=Path, default=OUTPUT_ROOT / "kitchen_six_observation")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_independent_eval")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    metadata = json.loads((args.formal_dir / "validation_data.json").read_text(encoding="utf-8"))
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), args.reset_source)
    controller = sim.build_controller()
    with np.load(args.formal_dir / "validation_hold_queries.npz") as saved:
        reset = saved["fixed_reset_qpos"]
        reset_vel = saved["fixed_reset_qvel"]
    if not np.array_equal(reset, sim.reset_positions(controller[2])):
        raise ValueError("The same Franka and door reset must be used for the new comparisons")
    used_damping = np.concatenate((
        *(np.asarray(json.loads((args.formal_dir / f"{split}_data.json").read_text(encoding="utf-8"))["damping_nm_s_per_rad"])
          for split in ("train", "validation", "test")),
        sim.default_damping * TRAIN_DAMPING_MULTIPLIERS, sim.default_damping * TEST_DAMPING_MULTIPLIERS,
    ))
    if np.isclose(NEW_DAMPING[:, None], used_damping).any():
        raise ValueError("Independent damping settings overlap earlier Kitchen experiments")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_profiles = candidate_profiles(VALIDATION_PROFILES, VALIDATION_SEED)
    selected_offsets = {}
    validation_results = {}
    for goal in GOALS:
        data = simulate_candidates(
            sim, controller, reset, np.asarray(metadata["damping_nm_s_per_rad"]),
            validation_profiles, goal, OFFSET_GRID, "validation",
        )
        offsets, count, oracle_loss = choose_offsets(data, goal, sim.reference_angle)
        selected_offsets[goal] = offsets
        validation_results[f"{goal:.2f}"] = {
            "chosen_offsets_rad": offsets.tolist(), "profiles_where_best_action_varies_with_damping": count,
            "oracle_mean_squared_error_rad2": oracle_loss,
        }
        np.savez_compressed(args.output_dir / f"goal-{goal:.2f}_validation_candidates.npz", **data)
    design = {
        "goals_rad": GOALS, "new_test_damping_nm_s_per_rad": NEW_DAMPING.tolist(),
        "validation_damping_nm_s_per_rad": metadata["damping_nm_s_per_rad"],
        "validation_profiles": VALIDATION_PROFILES, "test_profiles": TEST_PROFILES,
        "data_seeds": {"validation": VALIDATION_SEED, "test": TEST_SEED, "test_histories": TEST_SEED + 1},
        "validation_candidate_design": validation_results, "preparation_prediction_steps": PULL_START,
        "feedback_observations": FEEDBACK, "frozen_weights_dir": str(args.weights_dir.resolve()),
    }
    write_json(args.output_dir / "design.json", design)
    print(f"Candidate rules frozen: {validation_results}", flush=True)

    profiles = candidate_profiles(TEST_PROFILES, TEST_SEED)
    history_data, probe = simulate_histories(sim, controller, reset)
    save_probes(args.output_dir / "test_histories.npz", {"uniform": probe}, history_data)
    queries, physics, actual = {}, {}, {}
    for goal in GOALS:
        data = simulate_candidates(sim, controller, reset, NEW_DAMPING, profiles, goal, selected_offsets[goal], "test")
        queries[goal] = data
        cost, best, switches = make_truth(data, goal, sim.reference_angle)
        physics[goal] = (cost, best, switches)
        contacts = (data["finger_contact_force_n"] > CONTACT_THRESHOLD_NEWTON).any(axis=-1)
        actual[f"{goal:.2f}"] = {
            "physical_candidate_rollouts": contacts.size, "rollouts_with_finger_contact": int(contacts.sum()),
            "open_at_endpoint": int((sim.reference_angle - data["door_angle_rad"][..., -1] >= OPEN_GOAL_RAD).sum()),
            "profiles_where_best_action_varies_with_damping": len(switches),
            "oracle_mean_absolute_goal_error_rad": float(np.sqrt(cost.min(axis=-1)).mean()),
        }
        np.savez_compressed(
            args.output_dir / f"goal-{goal:.2f}_test_candidates.npz", fixed_reset_qpos=reset, fixed_reset_qvel=reset_vel,
            true_squared_cost_rad2=cost, oracle_choice=best, **data,
        )
    results, recorded = [], []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(args.weights_dir / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        metrics, arrays = evaluate_seed(checkpoint, probe, queries, physics, metadata)
        results.append(metrics)
        recorded.append(arrays)
        np.savez_compressed(args.output_dir / f"seed-{seed}_predictions.npz", **arrays)
    archive = {
        "design": design, "test_candidate_physics": actual,
        "test_histories_with_contact_in_all_six_samples": int((probe["finger_contact_force_n"][..., PULL_START:]
                                                              > CONTACT_THRESHOLD_NEWTON).all(axis=-1).sum()),
        "per_seed": [{"seed": seed, **{f"{goal:.2f}": stage for goal, stage in rows.items()}}
                     for seed, rows in zip(FIT_SEEDS, results)],
        "aggregate": aggregate(results),
        "paired_profile_intervals": paired_intervals(recorded, history_data["profile_index"]),
    }
    write_json(args.output_dir / "metrics.json", archive)
    print(json.dumps({name: archive[name] for name in ("test_candidate_physics", "aggregate", "paired_profile_intervals")},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
