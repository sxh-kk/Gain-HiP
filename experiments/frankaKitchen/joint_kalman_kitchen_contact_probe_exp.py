"""Compare two six-feedback contact probes using frozen Gain-HiP action scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import decision_metrics, oracle_choices, write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_START,
    command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS, load_split
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT, SHORT_CONTACT_PULL_STEPS
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import action_tensor
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history, query_predictions


FEEDBACK = SHORT_CONTACT_PULL_STEPS
PROBE_END = PULL_START + FEEDBACK
TEMPLATES = {
    "uniform": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "fast_then_slow": (1.8, 1.5, 1.2, 0.75, 0.45, 0.3),
    "slow_then_fast": (0.3, 0.45, 0.75, 1.2, 1.5, 1.8),
    "mid_acceleration": (0.6, 0.9, 1.5, 1.5, 0.9, 0.6),
    "two_pulses": (1.5, 1.3, 0.4, 0.4, 1.1, 1.3),
}


def simulate_probe(sim, controller, reset, histories, name, *, observation_noise=None):
    labels = histories["damping_nm_s_per_rad"]
    speeds = histories["initial_door_velocity_rad_s"]
    commands = histories["commands_rad_and_m"][:, 0, :PROBE_END].copy()
    arcs = histories["arc_targets_rad"][:, 0, :PROBE_END].copy()
    increments = np.asarray(TEMPLATES[name])
    progress = np.cumsum(increments) / increments.sum()
    openings = -arcs[:, -1, None] * progress
    arc_grid, arm_path, _ = controller
    for joint, targets in enumerate(arm_path.T):
        commands[:, PULL_START:, joint] = np.interp(openings, arc_grid, targets)
    arcs[:, PULL_START:] = -openings
    angle = np.empty((len(labels), 2, PROBE_END))
    force = np.empty_like(angle)
    for i, damping in enumerate(labels):
        for state_variant, speed in enumerate(speeds[i]):
            angle[i, state_variant], _, force[i, state_variant], _ = sim.trace_joint_commands(
                damping, reset, commands[i], initial_door_velocity=speed,
            )
    if observation_noise is None:
        noise = histories["history_observed_angles_rad"] - histories["history_door_angles_rad"]
        observation_noise = noise[..., :PROBE_END]
    return {
        "commands_rad_and_m": commands,
        "arc_targets_rad": arcs,
        "door_angle_rad": angle,
        "observed_door_angle_rad": angle + observation_noise,
        "finger_contact_force_n": force,
    }


def physical_signal(probe, labels):
    """Measure damping response after removing its projection onto the speed-only response."""
    damping = np.unique(labels)
    angles = probe["door_angle_rad"][..., PULL_START:]
    paired = np.stack([angles[labels == level] for level in damping])
    speed_effect = paired[..., 1, :] - paired[..., 0, :]
    local_speed_direction = (0.5 * (speed_effect[:-1] + speed_effect[1:]))[:, :, None, :]
    damping_sensitivity = np.diff(paired, axis=0) / np.diff(damping)[:, None, None, None]
    projection = np.sum(damping_sensitivity * local_speed_direction, axis=-1, keepdims=True)
    speed_norm = np.sum(local_speed_direction ** 2, axis=-1, keepdims=True)
    isolated = damping_sensitivity - (projection / np.maximum(speed_norm, 1e-12)) * local_speed_direction
    contact = probe["finger_contact_force_n"][..., PULL_START:] > CONTACT_THRESHOLD_NEWTON
    return {
        "histories": int(np.prod(contact.shape[:-1])),
        "histories_with_contact_in_feedback": int(contact.any(axis=-1).sum()),
        "histories_with_contact_in_all_six_samples": int(contact.all(axis=-1).sum()),
        "speed_only_response_rms_rad": float(np.sqrt(np.mean(speed_effect ** 2))),
        "damping_sensitivity_rms": float(np.sqrt(np.mean(damping_sensitivity ** 2))),
        "damping_sensitivity_orthogonal_to_speed_rms": float(np.sqrt(np.mean(isolated ** 2))),
        "orthogonal_sensitivity_to_observation_noise_ratio_per_damping_unit": float(
            np.sqrt(np.mean(isolated ** 2)) / OBSERVATION_STD
        ),
    }


def save_probes(path, probes, histories):
    arrays = {f"{name}_{field}": values for name, probe in probes.items() for field, values in probe.items()}
    np.savez_compressed(
        path, damping_nm_s_per_rad=histories["damping_nm_s_per_rad"], profile_index=histories["profile_index"],
        initial_door_velocity_rad_s=histories["initial_door_velocity_rad_s"], **arrays,
    )


@torch.no_grad()
def evaluate_seed(checkpoint, probes, candidates, metadata, goal, true_cost, true_best, switching):
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    run = checkpoint["run"]
    start = np.asarray(metadata["reset_actuator_positions_rad_and_m"])
    scale = np.asarray(run["command_scale_rad_and_m"])
    closed = metadata["run"]["fixed_reset_door_angle_rad"]
    open_finger, closed_finger = metadata["open_finger_target_m"], metadata["closed_finger_target_m"]
    query = action_tensor(candidates, (start, scale, closed, open_finger, closed_finger))
    prior = (
        query.new_tensor([run["initial_context_mean"]]),
        query.new_tensor([run["initial_context_std"] ** 2]),
    )
    reports, recorded = {}, {}
    for name, probe in probes.items():
        actions = command_features(
            probe["commands_rad_and_m"], probe["arc_targets_rad"], start, scale, open_finger, closed_finger,
        ).repeat_interleave(2, dim=0)
        obs = torch.as_tensor(
            probe["observed_door_angle_rad"].reshape(-1, PROBE_END, 1) - closed, dtype=torch.float32,
        )
        mean, covariance, _, _ = filter_history(
            model, actions, obs, context_prior=prior, observe_after=PULL_START,
        )
        forecast, observation_variance = query_predictions(model, mean, covariance, query)
        opening = -forecast[:, :, -1, 0].unflatten(0, (-1, 2)).numpy()
        variance = observation_variance[:, :, -1, 0] - model.observation_noise[0, 0]
        endpoint_var = variance.unflatten(0, (-1, 2)).numpy()
        cost = np.square(opening - goal) + endpoint_var
        if not np.isfinite(cost).all() or np.any(endpoint_var < 0):
            raise FloatingPointError(f"Invalid query variances for seed {checkpoint['seed']} and {name}")
        chosen, metrics = decision_metrics(cost, true_cost, true_best, switching)
        chosen_cost = np.take_along_axis(true_cost[:, None, :], chosen[..., None], axis=-1)[..., 0]
        metrics["perturbed_history_absolute_goal_error_rad"] = float(np.sqrt(chosen_cost[:, 1]).mean())
        metrics["perturbed_history_oracle_choice_accuracy"] = float(
            (chosen_cost[:, 1] - true_cost.min(axis=-1) <= 1e-12).mean()
        )
        reports[name] = metrics
        recorded.update({
            f"{name}_choice": chosen,
            f"{name}_chosen_absolute_goal_error_rad": np.sqrt(chosen_cost),
            f"{name}_end_opening_mean_rad": opening,
            f"{name}_end_opening_variance_rad2": endpoint_var,
            f"{name}_expected_squared_cost_rad2": cost,
            f"{name}_joint_posterior_mean": mean.unflatten(0, (-1, 2)).numpy(),
            f"{name}_joint_posterior_covariance": covariance.unflatten(0, (-1, 2)).numpy(),
        })
    return reports, recorded


def paired_intervals(records, profiles, weaker, stronger):
    errors, flips = [], []
    for values in records:
        weaker_error = values[f"{weaker}_chosen_absolute_goal_error_rad"][:, 1]
        stronger_error = values[f"{stronger}_chosen_absolute_goal_error_rad"][:, 1]
        weaker_choice, stronger_choice = values[f"{weaker}_choice"], values[f"{stronger}_choice"]
        errors.append(weaker_error - stronger_error)
        flips.append((weaker_choice[:, 0] != weaker_choice[:, 1]).astype(float)
                     - (stronger_choice[:, 0] != stronger_choice[:, 1]))
    improvement = np.stack((np.mean(errors, axis=0), np.mean(flips, axis=0)), axis=-1)
    grouped = np.stack([improvement[profiles == profile].mean(axis=0) for profile in np.unique(profiles)])
    rng = np.random.default_rng(98527)
    selections = rng.integers(0, len(grouped), size=(10000, len(grouped)))
    intervals = np.quantile(grouped[selections].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        "perturbed_history_goal_error_reduction_profile_bootstrap_95_rad": intervals[:, 0].tolist(),
        "speed_only_flip_rate_reduction_profile_bootstrap_95": intervals[:, 1].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=OUTPUT_ROOT / "kitchen_formal")
    parser.add_argument("--choice-dir", type=Path, default=OUTPUT_ROOT / "kitchen_action_choice")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_contact_probe")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--reuse-validation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)

    validation, val_queries, val_metadata = load_split(args.formal_dir, "validation")
    sim = FrankaMicrowaveContact(Path(val_metadata["mjcf"]), args.reset_source)
    controller = sim.build_controller()
    reset = val_queries["fixed_reset_qpos"]
    if not np.array_equal(sim.reset_positions(controller[2]), reset):
        raise ValueError("The controller does not reproduce the fixed query reset")
    val_probes, screening = {}, {}
    if args.reuse_validation:
        with np.load(args.output_dir / "validation_probes.npz") as cached:
            indices = ("damping_nm_s_per_rad", "profile_index", "initial_door_velocity_rad_s")
            if any(not np.array_equal(validation[key], cached[key]) for key in indices):
                raise ValueError("Cached validation probes come from different paired histories")
            for name in TEMPLATES:
                prefix = f"{name}_"
                val_probes[name] = {key.removeprefix(prefix): cached[key] for key in cached.files if key.startswith(prefix)}
    for name in TEMPLATES:
        if name not in val_probes:
            val_probes[name] = simulate_probe(sim, controller, reset, validation, name)
        screening[name] = physical_signal(val_probes[name], validation["damping_nm_s_per_rad"])
        print(f"Validation {name}: isolated damping sensitivity "
              f"{screening[name]['damping_sensitivity_orthogonal_to_speed_rms']:.6g}, "
              f"six-sample contact {screening[name]['histories_with_contact_in_all_six_samples']}/"
              f"{screening[name]['histories']}", flush=True)
    available = [
        name for name, row in screening.items()
        if row["histories_with_contact_in_all_six_samples"] == row["histories"]
    ]
    if len(available) < 2:
        available = [
            name for name, row in screening.items()
            if row["histories_with_contact_in_feedback"] == row["histories"]
        ]
    if len(available) < 2:
        raise RuntimeError("Cannot match two contact probes on the validation histories")
    available.sort(key=lambda name: screening[name]["damping_sensitivity_orthogonal_to_speed_rms"])
    weaker, stronger = available[0], available[-1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    design = {
        "unobserved_preparation_steps": PULL_START,
        "observation_updates": FEEDBACK,
        "step_seconds": sim.step_seconds,
        "weaker_probe": weaker,
        "stronger_probe": stronger,
        "templates_relative_opening_increment": TEMPLATES,
        "validation_damping_nm_s_per_rad": val_metadata["damping_nm_s_per_rad"],
        "validation_screening": screening,
    }
    write_json(args.output_dir / "design.json", design)
    save_probes(args.output_dir / "validation_probes.npz", val_probes, validation)
    print(f"Selected {weaker} and {stronger} from validation physics; fixed the two test probes", flush=True)

    testing, test_queries, test_metadata = load_split(args.formal_dir, "test")
    with np.load(args.choice_dir / "heldout_candidates.npz") as data:
        candidates = dict(data)
    if (
        not np.array_equal(reset, test_queries["fixed_reset_qpos"])
        or not np.array_equal(reset, candidates["fixed_reset_qpos"])
        or not np.array_equal(candidates["profile_index"], testing["profile_index"])
        or not np.array_equal(candidates["damping_nm_s_per_rad"], testing["damping_nm_s_per_rad"])
    ):
        raise ValueError("The history and candidate query pairs do not align")
    probes = {}
    for name in (weaker, stronger):
        probes[name] = simulate_probe(sim, controller, reset, testing, name)
        print(f"Simulated held-out histories for {name}", flush=True)
    save_probes(args.output_dir / "heldout_probes.npz", probes, testing)
    choice_design = json.loads((args.choice_dir / "design.json").read_text(encoding="utf-8"))
    goal = choice_design["opening_goal_rad"]
    openings = test_metadata["run"]["fixed_reset_door_angle_rad"] - candidates["door_angle_rad"][..., -1]
    true_cost, true_best, switching_profiles = oracle_choices(
        openings, goal, candidates["damping_nm_s_per_rad"], candidates["profile_index"],
    )
    switching = np.isin(candidates["profile_index"], switching_profiles)
    reports, records = [], []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(args.formal_dir / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        result, recorded = evaluate_seed(checkpoint, probes, candidates, test_metadata, goal, true_cost, true_best, switching)
        reports.append({"seed": seed, **result})
        records.append(recorded)
        np.savez_compressed(args.output_dir / f"seed-{seed}_predictions.npz", **recorded)
    aggregate = {}
    for name in probes:
        aggregate[name] = {
            metric: {
                "mean": float(np.mean([row[name][metric] for row in reports])),
                "sample_std": float(np.std([row[name][metric] for row in reports], ddof=1)),
            }
            for metric, value in reports[0][name].items() if isinstance(value, float)
        }
    result = {
        "design": design,
        "goal_rad": goal,
        "frozen_weights_dir": str(args.formal_dir.resolve()),
        "fixed_start_candidates": str((args.choice_dir / "heldout_candidates.npz").resolve()),
        "test_damping_nm_s_per_rad": test_metadata["damping_nm_s_per_rad"],
        "test_profiles": test_metadata["command_profiles"],
        "test_physical_signals": {
            name: physical_signal(probe, testing["damping_nm_s_per_rad"]) for name, probe in probes.items()
        },
        "per_seed": reports,
        "aggregate": aggregate,
        "paired_intervals": paired_intervals(records, candidates["profile_index"], weaker, stronger),
    }
    write_json(args.output_dir / "metrics.json", result)
    print(json.dumps({key: result[key] for key in ("test_physical_signals", "per_seed", "aggregate", "paired_intervals")},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
