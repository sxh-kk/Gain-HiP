"""Measure the two Gain-HiP mechanism ablations with fixed Kitchen queries."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics
from experiments.frankaKitchen.joint_kalman_kitchen_closed_loop_exp import advance_batch, load_histories, replay_prefix
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_START,
    command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import FEEDBACK, PROBE_END
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.joint_kalman_kitchen_independent_eval_exp import GOALS
from experiments.frankaKitchen.joint_kalman_kitchen_six_observation_exp import context_setup
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history, query_predictions


VARIANTS = ("full", "no_dynamics_gain", "clear_cross_covariance")
STAGES = ("after_short_pull", "after_hold")
HOLD_STEPS = 6
HOLD_NOISE_SEED = 76419


def extend_with_hold(sim, histories, snapshots):
    hold_commands = np.repeat(histories["commands"][:, -1:, :], HOLD_STEPS, axis=1)
    hold_arcs = np.repeat(histories["arcs"][:, -1:], HOLD_STEPS, axis=1)
    hold_angles, hold_forces = advance_batch(sim, histories["damping"], snapshots, hold_commands)
    profiles = histories["profile"]
    noise = np.random.default_rng(HOLD_NOISE_SEED).normal(
        scale=OBSERVATION_STD, size=(int(profiles.max()) + 1, HOLD_STEPS),
    )[profiles]
    return {
        "commands": np.concatenate((histories["commands"], hold_commands), axis=1),
        "arcs": np.concatenate((histories["arcs"], hold_arcs), axis=1),
        "observations": np.concatenate((histories["observations"], hold_angles + noise), axis=1),
        "hold_angle": hold_angles, "hold_force": hold_forces,
    }


def load_queries(directory, histories, reset):
    queries = []
    for goal in GOALS:
        with np.load(directory / f"goal-{goal:.2f}_test_candidates.npz") as saved:
            np.testing.assert_array_equal(saved["fixed_reset_qpos"], reset)
            np.testing.assert_array_equal(saved["fixed_reset_qvel"], 0)
            np.testing.assert_array_equal(saved["damping_nm_s_per_rad"], histories["damping"][::2])
            np.testing.assert_array_equal(saved["profile_index"], histories["profile"][::2])
            queries.append({
                "commands": saved["commands_rad_and_m"], "arcs": saved["arc_targets_rad"],
                "endpoint": np.repeat(saved["door_angle_rad"][..., -1], 2, axis=0),
            })
    return queries


def hold_gain_components(model, actions, updates):
    """Separate the two contributions to the full model's dynamics gain."""
    h = model.observation_matrix
    nz = model.state_size
    gains, corrections = [], []
    for i in range(FEEDBACK, FEEDBACK + HOLD_STEPS):
        _, previous_mean, previous_covariance, _, _ = updates[i - 1]
        prior_covariance, _, _, dynamics_gain, innovation = updates[i]
        _, a, b = model(previous_mean[..., :nz], previous_mean[..., nz:], actions[:, PULL_START + i])
        s = h @ prior_covariance[..., :nz, :nz] @ h.T + model.observation_noise
        historical = previous_covariance[..., nz:, :nz] @ a.transpose(-1, -2) @ h.T
        current_action = previous_covariance[..., nz:, nz:] @ b.transpose(-1, -2) @ h.T
        parts = torch.cat((historical, current_action), dim=-2)
        parts = torch.linalg.solve(s, parts.transpose(-1, -2)).transpose(-1, -2)
        torch.testing.assert_close(parts.sum(dim=-2, keepdim=True), dynamics_gain, atol=1e-8, rtol=1e-4)
        gains.append(parts.squeeze(-1))
        corrections.append(parts.squeeze(-1) * innovation)
    return torch.stack(gains, dim=1).numpy(), torch.stack(corrections, dim=1).numpy()


@torch.no_grad()
def evaluate(checkpoint, metadata, history, queries):
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    run = checkpoint["run"]
    start, scale, closed, open_finger, closed_finger = context_setup(run, metadata)
    actions = command_features(history["commands"], history["arcs"], start, scale, open_finger, closed_finger)
    observed = torch.as_tensor(history["observations"][..., None] - closed, dtype=actions.dtype)
    context_prior = (actions.new_tensor([run["initial_context_mean"]]),
                     actions.new_tensor([run["initial_context_std"] ** 2]))
    query_actions = torch.cat([
        command_features(q["commands"], q["arcs"], start, scale, open_finger, closed_finger)
        for q in queries
    ], dim=1).repeat_interleave(2, dim=0)
    shape = (len(STAGES), len(VARIANTS), len(actions), len(queries), queries[0]["commands"].shape[1])
    endpoint_mean = np.empty(shape)
    endpoint_variance = np.empty_like(endpoint_mean)
    means, covariances = [], []
    for group, variant in enumerate(VARIANTS):
        updates = []

        def record(prior_mean, prior_covariance, mean, covariance, kz, kl, innovation):
            updates.append((prior_covariance, mean, covariance, kl, innovation))

        filter_history(
            model, actions, observed, observe_after=PULL_START, context_prior=context_prior,
            update_dynamics=variant != "no_dynamics_gain", clear_cross_covariance=variant == "clear_cross_covariance",
            on_update=record,
        )
        if variant == "full":
            gain_parts, correction_parts = hold_gain_components(model, actions, updates)
        group_means, group_covariances = [], []
        for stage, number_observed in enumerate((FEEDBACK, FEEDBACK + HOLD_STEPS)):
            _, mean, covariance, _, _ = updates[number_observed - 1]
            forecast, variance = query_predictions(model, mean, covariance, query_actions)
            endpoint_mean[stage, group] = closed + forecast[:, :, -1, 0].reshape(shape[2:]).numpy()
            physical_variance = variance[:, :, -1, 0] - model.observation_noise[0, 0]
            endpoint_variance[stage, group] = physical_variance.reshape(shape[2:]).numpy()
            group_means.append(mean.numpy())
            group_covariances.append(covariance.numpy())
        means.append(np.stack(group_means))
        covariances.append(np.stack(group_covariances))
    if not np.isfinite(endpoint_mean).all() or not np.isfinite(endpoint_variance).all() or (endpoint_variance <= 0).any():
        raise FloatingPointError("Invalid endpoint distribution")
    return {
        "endpoint_angle_mean_rad": endpoint_mean, "endpoint_angle_variance_rad2": endpoint_variance,
        "joint_mean": np.stack(means, axis=1), "joint_covariance": np.stack(covariances, axis=1),
        "hold_dynamics_gain_components": gain_parts, "hold_context_correction_components": correction_parts,
    }


def endpoint_scores(error, variance, levels):
    half_width = 1.959963984540054 * np.sqrt(variance)
    per_damping = np.stack([error[:, levels == level] for level in np.unique(levels)], axis=1)
    return {
        "endpoint_rmse_rad": float(np.sqrt(np.mean(error ** 2))),
        "adjacent_damping_response_rmse_rad": float(np.sqrt(np.mean(np.diff(per_damping, axis=1) ** 2))),
        "endpoint_95_coverage": float(np.mean(np.abs(error) <= half_width)),
        "endpoint_95_mean_interval_width_rad": float(2.0 * half_width.mean()),
    }


def summarize(error, variance, profile, damping):
    # Resample matched command profiles, retaining all models, damping settings and candidate queries.
    profiles = np.unique(profile)
    profile_mse = np.stack([
        np.mean(error[:, :, :, profile == p] ** 2, axis=(0, 3, 4, 5)) for p in profiles
    ], axis=-1)
    rng = np.random.default_rng(HOLD_NOISE_SEED + 1)
    bootstrap = rng.integers(0, len(profiles), (4000, len(profiles)))
    bootstrap_rmse = np.sqrt(profile_mse[..., bootstrap].mean(axis=-1))
    result = {}
    for stage, name in enumerate(STAGES):
        results = {
            variant: endpoint_scores(error[:, stage, i], variance[:, stage, i], damping)
            for i, variant in enumerate(VARIANTS)
        }
        for i, variant in enumerate(VARIANTS[1:], start=1):
            effect = results[variant]["endpoint_rmse_rad"] - results["full"]["endpoint_rmse_rad"]
            interval = np.quantile(bootstrap_rmse[stage, i] - bootstrap_rmse[stage, 0], [0.025, 0.975])
            results[variant]["rmse_increase_vs_full_rad"] = effect
            results[variant]["rmse_increase_vs_full_95_interval_rad"] = interval.tolist()
        result[name] = results
    return result


def rms_parts(parts):
    return {
        "historical": float(np.sqrt(np.mean(parts[..., 0] ** 2))),
        "current_action": float(np.sqrt(np.mean(parts[..., 1] ** 2))),
        "total": float(np.sqrt(np.mean(parts.sum(axis=-1) ** 2))),
        "hist_magnitude_exceeds_current_fraction": float((np.abs(parts[..., 0]) > np.abs(parts[..., 1])).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_mechanism_ablation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start_time = perf_counter()
    formal = OUTPUT_ROOT / "kitchen_formal"
    independent = OUTPUT_ROOT / "kitchen_independent_eval"
    weights = OUTPUT_ROOT / "kitchen_six_observation"
    metadata = json.loads((formal / "validation_data.json").read_text(encoding="utf-8"))
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), DEFAULT_RESET_SOURCE)
    controller = sim.build_controller()
    with np.load(formal / "validation_hold_queries.npz") as saved:
        reset = saved["fixed_reset_qpos"]
    histories = load_histories(independent / "test_histories.npz", pilot=False)
    queries = load_queries(independent, histories, reset)
    snapshots, prefix_angles, prefix_forces = replay_prefix(sim, reset, histories)
    augmented = extend_with_hold(sim, histories, snapshots)
    print(f"Replayed {len(snapshots)} matched short pulls and simulated their six-step holds", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = np.stack([q["endpoint"] for q in queries], axis=1)
    np.savez_compressed(
        args.output_dir / "paired_cases.npz", damping_nm_s_per_rad=histories["damping"],
        profile_index=histories["profile"], initial_speed_rad_s=histories["initial_speed"],
        history_commands_rad_and_m=augmented["commands"], history_arc_targets_rad=augmented["arcs"],
        history_true_angle_rad=np.concatenate((prefix_angles, augmented["hold_angle"]), axis=1),
        history_observed_angle_rad=augmented["observations"],
        history_contact_force_n=np.concatenate((prefix_forces, augmented["hold_force"]), axis=1),
        fixed_query_true_endpoint_angle_rad=reference,
    )
    records = []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(weights / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        result = evaluate(checkpoint, metadata, augmented, queries)
        np.savez_compressed(args.output_dir / f"seed-{seed}_forecasts.npz", **result)
        records.append(result)
        rmse = np.sqrt(np.mean((result["endpoint_angle_mean_rad"] - reference) ** 2, axis=(2, 3, 4)))
        print(f"Seed {seed} endpoint RMSE by stage and variant (rad): {rmse.round(6).tolist()}", flush=True)

    errors = np.stack([record["endpoint_angle_mean_rad"] - reference for record in records])
    variances = np.stack([record["endpoint_angle_variance_rad2"] for record in records])
    profile = histories["profile"]
    damping = histories["damping"]
    disturbed = histories["initial_speed"] != 0
    gain_parts = np.stack([record["hold_dynamics_gain_components"] for record in records])
    correction_parts = np.stack([record["hold_context_correction_components"] for record in records])
    contact = augmented["hold_force"] >= CONTACT_THRESHOLD_NEWTON
    metrics = {
        "design": {
            "variants": VARIANTS, "stages": STAGES, "seeds": FIT_SEEDS,
            "damping_nm_s_per_rad": np.unique(damping).tolist(), "profiles": int(np.unique(profile).size),
            "physical_histories": len(damping), "goals_rad": GOALS,
            "fixed_candidates_per_history": int(reference.shape[1] * reference.shape[2]),
            "preparation_steps": PULL_START, "short_pull_steps": FEEDBACK, "hold_steps": HOLD_STEPS,
            "control_step_seconds": sim.step_seconds, "observed_angle_noise_std_rad": OBSERVATION_STD,
            "hold_noise_seed": HOLD_NOISE_SEED,
        },
        "all": summarize(errors, variances, profile, damping),
        "disturbed": summarize(errors[:, :, :, disturbed], variances[:, :, :, disturbed], profile[disturbed], damping[disturbed]),
        "hold_contact": {"step_fraction": float(contact.mean()), "all_six_count": int(contact.all(axis=-1).sum())},
        "full_hold_gain_components_rms": rms_parts(gain_parts),
        "full_hold_context_correction_components_rms": rms_parts(correction_parts),
        "full_hold_gain_components_by_step": [rms_parts(gain_parts[:, :, i]) for i in range(HOLD_STEPS)],
        "elapsed_seconds": perf_counter() - start_time,
    }
    write_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
