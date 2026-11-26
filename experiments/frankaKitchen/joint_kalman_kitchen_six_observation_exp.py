"""Fine-tune full Gain-HiP with six observations and compare matched choices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import oracle_choices, write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics, make_tensors
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import DEFAULT_RESET_SOURCE, PULL_START, command_features
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import (
    FEEDBACK,
    PROBE_END,
    evaluate_seed,
    save_probes,
    simulate_probe,
)
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS, load_split, record_training_losses
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.joint_kalman_kitchen_short_feedback_exp import (
    DAMPING_PAIR_WEIGHT,
    paired_response_losses,
    profile_batches,
    query_loss,
    sweep_mse,
)
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import action_tensor, phase_masks
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history, query_predictions
from gainhip.losses import gaussian_nll


EPOCHS = 32
BATCH_PROFILES = 4
LEARNING_RATE = 0.0005
SPEED_PAIR_WEIGHT = 2.0
VALIDATE_EVERY = 4


def templates(probe_dir):
    design = json.loads((probe_dir / "design.json").read_text(encoding="utf-8"))
    return (design["weaker_probe"], design["stronger_probe"])


def prepare(args):
    data, holds, metadata = load_split(args.formal_dir, "train")
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), args.reset_source)
    controller = sim.build_controller()
    reset = holds["fixed_reset_qpos"]
    if not np.array_equal(sim.reset_positions(controller[2]), reset):
        raise ValueError("Training probe reset does not match the formal experiment")
    probes = {}
    for name in templates(args.probe_dir):
        probes[name] = simulate_probe(sim, controller, reset, data, name)
        print(f"Prepared {probes[name]['door_angle_rad'].shape[0] * 2} training histories for {name}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_probes(args.output_dir / "training_probes.npz", probes, data)


def load_probes(path, data, names):
    with np.load(path) as stored:
        for field in ("profile_index", "damping_nm_s_per_rad", "initial_door_velocity_rad_s"):
            if not np.array_equal(stored[field], data[field]):
                raise ValueError(f"Probe pairs differ from {path.name} at {field}")
        probes = {}
        for name in names:
            prefix = f"{name}_"
            probes[name] = {key.removeprefix(prefix): stored[key] for key in stored.files if key.startswith(prefix)}
    return probes


def context_setup(run, metadata):
    return (
        np.asarray(metadata["reset_actuator_positions_rad_and_m"]),
        np.asarray(run["command_scale_rad_and_m"]),
        metadata["run"]["fixed_reset_door_angle_rad"],
        metadata["open_finger_target_m"], metadata["closed_finger_target_m"],
    )


def probe_tensors(probes, setup):
    start, scale, closed, open_finger, closed_finger = setup
    actions = torch.stack([
        command_features(
            probe["commands_rad_and_m"], probe["arc_targets_rad"], start, scale, open_finger, closed_finger,
        ).repeat_interleave(2, dim=0)
        for probe in probes.values()
    ])
    observations = torch.stack([
        torch.as_tensor(probe["observed_door_angle_rad"].reshape(-1, PROBE_END, 1) - closed, dtype=torch.float32)
        for probe in probes.values()
    ])
    return actions, observations


def query_blocks(data, holds, setup, groups, observation_variance):
    _, _, actions, angles = make_tensors(data, *setup)
    held_actions = action_tensor(holds, setup)
    held_angles = torch.as_tensor(holds["observed_door_angle_rad"][..., None] - setup[2], dtype=torch.float32)
    held_angles = held_angles.repeat_interleave(2, dim=0)
    focus = torch.from_numpy(np.logical_or.reduce(tuple(phase_masks(holds).values()))).repeat_interleave(2, dim=0)
    output = []
    for commands, target, emphasis in ((actions, angles, None), (held_actions, held_angles, focus)):
        paired = target[groups]
        pair_scale = sweep_mse(paired - paired.mean(dim=1, keepdim=True), PULL_START).clamp_min(observation_variance)
        output.append((commands, target, emphasis, pair_scale))
    return output


def loss_for_batch(model, support, queries, pairs, context_prior):
    history_actions, history_observations = support
    count = history_actions.shape[0]
    indices = pairs.flatten()
    observed = history_observations[:, indices].flatten(0, 1)
    mean, covariance, predicted_history, history_variance = filter_history(
        model, history_actions[:, indices].flatten(0, 1), observed,
        context_prior=context_prior, observe_after=PULL_START,
    )
    feedback_nll = gaussian_nll(
        observed[:, PULL_START:], predicted_history[:, PULL_START:], history_variance[:, PULL_START:].clone(),
    )
    terms = []
    for commands, angles, focus, pair_scale in queries:
        target = angles[indices]
        emphasis = None if focus is None else focus[indices]
        prediction, variance = query_predictions(model, mean, covariance, commands[indices].repeat(count, 1, 1, 1))
        shape = (count, len(indices))
        for mu, var in zip(prediction.unflatten(0, shape), variance.unflatten(0, shape)):
            speed, damping = paired_response_losses(mu, target, pairs.shape, PULL_START, pair_scale)
            terms.append(torch.stack((query_loss(target, mu, var, PULL_START, emphasis), speed, damping)))
    return torch.cat((feedback_nll.unsqueeze(0), torch.stack(terms).mean(dim=0)))


def read_decision_data(args, split, names):
    histories, _, metadata = load_split(args.formal_dir, split)
    probe_file = "validation_probes.npz" if split == "validation" else "heldout_probes.npz"
    probes = load_probes(args.probe_dir / probe_file, histories, names)
    with np.load(args.choice_dir / f"{'validation' if split == 'validation' else 'heldout'}_candidates.npz") as raw:
        candidates = dict(raw)
    for key in ("profile_index", "damping_nm_s_per_rad"):
        if not np.array_equal(candidates[key], histories[key]):
            raise ValueError(f"Candidate and probe profiles disagree in {split}")
    goal = json.loads((args.choice_dir / "design.json").read_text(encoding="utf-8"))["opening_goal_rad"]
    truth = metadata["run"]["fixed_reset_door_angle_rad"] - candidates["door_angle_rad"][..., -1]
    true_cost, true_best, switching_profiles = oracle_choices(
        truth, goal, candidates["damping_nm_s_per_rad"], candidates["profile_index"],
    )
    switching = np.isin(candidates["profile_index"], switching_profiles)
    return (probes, candidates, metadata, goal, true_cost, true_best, switching), truth


def add_paired_forecast_metrics(metrics, recorded, labels, truth, reference):
    levels = np.unique(labels)
    comparison = levels[np.searchsorted(levels, reference) + 1]
    low, high = labels == reference, labels == comparison
    for name, score in metrics.items():
        forecast = recorded[f"{name}_end_opening_mean_rad"]
        state_only = forecast[low, 1] - forecast[low, 0]
        target_contrast = (truth[high] - truth[low])[:, None, :]
        predicted_contrast = forecast[high] - forecast[low]
        residual = np.stack([(forecast - truth[:, None, :])[labels == damping] for damping in levels])
        score["reference_speed_only_forecast_shift_rad"] = float(np.sqrt(np.mean(state_only ** 2)))
        score["adjacent_damping_true_response_rms_rad"] = float(np.sqrt(np.mean(target_contrast ** 2)))
        score["adjacent_damping_contrast_rmse_rad"] = float(np.sqrt(np.mean((predicted_contrast - target_contrast) ** 2)))
        score["all_damping_centered_contrast_rmse_rad"] = float(np.sqrt(np.mean((residual - residual.mean(axis=0)) ** 2)))


def decision_evaluation(checkpoint, data, truth):
    metrics, recorded = evaluate_seed(checkpoint, *data)
    _, candidates, metadata, *_ = data
    add_paired_forecast_metrics(
        metrics, recorded, candidates["damping_nm_s_per_rad"], truth, metadata["run"]["reference_damping_nm_s_per_rad"],
    )
    return metrics, recorded


def fit(args, seed):
    names = templates(args.probe_dir)
    source = args.formal_dir / f"seed-{seed}" / "model.ckpt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    training, holds, metadata = load_split(args.formal_dir, "train")
    train_probes = load_probes(args.output_dir / "training_probes.npz", training, names)
    setup = context_setup(run, metadata)
    actions, observations = probe_tensors(train_probes, setup)
    groups = profile_batches(training)
    queries = query_blocks(training, holds, setup, groups, model.observation_noise[0, 0])
    prior = (
        actions.new_tensor([run["initial_context_mean"]]),
        actions.new_tensor([run["initial_context_std"] ** 2]),
    )
    val, val_truth = read_decision_data(args, "validation", names)
    flip_scale = 0.5 * float(np.sqrt(val[4].min(axis=-1)).mean())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE * 0.1)
    rng = torch.Generator().manual_seed(seed + 567)
    save_dir = args.output_dir / f"seed-{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    training_history, validation_history = [], []
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total = np.zeros(4)
        for profiles in torch.randperm(len(groups), generator=rng).split(BATCH_PROFILES):
            terms = loss_for_batch(model, (actions, observations), queries, groups[profiles], prior)
            nll, query_nll, speed_loss, damping_loss = terms
            loss = nll + query_nll + SPEED_PAIR_WEIGHT * speed_loss + DAMPING_PAIR_WEIGHT * damping_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += terms.detach().numpy() * len(profiles)
        scheduler.step()
        losses = (total / len(groups)).tolist()
        training_history.append(dict(zip(("feedback_nll", "query_nll", "speed_pair", "damping_pair"), losses)))
        if epoch == 1 or epoch % VALIDATE_EVERY == 0:
            print(f"Seed {seed} epoch {epoch}/{EPOCHS} | query NLL {losses[1]:.3f} | "
                  f"speed pair {losses[2]:.3f} | damping pair {losses[3]:.3f}", flush=True)
        if epoch % VALIDATE_EVERY:
            continue
        candidate = {"model_state_dict": model.state_dict(), "run": run, "seed": seed, "source_checkpoint": str(source)}
        val_metrics, _ = decision_evaluation(candidate, val, val_truth)
        score = float(np.mean([
            m["perturbed_history_absolute_goal_error_rad"] + flip_scale * m["speed_only_choice_flip_rate"]
            + 0.5 * m["all_damping_centered_contrast_rmse_rad"]
            for m in val_metrics.values()
        ]))
        validation_history.append({"epoch": epoch, "score": score, "metrics": val_metrics})
        print(f"Seed {seed} epoch {epoch} | validation choice score {score:.6f} rad", flush=True)
        if score < best_score:
            best_score = score
            torch.save({**candidate, "selected_epoch": epoch, "validation_score": score}, save_dir / "model.ckpt")
    write_json(save_dir / "fit.json", {
        "seed": seed, "epochs": EPOCHS, "profiles_per_batch": BATCH_PROFILES, "learning_rate": LEARNING_RATE,
        "feedback_updates_per_history": FEEDBACK, "training_histories_per_probe": groups.numel(),
        "state_pair_weight": SPEED_PAIR_WEIGHT, "damping_pair_weight": DAMPING_PAIR_WEIGHT,
        "validation_flip_weight_rad": flip_scale, "training_losses": record_training_losses(training_history),
        "validation": validation_history,
    })


def improvement_intervals(before, after, profiles, name):
    improvements = []
    for prior, fitted in zip(before, after):
        a, b = prior[f"{name}_choice"], fitted[f"{name}_choice"]
        prior_error = prior[f"{name}_chosen_absolute_goal_error_rad"][:, 1]
        fitted_error = fitted[f"{name}_chosen_absolute_goal_error_rad"][:, 1]
        flip_difference = (a[:, 0] != a[:, 1]).astype(float) - (b[:, 0] != b[:, 1])
        improvements.append(np.stack((prior_error - fitted_error, flip_difference), axis=-1))
    averaged = np.mean(improvements, axis=0)
    grouped = np.stack([averaged[profiles == i].mean(axis=0) for i in np.unique(profiles)])
    rng = np.random.default_rng(7691)
    indices = rng.integers(0, len(grouped), size=(10000, len(grouped)))
    intervals = np.quantile(grouped[indices].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        "perturbed_goal_mae_reduction_95_rad": intervals[:, 0].tolist(),
        "speed_only_flip_rate_reduction_95": intervals[:, 1].tolist(),
    }


def report(args):
    for seed in FIT_SEEDS:
        if not (args.output_dir / f"seed-{seed}" / "fit.json").exists():
            raise FileNotFoundError(f"Training for seed {seed} is incomplete")
    names = templates(args.probe_dir)
    test, truth = read_decision_data(args, "test", names)
    metadata, profiles = test[2], test[1]["profile_index"]
    previous = json.loads((args.probe_dir / "metrics.json").read_text(encoding="utf-8"))
    rows, previous_records, optimized_records = [], [], []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(args.output_dir / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        optimized, recorded = decision_evaluation(checkpoint, test, truth)
        with np.load(args.probe_dir / f"seed-{seed}_predictions.npz") as raw:
            archived = dict(raw)
        before = {name: values.copy() for name, values in next(r for r in previous["per_seed"] if r["seed"] == seed).items()
                  if name in names}
        add_paired_forecast_metrics(
            before, archived, test[1]["damping_nm_s_per_rad"], truth, metadata["run"]["reference_damping_nm_s_per_rad"],
        )
        rows.append({"seed": seed, "selected_epoch": checkpoint["selected_epoch"], "before": before, "after": optimized})
        previous_records.append(archived)
        optimized_records.append(recorded)
        np.savez_compressed(args.output_dir / f"seed-{seed}" / "heldout_predictions.npz", **recorded)
    report = {
        "protocol": {
            "unobserved_preparation_steps": PULL_START, "feedback_updates": FEEDBACK,
            "probe_templates": names, "goal_rad": test[3], "test_damping_nm_s_per_rad": metadata["damping_nm_s_per_rad"],
            "test_profiles": metadata["command_profiles"],
        },
        "per_seed": rows,
        "aggregate": {
            name: {
                phase: {
                    metric: float(np.mean([row[phase][name][metric] for row in rows]))
                    for metric, value in rows[0][phase][name].items() if isinstance(value, float)
                }
                for phase in ("before", "after")
            }
            for name in names
        },
        "paired_profile_intervals": {
            name: improvement_intervals(previous_records, optimized_records, profiles, name)
            for name in names
        },
    }
    write_json(args.output_dir / "metrics.json", report)
    print(json.dumps({name: report[name] for name in ("protocol", "aggregate", "paired_profile_intervals")},
                     indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "fit", "report"), default="all")
    parser.add_argument("--seed", type=int, choices=FIT_SEEDS)
    parser.add_argument("--formal-dir", type=Path, default=OUTPUT_ROOT / "kitchen_formal")
    parser.add_argument("--probe-dir", type=Path, default=OUTPUT_ROOT / "kitchen_contact_probe")
    parser.add_argument("--choice-dir", type=Path, default=OUTPUT_ROOT / "kitchen_action_choice")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_six_observation")
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("all", "prepare"):
        prepare(args)
    if args.stage in ("all", "fit"):
        for seed in (FIT_SEEDS if args.seed is None else (args.seed,)):
            fit(args, seed)
    if args.stage in ("all", "report"):
        report(args)


if __name__ == "__main__":
    main()
