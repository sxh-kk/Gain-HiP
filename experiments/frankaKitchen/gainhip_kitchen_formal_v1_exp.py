"""Fit and evaluate full Gain-HiP on the frozen Franka Kitchen v1 dataset."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.frankaKitchen.gainhip_kitchen_dataset import OUTPUT as DATASET, write_json
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import PULL_START, command_features
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.joint_kalman_learn_exp import filter_history, query_predictions


OUTPUT = OUTPUT_ROOT / "kitchen_v1_formal"
STAGES = {
    "prior": (0, True, False),
    "three_feedback": (3, True, False),
    "six_feedback": (6, True, False),
    "no_dynamics_gain": (6, False, False),
    "clear_cross_covariance": (6, True, True),
}
EVAL_INTERVAL = 4
BATCH_PROFILES = 4
NOMINAL_EPOCHS = 24
JOINT_EPOCHS = 48


def read_split(root, manifest, split, digest):
    spec = manifest["splits"][split]
    with np.load(root / spec["profiles_file"]) as archive:
        fields = dict(archive)
    names = (
        "history_observed_angle_rad", "history_true_door_angle_rad",
        "query_observed_angle_rad", "query_true_door_angle_rad", "query_squared_cost_rad2",
    )
    samples = {key: [] for key in names}
    for physics in spec["physics"]:
        with np.load(root / physics["file"]) as archive:
            if str(archive["manifest_sha256"]) != digest:
                raise ValueError(f"Dataset shard is outside the frozen manifest: {physics['file']}")
            for key in names:
                samples[key].append(archive[key])
    for key, arrays in samples.items():
        fields[key] = np.stack(arrays)
    fields["damping"] = np.array([level["damping_nm_s_per_rad"] for level in spec["physics"]])
    masks = fields["history_observation_mask"]
    expected = np.arange(masks.shape[-1]) >= PULL_START
    for row, budget in zip(masks, (0, 3, 6)):
        np.testing.assert_array_equal(row, expected & (np.arange(len(row)) < PULL_START + budget))
    return fields


def command_setup(reference, training):
    start = reference["reset_actuator_positions_rad_and_m"]
    command_scale = np.maximum(
        np.abs(training["query_commands_rad_and_m"] - start).reshape(-1, len(start)).max(axis=0), 0.005,
    )
    return (start, command_scale, float(reference["closed_door_angle_rad"]),
            float(reference["open_finger_m"]), float(reference["closed_finger_m"]))


def make_data(store, setup):
    start, scale, closed, open_finger, closed_finger = setup
    data = {
        "history_actions": command_features(
            store["history_commands_rad_and_m"], store["history_arc_targets_rad"],
            start, scale, open_finger, closed_finger,
        ),
        "query_actions": command_features(
            store["query_commands_rad_and_m"], store["query_arc_targets_rad"],
            start, scale, open_finger, closed_finger,
        ),
    }
    for key in ("history_observed_angle_rad", "history_true_door_angle_rad",
                "query_observed_angle_rad", "query_true_door_angle_rad"):
        data[key] = torch.as_tensor(store[key] - closed, dtype=torch.float32)
    for key in ("query_family", "query_goal_rad", "query_squared_cost_rad2"):
        data[key] = store[key]
    return data


def pack_inputs(data, profiles, candidate_cycle=None):
    observed = data["history_observed_angle_rad"][:, profiles]
    d, p, h, v, steps = observed.shape
    commands = data["history_actions"][profiles][None, :, :, None].expand(d, p, h, v, steps, -1)
    queries = data["query_actions"][profiles]
    target = data["query_observed_angle_rad"][:, profiles]
    if candidate_cycle is None:
        queries = queries.flatten(1, 2)
        target = target.flatten(2, 3)
    else:
        goals = torch.arange(queries.shape[1])[None]
        chosen = (profiles[:, None] + goals + candidate_cycle) % queries.shape[2]
        rows = torch.arange(p)[:, None]
        queries = queries[rows, goals, chosen]
        target = target[:, rows, goals, chosen]
    queries = queries[None, :, None, None].expand(d, p, h, v, *queries.shape[1:])
    return (commands.flatten(0, 3), observed.flatten(0, 3).unsqueeze(-1), queries.flatten(0, 3),
            target[:, :, None, None].unsqueeze(-1), (d, p, h, v))


def gaussian_nll(target, mean, variance):
    return 0.5 * (((target - mean).square() / variance) + variance.log()).mean()


def sweep_mse(error):
    return 0.75 * error[..., PULL_START:, :].square().mean() + 0.25 * error[..., -1, :].square().mean()


def nominal_fit(model, training, seed):
    rng = torch.Generator().manual_seed(seed + 10)
    actions = training["query_actions"].flatten(0, 2)
    target = training["query_observed_angle_rad"].mean(dim=0).flatten(0, 2).unsqueeze(-1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NOMINAL_EPOCHS, eta_min=0.0005)
    history = []
    for epoch in range(NOMINAL_EPOCHS):
        total = 0.0
        for indices in torch.randperm(len(actions), generator=rng).split(48):
            state = actions.new_zeros((len(indices), model.state_size))
            context = actions.new_zeros((len(indices), model.dynamics_size))
            trajectory = []
            for action in actions[indices].unbind(dim=1):
                state = model(state, context, action)[0]
                trajectory.append(state[..., :1])
            loss = sweep_mse(torch.stack(trajectory, dim=1) - target[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(indices)
        schedule.step()
        history.append(total / len(actions))
        if epoch == 0 or (epoch + 1) % 8 == 0:
            print(f"Seed {seed} nominal {epoch + 1}/{NOMINAL_EPOCHS}, weighted RMSE {history[-1] ** 0.5:.6f} rad", flush=True)
    return history


def train_batch(model, data, profiles, epoch):
    commands, observations, queries, target, shape = pack_inputs(data, profiles, candidate_cycle=epoch)
    mean, covariance, history_prediction, history_variance = filter_history(
        model, commands, observations, observe_after=PULL_START,
    )
    pred, var = query_predictions(model, mean, covariance, queries)
    pred, var = pred.unflatten(0, shape), var.unflatten(0, shape)
    history_nll = gaussian_nll(observations[:, PULL_START:], history_prediction[:, PULL_START:], history_variance[:, PULL_START:])
    query_nll = (
        0.75 * gaussian_nll(target[..., PULL_START:, :], pred[..., PULL_START:, :], var[..., PULL_START:, :])
        + 0.25 * gaussian_nll(target[..., -1, :], pred[..., -1, :], var[..., -1, :])
    )
    normalizer = sweep_mse(target - target.mean(dim=0, keepdim=True)).clamp_min(model.observation_noise[0, 0])
    speed_pair = sweep_mse(pred[..., 1, :, :, :] - pred[..., 0, :, :, :]) / normalizer
    error = pred - target
    damping_pair = sweep_mse(error - error.mean(dim=0, keepdim=True)) / normalizer
    return torch.stack((history_nll, query_nll, speed_pair, damping_pair))


def score_partition(pred, var, data, mask, closed_noise):
    truth = data["query_true_door_angle_rad"].numpy()[:, :, None, None]
    observed = data["query_observed_angle_rad"].numpy()[:, :, None, None]
    error = pred - truth
    terminal_error = error[..., -1]
    noisy_var = var + closed_noise
    interval = 1.959963984540054 * np.sqrt(var[..., -1])
    goals = data["query_goal_rad"][None, None, None, None, :, None]
    expected_cost = np.square(-pred[..., -1] - goals) + var[..., -1]
    ranking = expected_cost.argmin(-1)
    cost = np.broadcast_to(data["query_squared_cost_rad2"][:, :, None, None], expected_cost.shape)
    paid_cost = np.take_along_axis(cost, ranking[..., None], axis=-1)[..., 0]
    oracle_cost = cost.min(-1)
    prices = paid_cost[mask]
    errors = error[mask]
    centered = terminal_error - terminal_error.mean(axis=0, keepdims=True)
    return {
        "histories_with_goal": int(mask.sum()),
        "query_endpoint_rmse_rad": float(np.sqrt(np.mean(terminal_error[mask] ** 2))),
        "query_sweep_rmse_rad": float(np.sqrt(np.mean(errors[..., PULL_START:] ** 2))),
        "query_observation_nll": float(0.5 * np.mean(
            np.square((pred - observed)[mask][..., PULL_START:]) / noisy_var[mask][..., PULL_START:]
            + np.log(2 * np.pi * noisy_var[mask][..., PULL_START:]),
        )),
        "query_endpoint_95_coverage": float((np.abs(terminal_error[mask]) <= interval[mask]).mean()),
        "query_endpoint_95_interval_width_rad": float(2 * interval[mask].mean()),
        "damping_centered_endpoint_rmse_rad": float(np.sqrt(np.mean(centered[mask] ** 2))),
        "chosen_goal_mae_rad": float(np.sqrt(prices).mean()),
        "chosen_squared_goal_error_rad2": float(prices.mean()),
        "oracle_hit_rate": float(((paid_cost - oracle_cost)[mask] <= 1e-12).mean()),
        "mean_regret_rad2": float((paid_cost - oracle_cost)[mask].mean()),
    }, (ranking, paid_cost, terminal_error)


@torch.no_grad()
def evaluate_stage(model, data, stage, detailed=False, context_prior=None):
    budget, update_context, clear_cross = STAGES[stage]
    profiles = torch.arange(data["history_actions"].shape[0])
    actions, observations, queries, _, shape = pack_inputs(data, profiles)
    cut = PULL_START + budget
    z_prior, z_posterior = [], []

    def record(prior_mean, prior_cov, mean, cov, state_gain, dynamics_gain, residual):
        z_prior.append(prior_mean[..., 0])
        z_posterior.append(mean[..., 0])

    mean, cov, _, _ = filter_history(
        model, actions[:, :cut], observations[:, :cut], observe_after=PULL_START,
        update_dynamics=update_context, clear_cross_covariance=clear_cross, context_prior=context_prior,
        on_update=record if budget else None,
    )
    prediction, variance = query_predictions(model, mean, cov, queries)
    tail = data["query_actions"].shape[1:4]
    prediction = prediction.reshape(*shape, *tail).numpy()
    physical_var = (variance - model.observation_noise[0, 0]).reshape(*shape, *tail).numpy()
    if not np.isfinite(prediction).all() or not np.isfinite(physical_var).all() or (physical_var <= 0).any():
        raise FloatingPointError(f"{stage} produced invalid predictions")
    mask_shape = prediction.shape[:5]
    all_samples = np.ones(mask_shape, dtype=bool)
    disturbed = all_samples.copy()
    disturbed[:, :, :, 0] = False
    noise = model.observation_noise[0, 0].item()
    totals, outputs = score_partition(prediction, physical_var, data, all_samples, noise)
    choices, realized_cost, terminal_error = outputs
    speed_drift = prediction[:, :, :, 1, ..., -1] - prediction[:, :, :, 0, ..., -1]
    totals["speed_only_endpoint_shift_rms_rad"] = float(np.sqrt(np.mean(speed_drift ** 2)))
    totals["speed_only_choice_flip_rate"] = float((choices[:, :, :, 1] != choices[:, :, :, 0]).mean())
    results = {"all": totals, "disturbed": score_partition(prediction, physical_var, data, disturbed, noise)[0]}
    if budget:
        prior_error = torch.stack(z_prior, dim=-1).reshape(*shape, budget)
        post_error = torch.stack(z_posterior, dim=-1).reshape(*shape, budget)
        truth = data["history_true_door_angle_rad"][..., PULL_START:cut]
        results["history_state"] = {
            "prior_angle_rmse_rad": float((prior_error - truth).square().mean().sqrt()),
            "posterior_angle_rmse_rad": float((post_error - truth).square().mean().sqrt()),
        }
    if not detailed:
        return results, None
    results["by_probe"] = {}
    for h, name in enumerate(("uniform", "slow_then_fast")):
        membership = np.zeros(mask_shape, dtype=bool)
        membership[:, :, h] = True
        results["by_probe"][name] = score_partition(prediction, physical_var, data, membership & disturbed, noise)[0]
    results["by_query_family"] = {}
    for code, name in enumerate(("single_pause", "double_pause")):
        membership = np.broadcast_to(data["query_family"][None, :, None, None, :] == code, mask_shape)
        if membership.any():
            results["by_query_family"][name] = score_partition(prediction, physical_var, data, membership, noise)[0]
    arrays = {
        "endpoint_error_rad": terminal_error, "endpoint_physical_variance_rad2": physical_var[..., -1],
        "chosen_candidate": choices, "chosen_squared_cost_rad2": realized_cost,
        "history_joint_mean": mean.unflatten(0, shape).numpy(),
        "history_joint_covariance": cov.unflatten(0, shape).numpy(),
    }
    return results, arrays


def checkpoint_score(metrics):
    all_samples = metrics["all"]
    return float(
        all_samples["query_endpoint_rmse_rad"] + 0.5 * all_samples["damping_centered_endpoint_rmse_rad"]
        + 0.5 * all_samples["speed_only_endpoint_shift_rms_rad"] + 0.3 * metrics["disturbed"]["chosen_goal_mae_rad"],
    )


def fit(root, manifest, digest, reference, output, seed):
    start = perf_counter()
    train_raw = read_split(root, manifest, "train", digest)
    setup = command_setup(reference, train_raw)
    training = make_data(train_raw, setup)
    validation = make_data(read_split(root, manifest, "validation", digest), setup)
    torch.manual_seed(seed)
    model = KitchenBeliefDynamics()
    model.train()
    save_dir = output / f"seed-{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    nominal_losses = nominal_fit(model, training, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=JOINT_EPOCHS, eta_min=0.00015)
    rng = torch.Generator().manual_seed(seed + 605)
    fit_log = []
    eval_log = []
    best_score = float("inf")
    count_profiles = training["history_actions"].shape[0]
    run = {
        "initial_context_mean": 0.0, "initial_context_std": 1.0, "command_scale_rad_and_m": setup[1].tolist(),
        "fixed_reset_door_angle_rad": setup[2],
    }
    for epoch in range(1, JOINT_EPOCHS + 1):
        model.train()
        total = np.zeros(4)
        for indices in torch.randperm(count_profiles, generator=rng).split(BATCH_PROFILES):
            terms = train_batch(model, training, indices, epoch)
            loss = terms[0] + terms[1] + 2.0 * terms[2] + 2.0 * terms[3]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Seed {seed} epoch {epoch} yielded a non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += terms.detach().numpy() * len(indices)
        scheduler.step()
        means = (total / count_profiles).tolist()
        fit_log.append(dict(zip(("history_nll", "query_nll", "speed_pair", "damping_pair"), means)))
        if epoch == 1 or epoch % EVAL_INTERVAL == 0:
            model.eval()
            measures, _ = evaluate_stage(model, validation, "six_feedback")
            score = checkpoint_score(measures)
            eval_log.append({"epoch": epoch, "score": score, "metrics": measures})
            print(f"Seed {seed} joint {epoch}/{JOINT_EPOCHS}, validation RMSE "
                  f"{measures['all']['query_endpoint_rmse_rad']:.6f}, damping error "
                  f"{measures['all']['damping_centered_endpoint_rmse_rad']:.6f}, score {score:.6f}", flush=True)
            if score < best_score:
                best_score = score
                torch.save({
                    "model_state_dict": model.state_dict(), "run": run,
                    "dataset_manifest_sha256": digest, "seed": seed,
                    "selected_epoch": epoch, "validation_score": score,
                }, save_dir / "model.ckpt")
    write_json(save_dir / "fit.json", {
        "seed": seed, "dataset_manifest_sha256": digest, "nominal_epochs": NOMINAL_EPOCHS, "joint_epochs": JOINT_EPOCHS,
        "nominal_mse": nominal_losses, "joint_training": fit_log, "validation": eval_log,
        "elapsed_seconds": perf_counter() - start,
    })


def aggregate(records):
    sections = {}
    for stage in STAGES:
        items = [x[stage] for x in records]
        sections[stage] = {
            label: {metric: float(np.mean([r[label][metric] for r in items])) for metric in items[0][label]}
            for label in ("all", "disturbed", "history_state") if label in items[0]
        }
        for label in ("by_probe", "by_query_family"):
            sections[stage][label] = {
                key: {metric: float(np.mean([r[label][key][metric] for r in items])) for metric in group}
                for key, group in items[0][label].items()
            }
    return sections


def paired_intervals(saved, comparisons=(
    ("prior", "six_feedback"), ("three_feedback", "six_feedback"),
    ("no_dynamics_gain", "six_feedback"), ("clear_cross_covariance", "six_feedback"),
)):
    rng = np.random.default_rng(603521)
    first = saved[0]["prior_endpoint_error_rad"]
    d, p = first.shape[:2]
    levels = rng.integers(0, d, (4000, d, 1))
    profiles = rng.integers(0, p, (4000, 1, p))
    response = {}
    for a, b in comparisons:
        results = {}
        for mode in ("all", "disturbed"):
            choose_v = slice(None) if mode == "all" else slice(1, 2)

            def resample(stage, key, squared):
                values = np.stack([x[f"{stage}_{key}"][:, :, :, choose_v] for x in saved])
                transformed = np.square(values) if squared else np.sqrt(values)
                # Average within paired blocks, then resample damping levels and command profiles.
                per_seed = transformed.mean(axis=tuple(range(3, transformed.ndim)))
                resampled = per_seed[:, levels, profiles].mean(axis=(-2, -1))
                return (np.sqrt(resampled) if squared else resampled).mean(axis=0)

            rmse = resample(a, "endpoint_error_rad", True) - resample(b, "endpoint_error_rad", True)
            choice = resample(a, "chosen_squared_cost_rad2", False) - resample(b, "chosen_squared_cost_rad2", False)
            results[mode] = {
                "query_rmse_reduction_95_interval_rad": np.quantile(rmse, [0.025, 0.975]).tolist(),
                "chosen_goal_mae_reduction_95_interval_rad": np.quantile(choice, [0.025, 0.975]).tolist(),
            }
        response[f"{a}_to_{b}"] = results
    return response


def heldout(root, manifest, digest, reference, output):
    test_raw = read_split(root, manifest, "test", digest)
    records, saved = [], []
    epochs = []
    for seed in FIT_SEEDS:
        directory = output / f"seed-{seed}"
        fit_record = json.loads((directory / "fit.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(directory / "model.ckpt", map_location="cpu", weights_only=True)
        if checkpoint["dataset_manifest_sha256"] != digest or fit_record["dataset_manifest_sha256"] != digest:
            raise ValueError(f"Seed {seed} was trained on a different dataset")
        model = KitchenBeliefDynamics()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        setup = (reference["reset_actuator_positions_rad_and_m"], np.array(checkpoint["run"]["command_scale_rad_and_m"]),
                 float(reference["closed_door_angle_rad"]), float(reference["open_finger_m"]), float(reference["closed_finger_m"]))
        test = make_data(test_raw, setup)
        scored, arrays = {}, {}
        for mode in STAGES:
            scored[mode], measurements = evaluate_stage(model, test, mode, detailed=True)
            arrays.update({f"{mode}_{key}": item for key, item in measurements.items()})
        records.append(scored)
        saved.append(arrays)
        epochs.append(checkpoint["selected_epoch"])
        np.savez_compressed(directory / "heldout_predictions.npz", **arrays)
        write_json(directory / "heldout.json", scored)
        print(f"Evaluated frozen seed {seed}, selected epoch {epochs[-1]}", flush=True)
    metrics = {
        "dataset_manifest_sha256": digest, "seeds": FIT_SEEDS, "selected_epochs": epochs,
        "heldout_damping_nm_s_per_rad": test_raw["damping"].tolist(),
        "test_count_histories": int(test_raw["history_observed_angle_rad"][..., 0].size),
        "test_count_physical_queries": int(test_raw["query_squared_cost_rad2"].size),
        "means_across_three_seeds": aggregate(records),
        "paired_crossed_bootstrap": paired_intervals(saved),
    }
    write_json(output / "metrics.json", metrics)
    for name, section in metrics["means_across_three_seeds"].items():
        print(name, section["all"], flush=True)
    print(f"Saved formal evaluation at {output / 'metrics.json'}", flush=True)


@torch.no_grad()
def empirical_prior_diagnostic(root, manifest, digest, reference, output):
    """Use only training histories to estimate a shared prior for each frozen model."""
    train_raw = read_split(root, manifest, "train", digest)
    test_raw = read_split(root, manifest, "test", digest)
    records, saved = [], []
    for seed in FIT_SEEDS:
        checkpoint = torch.load(output / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
        if checkpoint["dataset_manifest_sha256"] != digest:
            raise ValueError(f"Seed {seed} was trained on a different dataset")
        model = KitchenBeliefDynamics()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        setup = (reference["reset_actuator_positions_rad_and_m"], np.array(checkpoint["run"]["command_scale_rad_and_m"]),
                 float(reference["closed_door_angle_rad"]), float(reference["open_finger_m"]), float(reference["closed_finger_m"]))
        training, test = make_data(train_raw, setup), make_data(test_raw, setup)
        means, variances = [], []
        for profiles in torch.arange(len(training["history_actions"])).split(BATCH_PROFILES):
            actions, observations, _, _, _ = pack_inputs(training, profiles, candidate_cycle=0)
            mean, cov, _, _ = filter_history(model, actions, observations, observe_after=PULL_START)
            means.append(mean[:, -1])
            variances.append(cov[:, -1, -1])
        dynamics_mean = torch.cat(means)
        prior_mean = dynamics_mean.mean().reshape(1)
        prior_variance = (torch.cat(variances).mean() + dynamics_mean.var(unbiased=False)).reshape(1)
        prior = (prior_mean, prior_variance)
        record = {"seed": seed, "training_prior_mean": prior_mean.item(), "training_prior_std": prior_variance.sqrt().item()}
        arrays = {}
        for stage in ("prior", "three_feedback", "six_feedback", "clear_cross_covariance"):
            record[stage], metrics = evaluate_stage(model, test, stage, detailed=True, context_prior=prior)
            for key in ("endpoint_error_rad", "chosen_squared_cost_rad2"):
                arrays[f"{stage}_{key}"] = metrics[key]
        records.append(record)
        saved.append(arrays)
        print(f"Empirical-prior seed {seed}: mean {prior_mean.item():.6f}, std {prior_variance.sqrt().item():.6f}", flush=True)
    write_json(output / "empirical_prior_diagnostic.json", {
        "dataset_manifest_sha256": digest, "records": records,
        "paired_crossed_bootstrap": paired_intervals(saved, (
            ("prior", "six_feedback"), ("three_feedback", "six_feedback"),
            ("clear_cross_covariance", "six_feedback"),
        )),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "heldout", "prior-diagnostic"), required=True)
    parser.add_argument("--seed", type=int, default=FIT_SEEDS[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = (args.dataset / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with np.load(args.dataset / manifest["reference"]) as data:
        reference = dict(data)
    if args.stage == "fit":
        fit(args.dataset, manifest, digest, reference, args.output, args.seed)
    elif args.stage == "heldout":
        heldout(args.dataset, manifest, digest, reference, args.output)
    else:
        empirical_prior_diagnostic(args.dataset, manifest, digest, reference, args.output)


if __name__ == "__main__":
    main()
