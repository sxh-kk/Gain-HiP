"""Fit matched LIBERO v2 models and evaluate the five preregistered mechanism contrasts."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.libero import gainhip_libero_dataset as v1_data
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_train as v1_train
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero.gainhip_libero_scene import TASKS


OUTPUT = v2.ROOT / "outputs" / "joint_kalman" / "libero_v2"
V1_CHECKPOINTS = v2.ROOT / "outputs" / "joint_kalman" / "libero_v1"
SEEDS = (137, 263, 509)
FITTED_MODES = ("full", "clear_cross", "kl_zero")
MOMENT_STEPS = (8, 16, 32)


def training_protocol(args, manifest):
    old_manifest = v1_data.json_read(args.v1 / "manifest.json")
    if protocol.file_digest(args.v1 / "manifest.json") != manifest["v1_training_manifest_sha256"]:
        raise ValueError("V1 manifest differs from the frozen study protocol")
    splits = {
        "train": {task: old_manifest["splits"]["train"] for task in manifest["tasks"]},
        "validation": {task: [i for i in old_manifest["splits"]["validation"] if i not in protocol.PILOT_IDS]
                       for task in manifest["tasks"]},
    }
    settings = {
        "study_manifest_sha256": protocol.file_digest(args.dataset / "manifest.json"),
        "v1_manifest_sha256": manifest["v1_training_manifest_sha256"],
        "splits": splits, "held_out_combination": [1, 1],
        "held_out_query": "reverse", "fit_modes": list(FITTED_MODES), "seeds": list(SEEDS),
        "epochs": args.epochs, "batch_size": args.batch_size, "hidden_size": args.hidden_size,
        "learning_rate": args.learning_rate, "validation_feedback_budget": 8,
    }
    path = args.dataset / "training-manifest.json"
    if not path.exists():
        protocol.json_write(path, settings)
    elif v1_data.json_read(path) != settings:
        raise ValueError("Training settings changed after freezing")
    return settings


def prepare_training(args, manifest):
    settings = training_protocol(args, manifest)
    for split, tasks in settings["splits"].items():
        for task, seeds in tasks.items():
            for seed in seeds:
                archived = v1_data.anchor_path(args.v1, "fastwam", task, seed)
                link = v1_data.anchor_path(args.dataset, "fastwam", task, seed)
                if archived.resolve() == link.resolve():
                    continue
                if link.exists():
                    raise ValueError(f"Different anchor already occupies {link}")
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(archived.resolve(strict=True))
        v2.collect_split(SimpleNamespace(output=args.dataset, workers=args.workers),
                         {**manifest, "splits": settings["splits"]}, split)


class Episodes:
    """Materialize data in common order [initial, anchor, gain, factor, speed, probe]."""

    def __init__(self, root, split, manifest, device, *, training=None):
        splits = training["splits"] if training is not None else manifest["splits"]
        manifest_hash = protocol.file_digest(root / "manifest.json")
        self.manifest_sha256 = protocol.file_digest(root / "training-manifest.json") if training else manifest_hash
        rows = [(task, seed) for task, seeds in splits[split].items() for seed in seeds]
        fields = ("reference_obs", "history_action", "history_observation", "history_truth",
                  "query_action", "query_observation", "query_truth", "goal", "observation_noise_std")
        grouped = {key: [] for key in fields}
        for task, seed in rows:
            with np.load(root / split / task / f"init-{seed:02d}.npz", allow_pickle=False) as shard:
                if shard["manifest_sha256"].item() != manifest_hash:
                    raise ValueError(f"Wrong manifest for task {task} seed {seed}")
                for name in fields:
                    grouped[name].append(shard[name])
        arrays = {name: np.stack(values) for name, values in grouped.items()}
        del grouped
        self.initial_tasks = np.array([protocol.TASK_NAMES.index(task) for task, _ in rows])
        self.initial_seeds = np.array([seed for _, seed in rows])
        self.groups = (len(rows), 2, 2, 2, 2, 2)
        tasks = np.broadcast_to(self.initial_tasks[:, None, None, None, None, None], self.groups)
        ids = np.broadcast_to(self.initial_seeds[:, None, None, None, None, None], self.groups)
        anchors = np.broadcast_to(np.arange(2)[None, :, None, None, None, None], self.groups)
        keep = np.ones(self.groups, dtype=bool)
        query_keep = np.arange(len(v2.QUERY_NAMES))
        if training is not None:
            keep[:, :, 1, 1] = False
            query_keep = query_keep[query_keep != v2.QUERY_NAMES.index("reverse")]
        masks = np.broadcast_to(protocol.observation_masks(), (*self.groups, len(v2.BUDGETS), 17))
        initial_obs = np.broadcast_to(arrays["reference_obs"][:, :, None, None, None, None], (*self.groups, 9))
        self.device = device
        self.noise_std = torch.as_tensor(arrays["observation_noise_std"][0], device=device)
        self.meta = {"initial_id": ids[keep], "task_id": tasks[keep], "anchor_id": anchors[keep]}
        self.inputs = {
            "initial_obs": initial_obs[keep], "task_index": tasks[keep],
            "history_actions": arrays["history_action"][keep], "history_observations": arrays["history_observation"][keep],
            "history_masks": masks[keep],
        }
        self.targets = {"history_truth": arrays["history_truth"][keep, ..., :9]}
        for key, field in (("query_actions", "query_action"), ("query_observations", "query_observation"),
                           ("query_truth", "query_truth")):
            values = arrays[field][..., query_keep, :, :]
            values = np.broadcast_to(values[:, :, :, :, None, None], (*self.groups, *values.shape[-3:]))
            if key in ("query_truth", "query_observations"):
                self.targets[key] = values[keep, ..., :9]
            else:
                self.inputs[key] = values[keep]
        self.inputs = {k: torch.as_tensor(x, device=device) for k, x in self.inputs.items()}
        self.targets = {k: torch.as_tensor(x, device=device) for k, x in self.targets.items()}
        self.goal = arrays["goal"]

    def __len__(self):
        return len(self.meta["initial_id"])

    def batch(self, ids):
        return (
            {k: x[ids] for k, x in self.inputs.items()},
            {k: x[ids] for k, x in self.targets.items()},
        )


def checkpoint(args, seed, mode, manifest, pilot):
    source = args.v1_checkpoints if pilot else args.output
    digest = manifest["v1_training_manifest_sha256"] if pilot else protocol.file_digest(args.dataset / "training-manifest.json")
    required = SimpleNamespace(device=args.device, manifest_sha256=digest)
    model, saved = v1_train.load_model(source / f"seed-{seed}-{mode}.pt", required, allow_partial=False)
    if (saved["seed"], saved["mode"]) != (seed, mode):
        raise ValueError(f"Unexpected checkpoint for {seed} {mode}")
    return model


def posterior(model, inputs, observations, *, mode="full", noise_scale=1.0, fork=False):
    origin = inputs["initial_obs"]
    task = inputs["task_index"]
    action = inputs["history_actions"]
    mask = inputs["history_masks"][0, v2.BUDGETS.index(8)]
    if not fork:
        return model.filter_history(origin, action, observations, mask, task, mode=mode, noise_scale=noise_scale)
    prefix = model.filter_history(origin, action[:, :8], observations[:, :9], mask[:9], task)
    retained = model.filter_history(
        origin, action[:, 8:], observations[:, 8:], mask[8:], task, initial_joint=(prefix.mean, prefix.covariance),
    )
    removed = model.filter_history(
        origin, action[:, 8:], observations[:, 8:], mask[8:], task,
        initial_joint=(prefix.mean, prefix.covariance * model._cross_mask),
    )
    return retained, removed, prefix


def context_projection(model, origin, belief, actions, tasks):
    """Compare context covariance in task coordinates at one common linearization."""
    batch, queries, steps, _ = actions.shape
    task = tasks.repeat_interleave(queries)
    conditioning = model.conditioning(origin.repeat_interleave(queries, 0), task)
    context = belief.mean[:, -2:].repeat_interleave(queries, 0)
    covariance = belief.covariance[:, -2:, -2:].repeat_interleave(queries, 0)
    initial, _ = model._initial_belief(conditioning, task, None)
    state = initial[:, :model.state_size]
    sensitivity = state.new_zeros((len(state), model.state_size, model.dynamics_size))
    for command in actions.reshape(batch * queries, steps, model.action_size).unbind(dim=1):
        state, transition, sensitivity_to_context = model.transition_linearization(
            state, context, command, conditioning,
        )
        sensitivity = transition @ sensitivity + sensitivity_to_context
    jacobian = sensitivity[:, :4] * model.observation_scale[task, :4, None]
    prior_at_same_mean = jacobian.square().sum(dim=-1)
    posterior = ((jacobian @ covariance) * jacobian).sum(dim=-1)
    return torch.stack((prior_at_same_mean, posterior), dim=-1).reshape(batch, queries, 4, 2)


@torch.no_grad()
def forecasts(data, model, mode, batch_size):
    estimates = {}
    for rows in torch.arange(len(data), device=data.device).split(batch_size):
        inputs, targets = data.batch(rows)
        actions = inputs["query_actions"]
        origin = inputs["initial_obs"]
        task = inputs["task_index"]
        observations = inputs["history_observations"]
        clean = targets["history_truth"]
        if mode == "full":
            retained, cut, prefix = posterior(model, inputs, observations, fork=True)
            if not estimates:
                unsplit = posterior(model, inputs, observations)
                torch.testing.assert_close(retained.mean, unsplit.mean)
                torch.testing.assert_close(retained.covariance, unsplit.covariance)
            zero_mask = torch.zeros(17, dtype=torch.bool, device=data.device)
            propagated = model.filter_history(origin, inputs["history_actions"], observations, zero_mask, task)
            arms = {
                "full": retained, "history_cross_cut": cut, "prefix_only": prefix,
                "same_weight_clear": posterior(model, inputs, observations, mode="clear_cross"),
                "prior": propagated,
            }
            for scale in (0.5, 2.0):
                changed = clean + scale * (observations - clean)
                for matched, assumed in (("matched", scale), ("fixed", 1.0)):
                    arms[f"noise{scale:g}_{matched}"] = posterior(model, inputs, changed, noise_scale=assumed)
        else:
            arms = {f"retrained_{mode}": posterior(model, inputs, observations, mode=mode)}
        timeline = torch.as_tensor(MOMENT_STEPS, device=data.device) - 1
        for label, belief in arms.items():
            mean, variance = model.query_predictions(origin, belief, actions, task, include_sensor=False)
            mean = model.denormalize(mean[:, :, timeline], task)[..., :4]
            variance = variance[:, :, timeline, :4] * model.observation_scale[task, None, None, :4].square()
            state = model.denormalize(belief.mean[..., :9], task)[..., :4]
            before = model.denormalize(belief.predicted_mean[:, -1], task)[..., :4]
            new = {
                "mean": mean.cpu().numpy(), "variance": variance.cpu().numpy(),
                "state": state.cpu().numpy(), "state_prior": before.cpu().numpy(),
                "state_residual": (observations[:, -1, :4] - before).cpu().numpy(),
                "latent_trace": belief.covariance[:, -2:, -2:].diagonal(dim1=-2, dim2=-1).sum(-1).cpu().numpy(),
            }
            if label == "full":
                new["context_projection"] = context_projection(model, origin, belief, actions, task).cpu().numpy()
            for key, item in new.items():
                estimates.setdefault(label, {}).setdefault(key, []).append(item)
    return {label: {key: np.concatenate(items).reshape(*data.groups, *items[0].shape[1:])
                    for key, items in fields.items()} for label, fields in estimates.items()}


class PairedStatistics:
    """Bootstrap task-stratified initial states, with matched draws across every contrast."""

    def __init__(self, initial_tasks, *, samples=2000):
        rng = np.random.default_rng(98913)
        self.tasks = initial_tasks
        self.ids = {int(task): np.flatnonzero(initial_tasks == task) for task in np.unique(initial_tasks)}
        self.sampled = {
            task: rng.choice(rows, size=(samples, len(rows)), replace=True)
            for task, rows in self.ids.items()
        }

    def contrast(self, effective, baseline, *, rmse=True):
        arrays = [np.asarray(y, dtype=np.float64).reshape(len(self.tasks), -1).mean(axis=1) for y in (effective, baseline)]
        measure = np.sqrt if rmse else lambda xs: xs
        absolute = measure(np.mean([[x[rows].mean() for rows in self.ids.values()] for x in arrays], axis=1))
        draws = measure(np.mean([[x[rows].mean(axis=1) for rows in self.sampled.values()] for x in arrays], axis=1))
        delta = draws[1] - draws[0]
        return {
            "value": float(absolute[0]), "comparator": float(absolute[1]), "improvement": float(absolute[1] - absolute[0]),
            "paired_95_ci": np.quantile(delta, [0.025, 0.975]).tolist(),
            "per_task": {
                protocol.TASK_NAMES[task]: [float(measure(x[rows].mean())) for x in arrays]
                for task, rows in self.ids.items()
            },
        }


def field_mask(tasks, ndim):
    active = np.column_stack((np.repeat((tasks != v1_train.DRAWER)[:, None], 3, axis=1), tasks == v1_train.DRAWER))
    return active.reshape(len(tasks), *([1] * (ndim - 2)), 4)


def error_square(predicted, actual, tasks):
    return ((1000.0 * (predicted - actual)) ** 2 * field_mask(tasks, actual.ndim)).sum(axis=-1)


def response(values, axis):
    return np.take(values, 1, axis=axis) - np.take(values, 0, axis=axis)


def action_pair_response(values):
    first, second = np.asarray(tuple(combinations(range(len(v2.QUERY_NAMES)), 2))).T
    return values[..., first, :] - values[..., second, :]


def calibration_stats(mean, variance, truth, tasks):
    active = field_mask(tasks, truth.ndim)
    normalized = (truth - mean) / np.sqrt(variance)
    denominator = np.broadcast_to(active, truth.shape).sum()
    nll = 0.5 * (np.log(2 * np.pi * variance * 1e6) + normalized ** 2)
    return {
        "coverage_50_80_95": [
            float(((np.abs(normalized) <= radius) * active).sum() / denominator)
            for radius in (0.674490, 1.281552, 1.959964)
        ],
        "width_95_mm": float((3.919928 * np.sqrt(variance) * 1000 * active).sum() / denominator),
        "marginal_nll_mm": float((nll * active).sum() / denominator),
    }


def direction_diagnostics(data, truth, projected):
    """Relate posterior contraction to an independent, observable physics contrast."""
    clean = data.targets["history_truth"].cpu().numpy().reshape(*data.groups, 17, 9)
    whitened = clean[..., v2.FEEDBACK_STEPS, :] / data.noise_std.cpu().numpy()
    effects = {}
    for axis, name in ((2, "gain"), (3, "factor")):
        difference = response(truth, axis)
        magnitude = np.sqrt(error_square(difference, np.zeros_like(difference), data.initial_tasks))
        effects[name] = np.broadcast_to(np.expand_dims(magnitude, axis), truth.shape[:-1])

    target_channels = field_mask(data.initial_tasks, projected.ndim - 1)
    projected = (projected * target_channels[..., None]).sum(axis=-2)
    original, posterior = projected[..., 0], projected[..., 1]
    fraction = 1 - posterior / np.maximum(original, 1e-12)
    summary = {}
    for axis, name, other in ((2, "gain", "factor"), (3, "factor", "gain")):
        baseline = np.take(whitened, 0, axis=axis)
        changed = np.take(whitened, 1, axis=axis)
        # Both history templates use the same other factor. Minimize over the other
        # branch's initial speed so speed is a nuisance rather than a free label.
        differences = baseline[:, :, :, :, None] - changed[:, :, :, None]
        distances = np.linalg.norm(differences, axis=(-1, -2))
        separation = np.stack((distances.min(axis=4), distances.min(axis=3)), axis=axis)
        relevant = (effects[name] >= 2.0) & (effects[name] >= 2.0 * effects[other]) & (original > 1e-12)
        cells = {"weak": relevant & (separation[..., None] <= 1.0),
                 "strong": relevant & (separation[..., None] >= 3.0)}
        summary[name] = {
            label: {
                "rows": int(mask.sum()),
                "initials": int(mask.reshape(len(mask), -1).any(axis=1).sum()),
                "median_variance_reduction": float(np.median(fraction[mask])) if mask.any() else None,
            }
            for label, mask in cells.items()
        }
    return summary


def task_stage_errors(data, truth, prediction):
    """Measure stages with physical coordinates and a common time within each task."""
    report = {}
    for task in np.unique(data.initial_tasks):
        selected = data.initial_tasks == task
        name = protocol.TASK_NAMES[task]
        y = truth[selected]
        y_hat = prediction[selected]
        kind = TASKS[name]["factor_kind"]
        rms = lambda errors: np.sqrt(np.mean(np.square(errors), axis=tuple(range(errors.ndim - 1)))).tolist()
        if kind == "damping":
            measurements = {"opening": rms(1000 * (y_hat[..., 3] - y[..., 3]))}
        else:
            goal = data.goal[selected, :, None, None, None, None, None, None, :2]
            physical_distance = np.linalg.norm(y[..., :2] - goal, axis=-1)
            model_distance = np.linalg.norm(y_hat[..., :2] - goal, axis=-1)
            measurements = {"distance_to_goal": rms(1000 * (model_distance - physical_distance))}
            if kind == "mass":
                measurements["height"] = rms(1000 * (y_hat[..., 2] - y[..., 2]))
        report[name] = {"prediction_steps": list(MOMENT_STEPS), "rmse_mm": measurements}
    return report


def observable_oracle(args, manifest, split):
    report = {"initial_groups": 0, "seeds_per_template": 160, "tasks": {}}
    starts = {}
    for task, ids in manifest["splits"][split].items():
        results = []
        for seed in ids:
            anchor_file = v1_data.anchor_path(args.dataset, "fastwam", task, seed)
            start = v1_data.load_npz(anchor_file)["nominal_start"]
            signature = (task, start.tobytes())
            if signature in starts:
                raise ValueError(f"Initial states duplicate: {anchor_file} and {starts[signature]}")
            starts[signature] = anchor_file
            path = args.dataset / split / task / f"init-{seed:02d}.npz"
            with np.load(path, allow_pickle=False) as shard:
                history, scale = shard["history_truth"], shard["observation_noise_std"]
                filtered = np.take(history[..., :9], v2.FEEDBACK_STEPS, axis=-2)
                results.append(np.stack([
                    np.stack([
                        v2.factor_oracle(filtered[phase, :, :, :, probe], scale,
                                         protocol.deterministic_seed(split, task, seed, phase, probe))
                        for probe in range(2)
                    ])
                    for phase in range(2)
                ]))
        report["initial_groups"] += len(ids)
        report["tasks"][task] = {
            "original_initials": len(ids), "accuracy_by_anchor_probe_target": np.mean(results, axis=0).tolist(),
        }
    protocol.json_write(args.output / f"{split}-oracle.json", report)
    print(f"{split} simulator oracle evaluated on {report['initial_groups']} initial groups", flush=True)


def analyze(data, predictions, shared_scalar=None):
    stat = PairedStatistics(data.initial_tasks)
    truth = data.targets["query_truth"].cpu().numpy()[:, :, np.array(MOMENT_STEPS), :4]
    truth = truth.reshape(*data.groups, *truth.shape[1:])
    terminal = truth[..., -1, :]
    stage_y = {label: values["mean"][..., -1, :] for label, values in predictions.items()}
    variance = {label: values["variance"][..., -1, :] for label, values in predictions.items()}
    mse = {name: error_square(values, terminal, data.initial_tasks) for name, values in stage_y.items()}
    anchored = {name: err[:, 1] for name, err in mse.items()}
    normed_terminal = data.targets["history_truth"].cpu().numpy()[:, -1, :4].reshape(*data.groups, 4)
    full = predictions["full"]
    report = {
        "cross": {label: stat.contrast(anchored["full"], anchored[label])
                  for label in ("history_cross_cut", "prefix_only", "same_weight_clear", "retrained_clear_cross")},
        "absolute": {label: stat.contrast(mse["full"], mse[label])
                     for label in ("prior", "retrained_clear_cross", "retrained_kl_zero")},
        "withheld_combination": {label: stat.contrast(mse["full"][:, :, 1, 1], mse[label][:, :, 1, 1])
                                 for label in ("prior", "retrained_clear_cross", "retrained_kl_zero")},
        "state": {
            "state_correction": stat.contrast(
                error_square(full["state"], normed_terminal, data.initial_tasks),
                error_square(full["state_prior"], normed_terminal, data.initial_tasks),
            ),
            "only_state_query_false_shift": stat.contrast(
                error_square(response(stage_y["full"], 4), np.zeros_like(response(terminal, 4)), data.initial_tasks),
                error_square(response(stage_y["retrained_clear_cross"], 4), np.zeros_like(response(terminal, 4)), data.initial_tasks),
            ),
        },
        "direction_uncertainty": direction_diagnostics(data, terminal, full["context_projection"]),
        "physical_stage_metrics": task_stage_errors(data, truth, full["mean"]),
        "response": {}, "calibration": {}, "cost": {},
    }
    for axis, name in ((2, "gain"), (3, "factor")):
        true_delta = response(terminal, axis)
        errors = {label: error_square(response(values, axis), true_delta, data.initial_tasks)
                  for label, values in stage_y.items()}
        target = action_pair_response(true_delta)
        interactions = {label: error_square(action_pair_response(response(values, axis)), target, data.initial_tasks)
                        for label, values in stage_y.items()}
        baselines = ("prior", "retrained_clear_cross", "retrained_kl_zero")
        report["response"][name] = {
            "both_factors_perturbed": {label: stat.contrast(errors["full"][:, :, 1], errors[label][:, :, 1])
                                       for label in baselines},
            "all_factors": {label: stat.contrast(errors["full"], errors[label]) for label in baselines},
            "stable_contact_history_cut": {
                label: stat.contrast(errors["full"][:, 1], errors[label][:, 1])
                for label in ("history_cross_cut", "prefix_only", "retrained_clear_cross")
            },
            "interaction": {label: stat.contrast(interactions["full"], interactions[label]) for label in baselines},
            "reverse_query": {label: stat.contrast(errors["full"][..., 4], errors[label][..., 4]) for label in baselines},
            "truth_response_rms_by_task_mm": {
                protocol.TASK_NAMES[task]: float(np.sqrt(error_square(true_delta, np.zeros_like(true_delta), data.initial_tasks)[rows].mean()))
                for task, rows in stat.ids.items()
            },
        }
    for label, values in predictions.items():
        if label == "full" or label == "prior" or label.startswith("noise"):
            report["calibration"][label] = {
                **calibration_stats(values["mean"], values["variance"], truth, data.initial_tasks),
                "latent_variance_trace": float(values["latent_trace"].mean()),
                "prediction_by_step": {
                    str(step): calibration_stats(values["mean"][..., k, :], values["variance"][..., k, :],
                                                 truth[..., k, :], data.initial_tasks)
                    for k, step in enumerate(MOMENT_STEPS)
                },
            }

    goal = data.goal.reshape(len(stat.tasks), 2, *([1] * (terminal.ndim - 3)), 4)
    weight = np.stack([v2.cost_weights(TASKS[protocol.TASK_NAMES[i]]["factor_kind"]) for i in stat.tasks])
    weight = weight.reshape(len(stat.tasks), *([1] * (terminal.ndim - 2)), 4)
    real_cost = (np.square(terminal - goal) * weight).sum(axis=-1)
    optimal = real_cost.min(axis=-1)

    def regret(means, var=0.0):
        scores = ((np.square(means - goal) + var) * weight).sum(axis=-1)
        chosen = scores.argmin(axis=-1)
        return np.take_along_axis(real_cost, chosen[..., None], axis=-1)[..., 0] - optimal

    cost = {
        "prior": regret(stage_y["prior"]),
        "full_mean": regret(stage_y["full"]),
        "full_expected": regret(stage_y["full"], variance["full"]),
        "clear_expected": regret(stage_y["retrained_clear_cross"], variance["retrained_clear_cross"]),
        "kl_zero_expected": regret(stage_y["retrained_kl_zero"], variance["retrained_kl_zero"]),
        "pool_uniform": real_cost.mean(axis=-1) - optimal,
    }
    residual = predictions["prior"]["state_residual"][..., None, :]
    if shared_scalar is None:
        choices = [0.0, 0.125, 0.25, 0.5, 1.0]
        shared_scalar = min(choices, key=lambda a: regret(stage_y["prior"] + a * residual).mean())
    cost["shared_residual"] = regret(stage_y["prior"] + shared_scalar * residual)
    report["cost"] = {
        "shared_residual_scalar": shared_scalar,
        "pool_headroom_m2": float(cost["pool_uniform"].mean()),
        "full_expected_vs": {label: stat.contrast(cost["full_expected"], other, rmse=False)
                             for label, other in cost.items() if label != "full_expected"},
        "full_mean_vs_prior": stat.contrast(cost["full_mean"], cost["prior"], rmse=False),
    }
    return report


def evaluate(args, manifest, split):
    data = Episodes(args.dataset, split, manifest, args.device)
    archive = args.output / f"{split}-mechanisms.json"
    report = {"study_manifest_sha256": data.manifest_sha256, "split": split, "histories": len(data),
              "initial_groups": len(data.initial_tasks), "predictions_at_steps": list(MOMENT_STEPS), "seeds": {}}
    pilot = split == "pilot"
    prior_pilot = None if pilot else v1_data.json_read(args.output / "pilot-mechanisms.json")
    for seed in SEEDS:
        results = {}
        for mode in FITTED_MODES:
            print(f"{split} mechanism predictions {seed} {mode}", flush=True)
            model = checkpoint(args, seed, mode, manifest, pilot)
            results.update(forecasts(data, model, mode, args.eval_batch_size))
        scalar = None if pilot else prior_pilot["seeds"][str(seed)]["cost"]["shared_residual_scalar"]
        report["seeds"][str(seed)] = analyze(data, results, scalar)
        protocol.json_write(archive, report)
        print(f"{split} mechanism evaluation saved for seed {seed}", flush=True)


@torch.no_grad()
def decision_inference_ablations(args, manifest):
    """Isolate K^l and cross retention on the already replayed candidate pool."""
    from experiments.libero import gainhip_libero_v2_decisions as decisions

    cases = decisions.case_list(manifest, "test")
    main_report = v1_data.json_read(args.output / "test-decisions.json")
    directories = [decisions.case_directory(args.dataset, "test", *case) for case in cases]
    pools = [v1_data.load_npz(directory / "pool.npz") for directory in directories]
    roles = ("reference", "history_action", "history_observation", "action")
    inputs = {key: torch.as_tensor(np.stack([p[key] for p in pools]), device=args.device) for key in roles}
    tasks = np.array([protocol.TASK_NAMES.index(case[0]) for case in cases])
    task_tensor = torch.as_tensor(tasks, device=args.device)
    goals = np.stack([p["goal"] for p in pools])[:, None, :]
    weight = np.stack([v2.cost_weights(TASKS[case[0]]["factor_kind"]) for case in cases])[:, None, :]
    tails = [[v1_data.load_npz(directory / f"tail-{i}.npz") for i in range(decisions.CANDIDATES)]
             for directory in directories]
    cost = np.array([[tail["cost"].item() for tail in group] for group in tails])
    success = np.array([[tail["success"].item() for tail in group] for group in tails], dtype=float)
    cost -= cost.min(axis=-1, keepdims=True)
    stat = PairedStatistics(tasks[::2])
    mask = torch.as_tensor(protocol.observation_masks()[v2.BUDGETS.index(8)], device=args.device)
    rows = np.arange(len(cases))
    result = {"study_manifest_sha256": main_report["study_manifest_sha256"], "seeds": {}}
    for seed in SEEDS:
        model = checkpoint(args, seed, "full", manifest, False)
        choices = {}
        for mode in ("full", "kl_zero", "clear_cross"):
            belief = model.filter_history(
                inputs["reference"], inputs["history_action"], inputs["history_observation"],
                mask, task_tensor, mode=mode,
            )
            prediction, variance = model.query_predictions(
                inputs["reference"], belief, inputs["action"], task_tensor, joint_start=True, include_sensor=False,
            )
            prediction = model.denormalize(prediction[:, :, -1], task_tensor)[..., :4].cpu().numpy()
            variance = (variance[:, :, -1, :4] * model.observation_scale[task_tensor, None, :4].square()).cpu().numpy()
            choices[mode] = (((prediction - goals) ** 2 + variance) * weight).sum(axis=-1).argmin(axis=-1)
        np.testing.assert_array_equal(choices["full"], main_report["seeds"][str(seed)]["full_chosen_indices"])
        base = choices["full"]
        result["seeds"][str(seed)] = {
            mode: {
                "task_regret": stat.contrast(cost[rows, base].reshape(-1, 2),
                                             cost[rows, other].reshape(-1, 2), rmse=False),
                "full_success": float(success[rows, base].mean()),
                "ablated_success": float(success[rows, other].mean()),
                "choices_changed": int((base != other).sum()),
            }
            for mode, other in choices.items() if mode != "full"
        }
    protocol.json_write(args.output / "test-decision-inference-ablations.json", result)
    print("Scored same-weight inference ablations on all preselected candidate pools", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "fit", "pilot", "test", "oracle", "decision-ablations"))
    parser.add_argument("--dataset", type=Path, default=v2.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--v1", type=Path, default=v2.V1_INPUT)
    parser.add_argument("--v1-checkpoints", type=Path, default=V1_CHECKPOINTS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=96)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    args.allow_partial = False
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    manifest = v1_data.json_read(args.dataset / "manifest.json")
    if args.stage == "prepare":
        prepare_training(args, manifest)
    elif args.stage == "decision-ablations":
        decision_inference_ablations(args, manifest)
    elif args.stage == "oracle":
        observable_oracle(args, manifest, "test")
    elif args.stage == "fit":
        settings = training_protocol(args, manifest)
        train = Episodes(args.dataset, "train", manifest, args.device, training=settings)
        validation = Episodes(args.dataset, "validation", manifest, args.device, training=settings)
        print(f"Training on {len(train)} histories, validation on {len(validation)}, matched splits", flush=True)
        for seed in SEEDS:
            for mode in FITTED_MODES:
                v1_train.fit(args, train, validation, seed, mode)
    else:
        evaluate(args, manifest, args.stage)


if __name__ == "__main__":
    main()
