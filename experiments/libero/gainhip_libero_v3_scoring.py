"""Fit and evaluate continuation-cost scorers with frozen Gain-HiP beliefs."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v2_decisions as decisions
from experiments.libero import gainhip_libero_v2_experiment as v2_exp
from experiments.libero import gainhip_libero_v3_decisions as v3
from experiments.libero import gainhip_libero_v3_scoring_data as scoring_data
from experiments.libero.gainhip_libero_scene import TASKS
from experiments.libero.gainhip_libero_v3_push_calibration import TASK as PUSH_TASK


ARMS = ("full", "state_only")
HIDDEN_WIDTH = 64
FIT_EPOCHS = 80
BATCH_POOLS = 16
LEARNING_RATE = 0.001


@dataclass
class Pools:
    tasks: torch.Tensor
    goal: torch.Tensor
    reference: torch.Tensor
    history_action: torch.Tensor
    history_observation: torch.Tensor
    actions: torch.Tensor
    stage_cost: torch.Tensor
    terminal_cost: np.ndarray
    success: np.ndarray
    steps: np.ndarray


def pool_locations(args, manifest, split):
    if split == "dev":
        source = v1.json_read(args.development / "manifest.json")
        seeds_by_task = source["splits"]["dev"]
    else:
        seeds_by_task = manifest["splits"][split]
    for task, seeds in seeds_by_task.items():
        for seed in seeds:
            for gain, factor in manifest["physics_cells"]:
                dataset = args.dataset
                if split == "dev":
                    dataset = args.development
                    if task == PUSH_TASK and factor == 1:
                        friction = manifest["factors"][PUSH_TASK]
                        dataset = dataset / "push-calibration" / f"friction-{friction:.3f}"
                yield task, dataset, decisions.case_directory(dataset, split, task, seed, gain, factor)


def load_pools(args, manifest, split):
    rows, tasks, stage, terminal, successes, times = [], [], [], [], [], []
    digests = {}
    for task, dataset, path in pool_locations(args, manifest, split):
        if dataset not in digests:
            digests[dataset] = protocol.file_digest(dataset / "manifest.json")
        pool = v1.load_npz(path / "pool.npz")
        if pool["manifest"].item() != digests[dataset]:
            raise ValueError(f"Nonmatching candidate pool: {path}")
        if pool["action"].shape != (manifest["candidates_per_pool"], protocol.QUERY_STEPS, 7):
            raise ValueError(f"Unexpected action shape: {path}")
        tails = [v1.load_npz(path / f"tail-{index}.npz") for index in range(len(pool["action"]))]
        endpoint = np.stack([
            np.stack([tail["trace"][min(h, len(tail["trace"]) - 1)] for h in manifest["scoring_horizons"]])
            for tail in tails
        ])
        kind = TASKS[task]["factor_kind"]
        stage.append(v2.stage_cost(endpoint, pool["goal"], kind) / decisions.TASK_COST_SCALE_M2)
        rows.append(pool)
        tasks.append(protocol.TASK_NAMES.index(task))
        terminal.append([float(tail["cost"].item()) for tail in tails])
        successes.append([bool(tail["success"].item()) for tail in tails])
        times.append([int(tail["steps"].item()) for tail in tails])
    fields = {key: torch.as_tensor(np.stack([row[key] for row in rows]), dtype=torch.float32)
              for key in ("goal", "reference", "history_action", "history_observation")}
    return Pools(torch.as_tensor(tasks), **fields,
                 actions=torch.as_tensor(np.stack([row["action"] for row in rows]), dtype=torch.float32),
                 stage_cost=torch.as_tensor(np.stack(stage), dtype=torch.float32),
                 terminal_cost=np.asarray(terminal), success=np.asarray(successes), steps=np.asarray(times))


def make_scorer(input_size, output_size):
    return nn.Sequential(nn.Linear(input_size, HIDDEN_WIDTH), nn.SiLU(), nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH),
                         nn.SiLU(), nn.Linear(HIDDEN_WIDTH, output_size))


def belief_features(state, context, state_size):
    state_mean = state.mean[:, :state_size]
    state_var = state.covariance.diagonal(dim1=-2, dim2=-1)[:, :state_size]
    context_mean = context.mean[:, state_size:]
    context_cov = context.covariance[:, state_size:, state_size:]
    context_var = context_cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-10)
    correlation = context_cov[:, 0, 1] / (context_var[:, 0] * context_var[:, 1]).sqrt()
    return torch.cat((state_mean, state_var.clamp_min(1e-10).log(), context_mean, context_var.log(),
                      correlation[:, None]), dim=-1)


@torch.no_grad()
def features(model, pools, manifest, *, include_legacy=False):
    mask = torch.zeros(pools.history_observation.shape[1], dtype=torch.bool)
    mask[manifest["feedback_steps"]] = True
    history = (pools.reference, pools.history_action, pools.history_observation)
    posterior = model.filter_history(*history, mask, pools.tasks)
    prior = model.filter_history(*history, torch.zeros_like(mask), pools.tasks)
    no_dynamics_update = model.filter_history(*history, mask, pools.tasks, mode="kl_zero")
    candidates = pools.actions[:, :, :manifest["prefix_steps"]].flatten(start_dim=2)
    shared = torch.cat((F.one_hot(pools.tasks, num_classes=len(protocol.TASK_NAMES)).float(), pools.goal), dim=-1)
    beliefs = {
        "full": (posterior, posterior),
        "state_only": (posterior, prior),
        "kl_zero": (no_dynamics_update, prior),
    }
    features_by_arm = {}
    for name, (state, context) in beliefs.items():
        pool_inputs = torch.cat((shared, belief_features(state, context, model.state_size)), dim=-1)
        features_by_arm[name] = torch.cat((pool_inputs[:, None].expand(-1, candidates.shape[1], -1), candidates), dim=-1)
    if not all(torch.isfinite(value).all() for value in features_by_arm.values()):
        raise FloatingPointError("Non-finite features from a saved Gain-HiP filter")
    if include_legacy:
        mean, variance = model.query_predictions(pools.reference, posterior, pools.actions, pools.tasks,
                                                joint_start=True, include_sensor=False)
        mean = model.denormalize(mean[:, :, -1], pools.tasks)[..., :4]
        scale = model.observation_scale[pools.tasks, None, :4]
        variance = variance[:, :, -1, :4] * scale.square()
        weights = np.stack([v2.cost_weights(TASKS[protocol.TASK_NAMES[i]]["factor_kind"]) for i in pools.tasks.tolist()])
        features_by_arm["v2_open_32"] = (((mean - pools.goal[:, None]).square() + variance)
                                         * torch.as_tensor(weights[:, None], dtype=mean.dtype)).sum(dim=-1)
    return features_by_arm


def normalization(train_x, train):
    x = train_x.flatten(0, 1)
    y_mean = torch.zeros((len(protocol.TASK_NAMES), train.stage_cost.shape[-1]))
    y_scale = torch.ones_like(y_mean)
    for task in train.tasks.unique():
        y = train.stage_cost[train.tasks == task].flatten(0, 1)
        y_mean[task] = y.mean(dim=0)
        y_scale[task] = y.std(dim=0, unbiased=False).clamp_min(1e-4)
    return {"x_mean": x.mean(dim=0), "x_scale": x.std(dim=0, unbiased=False).clamp_min(1e-4),
            "y_mean": y_mean, "y_scale": y_scale}


def fit_head(train_x, train, dev_x, dev, seed, *, epochs=FIT_EPOCHS):
    norm = normalization(train_x, train)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = make_scorer(train_x.shape[-1], train.stage_cost.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    train_input, dev_input = [(x - norm["x_mean"]) / norm["x_scale"] for x in (train_x, dev_x)]
    train_target, dev_target = [
        (pool.stage_cost - norm["y_mean"][pool.tasks, None]) / norm["y_scale"][pool.tasks, None]
        for pool in (train, dev)
    ]
    best = {"validation_mse": float("inf")}
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train.tasks), generator=shuffle).split(BATCH_POOLS):
            loss = F.mse_loss(model(train_input[ids]), train_target[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss for seed {seed}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = F.mse_loss(model(dev_input), dev_target).item()
        if validation < best["validation_mse"]:
            best = {"validation_mse": validation, "epoch": epoch,
                    "state_dict": {name: value.detach().clone() for name, value in model.state_dict().items()}}
    if "state_dict" not in best:
        raise FloatingPointError(f"No finite validation epoch for seed {seed}")
    return {**norm, **best}


@torch.no_grad()
def predict(saved, x, tasks):
    model = make_scorer(x.shape[-1], saved["y_mean"].shape[-1])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    mean = (model((x - saved["x_mean"]) / saved["x_scale"]) * saved["y_scale"][tasks, None]
            + saved["y_mean"][tasks, None])
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Non-finite evaluation scores")
    return mean.numpy()


def scorer_path(args, seed, arm):
    return args.output / "scorers" / f"seed-{seed}-{arm}.pt"


def completed_split(args, manifest, split):
    digest = protocol.file_digest(args.dataset / "manifest.json")
    report = v1.json_read(args.output / f"{split}-replay-summary.json")
    target = (sum(map(len, manifest["splits"][split].values())) * len(manifest["physics_cells"])
              * manifest["candidates_per_pool"])
    if report["manifest_sha256"] != digest or report["candidate_rollouts"] != target:
        raise ValueError(f"{split} collection does not match the frozen dataset")


def load_filter(args, seed):
    source = v1.json_read(args.v2 / "manifest.json")
    options = SimpleNamespace(dataset=args.v2, output=args.v2_checkpoints, device=torch.device("cpu"))
    return v2_exp.checkpoint(options, seed, "full", source, pilot=False).eval().requires_grad_(False)


def filter_digests(args):
    return {str(seed): protocol.file_digest(args.v2_checkpoints / f"seed-{seed}-full.pt")
            for seed in v2_exp.SEEDS}


def fit(args, manifest, digest):
    completed_split(args, manifest, "train")
    train = load_pools(args, manifest, "train")
    dev = load_pools(args, manifest, "dev")
    fit_report = {"manifest_sha256": digest, "model": "multi-horizon geometric cost MLP",
                  "train_pools": len(train.tasks), "dev_pools": len(dev.tasks),
                  "hidden_width": HIDDEN_WIDTH, "fit_epochs": FIT_EPOCHS, "batch_pools": BATCH_POOLS,
                  "learning_rate": LEARNING_RATE, "filter_checkpoints_sha256": filter_digests(args),
                  "seeds": {}}
    for seed in v2_exp.SEEDS:
        model = load_filter(args, seed)
        train_features, dev_features = [features(model, pools, manifest) for pools in (train, dev)]
        fit_report["seeds"][str(seed)] = {}
        for arm in ARMS:
            saved = fit_head(train_features[arm], train, dev_features[arm], dev, seed)
            path = scorer_path(args, seed, arm)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            torch.save({**saved, "manifest_sha256": digest, "seed": seed, "arm": arm}, temporary)
            temporary.replace(path)
            info = {key: saved[key] for key in ("epoch", "validation_mse")}
            fit_report["seeds"][str(seed)][arm] = {**info, "sha256": protocol.file_digest(path)}
            print(f"Fit seed {seed} {arm}: {info}", flush=True)
    protocol.json_write(args.output / "scorer-fit-summary.json", fit_report)


def scores_at_task_horizon(predictions, indices):
    return predictions[np.arange(len(predictions))[:, None], np.arange(predictions.shape[1])[None], indices[:, None]]


def evaluate(args, manifest, digest):
    completed_split(args, manifest, "test")
    fit_report = v1.json_read(args.output / "scorer-fit-summary.json")
    if fit_report["manifest_sha256"] != digest or fit_report["filter_checkpoints_sha256"] != filter_digests(args):
        raise ValueError("Scorers were fitted for a different protocol or filter")
    pools = load_pools(args, manifest, "test")
    horizons = manifest["scoring_horizons"]
    indices = np.array([horizons.index(manifest["selected_horizon_by_task"][protocol.TASK_NAMES[i]])
                        for i in pools.tasks.tolist()])
    cells = len(manifest["physics_cells"])
    stats = v2_exp.PairedStatistics(pools.tasks.numpy()[::cells])
    rows = np.arange(len(pools.tasks))
    actual_regret = pools.terminal_cost - pools.terminal_cost.min(axis=1, keepdims=True)
    any_success = pools.success.any(axis=1)
    mixed = any_success & ~pools.success.all(axis=1)
    report = {
        "manifest_sha256": digest, "original_initial_states": len(rows) // cells, "candidate_pools": len(rows),
        "candidate_rollouts": int(pools.success.size),
        "mixed_success_pools": int(mixed.sum()), "uniform_success": float(pools.success.mean()),
        "oracle_success": float(any_success.mean()), "uniform_regret": float(actual_regret.mean()),
        "selected_horizons": manifest["selected_horizon_by_task"], "seeds": {},
    }

    def compare(value, baseline):
        return stats.contrast(value.reshape(-1, cells), baseline.reshape(-1, cells), rmse=False)

    for seed in v2_exp.SEEDS:
        data = features(load_filter(args, seed), pools, manifest, include_legacy=True)
        saved = {}
        for arm in ARMS:
            path = scorer_path(args, seed, arm)
            if protocol.file_digest(path) != fit_report["seeds"][str(seed)][arm]["sha256"]:
                raise ValueError(f"Scorer differs from the recorded fit: {path}")
            item = torch.load(path, map_location="cpu", weights_only=True)
            if (item["manifest_sha256"], item["seed"], item["arm"]) != (digest, seed, arm):
                raise ValueError(f"Unexpected checkpoint provenance in {path}")
            saved[arm] = item
        full = predict(saved["full"], data["full"], pools.tasks)
        state_only = predict(saved["state_only"], data["state_only"], pools.tasks)
        prior_inference = predict(saved["full"], data["state_only"], pools.tasks)
        kl_zero = predict(saved["state_only"], data["kl_zero"], pools.tasks)
        scores = {
            "full_selected_horizon": scores_at_task_horizon(full, indices),
            "full_replan_32": full[..., horizons.index(32)],
            "matched_state_only": scores_at_task_horizon(state_only, indices),
            "same_weight_prior_context": scores_at_task_horizon(prior_inference, indices),
            "kl_zero": scores_at_task_horizon(kl_zero, indices),
            "v2_open_32": data["v2_open_32"].numpy(),
            "true_selected_horizon": scores_at_task_horizon(pools.stage_cost.numpy(), indices),
            "true_task_cost": pools.terminal_cost,
        }
        choices = {arm: score.argmin(axis=1) for arm, score in scores.items()}
        choices["fastwam_first"] = np.zeros(len(rows), dtype=int)
        methods = {arm: (actual_regret[rows, pick], pools.success[rows, pick].astype(float), pools.steps[rows, pick])
                   for arm, pick in choices.items()}
        regret, success, _ = methods["full_selected_horizon"]
        result = {}
        for arm, (other_regret, other_success, other_steps) in methods.items():
            successful_steps = other_steps[other_success.astype(bool)]
            result[arm] = {
                "full_vs_arm_regret": compare(regret, other_regret),
                "full_vs_arm_success": compare(-success, -other_success),
                "success": float(other_success.mean()),
                "mixed_pool_success": float(other_success[mixed].mean()) if mixed.any() else None,
                "median_success_steps": float(np.median(successful_steps)) if len(successful_steps) else None,
                "selections": choices[arm].tolist(),
            }
        report["seeds"][str(seed)] = result
    path = args.output / "scorer-test-summary.json"
    protocol.json_write(path, report)
    print(json.dumps({key: value for key, value in report.items() if key != "seeds"}), flush=True)
    print(f"Independent scoring evaluation written to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "test"), required=True)
    parser.add_argument("--dataset", type=Path, default=scoring_data.SCORING_DATASET)
    parser.add_argument("--development", type=Path, default=v3.DATASET)
    parser.add_argument("--output", type=Path, default=v3.OUTPUT)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--v2-checkpoints", type=Path, default=v2_exp.OUTPUT)
    args = parser.parse_args()
    path = args.dataset / "manifest.json"
    manifest = v1.json_read(path)
    digest = protocol.file_digest(path)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    (fit if args.stage == "fit" else evaluate)(args, manifest, digest)


if __name__ == "__main__":
    main()
