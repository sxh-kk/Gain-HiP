"""Train and evaluate the joint Gain-HiP filter on paired LIBERO rollouts."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.libero.gainhip_libero_model import LiberoJointFilter
from experiments.libero.gainhip_libero_protocol import OBSERVATION_BUDGETS, PILOT_IDS, TASK_NAMES, json_write
from experiments.libero.gainhip_libero_train_data import LiberoEpisodeDataset


ROOT = Path(__file__).resolve().parents[2]
TRAIN_BUDGETS = (4, 8, 16, 8, 16, 0)
MODES = ("full", "clear_cross", "kl_zero")
DRAWER = TASK_NAMES.index("open_the_middle_drawer_of_the_cabinet")


class Episodes:
    """Materialize the compact sensor and control arrays once for repeated training passes."""

    def __init__(self, dataset, device):
        collected = {key: defaultdict(list) for key in ("inputs", "targets", "meta")}
        for batch in DataLoader(dataset, batch_size=512):
            for group, fields in collected.items():
                for name, values in batch[group].items():
                    fields[name].append(values)
        self.manifest_sha256 = dataset.manifest_sha256
        self.noise_std = torch.as_tensor(dataset.observation_noise_std, device=device)
        self.inputs = {key: torch.cat(values).to(device) for key, values in collected["inputs"].items()}
        self.targets = {key: torch.cat(values).to(device) for key, values in collected["targets"].items()}
        self.meta = {
            name: torch.cat(values).numpy() if torch.is_tensor(values[0]) else np.concatenate(values)
            for name, values in collected["meta"].items()
        }
        self.inputs["task_index"] = self.inputs["task_onehot"].argmax(dim=-1)
        self.device = device

    def __len__(self):
        return len(self.inputs["initial_obs"])

    def batch(self, ids):
        return (
            {key: values[ids] for key, values in self.inputs.items()},
            {key: values[ids] for key, values in self.targets.items()},
        )


def normalization(training):
    """Use the training split to set the normalization of each measured channel."""
    truth = training.targets["query_observations"]
    task_indices = training.inputs["task_index"]
    floor = truth.new_tensor([0.025, 0.025, 0.025, 0.025, 0.025, 0.025, 0.025, 0.004, 0.004])
    location, scale = [], []
    for task in range(len(TASK_NAMES)):
        selected = truth[task_indices == task].reshape(-1, truth.shape[-1])
        if selected.numel():
            location.append(selected.mean(dim=0))
            scale.append(selected.std(dim=0, unbiased=False).clamp_min(floor))
        else:
            location.append(torch.zeros_like(floor))
            scale.append(floor)
    return torch.stack(location), torch.stack(scale)


def forecast(model, inputs, budget, mode, *, query=None):
    task = inputs["task_index"]
    budget_index = OBSERVATION_BUDGETS.index(budget)
    initial = inputs["initial_obs"]
    history = model.filter_history(
        initial, inputs["history_actions"], inputs["history_observations"],
        inputs["history_masks"][0, budget_index], task, mode=mode,
    )
    actions = inputs["query_actions"]
    if query is not None:
        actions = actions[:, query]
    mean, variance = model.query_predictions(initial, history, actions, task)
    return mean, variance, history


def query_loss(model, inputs, targets, budget, mode, *, query=None):
    task = inputs["task_index"]
    if budget == 0 or mode == "kl_zero":
        actions = inputs["query_actions"]
        if query is not None:
            actions = actions[:, query]
        mean, variance = model.query_predictions(inputs["initial_obs"], None, actions, task)
    else:
        mean, variance, _ = forecast(model, inputs, budget, mode, query=query)
    measured = targets["query_observations"][..., 1:, :]
    if query is not None:
        measured = measured[:, query]
    return trajectory_nll(model, mean, variance, measured, task)


def trajectory_nll_terms(model, mean, variance, measured, task, *, drawer_index=DRAWER):
    """Score each observation with the task-specific target and auxiliary channel weights."""
    target = model.normalize(measured, task)
    nll = F.gaussian_nll_loss(mean, target, variance, full=True, eps=1e-8, reduction="none")
    drawer = (task == drawer_index).reshape((len(task),) + (1,) * (nll.ndim - 2))
    main = torch.where(drawer, nll[..., 3], nll[..., :3].mean(dim=-1))
    active_channels = torch.where(drawer, 1, 3)
    auxiliary = (nll.sum(dim=-1) - main * active_channels) / (nll.shape[-1] - active_channels)
    return main + 0.35 * auxiliary


def trajectory_nll(model, mean, variance, measured, task):
    """Preserve the legacy six-task averaged trajectory loss."""
    return trajectory_nll_terms(model, mean, variance, measured, task).mean()


@torch.no_grad()
def validation_nll(model, data, ids, batch_size, mode):
    total = 0.0
    for indices in ids.split(batch_size):
        inputs, targets = data.batch(indices)
        total += query_loss(model, inputs, targets, 8, mode).item() * len(indices)
    return total / len(ids)


def checkpoint_path(args, seed, mode):
    return args.output / f"seed-{seed}-{mode}.pt"


def fit(args, training, validation, seed, mode):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    location, scale = normalization(training)
    model = LiberoJointFilter(location, scale, training.noise_std, hidden_size=args.hidden_size).to(training.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.15,
    )
    records = []
    best = float("inf")
    path = checkpoint_path(args, seed, mode)
    validation_ids = np.flatnonzero(~np.isin(validation.meta["initial_id"], PILOT_IDS))
    if not len(validation_ids) and args.allow_partial:
        validation_ids = np.arange(len(validation))
    if not len(validation_ids):
        raise ValueError("No validation episodes outside the physical calibration initial states")
    rows = np.linspace(0, len(validation_ids) - 1, min(1024, len(validation_ids))).round().astype(int)
    validation_ids = torch.as_tensor(validation_ids[rows], device=validation.device)
    for epoch in range(args.epochs):
        start = perf_counter()
        model.train()
        total = 0.0
        for step, indices in enumerate(torch.randperm(len(training), generator=generator).split(args.batch_size)):
            inputs, targets = training.batch(indices.to(training.device))
            budget = TRAIN_BUDGETS[(epoch + step) % len(TRAIN_BUDGETS)]
            query = torch.randint(inputs["query_actions"].shape[1], (), generator=generator).item()
            loss = query_loss(model, inputs, targets, budget, mode, query=query)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at seed {seed}, {mode}, epoch {epoch + 1}, batch {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(indices)
        schedule.step()
        model.eval()
        valid = validation_nll(model, validation, validation_ids, args.batch_size, mode)
        records.append({"epoch": epoch + 1, "training_nll": total / len(training), "validation_nll": valid})
        if valid < best:
            best = valid
            temp = path.with_suffix(".tmp")
            torch.save({
                "state_dict": model.state_dict(), "observation_location": location.cpu(),
                "observation_scale": scale.cpu(), "observation_noise_std": training.noise_std.cpu(),
                "hidden_size": args.hidden_size, "manifest_sha256": training.manifest_sha256,
                "seed": seed, "mode": mode, "epoch": epoch + 1, "validation_nll": valid,
                "partial_training": args.allow_partial,
            }, temp)
            temp.replace(path)
        print(
            f"seed {seed} {mode} epoch {epoch + 1}/{args.epochs}, NLL {total / len(training):.4f} train, "
            f"{valid:.4f} validation, {perf_counter() - start:.1f}s", flush=True,
        )
        json_write(path.with_suffix(".learning.json"), records)
    if not path.is_file() or not np.isfinite(best):
        raise FloatingPointError(f"No finite validation checkpoint for seed {seed}, mode {mode}")


@torch.no_grad()
def predict_dataset(model, data, budget, mode, batch_size):
    means, variances, contexts, context_variance, cross_norms, states = [], [], [], [], [], []
    for indices in torch.arange(len(data), device=data.device).split(batch_size):
        inputs = {name: values[indices] for name, values in data.inputs.items()}
        task = inputs["task_index"]
        mean, variance, history = forecast(model, inputs, budget, mode)
        means.append(model.denormalize(mean, task).cpu().numpy())
        scale = model.observation_scale[task, None, None, :]
        variances.append((variance * scale.square()).cpu().numpy())
        contexts.append(history.mean[:, -2:].cpu().numpy())
        context_variance.append(history.covariance[:, -2:, -2:].diagonal(dim1=-2, dim2=-1).cpu().numpy())
        cross_norms.append(torch.linalg.matrix_norm(history.covariance[:, :-2, -2:]).cpu().numpy())
        states.append(model.denormalize(history.mean[:, :model.observation_size], task).cpu().numpy())
    return {key: np.concatenate(values) for key, values in (
        ("mean", means), ("variance", variances), ("context", contexts), ("context_variance", context_variance),
        ("cross_norm", cross_norms), ("history_state", states),
    )}


def load_model(path, data, *, allow_partial):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"The checkpoint was fitted against a different dataset: {path}")
    if saved.get("partial_training") and not allow_partial:
        raise ValueError(f"The checkpoint was fitted with a partial dataset: {path}")
    model = LiberoJointFilter(
        saved["observation_location"], saved["observation_scale"], saved["observation_noise_std"],
        hidden_size=saved["hidden_size"],
    ).to(data.device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def compare_endpoints(full, baseline, meta, *, seed):
    from experiments.libero.gainhip_libero_train_metrics import paired_endpoint_rmse

    standard = ~meta["state_perturbed"]
    held_out = standard & meta["held_out"]
    pair = (full, baseline, meta)
    return {
        "overall": paired_endpoint_rmse(*pair, mask=standard, seed=seed),
        "held_out_physics": paired_endpoint_rmse(*pair, mask=held_out, seed=seed) if held_out.any() else None,
    }


@torch.no_grad()
def audit_gain(model, data, limit=768):
    ids = np.linspace(0, len(data) - 1, min(limit, len(data))).round().astype(int)
    rows = torch.as_tensor(ids, device=data.device)
    task = data.inputs["task_index"][rows]
    mask = data.inputs["history_masks"][0, OBSERVATION_BUDGETS.index(8)]
    result = model.filter_history(
        data.inputs["initial_obs"][rows], data.inputs["history_actions"][rows],
        data.inputs["history_observations"][rows], mask, task, diagnostics=True,
    )
    trace = result.trace
    observed = mask[1:]
    previous = F.pad(trace.posterior_mean[:, :-1, -2:], (0, 0, 1, 0))
    change = (trace.posterior_mean[..., -2:] - previous)[:, observed]
    gain = trace.dynamics_gain[:, observed]
    innovation = trace.innovation[:, observed]
    expected_change = (gain @ innovation.unsqueeze(-1)).squeeze(-1)
    prior = trace.prior_covariance[:, observed, -2:, -2:]
    posterior = trace.posterior_covariance[:, observed, -2:, -2:]
    noise = torch.diag_embed(model.measurement_variance(task))[:, None]
    innovation_covariance = trace.prior_covariance[:, observed, :model.observation_size, :model.observation_size] + noise
    reduction = gain @ innovation_covariance @ gain.mT
    information = (prior - posterior).diagonal(dim1=-2, dim2=-1).sum(-1)
    gain_norm = torch.linalg.matrix_norm(gain).mean(dim=-1).cpu().numpy()
    phase = data.meta["anchor_id"][ids]
    return {
        "audited_histories": len(ids),
        "feedback_budget": 8,
        "maximum_mean_update_residual": (change - expected_change).abs().max().item(),
        "maximum_covariance_update_residual": (posterior - (prior - reduction)).abs().max().item(),
        "mean_latent_trace_reduction_per_observation": information.mean().item(),
        "mean_gain_norm_by_anchor": {
            name: float(gain_norm[phase == i].mean()) if (phase == i).any() else None
            for i, name in enumerate(("before_contact", "engaged"))
        },
    }


def evaluate(args, data, split, seed, fit_mode):
    from experiments.libero.gainhip_libero_train_metrics import endpoint_squared_errors, summarize_predictions

    path = checkpoint_path(args, seed, fit_mode)
    model, saved = load_model(path, data, allow_partial=args.allow_partial)
    diagnostics, errors = {}, {}
    targets = {name: values.cpu().numpy() for name, values in data.targets.items()}
    modes = MODES if fit_mode == "full" else (fit_mode,)
    for budget in OBSERVATION_BUDGETS:
        for mode in modes[:1] if budget == 0 else modes:
            preds = predict_dataset(model, data, budget, mode, args.eval_batch_size)
            label = f"{mode}_{budget}"
            statistics = summarize_predictions(
                preds["mean"], preds["variance"], targets["query_truth"], targets["query_observations"], data.meta,
            )
            statistics["posterior_context"] = {
                "mean_l2": float(np.linalg.norm(preds["context"], axis=-1).mean()),
                "mean_marginal_variance": float(preds["context_variance"].mean()),
                "mean_cross_covariance_frobenius": float(preds["cross_norm"].mean()),
            }
            residual = 1000 * (preds["history_state"] - targets["history_truth"][:, -1])
            is_drawer = data.meta["task_id"] == DRAWER
            squared = np.where(is_drawer, residual[:, 3] ** 2, np.sum(residual[:, :3] ** 2, axis=-1))
            statistics["history_target_endpoint_rmse_mm"] = float(np.sqrt(squared.mean()))
            diagnostics[label] = statistics
            errors[label] = endpoint_squared_errors(preds["mean"], targets["query_truth"], data.meta)
            print(f"evaluated seed {seed} {fit_mode}: {split} {label}", flush=True)
    comparisons = {}
    if fit_mode == "full":
        for budget in OBSERVATION_BUDGETS[1:]:
            for label in (f"clear_cross_{budget}", f"kl_zero_{budget}", "full_0"):
                comparisons[f"full_{budget}_vs_{label}"] = compare_endpoints(
                    errors[f"full_{budget}"], errors[label], data.meta, seed=seed,
                )
    report = {
        "manifest_sha256": data.manifest_sha256, "checkpoint": path.name, "checkpoint_epoch": saved["epoch"],
        "checkpoint_validation_nll": saved["validation_nll"], "split": split,
        "predictions": diagnostics, "comparisons": comparisons,
    }
    if fit_mode == "full":
        report["gain_audit"] = audit_gain(model, data)
    json_write(args.output / f"seed-{seed}-{fit_mode}-{split}.json", report)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "evaluate", "all"), default="all")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "libero_gainhip_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "joint_kalman" / "libero_v1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=(137, 263))
    parser.add_argument("--fit-modes", nargs="+", choices=MODES, default=("full",))
    parser.add_argument("--eval-splits", nargs="+", choices=("validation", "test", "openwam"), default=("test",))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    parser.add_argument("--allow-partial", action="store_true", help="Allow a partial dataset for an isolated smoke test")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.hidden_size) < 1 or args.learning_rate <= 0:
        parser.error("Epochs, batch sizes, hidden size and learning rate must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")

    def load(split):
        dataset = LiberoEpisodeDataset(
            args.dataset, split, include_state_perturbed=split == "test", allow_partial=args.allow_partial,
        )
        bank = Episodes(dataset, device)
        print(f"loaded {split}: {len(bank)} history episodes", flush=True)
        return bank

    if args.stage in ("fit", "all"):
        training, validation = load("train"), load("validation")
        for seed in args.seeds:
            for mode in args.fit_modes:
                fit(args, training, validation, seed, mode)
        del training, validation
    if args.stage in ("evaluate", "all"):
        for split in args.eval_splits:
            data = load(split)
            for seed in args.seeds:
                fitted = {mode: evaluate(args, data, split, seed, mode) for mode in args.fit_modes}
                if "full" in fitted and len(fitted) > 1:
                    comparisons = {}
                    for mode in args.fit_modes:
                        if mode != "full":
                            comparisons[mode] = compare_endpoints(
                                fitted["full"]["full_8"], fitted[mode][f"{mode}_8"], data.meta, seed=seed,
                            )
                    json_write(args.output / f"seed-{seed}-retrained-comparisons-{split}.json", comparisons)


if __name__ == "__main__":
    main()
