"""Train Gain-HiP jointly on complete LIBERO trajectories and fixed-start queries."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from math import isfinite, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.libero.gainhip_libero_joint_data import ACTION_PHASES, JointData, collate_episodes
from experiments.libero.gainhip_libero_model import LiberoJointFilter
from experiments.libero.gainhip_libero_protocol import HISTORY_STEPS, json_write, noise_scales
from experiments.libero.gainhip_libero_scene import LiberoScene
from experiments.libero.gainhip_libero_train import MODES, trajectory_nll_terms
from experiments.libero.gainhip_libero_train_metrics import paired_query_nll_gains


DRAWER_TASK = "open_the_middle_drawer_of_the_cabinet"
OBSERVATION_SCALE_FLOOR = (0.025,) * 7 + (0.004,) * 2
SELECTION_METRIC = "validation_matched_query_nll"


def training_normalization(episodes, task_count):
    """Estimate per-task statistics using only training episodes, without padding."""
    counts = np.zeros(task_count, dtype=np.int64)
    sums = np.zeros((task_count, LiberoJointFilter.observation_size), dtype=np.float64)
    squares = np.zeros_like(sums)
    for sample in episodes:
        task = sample["task"]
        observations = np.asarray(sample["observations"], dtype=np.float64)
        counts[task] += len(observations)
        sums[task] += observations.sum(axis=0)
        squares[task] += np.square(observations).sum(axis=0)
    if not counts.all():
        raise ValueError("Each trained task needs at least one training episode")
    location = sums / counts[:, None]
    variance = squares / counts[:, None] - np.square(location)
    scale = np.sqrt(np.maximum(variance, np.square(OBSERVATION_SCALE_FLOOR)))
    return torch.tensor(location, dtype=torch.float32), torch.tensor(scale, dtype=torch.float32)


def episode_prediction(model, batch, *, filter_mode="full"):
    """Return pre-update predictions and their targets at valid control steps."""
    observations, valid = batch["observations"], batch["valid"]
    task = batch["task"]
    mask = torch.cat((torch.zeros_like(valid[:, :1]), valid), dim=1)
    history = model.filter_history(observations[:, 0], batch["actions"], observations, mask, task, mode=filter_mode)
    return (
        history.predicted_mean[valid],
        history.predicted_variance[valid],
        observations[:, 1:][valid],
        task[:, None].expand_as(valid)[valid],
    )


def query_prediction(model, batch, budget=HISTORY_STEPS, *, swapped=False, filter_mode="full"):
    """Infer from a probe, then predict both queries from their shared anchor."""
    posterior = None
    task = batch["task"]
    if budget:
        prefix = "swapped_history" if swapped else "history"
        actions = batch[f"{prefix}_actions"][:, :budget]
        observations = batch[f"{prefix}_observations"][:, :budget + 1]
        mask = torch.ones(budget + 1, dtype=torch.bool, device=task.device)
        posterior = model.filter_history(observations[:, 0], actions, observations, mask, task, mode=filter_mode)
    query_observations = batch["query_observations"]
    mean, variance = model.query_predictions(query_observations[:, 0, 0], posterior, batch["query_actions"], task)
    return mean, variance, query_observations[:, :, 1:], task


def on_device(batch, device):
    return {name: torch.as_tensor(value, device=device) for name, value in batch.items() if name != "family"}


def repeating_batches(loader):
    """Resample the smaller stream rather than dropping batches from the larger one."""
    while True:
        yield from loader


def train_epoch(model, episodes, pairs, optimizer, args, drawer_index, *, epoch, epochs, steps, filter_mode="full"):
    model.train()
    episode_batches, pair_batches = repeating_batches(episodes), repeating_batches(pairs)
    totals = Counter()
    for step in range(1, steps + 1):
        episode = on_device(next(episode_batches), args.device)
        pair = on_device(next(pair_batches), args.device)
        optimizer.zero_grad(set_to_none=True)
        step_prediction = episode_prediction(model, episode, filter_mode=filter_mode)
        probe_prediction = query_prediction(model, pair, filter_mode=filter_mode)
        step_loss = trajectory_nll_terms(model, *step_prediction, drawer_index=drawer_index).mean()
        query_loss = trajectory_nll_terms(model, *probe_prediction, drawer_index=drawer_index).mean()
        loss = step_loss + args.query_weight * query_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite joint loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        totals.update(step_nll=step_loss.item(), query_nll=query_loss.item(), joint_nll=loss.item())
        if step == 1 or step == steps or step % 50 == 0:
            print(
                f"epoch {epoch}/{epochs} update {step}/{steps} "
                f"step NLL {totals['step_nll'] / step:.4f} "
                f"query NLL {totals['query_nll'] / step:.4f} "
                f"joint NLL {totals['joint_nll'] / step:.4f}", flush=True,
            )
    return {key: value / steps for key, value in totals.items()}


def prediction_scores(model, mean, variance, measured, task, drawer_index):
    nll = trajectory_nll_terms(model, mean, variance, measured, task, drawer_index=drawer_index)
    drawer = (task == drawer_index).reshape((len(task),) + (1,) * (mean.ndim - 2))
    error = model.denormalize(mean, task) - measured
    squared = torch.where(drawer, error[..., 3].square(), error[..., :3].square().sum(dim=-1))
    inside = (model.normalize(measured, task) - mean).abs() <= 1.96 * variance.clamp_min(1e-8).sqrt()
    coverage = torch.where(drawer, inside[..., 3].float(), inside[..., :3].float().mean(dim=-1))
    return nll, squared, coverage


def accumulate_scores(totals, nll, squared, coverage):
    totals.update(
        predictions=nll.numel(), nll=nll.sum().item(),
        squared_error=squared.sum().item(), coverage=coverage.sum().item(),
    )
    if squared.ndim == 3:
        endpoint = squared[..., -1]
        totals.update(endpoints=endpoint.numel(), endpoint_squared_error=endpoint.sum().item())


def summarize_scores(scores):
    count = scores["predictions"]
    metrics = {
        "predictions": count,
        "nll": scores["nll"] / count,
        "target_rmse_mm": 1000 * sqrt(scores["squared_error"] / count),
        "target_coverage_95": scores["coverage"] / count,
    }
    if scores["endpoints"]:
        metrics["target_endpoint_rmse_mm"] = 1000 * sqrt(scores["endpoint_squared_error"] / scores["endpoints"])
    return metrics


@torch.no_grad()
def evaluate(model, episodes, pairs, args, drawer_index, *, task_names=None, filter_mode="full"):
    model.eval()
    compare_feedback = task_names is not None
    single_step, phases = Counter(), defaultdict(Counter)
    for batch in islice(episodes, args.eval_batches):
        batch = on_device(batch, args.device)
        scores = prediction_scores(model, *episode_prediction(model, batch, filter_mode=filter_mode), drawer_index)
        accumulate_scores(single_step, *scores)
        if compare_feedback:
            active_phase = batch["action_phase"][batch["valid"]]
            for phase in active_phase.unique().tolist():
                mask = active_phase == phase
                accumulate_scores(phases[ACTION_PHASES[phase]], *(value[mask] for value in scores))
    protocols = {"matched": (HISTORY_STEPS, False)}
    if compare_feedback:
        protocols.update(prior=(0, False), feedback_4=(4, False), feedback_8=(8, False), swapped=(HISTORY_STEPS, True))
    query = {name: Counter() for name in protocols}
    families = defaultdict(lambda: defaultdict(Counter))
    for raw_batch in islice(pairs, args.eval_batches):
        family_indices = defaultdict(list)
        if compare_feedback:
            for index, family in enumerate(zip(raw_batch["task"].tolist(), raw_batch["family"])):
                family_indices[family].append(index)
        batch = on_device(raw_batch, args.device)
        for name, (budget, swapped) in protocols.items():
            prediction = query_prediction(model, batch, budget, swapped=swapped, filter_mode=filter_mode)
            scores = prediction_scores(model, *prediction, drawer_index)
            accumulate_scores(query[name], *scores)
            for family, indices in family_indices.items():
                accumulate_scores(families[family][name], *(value[indices] for value in scores))
    report = {"step": summarize_scores(single_step), "query": {name: summarize_scores(v) for name, v in query.items()}}
    if compare_feedback:
        report["step_by_phase"] = {name: summarize_scores(v) for name, v in phases.items()}
        report["query_by_family"] = {}
        for (task, family), results in families.items():
            task_families = report["query_by_family"].setdefault(task_names[task], {})
            task_families[family] = {name: summarize_scores(v) for name, v in results.items()}
        gains_by_family, paired_gains = paired_query_nll_gains(
            report["query_by_family"], complete=args.eval_batches is None,
        )
        report.update(query_gains_by_family=gains_by_family, paired_query_gains=paired_gains)
    return report


def loaders(data, split, args):
    episodes, pairs = data.episodes(split), data.pairs(split)
    if not len(episodes) or not len(pairs):
        raise ValueError(f"The {split} split needs both expert trajectories and matched query data")
    shuffle = split == "train"
    options = {"shuffle": shuffle, "num_workers": args.loader_workers}
    return (
        DataLoader(episodes, batch_size=args.episode_batch_size, collate_fn=collate_episodes, **options),
        DataLoader(pairs, batch_size=args.pair_batch_size, **options),
    )


def save_checkpoint(path, model, args, noise_std, split_spec, epoch, score, *, optimizer_updates, filter_mode="full"):
    saved = {
        "state_dict": model.state_dict(),
        "observation_location": model.observation_location.cpu(),
        "observation_scale": model.observation_scale.cpu(),
        "observation_noise_std": noise_std,
        "hidden_size": args.hidden_size,
        "query_weight": args.query_weight,
        "filter_mode": filter_mode,
        "epoch": epoch,
        "optimizer_updates": optimizer_updates,
        SELECTION_METRIC: score,
        "manifest_sha256": split_spec["manifest_sha256"],
        "task_names": split_spec["task_names"],
        "splits": split_spec,
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(saved, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fit(args, data, split_spec, drawer_index, checkpoint):
    filter_mode = args.filter_mode or "full"
    train = loaders(data, "train", args)
    validate = loaders(data, "validation", args)
    steps_per_epoch = args.steps_per_epoch or max(len(train[0]), len(train[1]))
    total_updates = args.epochs * steps_per_epoch
    if args.max_updates is not None:
        total_updates = min(total_updates, args.max_updates)
    epochs = (total_updates + steps_per_epoch - 1) // steps_per_epoch
    save_epochs = set(args.save_epoch or ())
    if save_epochs and max(save_epochs) > epochs:
        raise ValueError(f"Cannot save epoch {max(save_epochs)} with an update budget ending at epoch {epochs}")
    print(
        f"Training {len(data.task_names)} tasks on {args.device}: "
        f"{len(train[0].dataset)} complete episodes and {len(train[1].dataset)} matched probe samples; "
        f"{total_updates} optimizer updates over {epochs} epochs; "
        f"filter mode {filter_mode}; "
        "computing training-only observation normalization", flush=True,
    )
    location, scale = training_normalization(data.episodes("train"), len(data.task_names))
    noise = torch.from_numpy(noise_scales(LiberoScene.observation_names))
    model = LiberoJointFilter(location, scale, noise, hidden_size=args.hidden_size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    history, best = [], float("inf")
    optimizer_updates = 0
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        steps = min(steps_per_epoch, total_updates - optimizer_updates)
        training = train_epoch(model, *train, optimizer, args, drawer_index, epoch=epoch, epochs=epochs, steps=steps,
                               filter_mode=filter_mode)
        optimizer_updates += steps
        validation = evaluate(model, *validate, args, drawer_index, filter_mode=filter_mode)
        score = validation["query"]["matched"]["nll"]
        if not isfinite(score) or not isfinite(validation["step"]["nll"]):
            raise FloatingPointError("Non-finite validation loss")
        history.append({"epoch": epoch, "optimizer_updates": optimizer_updates, "filter_mode": filter_mode,
                        "train": training, "validation": validation, SELECTION_METRIC: score})
        if score < best:
            best = score
            save_checkpoint(checkpoint, model, args, noise, split_spec, epoch, score,
                            optimizer_updates=optimizer_updates, filter_mode=filter_mode)
        if epoch in save_epochs:
            snapshot = checkpoint.with_name(f"epoch-{epoch}.pt")
            save_checkpoint(snapshot, model, args, noise, split_spec, epoch, score,
                            optimizer_updates=optimizer_updates, filter_mode=filter_mode)
            print(f"Saved epoch {epoch} checkpoint to {snapshot}", flush=True)
        json_write(args.output / "learning.json", history)
        print(
            f"epoch {epoch}/{epochs} step {training['step_nll']:.4f} "
            f"query {training['query_nll']:.4f} validation matched query NLL {score:.4f} "
            f"optimizer updates {optimizer_updates}/{total_updates} "
            f"({perf_counter() - start:.1f}s)", flush=True,
        )


def restore_checkpoint(saved, split_spec, device, *, filter_mode=None):
    if saved["splits"] != split_spec:
        raise ValueError("Checkpoint task list or family split differs from the requested dataset")
    saved_mode = saved.get("filter_mode", "full")
    if saved_mode not in MODES:
        raise ValueError(f"Unknown checkpoint filter mode: {saved_mode!r}")
    if filter_mode is not None and filter_mode != saved_mode:
        raise ValueError(f"Requested filter mode {filter_mode!r} differs from checkpoint mode {saved_mode!r}")
    model = LiberoJointFilter(
        saved["observation_location"], saved["observation_scale"], saved["observation_noise_std"],
        hidden_size=saved["hidden_size"],
    ).to(device)
    model.load_state_dict(saved["state_dict"])
    return model, saved_mode


def evaluate_checkpoint(args, data, split_spec, drawer_index, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, filter_mode = restore_checkpoint(saved, split_spec, args.device, filter_mode=args.filter_mode)
    splits = ("validation", "test") if args.test_fraction else ("validation",)
    report_path = args.output / "evaluation.json"
    if args.eval_split:
        splits = (args.eval_split,)
        report_path = args.output / f"evaluation-{args.eval_split}.json"
    report = {"checkpoint": checkpoint.name, "epoch": saved["epoch"], "manifest_sha256": data.manifest_sha256,
              "filter_mode": filter_mode,
              "checkpoint_selection": {key: saved[key] for key in (SELECTION_METRIC, "validation_joint_nll")
                                       if key in saved},
              "task_names": list(data.task_names), "eval_batches_per_stream": args.eval_batches}
    if "optimizer_updates" in saved:
        report["optimizer_updates"] = saved["optimizer_updates"]
    for split in splits:
        report[split] = evaluate(model, *loaders(data, split, args), args, drawer_index,
                                 task_names=data.task_names, filter_mode=filter_mode)
    json_write(report_path, report)
    print(f"Saved evaluation to {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Collected LIBERO-16 root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="Selected task names from the manifest")
    parser.add_argument("--stage", choices=("fit", "evaluate", "all"), default="fit")
    parser.add_argument("--filter-mode", choices=MODES,
                        help="Training filter (default: full); evaluation follows the saved mode")
    parser.add_argument("--eval-split", choices=("validation", "test"),
                        help="Evaluate one split and save its own report (default: all enabled holdouts)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--split-seed", type=int, default=137)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--save-epoch", type=int, action="append",
                        help="Also save epoch-N.pt after validation at epoch N (repeatable)")
    parser.add_argument("--steps-per-epoch", type=int, help="Optional cap for a small smoke run")
    parser.add_argument("--max-updates", type=int, help="Optional cap on total optimizer updates")
    parser.add_argument("--eval-batches", type=int, help="Optional limit per data stream for a smoke run")
    parser.add_argument("--episode-batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=32)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    parser.add_argument("--query-weight", type=float, default=1.0)
    args = parser.parse_args()
    sizes = (args.epochs, args.episode_batch_size, args.pair_batch_size, args.hidden_size)
    limits = (args.steps_per_epoch, args.max_updates, args.eval_batches)
    if min(sizes) < 1 or args.loader_workers < 0 or any(v is not None and v < 1 for v in limits):
        parser.error("Batch sizes, epochs and optional limits must be positive")
    if any(not 1 <= epoch <= args.epochs for epoch in args.save_epoch or ()):
        parser.error("--save-epoch must be between 1 and --epochs")
    if not all(isfinite(v) and v > 0 for v in (args.learning_rate, args.query_weight)):
        parser.error("Learning rate and query loss weight must be finite and positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("A held-out validation split is required for checkpoint selection")
    if args.eval_split == "test" and not args.test_fraction:
        parser.error("Test evaluation requires a nonzero test fraction")
    args.device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    data = JointData(args.dataset, args.tasks, split_seed=args.split_seed,
                     validation_fraction=args.validation_fraction, test_fraction=args.test_fraction)
    split_spec = {
        "manifest_sha256": data.manifest_sha256, "task_names": list(data.task_names),
        "split_seed": args.split_seed, "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction, "families": data.splits,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    split_path = args.output / "splits.json"
    if split_path.is_file():
        if json.loads(split_path.read_text(encoding="utf-8")) != split_spec:
            raise ValueError(f"Refusing to change the recorded family split in {args.output}")
    elif args.stage != "evaluate":
        json_write(split_path, split_spec)
    drawer_index = split_spec["task_names"].index(DRAWER_TASK) if DRAWER_TASK in data.task_names else -1
    checkpoint = args.output / "best.pt"
    if args.stage in ("fit", "all"):
        fit(args, data, split_spec, drawer_index, checkpoint)
    if args.stage in ("evaluate", "all"):
        evaluate_checkpoint(args, data, split_spec, drawer_index, checkpoint)


if __name__ == "__main__":
    main()
