"""Evaluate dynamics-gain and cross-covariance interventions on one frozen Gain-HiP model."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from experiments.libero.gainhip_libero_joint_data import JointData
from experiments.libero.gainhip_libero_joint_train import (
    DRAWER_TASK,
    MODES,
    accumulate_scores,
    episode_prediction,
    loaders,
    on_device,
    prediction_scores,
    query_prediction,
    restore_checkpoint,
    summarize_scores,
)
from experiments.libero.gainhip_libero_protocol import HISTORY_STEPS, file_digest, json_write


def _query_after_cross_reset(model, batch, step):
    observations = batch["history_observations"]
    commands = batch["history_actions"]
    task = batch["task"]
    reference = observations[:, 0]
    mask = torch.ones(HISTORY_STEPS + 1, dtype=torch.bool, device=task.device)
    prefix = model.filter_history(reference, commands[:, :step], observations[:, :step + 1], mask[:step + 1], task)
    cut = model.filter_history(
        reference, commands[:, step:], observations[:, step:], mask[step:], task,
        initial_joint=(prefix.mean, prefix.covariance * model._cross_mask),
    )
    query_observations = batch["query_observations"]
    mean, variance = model.query_predictions(query_observations[:, 0, 0], cut, batch["query_actions"], task)
    return mean, variance, query_observations[:, :, 1:], task


def _paired_gains(raw_by_family, modes, *, complete):
    metrics = ("nll", "target_rmse_mm", "target_endpoint_rmse_mm")
    contrasts = tuple((mode, metric) for mode in modes if mode != "full" for metric in metrics)
    names = tuple(f"{mode}_minus_full_{metric}" for mode, metric in contrasts)
    family_gains, grouped = {}, []
    for task, families in sorted(raw_by_family.items()):
        family_gains[task] = task_gains = {}
        differences = []
        for family, raw in sorted(families.items()):
            counts = {raw[mode]["predictions"] for mode in modes}
            if len(counts) != 1 or min(counts) <= 0:
                raise ValueError(f"Paired queries have inconsistent prediction counts in {task}/{family}")
            delta = [raw[mode][metric] - raw["full"][metric] for mode, metric in contrasts]
            if not np.isfinite(delta).all():
                raise ValueError(f"Nonfinite paired gains in {task}/{family}")
            task_gains[family] = dict(zip(names, delta))
            differences.append(delta)
        grouped.append(np.asarray(differences, dtype=np.float64))

    estimates = np.mean([task.mean(axis=0) for task in grouped], axis=0)
    seed, samples, interval = 137, 10_000, None
    if complete and min(map(len, grouped)) >= 2:
        rng = np.random.default_rng(seed)
        samples_by_task = [
            task[rng.integers(len(task), size=(samples, len(task)))].mean(axis=1)
            for task in grouped
        ]
        interval = np.quantile(np.mean(samples_by_task, axis=0), (0.025, 0.975), axis=0)
    summary = {
        "complete": complete,
        "task_count": len(grouped),
        "family_count": sum(map(len, grouped)),
        "families_per_task": {task: len(families) for task, families in family_gains.items()},
        "bootstrap": {"seed": seed, "samples": samples, "unit": "family", "strata": "task",
                      "method": "paired_percentile", "performed": interval is not None},
    }
    for index, name in enumerate(names):
        summary[name] = {"mean": float(estimates[index]),
                         "ci95": interval[:, index].tolist() if interval is not None else None}
    return family_gains, summary


@torch.no_grad()
def evaluate_interventions(model, episodes, pairs, args, task_names):
    model.eval()
    drawer_index = task_names.index(DRAWER_TASK) if DRAWER_TASK in task_names else -1
    step_scores = {mode: Counter() for mode in MODES}
    for raw_batch in islice(episodes, args.eval_batches):
        batch = on_device(raw_batch, args.device)
        for mode in MODES:
            episode = episode_prediction(model, batch, filter_mode=mode)
            accumulate_scores(step_scores[mode], *prediction_scores(model, *episode, drawer_index))

    query_scores = {mode: Counter() for mode in MODES}
    if args.reset_cross_step is not None:
        query_scores["reset_cross"] = Counter()
    by_family = defaultdict(lambda: defaultdict(Counter))
    for batch_id, raw_batch in enumerate(islice(pairs, args.eval_batches)):
        family_indices = defaultdict(list)
        for index, identity in enumerate(zip(raw_batch["task"].tolist(), raw_batch["family"])):
            family_indices[identity].append(index)
        batch = on_device(raw_batch, args.device)
        for mode, totals in query_scores.items():
            if mode == "reset_cross":
                forecast = _query_after_cross_reset(model, batch, args.reset_cross_step)
            else:
                forecast = query_prediction(model, batch, filter_mode=mode)
            if mode == "kl_zero" and batch_id == 0:
                prior = query_prediction(model, batch, budget=0)
                torch.testing.assert_close(forecast[:2], prior[:2], msg="K^l=0 must preserve the prior query forecast")
            scores = prediction_scores(model, *forecast, drawer_index)
            accumulate_scores(totals, *scores)
            for identity, indices in family_indices.items():
                accumulate_scores(by_family[identity][mode], *(value[indices] for value in scores))

    raw_by_family = {}
    for (task, family), scores in by_family.items():
        raw_by_family.setdefault(task_names[task], {})[family] = {
            mode: summarize_scores(totals) for mode, totals in scores.items()
        }
    gains, paired = _paired_gains(raw_by_family, query_scores, complete=args.eval_batches is None)
    return {
        "step": {mode: summarize_scores(totals) for mode, totals in step_scores.items()},
        "query": {mode: summarize_scores(totals) for mode, totals in query_scores.items()},
        "query_by_family": raw_by_family,
        "query_gains_by_family": gains,
        "paired_query_gains": paired,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Full-mode checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON file")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episode-batch-size", type=int, default=128)
    parser.add_argument("--pair-batch-size", type=int, default=512)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, help="Optional limit for a smoke check")
    parser.add_argument("--reset-cross-step", type=int, help="Also clear the cross block once after this probe step")
    args = parser.parse_args()
    if min(args.episode_batch_size, args.pair_batch_size) < 1 or args.loader_workers < 0:
        parser.error("Batch sizes must be positive and loader workers nonnegative")
    if args.eval_batches is not None and args.eval_batches < 1:
        parser.error("--eval-batches must be positive")
    if args.reset_cross_step is not None and not 1 <= args.reset_cross_step < HISTORY_STEPS:
        parser.error(f"--reset-cross-step must be between 1 and {HISTORY_STEPS - 1}")
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    spec = saved["splits"]
    data = JointData(args.dataset, spec["task_names"], split_seed=spec["split_seed"],
                     validation_fraction=spec["validation_fraction"], test_fraction=spec["test_fraction"])
    actual = {**spec, "manifest_sha256": data.manifest_sha256, "task_names": list(data.task_names),
              "families": data.splits}
    model, filter_mode = restore_checkpoint(saved, actual, args.device, filter_mode="full")
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_digest(args.checkpoint),
        "epoch": saved["epoch"],
        "filter_mode": filter_mode,
        "manifest_sha256": data.manifest_sha256,
        "task_names": list(data.task_names),
        "eval_batches_per_stream": args.eval_batches,
        "reset_cross_step": args.reset_cross_step,
        args.split: evaluate_interventions(model, *loaders(data, args.split, args), args, data.task_names),
    }
    if "optimizer_updates" in saved:
        report["optimizer_updates"] = saved["optimizer_updates"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.output, report)
    print(f"Saved {args.split} interventions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
