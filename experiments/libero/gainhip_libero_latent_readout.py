"""Decode physical interventions from a frozen LIBERO-16 dynamics belief."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from experiments.libero.gainhip_libero_collection_config import load_manifest
from experiments.libero.gainhip_libero_model import LiberoJointFilter


BUDGETS = (0, 1, 4, 8, 16)
SPLITS = ("train", "validation", "test")
ANCHORS = ("precontact", "contact")
PROBES = ("probe_original", "probe_pulse")
GAIN_LEVELS = (0.85, 1.0, 1.15)
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)
FEATURES = ("prior", "raw_history", "mean", "covariance", "full")
PAIRED_FEATURES = (("full", "prior"), ("full", "raw_history"), ("full", "mean"), ("full", "covariance"))
BOOTSTRAP_SEED = 20261208


@dataclass(frozen=True)
class PairGroup:
    """Nine physical cells sharing an initial family, anchor and issued probe."""

    task_index: int
    family: str
    anchor: str
    probe: str
    path: Path
    anchor_sha256: str
    cases: tuple


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, tasks, split_spec, manifest_hash):
    groups = {split: [] for split in SPLITS}
    grids = {}
    for task_index, task in enumerate(tasks):
        name = task["name"]
        by_id = {case["id"]: case for case in task["physics_cases"]}
        factor_levels = tuple(by_id[case]["factor"] for case in ("factor_low", "nominal", "factor_high"))
        by_level = {(case["gain"], case["factor"]): case for case in by_id.values()}
        cases = tuple(by_level[gain, factor] for gain in GAIN_LEVELS for factor in factor_levels)
        omitted = set(by_id) - {case["id"] for case in cases}
        if omitted != {"factor_mid"} or len(by_level) != len(by_id):
            raise ValueError(f"Expected a complete 3×3 intervention grid and one factor_mid for {name}")
        grids[name] = {
            "kind": task["factor_kind"], "gain": GAIN_LEVELS, "factor": factor_levels,
            "cell_ids_row_major": [case["id"] for case in cases], "excluded": by_id["factor_mid"],
        }
        task_path = root / "records" / task["suite"] / name
        paired_paths = {marker.parent.name: marker for marker in task_path.glob("*/pair-complete.json")}
        used = set()
        for split in SPLITS:
            for family in split_spec["families"][split][name]:
                if family in used:
                    raise ValueError(f"Duplicate family across original split entries: {name}/{family}")
                used.add(family)
                marker = paired_paths.get(family)
                if marker is None:
                    continue
                pair = read_json(marker)
                if (pair["manifest_sha256"] != manifest_hash or pair["cases"] != list(by_id)
                        or pair["anchor_sha256"] != digest(marker.parent / "anchors.npz")):
                    raise ValueError(f"Pair marker or anchor archive does not match the manifest: {marker}")
                groups[split].extend(PairGroup(task_index, family, anchor, probe, marker.parent,
                                               pair["anchor_sha256"], cases)
                                     for anchor in ANCHORS for probe in PROBES)
        if set(paired_paths) - used:
            raise ValueError(f"Complete pairs are missing from the original family split: {name}")
    return groups, grids


def load_group(group, tasks, manifest_hash):
    task = tasks[group.task_index]
    actions, observations, engaged = [], [], []
    for case in group.cases:
        path = group.path / case["id"] / group.anchor / group.probe
        record = read_json(path / "record.json")
        expected = {
            "suite": task["suite"], "task": task["name"], "family": group.family, "physics": case,
            "anchor": group.anchor, "source": group.probe, "anchor_sha256": group.anchor_sha256,
            "manifest_sha256": manifest_hash, "steps": BUDGETS[-1], "observations": BUDGETS[-1] + 1,
        }
        if any(record[key] != value for key, value in expected.items()):
            raise ValueError(f"Unexpected record identity or physical case: {path}")
        applied = record["applied_physics"]
        if (applied["gain"], applied["factor"], applied["kind"]) != (case["gain"], case["factor"], task["factor_kind"]):
            raise ValueError(f"Actual intervention differs from readout labels: {path}")
        with np.load(path / "steps.npz", allow_pickle=False) as archive:
            actions.append(archive["issued_action"])
            observations.append(archive["sim_observation"])
            engaged.append(archive["engaged"])
    actions, observations, engaged = map(np.stack, (actions, observations, engaged))
    if (actions.shape != (9, 16, 7) or observations.shape != (9, 17, 9) or engaged.shape != (9, 17)
            or engaged.dtype.kind != "b" or not np.isfinite(actions).all() or not np.isfinite(observations).all()):
        raise ValueError(f"Unexpected probe arrays: {group.path}/{group.anchor}/{group.probe}")
    if not np.all(actions == actions[0]):
        raise ValueError(f"Issued probes differ within the matched factorial: {group.path}/{group.anchor}/{group.probe}")
    return actions, observations, engaged


def load_split(groups, tasks, manifest_hash, io_workers):
    def load(group):
        return load_group(group, tasks, manifest_hash)

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        rows = list(pool.map(load, groups))
    actions, observations, engaged = (np.concatenate(array) for array in zip(*rows))
    task = np.repeat([group.task_index for group in groups], 9)
    return torch.from_numpy(actions).float(), torch.from_numpy(observations).float(), torch.from_numpy(task), engaged


@torch.inference_mode()
def features_for_split(model, actions, observations, task, batch_size):
    count = len(task)
    means = {budget: np.zeros((count, 2), dtype=np.float32) for budget in BUDGETS}
    covariances = {budget: np.zeros((count, 3), dtype=np.float32) for budget in BUDGETS}
    mask = torch.ones(observations.shape[1], dtype=torch.bool)
    for start in range(0, count, batch_size):
        batch = slice(start, start + batch_size)
        result = model.filter_history(observations[batch, 0], actions[batch], observations[batch], mask,
                                      task[batch], diagnostics=True)
        for budget in BUDGETS[1:]:
            means[budget][batch] = result.trace.posterior_mean[:, budget - 1, -2:]
            covariance = result.trace.posterior_covariance[:, budget - 1, -2:, -2:]
            variance = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
            correlation = covariance[:, 0, 1] / variance.prod(dim=-1).sqrt()
            covariances[budget][batch] = torch.column_stack((variance.log(), correlation.clamp(-0.999999, 0.999999).atanh()))
    normalized = model.normalize(observations, task)
    raw = {
        budget: torch.cat((normalized[:, 0], (normalized[:, 1:budget + 1] - normalized[:, :1]).flatten(1),
                           actions[:, :budget].flatten(1)), dim=1).numpy()
        for budget in BUDGETS
    }
    return {budget: {"raw_history": raw[budget], "mean": means[budget], "covariance": covariances[budget],
                     "full": np.column_stack((means[budget], covariances[budget]))} for budget in BUDGETS}


def linear_fit(train, labels, penalty):
    coefficients = torch.zeros((train.shape[1], 3), dtype=train.dtype, requires_grad=True)
    bias = torch.zeros(3, dtype=train.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS((coefficients, bias), max_iter=90, tolerance_grad=1e-8,
                                  tolerance_change=1e-11, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = cross_entropy(train @ coefficients + bias, labels) + 0.5 * penalty * coefficients.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return coefficients.detach(), bias.detach()


def fit_and_predict(features, labels):
    train, validation, test = (torch.from_numpy(features[split]).double() for split in SPLITS)
    location = train.mean(dim=0)
    scale = train.std(dim=0, unbiased=False)
    scale = torch.where(scale > 1e-8, scale, 1.0)
    train, validation, test = ((matrix - location) / scale for matrix in (train, validation, test))
    training_truth, validation_truth = (torch.from_numpy(labels[split]) for split in SPLITS[:2])
    candidates = []
    for penalty in PENALTIES:
        weight, bias = linear_fit(train, training_truth, penalty)
        score = float(cross_entropy(validation @ weight + bias, validation_truth))
        candidates.append((score, penalty, weight, bias))
    score, penalty, weight, bias = min(candidates, key=lambda result: result[:2])
    probability = (test @ weight + bias).softmax(dim=-1).numpy()
    details = {
        "penalty": penalty, "validation_nll": score,
        "validation_grid": {str(candidate_penalty): loss for loss, candidate_penalty, _, _ in candidates},
        "train_center": location.tolist(), "train_scale": scale.tolist(),
        "coefficients": weight.tolist(), "bias": bias.tolist(),
    }
    return probability, details


def group_metrics(probability, outcome, target):
    score = (probability[:, 2] - probability[:, 0]).reshape(-1, 3, 3)
    if target == "factor":
        score = score.transpose(0, 2, 1)
    adjacent = np.diff(score, axis=1)
    ties = np.isclose(adjacent, 0, rtol=0, atol=1e-10)
    return {
        "accuracy": (probability.argmax(axis=1) == outcome).reshape(-1, 9).mean(axis=1),
        "nll": (-np.log(probability[np.arange(len(outcome)), outcome].clip(1e-15))).reshape(-1, 9).mean(axis=1),
        "own_extreme_shift": (score[:, 2] - score[:, 0]).mean(axis=1),
        "own_adjacent_order": np.where(ties, 0.5, adjacent > 0).mean(axis=(1, 2)),
        "nuisance_extreme_abs_shift": np.abs(score[:, :, 2] - score[:, :, 0]).mean(axis=1),
        "own_minus_nuisance": ((score[:, 2] - score[:, 0]).mean(axis=1)
                               - np.abs(score[:, :, 2] - score[:, :, 0]).mean(axis=1)),
    }


class FamilyBootstrap:
    """Resample initial families within tasks, keeping correlated probes and cells together."""

    def __init__(self, groups, included, replicates):
        family_groups = {}
        for index in np.flatnonzero(included):
            group = groups[index]
            family_groups.setdefault(group.task_index, {}).setdefault(group.family, []).append(index)
        self.groups = [[np.asarray(indices) for indices in family.values()] for family in family_groups.values()]
        self.replicates = replicates
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.samples = [rng.integers(len(families), size=(replicates, len(families))) for families in self.groups]
        self.counts = {"tasks": len(self.groups), "families": sum(map(len, self.groups)),
                       "groups": int(included.sum()), "probes": int(included.sum()) * 9}

    def summarize(self, metric):
        families = [np.array([metric[group].mean() for group in groups]) for groups in self.groups]
        point = np.mean([values.mean() for values in families])
        draws = sum(values[indices].mean(axis=1) for values, indices in zip(families, self.samples)) / len(families)
        return {"value": float(point), "ci95": np.quantile(draws, (0.025, 0.975)).tolist()}


def strata_for(groups, tasks, engaged, budget):
    anchored = np.array([group.anchor for group in groups])
    factor_kinds = np.array([tasks[group.task_index]["factor_kind"] for group in groups])
    probes = np.array([group.probe for group in groups])
    contacted = engaged[:, :budget + 1].any(axis=1).reshape(-1, 9)
    precontact = anchored == "precontact"
    strata = {
        "all": np.ones(len(groups), dtype=bool),
        **{f"anchor_{anchor}": anchored == anchor for anchor in ANCHORS},
        **{f"factor_{factor_kind}": factor_kinds == factor_kind for factor_kind in sorted(set(factor_kinds))},
        **{probe: probes == probe for probe in PROBES},
        "precontact_no_target_contact": precontact & ~contacted.any(axis=1),
        "precontact_all_cells_target_contact": precontact & contacted.all(axis=1),
    }
    contact = {anchor: {"probe_count": int((anchored == anchor).sum()) * 9,
                        "ever_contacted_probes": int(contacted[anchored == anchor].sum()),
                        "all_uncontacted_groups": int((~contacted[anchored == anchor].any(axis=1)).sum()),
                        "all_contacted_groups": int(contacted[anchored == anchor].all(axis=1).sum())}
               for anchor in ANCHORS}
    return {name: included for name, included in strata.items() if included.any()}, contact


def run(args):
    started = monotonic()
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    manifest = load_manifest(args.data_root / "manifest.json")
    split_spec = read_json(args.splits)
    checkpoint_hash = digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest_hash = manifest["manifest_sha256"]
    if not (manifest_hash == checkpoint["manifest_sha256"] == split_spec["manifest_sha256"]
            and split_spec == checkpoint["splits"] and split_spec["task_names"] == checkpoint["task_names"]):
        raise ValueError("Checkpoint, source manifest, and original family splits disagree")
    tasks_by_name = {task["name"]: task for task in manifest["tasks"]}
    tasks = [tasks_by_name[name] for name in checkpoint["task_names"]]
    model = LiberoJointFilter(checkpoint["observation_location"], checkpoint["observation_scale"],
                              checkpoint["observation_noise_std"], hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().requires_grad_(False)
    groups, grids = inventory(args.data_root, tasks, split_spec, manifest_hash)
    basis = {}
    for split in SPLITS:
        actions, observations, task, engaged = load_split(groups[split], tasks, manifest_hash, args.io_workers)
        print(f"{split}: loaded {len(task)} causal histories at {monotonic() - started:.1f}s", flush=True)
        basis[split] = features_for_split(model, actions, observations, task, args.batch_size)
        print(f"{split}: inferred frozen beliefs at {monotonic() - started:.1f}s", flush=True)
    test_groups = groups["test"]
    test_engaged = engaged
    labels = {target: {split: np.tile(cell_labels, len(groups[split])) for split in SPLITS}
              for target, cell_labels in (("gain", np.repeat(np.arange(3), 3)), ("factor", np.tile(np.arange(3), 3)))}

    report = {
        "schema": 1, "data_root": str(args.data_root), "manifest_sha256": manifest_hash,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_updates": checkpoint["optimizer_updates"],
        "splits": str(args.splits), "splits_sha256": digest(args.splits), "physical_grids": grids,
        "split_counts": {split: FamilyBootstrap(groups[split], np.ones(len(groups[split]), dtype=bool), 1).counts
                         for split in SPLITS},
        "protocol": {
            "budgets": BUDGETS, "inputs": "sim_observation through t and issued_action through t-1",
            "feature_transforms": {
                "prior": "balanced uniform categorical prediction from the constant dynamics prior",
                "raw_history": "task-normalized initial observation, cumulative changes and every issued action",
                "mean": "2D dynamics posterior mean",
                "covariance": "two log variances and Fisher transformed correlation of 2D dynamics posterior",
                "full": "posterior mean concatenated with covariance features",
            },
            "method": "pooled linear logits per horizon and outcome; train-only standardization; choose L2 by dev NLL",
            "cross_talk": "within each factorial, compare p(high)-p(low) across own levels holding nuisance fixed, "
                          "and across nuisance levels holding own fixed",
            "aggregation": "mean over groups within family, then within task, then macro-average tasks",
            "ci95": "task-stratified initial-family percentile bootstrap; checkpoints and probes held fixed",
            "bootstrap_replicates": args.bootstrap, "bootstrap_seed": BOOTSTRAP_SEED,
            "contact": "logged target engagement since frame zero; contact-defined strata retain all nine cells or none",
        },
        "contact_by_budget": {}, "fits": {}, "metrics": [],
        "test_groups": [{"task": tasks[group.task_index]["name"], "family": group.family, "anchor": group.anchor,
                         "probe": group.probe} for group in test_groups],
    }
    archived = {"engaged": test_engaged.reshape(len(test_groups), 3, 3, 17)}
    for budget in BUDGETS:
        strata, contact = strata_for(test_groups, tasks, test_engaged, budget)
        report["contact_by_budget"][str(budget)] = contact
        resamplers = {name: FamilyBootstrap(test_groups, included, args.bootstrap) for name, included in strata.items()}
        for target, split_labels in labels.items():
            methods = {}
            for feature in FEATURES:
                if feature == "prior" or (budget == 0 and feature != "raw_history"):
                    probability = np.full((len(split_labels["test"]), 3), 1 / 3)
                    fit = {"penalty": None, "validation_nll": float(np.log(3)), "constant_prior": True}
                else:
                    probability, fit = fit_and_predict({split: basis[split][budget][feature] for split in SPLITS},
                                                       split_labels)
                key = f"t{budget}_{target}_{feature}"
                report["fits"][key] = fit
                archived[key] = probability.reshape(len(test_groups), 3, 3, 3)
                methods[feature] = group_metrics(probability, split_labels["test"], target)
            comparisons = {f"{left}_minus_{right}": {key: value - methods[right][key]
                                                       for key, value in methods[left].items()}
                           for left, right in PAIRED_FEATURES}
            for stratum, resample in resamplers.items():
                for method, metrics in {**methods, **comparisons}.items():
                    report["metrics"].extend({"budget": budget, "target": target, "method": method, "stratum": stratum,
                                              "metric": metric, **resample.counts, **resample.summarize(values)}
                                             for metric, values in metrics.items())
        print(f"t={budget}: completed paired held-out statistics at {monotonic() - started:.1f}s", flush=True)

    if digest(args.checkpoint) != checkpoint_hash:
        raise ValueError("Frozen checkpoint hash changed during decoding")
    report["wall_seconds"] = monotonic() - started
    np.savez_compressed(args.output / "test-probabilities.npz", **archived)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = [*report["metrics"][0], "ci95_low", "ci95_high"]
        writer = csv.DictWriter(stream, fieldnames=[key for key in keys if key != "ci95"])
        writer.writeheader()
        for row in report["metrics"]:
            low, high = row["ci95"]
            writer.writerow({**{key: value for key, value in row.items() if key != "ci95"},
                             "ci95_low": low, "ci95_high": high})
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_multiplier_mae(output):
    """Summarize absolute error for probability-weighted physical multipliers."""
    source_files = ("report.json", "metrics.csv", "test-probabilities.npz")
    source_hashes = {name: digest(output / name) for name in source_files}
    report = read_json(output / "report.json")
    protocol = report["protocol"]
    if protocol["bootstrap_seed"] != BOOTSTRAP_SEED:
        raise ValueError("Saved probabilities use an unexpected family bootstrap seed")
    grids = report["physical_grids"]
    task_indices = {name: index for index, name in enumerate(grids)}
    tasks = [{"factor_kind": grid["kind"]} for grid in grids.values()]
    groups = [SimpleNamespace(task_index=task_indices[group["task"]], **group) for group in report["test_groups"]]
    levels = {target: np.array([grids[group.task][target] for group in groups]) for target in ("gain", "factor")}
    rows = []
    with np.load(output / "test-probabilities.npz", allow_pickle=False) as archived:
        engaged = archived["engaged"].reshape(len(groups) * 9, -1)
        for budget in protocol["budgets"]:
            strata, _ = strata_for(groups, tasks, engaged, budget)
            resamplers = {name: FamilyBootstrap(groups, included, protocol["bootstrap_replicates"])
                          for name, included in strata.items()}
            for target, multiplier in levels.items():
                truth = multiplier[:, :, None] if target == "gain" else multiplier[:, None, :]
                errors = {}
                for method in FEATURES:
                    probability = archived[f"t{budget}_{target}_{method}"]
                    if (probability.shape != (len(groups), 3, 3, 3) or np.any(probability < 0)
                            or not np.allclose(probability.sum(axis=-1), 1.0)):
                        raise ValueError(f"Invalid saved probabilities: t={budget}, {target}, {method}")
                    estimate = (probability * multiplier[:, None, None, :]).sum(axis=-1)
                    errors[method] = np.abs(estimate - truth).mean(axis=(1, 2))
                errors.update({f"{left}_minus_{right}": errors[left] - errors[right]
                               for left, right in PAIRED_FEATURES})
                for stratum, resampler in resamplers.items():
                    rows.extend({"budget": budget, "target": target, "stratum": stratum, "method": method,
                                 **resampler.counts, **resampler.summarize(error)}
                                for method, error in errors.items())
    if any(digest(output / name) != expected for name, expected in source_hashes.items()):
        raise ValueError("The original evaluation artifacts changed during the supplemental calculation")
    supplement = {
        "schema": 1, "source_sha256": source_hashes, "checkpoint_sha256": report["checkpoint_sha256"],
        "metric": "mean absolute error in actual simulator multiplier units relative to nominal = 1",
        "estimate": "probability-weighted mean of the three labels using the physical levels of each task",
        "paired_differences": "subtract group MAEs before bootstrap; negative favors the first method",
        "aggregation": protocol["aggregation"], "ci95": protocol["ci95"],
        "bootstrap_replicates": protocol["bootstrap_replicates"], "bootstrap_seed": protocol["bootstrap_seed"],
        "metrics": rows,
    }
    with (output / "physical-multiplier-mae.json").open("x", encoding="utf-8") as stream:
        json.dump(supplement, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multiplier-mae", action="store_true", help="Summarize existing probabilities in physical units")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.multiplier_mae:
        run_multiplier_mae(args.output)
        return
    if None in (args.data_root, args.checkpoint, args.splits):
        parser.error("--data-root, --checkpoint and --splits are required for a readout run")
    if min(args.cpu_threads, args.io_workers, args.batch_size, args.bootstrap) < 1:
        parser.error("thread counts, batch size and bootstrap repetitions must be positive")
    if not args.output.is_dir() or any((args.output / filename).exists()
                                      for filename in ("report.json", "metrics.csv", "test-probabilities.npz")):
        parser.error("output directory must exist and must not contain readout artifacts")
    run(args)


if __name__ == "__main__":
    main()
