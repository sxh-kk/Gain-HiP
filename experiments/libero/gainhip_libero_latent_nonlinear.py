"""Nonlinear readouts of the frozen 16-step LIBERO-16 physical belief."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from experiments.libero.gainhip_libero_collection_config import load_manifest
from experiments.libero.gainhip_libero_latent_readout import (
    BOOTSTRAP_SEED, SPLITS, FamilyBootstrap, digest, features_for_split, group_metrics,
    inventory, load_split, read_json, strata_for,
)
from experiments.libero.gainhip_libero_model import LiberoJointFilter


BUDGET = 16
FEATURES = ("mean", "full", "raw_history")
SVM_BANDWIDTHS = (0.5, 2.0, 8.0)
SVM_PENALTIES = (0.0001, 0.002, 0.04)
SVM_TEMPERATURES = (0.15, 0.25, 0.4, 0.65, 1.0, 1.5, 2.5, 4.0)
MLP_WIDTHS = (32, 64)
MLP_PENALTIES = (0.0001, 0.01)
SEED = 20261209


def standardized(values):
    matrices = {split: torch.from_numpy(values[split]).float() for split in SPLITS}
    train = matrices["train"]
    center = train.mean(dim=0)
    scale = train.std(dim=0, unbiased=False)
    scale = torch.where(scale > 1e-8, scale, 1.0)
    return {split: (matrix - center) / scale for split, matrix in matrices.items()}


def rbf_bases(matrices, landmark_count):
    """Nyström features for exp(-squared distance / bandwidth)."""
    train = matrices["train"].double()
    rng = np.random.default_rng(SEED)
    landmark_indices = rng.choice(len(train), size=min(landmark_count, len(train)), replace=False)
    landmarks = train[landmark_indices]
    gram_distance = torch.cdist(landmarks, landmarks).square()
    median_distance = float(gram_distance[gram_distance > 1e-12].median())
    if not np.isfinite(median_distance):
        raise ValueError("Training features have no distinct RBF landmark distances")
    distance = {split: torch.cdist(matrix.double(), landmarks).square() for split, matrix in matrices.items()}
    bases = {}
    for multiplier in SVM_BANDWIDTHS:
        denominator = median_distance * multiplier
        eigenvalues, eigenvectors = torch.linalg.eigh((-gram_distance / denominator).exp())
        keep = eigenvalues > 1e-8
        projection = eigenvectors[:, keep] * eigenvalues[keep].rsqrt()
        bases[multiplier] = {split: ((-matrix / denominator).exp() @ projection).float()
                             for split, matrix in distance.items()}
    return bases, median_distance


def squared_hinge_fit(train, labels, penalty):
    signed_label = 2 * one_hot(labels, num_classes=3).to(train.dtype) - 1
    weight = torch.zeros((train.shape[1], 3), requires_grad=True)
    bias = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.LBFGS((weight, bias), max_iter=90, tolerance_grad=1e-7,
                                  tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        margin = signed_label * (train @ weight + bias)
        loss = (1 - margin).clamp_min(0).square().mean() + 0.5 * penalty * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return weight.detach(), bias.detach()


def select_svm(bases, labels):
    best = None
    candidates = []
    for bandwidth, matrix in bases.items():
        for penalty in SVM_PENALTIES:
            weight, bias = squared_hinge_fit(matrix["train"], labels["train"], penalty)
            logits = matrix["validation"] @ weight + bias
            for temperature in SVM_TEMPERATURES:
                loss = float(cross_entropy(logits / temperature, labels["validation"]))
                candidate = {"bandwidth_multiplier": bandwidth, "penalty": penalty,
                             "temperature": temperature, "validation_nll": loss}
                candidates.append(candidate)
                if best is None or loss < best[0]["validation_nll"]:
                    best = candidate, weight, bias
    chosen, weight, bias = best
    test = bases[chosen["bandwidth_multiplier"]]["test"]
    probability = ((test @ weight + bias) / chosen["temperature"]).softmax(dim=-1).numpy()
    return probability, {"selected": chosen, "validation_grid": candidates}


def train_mlp(matrix, labels, width, penalty, max_epochs, *, train_override=None):
    torch.manual_seed(SEED)
    network = nn.Sequential(nn.Linear(matrix["train"].shape[1], width), nn.GELU(),
                            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.008, weight_decay=penalty)
    best = None
    for epoch in range(1, max_epochs + 1):
        optimizer.zero_grad()
        train_labels = labels["train"] if train_override is None else train_override
        loss = cross_entropy(network(matrix["train"]), train_labels)
        loss.backward()
        optimizer.step()
        if train_override is None and (epoch % 4 == 0 or epoch == max_epochs):
            with torch.no_grad():
                score = float(cross_entropy(network(matrix["validation"]), labels["validation"]))
            if best is None or score < best[0]:
                best = score, epoch, {key: value.detach().clone() for key, value in network.state_dict().items()}
    if best is not None:
        network.load_state_dict(best[2])
    return network, best


def select_mlp(matrix, labels, epochs):
    best = None
    candidates = []
    for width in MLP_WIDTHS:
        for penalty in MLP_PENALTIES:
            network, (loss, epoch, _) = train_mlp(matrix, labels, width, penalty, epochs)
            candidate = {"width": width, "weight_decay": penalty, "epoch": epoch, "validation_nll": loss}
            candidates.append(candidate)
            if best is None or loss < best[0]["validation_nll"]:
                best = candidate, network
    chosen, network = best
    permuted_labels = permute_training_labels(labels["train"], SEED)
    control, _ = train_mlp(matrix, labels, chosen["width"], chosen["weight_decay"], chosen["epoch"],
                           train_override=permuted_labels)
    with torch.no_grad():
        probability = network(matrix["test"]).softmax(dim=-1).numpy()
        permuted_probability = control(matrix["test"]).softmax(dim=-1).numpy()
    return probability, permuted_probability, {"selected": chosen, "validation_grid": candidates}


def permute_training_labels(labels, seed):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(np.concatenate([rng.permutation(group) for group in labels.numpy().reshape(-1, 9)]))


def physical_group_metrics(probability, labels, target, levels):
    metrics = group_metrics(probability, labels, target)
    truth = levels[:, :, None] if target == "gain" else levels[:, None, :]
    estimate = (probability.reshape(-1, 3, 3, 3) * levels[:, None, None, :]).sum(axis=-1)
    metrics["multiplier_mae"] = np.abs(estimate - truth).mean(axis=(1, 2))
    return metrics


def permutation_sensitivity(output, repeats, basis, labels, test_groups, grids, sampler, source_hashes):
    path = output / "report.json"
    report_hash = digest(path)
    report = read_json(path)
    if report["source_sha256"] != source_hashes or report["test_groups"] != test_groups:
        raise ValueError("Nonlinear run does not match the permutation inputs")
    matrix = standardized({split: basis[split]["full"] for split in SPLITS})
    series = {}
    for target, outcomes in labels.items():
        chosen = report["fits"][f"{target}_full"]["mlp"]["selected"]
        levels = np.array([grids[group["task"]][target] for group in test_groups])
        replicates = []
        for seed in range(SEED, SEED + repeats):
            control, _ = train_mlp(matrix, outcomes, chosen["width"], chosen["weight_decay"], chosen["epoch"],
                                   train_override=permute_training_labels(outcomes["train"], seed))
            with torch.no_grad():
                probability = control(matrix["test"]).softmax(dim=-1).numpy()
            metrics = physical_group_metrics(probability, outcomes["test"].numpy(), target, levels)
            replicates.append({"seed": seed, **{name: sampler.summarize(values)["value"]
                                               for name, values in metrics.items()}})
        series[target] = {
            "replicates": replicates,
            "range_and_mean": {name: {"min": float(values.min()), "mean": float(values.mean()),
                                      "max": float(values.max())}
                               for name, values in ((key, np.array([row[key] for row in replicates]))
                                                    for key in metrics)},
        }
    if report_hash != digest(path):
        raise ValueError("Nonlinear source report changed during the permutation check")
    with (output / "permutation-sensitivity.json").open("x", encoding="utf-8") as stream:
        json.dump({"source_report_sha256": report_hash, "repeats": repeats,
                   "protocol": "vary training label shuffle seed with frozen full features, same unshuffled test labels, "
                               "and fixed original MLP initialization, hyperparameters and training duration",
                   "full_mlp_training_label_permutations": series}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(args):
    started = monotonic()
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    original = read_json(args.linear_run / "report.json")
    manifest = load_manifest(args.data_root / "manifest.json")
    split_spec = read_json(args.splits)
    source_hashes = {"checkpoint": digest(args.checkpoint), "splits": digest(args.splits),
                     "linear_report": digest(args.linear_run / "report.json"),
                     "linear_probabilities": digest(args.linear_run / "test-probabilities.npz")}
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if not (source_hashes["checkpoint"] == original["checkpoint_sha256"]
            and source_hashes["splits"] == original["splits_sha256"] and split_spec == checkpoint["splits"]
            and manifest["manifest_sha256"] == original["manifest_sha256"] == checkpoint["manifest_sha256"]):
        raise ValueError("The checkpoint and splits must match the locked linear run")
    task_spec = {task["name"]: task for task in manifest["tasks"]}
    tasks = [task_spec[name] for name in checkpoint["task_names"]]
    groups, grids = inventory(args.data_root, tasks, split_spec, manifest["manifest_sha256"])
    test_groups = [{"task": tasks[group.task_index]["name"], "family": group.family, "anchor": group.anchor,
                    "probe": group.probe} for group in groups["test"]]
    if test_groups != original["test_groups"] or grids != {
            name: {**grid, "gain": tuple(grid["gain"]), "factor": tuple(grid["factor"])}
            for name, grid in original["physical_grids"].items()}:
        raise ValueError("Factorial cases or held-out sample order differ from the linear run")

    model = LiberoJointFilter(checkpoint["observation_location"], checkpoint["observation_scale"],
                              checkpoint["observation_noise_std"], hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().requires_grad_(False)
    basis = {}
    for split in SPLITS:
        actions, observations, task, engaged = load_split(groups[split], tasks, manifest["manifest_sha256"], args.io_workers)
        basis[split] = features_for_split(model, actions, observations, task, args.batch_size)[BUDGET]
        print(f"{split}: {len(actions)} frozen histories at {monotonic() - started:.1f}s", flush=True)
    strata, _ = strata_for(groups["test"], tasks, engaged, BUDGET)
    bootstrap = {name: FamilyBootstrap(groups["test"], mask, original["protocol"]["bootstrap_replicates"])
                 for name, mask in strata.items()}
    labels = {target: {split: torch.from_numpy(np.tile(cell_labels, len(groups[split]))) for split in SPLITS}
              for target, cell_labels in (("gain", np.repeat(np.arange(3), 3)), ("factor", np.tile(np.arange(3), 3)))}
    if args.permutation_repeats:
        permutation_sensitivity(args.output, args.permutation_repeats, basis, labels, test_groups, grids,
                                bootstrap["all"], source_hashes)
        return
    fits = {}
    probabilities = {"gain": {}, "factor": {}}
    with np.load(args.linear_run / "test-probabilities.npz", allow_pickle=False) as linear:
        if not np.array_equal(engaged.reshape(linear["engaged"].shape), linear["engaged"]):
            raise ValueError("Held-out contact labels differ from the locked linear run")
        for target in labels:
            probabilities[target]["prior"] = linear[f"t{BUDGET}_{target}_prior"].reshape(-1, 3)
            for feature in FEATURES:
                probabilities[target][f"linear_{feature}"] = linear[f"t{BUDGET}_{target}_{feature}"].reshape(-1, 3)
    for feature in FEATURES:
        matrix = standardized({split: basis[split][feature] for split in SPLITS})
        rbf, median_distance = rbf_bases(matrix, args.landmarks)
        for target, outcomes in labels.items():
            series = probabilities[target]
            series[f"svm_{feature}"], svm_fit = select_svm(rbf, outcomes)
            series[f"mlp_{feature}"], series[f"permuted_mlp_{feature}"], mlp_fit = select_mlp(matrix, outcomes, args.epochs)
            fits[f"{target}_{feature}"] = {"svm": svm_fit, "mlp": mlp_fit, "median_landmark_distance": median_distance}
            print(f"{target}/{feature}: completed at {monotonic() - started:.1f}s", flush=True)

    rows = []
    comparisons = [(f"{method}_{feature}", f"linear_{feature}") for method in ("svm", "mlp") for feature in FEATURES]
    comparisons.extend((f"{method}_full", f"{method}_{feature}")
                       for method in ("svm", "mlp") for feature in ("mean", "raw_history"))
    comparisons.extend((f"{method}_full", "prior") for method in ("svm", "mlp"))
    for target, series in probabilities.items():
        levels = np.array([grids[group["task"]][target] for group in test_groups])
        metrics = {name: physical_group_metrics(p, labels[target]["test"].numpy(), target, levels) for name, p in series.items()}
        metrics.update({f"{left}_minus_{right}": {metric: values - metrics[right][metric]
                                                   for metric, values in metrics[left].items()}
                        for left, right in comparisons})
        for stratum, sampler in bootstrap.items():
            for method, measured in metrics.items():
                rows.extend({"target": target, "method": method, "stratum": stratum, "metric": name,
                             **sampler.counts, **sampler.summarize(values)} for name, values in measured.items())
    if (source_hashes["checkpoint"] != digest(args.checkpoint) or source_hashes["splits"] != digest(args.splits)
            or source_hashes["linear_report"] != digest(args.linear_run / "report.json")
            or source_hashes["linear_probabilities"] != digest(args.linear_run / "test-probabilities.npz")):
        raise ValueError("A frozen input changed during nonlinear decoding")
    report = {
        "schema": 1, "budget": BUDGET, "linear_run": str(args.linear_run), "data_root": str(args.data_root),
        "checkpoint": str(args.checkpoint), "splits": str(args.splits), "source_sha256": source_hashes,
        "manifest_sha256": manifest["manifest_sha256"], "counts": original["split_counts"],
        "test_groups": test_groups, "physical_grids": grids, "fits": fits, "metrics": rows,
        "protocol": {
            "seed": SEED, "bootstrap_seed": BOOTSTRAP_SEED, "aggregation": original["protocol"]["aggregation"],
            "bootstrap_replicates": original["protocol"]["bootstrap_replicates"], "ci95": original["protocol"]["ci95"],
            "features": "same pooled causal mean, full and raw features as the locked linear run; training-only scaling",
            "svm": "one-vs-rest squared hinge in train-landmark Nyström RBF features; calibrate temperature on validation",
            "landmarks": args.landmarks, "mlp": "two GELU hidden layers, full-batch AdamW, validation-selected epoch",
            "mlp_max_epochs": args.epochs, "selection": "lowest validation NLL for each method, target and feature family",
            "permutation": "one independent within-factorial shuffle per training group; keep MLP hyperparameters fixed; "
                           "evaluate on unshuffled test labels; diagnostic only",
            "multiplier_mae": "absolute deviation of the probability-weighted mean in task-specific physical multiplier units",
        },
        "wall_seconds": monotonic() - started,
    }
    np.savez_compressed(args.output / "test-probabilities.npz", **{
        f"{target}_{method}": p.reshape(len(test_groups), 3, 3, 3)
        for target, series in probabilities.items() for method, p in series.items()
    })
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "checkpoint", "splits", "linear-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--landmarks", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--permutation-repeats", type=int, default=0,
                        help="Repeat the training-label negative control for an existing nonlinear run")
    args = parser.parse_args()
    if min(args.cpu_threads, args.io_workers, args.batch_size, args.epochs) < 1 or args.landmarks < 2:
        parser.error("thread counts, batch size and epochs must be positive and at least two landmarks are required")
    if args.permutation_repeats < 0:
        parser.error("permutation repetitions cannot be negative")
    if args.permutation_repeats:
        if not (args.output / "report.json").is_file() or (args.output / "permutation-sensitivity.json").exists():
            parser.error("permutation sensitivity requires an existing report and an unused supplemental output")
    elif not args.output.is_dir() or any((args.output / name).exists() for name in ("report.json", "test-probabilities.npz")):
        parser.error("output must be an existing directory without prior readout artifacts")
    run(args)


if __name__ == "__main__":
    main()
