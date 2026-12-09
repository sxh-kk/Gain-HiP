"""Evaluate fixed-mean posterior covariance on frozen LIBERO-16 queries."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

import numpy as np
import torch

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint
from experiments.libero.gainhip_libero_joint_data import JointData
from experiments.libero.gainhip_libero_joint_train import DRAWER_TASK
from experiments.libero.gainhip_libero_model import LiberoJointFilter
from experiments.libero.gainhip_libero_protocol import json_write


RUNS = Path("/gaozt-test1/sxh/Gain-HiP/runs")
SUITE = RUNS / "gainhip-joint-eight-4200-20261208-033024-PLkweJ"
DATASET = RUNS.parent / "datasets/libero-gainhip-16"
BUDGETS = (4, 8, 16)
LEVELS = (.50, .80, .95)
SEED = 137
DRAWS = 10000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_batches(dataset, size):
    # Use the indexed archive paths to recover the anchor, variant, and case without
    # changing the production dataset API or loading an unused swapped history.
    for start in range(0, len(dataset), size):
        chunk = dataset._items[start:start + size]
        metadata, values = [], []
        for task, family, pair in chunk:
            probe, anchor, case, archived_family = (p.name for p in pair.history.path.parents[:4])
            if archived_family != family:
                raise ValueError("Probe and index disagree on the initial-state family")
            actions, observations = pair.history.read()
            query_actions, query_observations = map(np.stack, zip(*(query.read() for query in pair.queries)))
            if not np.allclose(query_observations[:, 0], observations[0], atol=1e-6, rtol=0):
                raise ValueError(f"Fixed-start mismatch in {pair.history.path}")
            metadata.append((task, family, anchor, probe, case))
            values.append((actions, observations, query_actions, query_observations))
        tensors = tuple(torch.from_numpy(np.stack(column)) for column in zip(*values))
        yield metadata, torch.tensor([row[0] for row in metadata]), tensors


def query_parts(model, reference, actions, task, context_mean):
    """Compute the common mean, base variance, and context Jacobian of the query."""
    batch, queries, steps, width = actions.shape
    repeat = lambda value: value.repeat_interleave(queries, dim=0)
    tasks = repeat(task)
    condition = model.conditioning(repeat(reference), tasks)
    latent = repeat(context_mean)
    d = model.dynamics_size
    mean, covariance = model._initial_belief(condition, tasks, (latent, latent.new_zeros((len(tasks), d, d))))
    process = model._process_covariance(tasks)
    sensor = model.measurement_variance(tasks)
    context_jacobian = actions.new_zeros((len(tasks), model.state_size, d))
    means, base_variances, jacobians = [], [], []
    for action in actions.reshape(len(tasks), steps, width).unbind(1):
        state, a, b = model.transition_linearization(mean[:, :model.state_size], latent, action, condition)
        mean, covariance = predict_joint(mean, covariance, state, a, b, process)
        context_jacobian = a @ context_jacobian + b
        estimate, variance = model._observation_moments(mean, covariance, sensor)
        means.append(estimate)
        base_variances.append(variance)
        jacobians.append(context_jacobian[:, :model.observation_size])
    shape = (batch, queries, steps, model.observation_size)
    return (
        torch.stack(means, 1).reshape(shape), torch.stack(base_variances, 1).reshape(shape),
        torch.stack(jacobians, 1).reshape((*shape, d)),
    )


def project(jacobian, covariance):
    return np.maximum(np.einsum("b...i,bij,b...j->b...", jacobian, covariance, jacobian, optimize=True), 0)


def choose_channels(values, tasks, drawer):
    # An XYZ norm describes position error; this helper averages its coordinate
    # quantities when computing marginal reliability and interval coverage.
    mask = (tasks == drawer).reshape((len(tasks),) + (1,) * (values.ndim - 2))
    return np.where(mask, values[..., 3], values[..., :3].mean(axis=-1))


def physical_errors(normalized_error, scales, tasks, drawer):
    error_mm = normalized_error * scales[:, None, None] * 1000
    squared_mm = error_mm ** 2
    drawer_row = (tasks == drawer)[:, None, None]
    scalar_error = np.where(drawer_row, squared_mm[..., 3], squared_mm[..., :3].sum(-1))
    return squared_mm, scalar_error


@torch.inference_mode()
def collect(model, data, split, batch_size, drawer):
    metadata = []
    cached = {budget: defaultdict(list) for budget in BUDGETS}
    audit = {"max_abs_mean_error": 0., "max_abs_variance_error": 0.}
    mask = torch.ones(17, dtype=torch.bool)
    for rows, tasks, (actions, observations, query, labels) in split_batches(data.pairs(split), batch_size):
        first_batch = not metadata
        metadata.extend(rows)
        reference = labels[:, 0, 0]
        target = model.normalize(labels[:, :, 1:], tasks)
        prior_mean, _ = model.query_predictions(reference, None, query, tasks)
        trace = model.filter_history(observations[:, 0], actions, observations, mask, tasks, diagnostics=True).trace
        for budget in BUDGETS:
            mean = trace.posterior_mean[:, budget - 1, -model.dynamics_size:]
            covariance = trace.posterior_covariance[:, budget - 1, -model.dynamics_size:, -model.dynamics_size:]
            pred, base, jacobian = query_parts(model, reference, query, tasks, mean)
            if first_batch:
                expected_mean, expected_var = model.query_predictions(reference, (mean, covariance), query, tasks)
                const_mean, _ = model.query_predictions(reference, (mean, torch.eye(2).expand_as(covariance)), query, tasks)
                reconstructed = base.numpy() + project(jacobian.numpy(), covariance.numpy())
                audit["max_abs_mean_error"] = max(audit["max_abs_mean_error"], (pred - expected_mean).abs().max().item())
                audit["max_abs_variance_error"] = max(audit["max_abs_variance_error"], float(abs(reconstructed - expected_var.numpy()).max()))
                if not torch.equal(expected_mean, const_mean) or not torch.allclose(pred, expected_mean, rtol=1e-6, atol=1e-7):
                    raise ValueError("Conditional query means changed during the covariance intervention")
                if not np.allclose(reconstructed, expected_var.numpy(), rtol=5e-5, atol=2e-6):
                    raise ValueError("Covariance decomposition did not reproduce the production query")
            dst = cached[budget]
            for key, value in (("covariance", covariance), ("mean", mean), ("base", base), ("jacobian", jacobian),
                               ("error", pred - target), ("prior_error", prior_mean - target)):
                dst[key].append(value.numpy())
    cache = {budget: {key: np.concatenate(values) for key, values in item.items()} for budget, item in cached.items()}
    for values in cache.values():
        if any(not np.isfinite(value).all() for value in values.values()):
            raise ValueError(f"Nonfinite {split} query input or output")
        if np.linalg.eigvalsh(values["covariance"]).min() < -1e-7:
            raise ValueError("Context covariance has a negative eigenvalue")
    return metadata, cache, audit


def index_strata(rows):
    groups = defaultdict(list)
    for i, (task, family, anchor, probe, _) in enumerate(rows):
        groups[task, anchor, probe].append(i)
    return {key: np.asarray(indices) for key, indices in sorted(groups.items())}


def shuffle_by_family(rows, strata, split):
    """Derange within evidence strata with donors always from another family."""
    rng = np.random.default_rng(SEED + (split == "test"))
    donor = np.full(len(rows), -1)
    for indices in strata.values():
        by_family = defaultdict(list)
        for i in indices:
            by_family[rows[i][1]].append(i)
        groups = [np.asarray(part) for part in by_family.values()]
        if len(groups) < 2 or len({len(part) for part in groups}) != 1:
            raise ValueError("Balanced, multi-family strata are required")
        routed = rng.permutation(len(groups))
        for src, other in zip(routed, np.roll(routed, 1)):
            donor[groups[src]] = rng.permutation(groups[other])
    if len(np.unique(donor)) != len(rows) or any(rows[i][1] == rows[j][1] for i, j in enumerate(donor)):
        raise ValueError("Expected a covariance permutation across initial-state families")
    return donor


def covariance_arms(covariance, rows, strata, const, donor):
    constant = np.empty_like(covariance)
    for key, indices in strata.items():
        constant[indices] = const[key]
    return covariance, constant, covariance[donor]


def gaussian_weights(tasks, drawer):
    main = np.where((tasks == drawer)[:, None], np.arange(9)[None, :] == 3, np.arange(9)[None, :] < 3)
    n = main.sum(axis=1, keepdims=True)
    return np.where(main, 1/n, .35/(9-n))[:, None, None, :]


def nll_values(error_sq, variance, weight):
    variance = np.maximum(variance, 1e-8)
    return (.5 * (np.log(2*np.pi*variance) + error_sq / variance) * weight).sum(axis=-1)


def fit_variance_scale(error_sq, base, component, weight):
    def loss(log_scale):
        return float(nll_values(error_sq, base + np.exp(log_scale) * component, weight).mean())

    grid = np.linspace(-12, 12, 13)
    for refinement in range(6):
        scores = np.asarray([loss(x) for x in grid])
        best = int(scores.argmin())
        value, log_scale = scores[best], grid[best]
        if refinement < 5:
            grid = np.linspace(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)], 7)
    return float(np.exp(log_scale)), float(value)


def summary_metrics(error_sq, variance, weight, scales, tasks, drawer):
    nll = nll_values(error_sq, variance, weight).mean(axis=(1, 2))
    std = np.sqrt(np.maximum(variance, 1e-8))
    summary = {"nll": nll}
    for level in LEVELS:
        z = NormalDist().inv_cdf((1+level)/2)
        prefix = str(round(level*100))
        summary[f"coverage{prefix}"] = choose_channels(error_sq <= (z*std)**2, tasks, drawer).mean(axis=(1, 2))
        summary[f"width{prefix}_mm"] = choose_channels(2*z*1000*std * scales[:, None, None], tasks, drawer).mean(axis=(1, 2))
    return summary


def bootstrap_keys(rows):
    by_task = defaultdict(set)
    for task, family, *_ in rows:
        by_task[task].add(family)
    by_task = dict(sorted((task, sorted(families)) for task, families in by_task.items()))
    if len({len(families) for families in by_task.values()}) != 1:
        raise ValueError("Family bootstrap expects the balanced official split")
    task_index = {task: i for i, task in enumerate(by_task)}
    family_index = {(task, family): i for task, families in by_task.items() for i, family in enumerate(families)}
    n_families = len(next(iter(by_task.values())))
    rng = np.random.default_rng(SEED)
    draws = np.stack([rng.integers(n_families, size=(DRAWS, n_families)) for _ in by_task], axis=1)
    counts = np.eye(n_families)[draws].sum(axis=2)
    locations = np.asarray([(task_index[t], family_index[t, f]) for t, f, *_ in rows])
    return locations, counts


def paired_mean(values, locations, counts):
    t, f = locations.T
    shape = counts.shape[1:]
    sums = np.zeros(shape)
    observations = np.zeros(shape)
    np.add.at(sums, (t, f), values)
    np.add.at(observations, (t, f), 1)
    averages = sums / observations
    draws = (counts * averages).sum(axis=(1, 2)) / np.prod(shape)
    return averages.mean(), draws


def ci_report(point, draws):
    finite = draws[np.isfinite(draws)]
    return {"point": float(point) if np.isfinite(point) else None,
            "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else None}


def risk_ranking(scores, risk, strata, locations, counts, *, binary):
    tasks, families = counts.shape[1:]
    den = np.zeros((tasks, families, families))
    num = {name: np.zeros_like(den) for name in scores}
    for indices in strata.values():
        indices = np.asarray(indices)
        task_ids = locations[indices, 0]
        family_ids = locations[indices, 1]
        y = risk[indices]
        positive = (y[:, None] > 0) & (y[None, :] <= 0) if binary else y[:, None] > y[None, :]
        a, b = np.nonzero(positive)
        key = task_ids[a], family_ids[a], family_ids[b]
        np.add.at(den, key, 1)
        for name, score in scores.items():
            difference = score[indices[a]] - score[indices[b]]
            np.add.at(num[name], key, (difference > 0) + .5 * (difference == 0))

    draws_den = np.einsum("rtf,tfg,rtg->r", counts, den, counts, optimize=True)
    output, all_draws = {}, {}
    for name, array in num.items():
        draw_sum = np.einsum("rtf,tfg,rtg->r", counts, array, counts, optimize=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            all_draws[name] = draw_sum/draws_den
        total = den.sum()
        point = array.sum()/total if total else np.nan
        output[name] = ci_report(point, all_draws[name])
    true = "trace_p"
    for arm in ("shuffled_trace_p", "negative_mean_shift"):
        a, b = output[true]["point"], output[arm]["point"]
        output[f"{true}_minus_{arm}"] = ci_report(a-b if a is not None else np.nan, all_draws[true]-all_draws[arm])
    return {"compared_pairs": int(den.sum()), "scores": output}


def reliability(variance, squared_error, scales, tasks, drawer):
    variance_mm = variance * (scales[:, None, None] * 1000) ** 2
    per_row_var = choose_channels(variance_mm, tasks, drawer).mean(axis=(1, 2))
    per_row_error = choose_channels(squared_error, tasks, drawer).mean(axis=(1, 2))
    bins = np.array_split(np.argsort(per_row_var, kind="stable"), 5)
    return [{"probes": len(ids), "rmv_mm": float(np.sqrt(per_row_var[ids].mean())),
             "rmse_mm": float(np.sqrt(per_row_error[ids].mean()))}
            for ids in bins]


def evaluate(cache, rows, task_names, observation_scale, prior_covariance, drawer, split, writer, dev_fit=None):
    tasks = np.asarray([row[0] for row in rows])
    scales = observation_scale[tasks].astype(np.float64)
    weight = gaussian_weights(tasks, drawer)
    strata = index_strata(rows)
    donor = shuffle_by_family(rows, strata, split)
    strict = defaultdict(list)
    for i, (task, _, anchor, probe, case) in enumerate(rows):
        strict[task, anchor, probe, case].append(i)
    strict_donor = shuffle_by_family(rows, strict, split)
    locations, counts = bootstrap_keys(rows)
    fitted, reports = {}, {}
    for budget, values in cache.items():
        covariance = values["covariance"]
        error_sq = np.square(values["error"].astype(np.float64))
        physical_sq, scalar = physical_errors(values["error"].astype(np.float64), scales, tasks, drawer)
        _, prior_sq = physical_errors(values["prior_error"].astype(np.float64), scales, tasks, drawer)
        risk = (scalar[..., -1] - prior_sq[..., -1]).mean(axis=1)
        if dev_fit is None:
            const = {key: covariance[ids].mean(axis=0) for key, ids in strata.items()}
        else:
            const = dev_fit[budget]["constant"]
        actual, constant, swapped = covariance_arms(covariance, rows, strata, const, donor)
        component = {name: project(values["jacobian"], matrix).astype(np.float64)
                     for name, matrix in (("actual", actual), ("constant", constant), ("shuffled", swapped))}
        base = values["base"].astype(np.float64)
        if dev_fit is None:
            scale_a, dev_a = fit_variance_scale(error_sq, base, component["actual"], weight)
            scale_c, dev_c = fit_variance_scale(error_sq, base, component["constant"], weight)
            fitted[budget] = {"constant": const, "actual_scale": scale_a, "constant_scale": scale_c,
                              "actual_dev_nll": dev_a, "constant_dev_nll": dev_c}
        else:
            scale_a, scale_c = (dev_fit[budget][k] for k in ("actual_scale", "constant_scale"))
        arms = {
            "actual_raw": base+component["actual"], "shuffled_raw": base+component["shuffled"],
            "actual_calibrated": base+scale_a*component["actual"],
            "constant_calibrated": base+scale_c*component["constant"],
            "shuffled_calibrated": base+scale_a*component["shuffled"], "base_only": base,
        }
        metrics = {name: summary_metrics(error_sq, var, weight, scales, tasks, drawer) for name, var in arms.items()}
        contrasts = {}
        for comparison, better in (("shuffled_raw", "actual_raw"), ("constant_calibrated", "actual_calibrated"),
                                   ("shuffled_calibrated", "actual_calibrated"), ("actual_raw", "actual_calibrated")):
            a, b = metrics[comparison], metrics[better]
            contrasts[f"{comparison}_minus_{better}"] = {
                key: ci_report(*paired_mean(a[key]-b[key], locations, counts))
                for key in ("nll", "coverage95", "width95_mm")
            }
        trace = np.einsum("ij,bji->b", np.linalg.inv(prior_covariance), covariance) / covariance.shape[-1]
        shift = np.linalg.norm(values["mean"], axis=-1)
        rank_scores = {"trace_p": trace, "shuffled_trace_p": trace[donor], "negative_mean_shift": -shift}
        strict_scores = {**rank_scores, "shuffled_trace_p": trace[strict_donor]}
        reports[budget] = {
            "common_mean": {"target_rmse_mm": float(np.sqrt(scalar.mean())),
                            "endpoint_rmse_mm": float(np.sqrt(scalar[..., -1].mean())),
                            "prior_endpoint_rmse_mm": float(np.sqrt(prior_sq[..., -1].mean()))},
            "covariance_scales": {"actual": scale_a, "constant": scale_c, "shuffled": scale_a},
            "scores": {name: {key: float(arr.mean()) for key, arr in item.items()} for name, item in metrics.items()},
            "paired_differences": contrasts,
            "reliability": {name: reliability(arms[name], physical_sq, scales, tasks, drawer) for name in metrics},
            "rank_risk": {"harmful_probes": int((risk > 0).sum()), "total_probes": len(risk),
                          "conditional_harm_auc": risk_ranking(rank_scores, risk, strata, locations, counts, binary=True),
                          "conditional_continuous_concordance": risk_ranking(rank_scores, risk, strata, locations, counts, binary=False),
                          "exact_physics_harm_auc": risk_ranking(strict_scores, risk, strict, locations, counts, binary=True)},
        }
        for i, (task, family, anchor, probe, case) in enumerate(rows):
            writer.writerow([split, budget, task_names[task], family, anchor, probe, case,
                             rows[donor[i]][1], rows[donor[i]][4], trace[i], trace[donor[i]], shift[i], risk[i],
                             scalar[i, :, -1].mean(), prior_sq[i, :, -1].mean(),
                             *(metrics[a][m][i] for a in ("actual_raw", "actual_calibrated",
                                "constant_calibrated", "shuffled_calibrated") for m in ("nll", "coverage95", "width95_mm"))])
        print(split, budget, "scores", {key: round(value["nll"], 6) for key, value in reports[budget]["scores"].items()},
              "harm count", reports[budget]["rank_risk"]["harmful_probes"], flush=True)
    return reports, fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(exist_ok=True)
    if (args.output/"summary.json").exists() or (args.output/"by_probe.csv").exists():
        raise ValueError("Output already contains an experiment")
    started = perf_counter()
    protocol = read_json(args.suite/"heldout-test"/"protocol.json")
    base_run = next(row for row in protocol["runs"] if row["name"] == "gpu0-baseline")
    entry = base_run["checkpoints"]["best"]
    path = Path(entry["path"])
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Frozen baseline checkpoint digest mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    split = saved["splits"]
    data = JointData(args.dataset, split["task_names"], split_seed=split["split_seed"],
                     validation_fraction=split["validation_fraction"], test_fraction=split["test_fraction"])
    if data.manifest_sha256 != protocol["manifest_sha256"] or data.splits != split["families"]:
        raise ValueError("Dataset or family split differs from the frozen evaluation")
    model = LiberoJointFilter(saved["observation_location"], saved["observation_scale"],
                              saved["observation_noise_std"], hidden_size=saved["hidden_size"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    drawer = data.task_names.index(DRAWER_TASK)
    observation_scale = model.observation_scale.numpy()
    prior_covariance = model._context_covariance.numpy()
    results = {"checkpoint": entry, "manifest_sha256": data.manifest_sha256, "device": "cpu", "threads": args.threads,
               "budgets": BUDGETS, "primary_budget": 16, "bootstrap": {"seed": SEED, "draws": DRAWS, "unit": "initial family",
               "strata": "task"}, "risk_strata": ["task", "anchor", "probe_variant", "feedback_budget"],
               "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
               "tuning": "Stratum mean P and separate NLL scale on dev. Shuffled uses actual scale. Fixed matched posterior mean.",
               "risk_definition": "Mean over two fixed query branches of matched-minus-prior endpoint squared error (mm^2).",
               "split_sizes": {}, "splits": {}, "decomposition_audit": {}}
    csv_path = args.output/"by_probe.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "budget", "task", "family", "anchor", "probe", "physics_case", "shuffle_donor_family",
                         "shuffle_donor_case", "trace_p", "shuffled_trace_p", "mean_shift", "risk_error_difference_mm2",
                         "matched_endpoint_squared_error_mm2", "prior_endpoint_squared_error_mm2",
                         *(f"{arm}_{metric}" for arm in ("actual_raw", "actual_calibrated", "constant_calibrated",
                           "shuffled_calibrated") for metric in ("nll", "coverage95", "width95_mm"))])
        fitted = None
        for key in ("validation", "test"):
            rows, cache, audit = collect(model, data, key, args.batch_size, drawer)
            reports, new_fit = evaluate(cache, rows, data.task_names, observation_scale, prior_covariance, drawer, key, writer, fitted)
            results["splits"][key] = reports
            results["decomposition_audit"][key] = audit
            results["split_sizes"][key] = {"families": len({(t, f) for t, f, *_ in rows}), "probes": len(rows),
                                          "query_steps_per_method": len(rows)*2*32}
            production = read_json(args.suite/("gpu0-baseline/evaluation-validation.json" if key == "validation"
                                   else "heldout-test/gpu0-baseline/best/evaluation-test.json"))
            actual = reports[16]["scores"]["actual_raw"]["nll"]
            reference = production[key]["query"]["matched"]["nll"]
            results["decomposition_audit"][key]["production_matched_nll_error"] = actual-reference
            if abs(actual-reference) >= 5e-6:
                raise ValueError(f"Reconstructed {key} matched NLL disagrees with production")
            if key == "validation":
                fitted = new_fit
                model_doc = {k: {**{name: value for name, value in fit.items() if name != "constant"},
                                "constant": [{"task": data.task_names[t], "anchor": a, "probe": p, "matrix": x.tolist()}
                                             for (t,a,p),x in fit["constant"].items()]}
                             for k, fit in fitted.items()}
                json_write(args.output/"development-fitted-controls.json", model_doc)
            del cache
    results["elapsed_seconds"] = perf_counter()-started
    json_write(args.output/"summary.json", results)
    print("Wrote", args.output/"summary.json", flush=True)


if __name__ == "__main__":
    main()
