"""Physical prediction, calibration, and paired adaptation metrics for LIBERO."""

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol


MILLIMETERS_PER_METER = 1000.0
NORMAL_95_RADIUS = 1.959963984540054
DRAWER_TASK = "open_the_middle_drawer_of_the_cabinet"


def _column(meta, name, length, dtype=None):
    values = np.asarray(meta[name], dtype=dtype)
    if values.shape != (length,):
        raise ValueError(f"Expected one {name} per history, got {values.shape}")
    return values


def _task_names(meta, length):
    key = "task" if "task" in meta else "task_id"
    values = _column(meta, key, length)
    if np.issubdtype(values.dtype, np.integer):
        names = np.asarray(protocol.TASK_NAMES)
        if np.any((values < 0) | (values >= len(names))):
            raise ValueError("Unknown LIBERO task ID in evaluation metadata")
        return names[values]
    return values.astype(str)


def _target_channels(tasks):
    drawer = tasks == DRAWER_TASK
    return np.column_stack((np.repeat((~drawer)[:, None], 3, axis=1), drawer))


def _prediction_mean(mean):
    mean = np.asarray(mean, dtype=np.float64)
    if mean.ndim != 4 or mean.shape[-2:] != (protocol.QUERY_STEPS, 9):
        raise ValueError(f"Expected predictions [history, query, {protocol.QUERY_STEPS}, 9], got {mean.shape}")
    if not 1 <= mean.shape[1] <= len(protocol.QUERY_NAMES) or not np.isfinite(mean).all():
        raise ValueError("Expected finite predictions for the canonical LIBERO query actions")
    return mean


def _after_initial_frame(values, shape, name):
    values = np.asarray(values, dtype=np.float64)
    expected = (*shape[:2], shape[2] + 1)
    if values.ndim != 4 or values.shape[:3] != expected or values.shape[-1] < shape[-1]:
        raise ValueError(f"{name} must include the initial frame and nine observation channels, got {values.shape}")
    values = values[:, :, 1:, :4]
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite target coordinates in {name}")
    return values


def _squared_target_distance(residual_mm, channels):
    return (np.square(residual_mm) * channels[:, None, None, :]).sum(axis=-1)


def endpoint_squared_errors(mean, query_truth, meta):
    """Return per-history, per-query terminal squared Euclidean error in mm²."""
    mean = _prediction_mean(mean)
    truth = _after_initial_frame(query_truth, mean.shape, "query_truth")
    channels = _target_channels(_task_names(meta, len(mean)))
    error = (mean[:, :, -1, :4] - truth[:, :, -1]) * MILLIMETERS_PER_METER
    return (np.square(error) * channels[:, None, :]).sum(axis=-1)


def _groups(meta, tasks, query_count):
    n = len(tasks)
    held_out = _column(meta, "held_out", n, bool)
    perturbed = _column(meta, "state_perturbed", n, bool)
    anchors = _column(meta, "anchor_id", n, int)
    physics = _column(meta, "physics_id", n, int)
    reverse = np.asarray(protocol.QUERY_NAMES[:query_count]) == "reverse_resume"
    standard = ~perturbed[:, None]
    matched = np.isin(tasks, protocol.REPRESENTATIVE_TASKS) & np.isin(physics, (9, 10, 13, 14))
    return {
        "seen_physics": np.broadcast_to(~held_out[:, None] & standard, (n, query_count)),
        "held_out_physics": np.broadcast_to(held_out[:, None] & standard, (n, query_count)),
        "seen_query": ~reverse & standard,
        "reverse_query": reverse & standard,
        "held_out_reverse": held_out[:, None] & reverse & standard,
        "before_contact": np.broadcast_to(anchors[:, None] == 0, (n, query_count)),
        "engaged": np.broadcast_to(anchors[:, None] == 1, (n, query_count)),
        "unperturbed": np.broadcast_to(~perturbed[:, None], (n, query_count)),
        "state_perturbed": np.broadcast_to(perturbed[:, None], (n, query_count)),
        "openwam_matched": matched[:, None] & ~reverse & standard,
    }


def _pairs(keys, reference, changed):
    lookup = {}
    for row in np.flatnonzero(reference):
        key = keys[row]
        if key in lookup:
            raise ValueError("Multiple evaluation reference histories share the same pairing key")
        lookup[key] = row
    rows = [row for row in np.flatnonzero(changed) if keys[row] in lookup]
    references = [lookup[keys[row]] for row in rows]
    return np.asarray(rows, dtype=np.intp), np.asarray(references, dtype=np.intp)


def _matched_rows(meta, tasks):
    n = len(tasks)
    initial = _column(meta, "initial_id", n)
    anchors = _column(meta, "anchor_id", n)
    physics = _column(meta, "physics_id", n)
    histories = _column(meta, "history_id", n)
    perturbed = _column(meta, "state_perturbed", n, bool)
    gains = _column(meta, "gain", n, float)
    factors = _column(meta, "factor", n, float)
    sources = _column(meta, "policy_source", n) if "policy_source" in meta else np.full(n, "")
    if not np.isfinite(gains).all() or not np.isfinite(factors).all():
        raise ValueError("Physics gains and factors must be finite")
    nominal_gain = np.isclose(gains, 1.0, rtol=0, atol=1e-8)
    nominal_factor = np.isclose(factors, 1.0, rtol=0, atol=1e-8)
    nominal = nominal_gain & nominal_factor
    physics_keys = list(zip(tasks, sources, initial, anchors, histories, perturbed))
    speed_keys = list(zip(tasks, sources, initial, anchors, histories, physics))
    gain_keys = list(zip(tasks, sources, initial, anchors, histories, perturbed, factors))
    factor_keys = list(zip(tasks, sources, initial, anchors, histories, perturbed, gains))
    return {
        "intervention_response": _pairs(physics_keys, nominal, ~nominal),
        "gain_response_at_fixed_factor": _pairs(gain_keys, nominal_gain, ~nominal_gain),
        "factor_response_at_fixed_gain": _pairs(factor_keys, nominal_factor, ~nominal_factor),
        "speed_false_adaptation": _pairs(speed_keys, ~perturbed, perturbed),
    }


def _mean_or_none(values):
    return float(np.mean(values)) if values.size else None


def _rms_or_none(squared):
    return float(np.sqrt(np.mean(squared))) if squared.size else None


def _prediction_report(mask, error, nll, covered, width):
    return {
        "query_count": int(mask.sum()),
        "trajectory_rmse_mm": _rms_or_none(error[mask]),
        "endpoint_rmse_mm": _rms_or_none(error[..., -1][mask]),
        "noisy_marginal_nll_mm": _mean_or_none(nll[mask]),
        "noisy_marginal_95_coverage": _mean_or_none(covered[mask]),
        "noisy_marginal_95_width_mm": _mean_or_none(width[mask]),
        "endpoint_noisy_marginal_nll_mm": _mean_or_none(nll[..., -1][mask]),
        "endpoint_noisy_marginal_95_coverage": _mean_or_none(covered[..., -1][mask]),
        "endpoint_noisy_marginal_95_width_mm": _mean_or_none(width[..., -1][mask]),
    }


def _pair_distances(means, targets, channels, indices):
    rows, references = indices
    prediction_delta = means[rows] - means[references]
    truth_delta = targets[rows] - targets[references]
    squared_error = _squared_target_distance(prediction_delta - truth_delta, channels[rows])
    predicted = _squared_target_distance(prediction_delta, channels[rows])
    truth = _squared_target_distance(truth_delta, channels[rows])
    return rows, squared_error, predicted, truth


def _pair_report(distances, masks):
    rows, squared_error, predicted, truth = distances
    reports = {}
    for name, mask in masks.items():
        paired = mask[rows]
        reports[name] = {
            "query_pairs": int(paired.sum()),
            "trajectory_response_rmse_mm": _rms_or_none(squared_error[paired]),
            "endpoint_response_rmse_mm": _rms_or_none(squared_error[..., -1][paired]),
            "trajectory_predicted_response_rms_mm": _rms_or_none(predicted[paired]),
            "endpoint_predicted_response_rms_mm": _rms_or_none(predicted[..., -1][paired]),
            "trajectory_true_response_rms_mm": _rms_or_none(truth[paired]),
            "endpoint_true_response_rms_mm": _rms_or_none(truth[..., -1][paired]),
        }
    return reports


def summarize_predictions(mean, variance, query_truth, query_observations, meta):
    """Score physical-meter means and m² marginals against truth and noisy observations.

    XYZ scores use Euclidean distance, and drawer scores use opening alone.
    NLL and coverage are coordinate-marginal scores for the injected observations.
    Both target arrays contain time zero, which is excluded from every score.
    """
    mean = _prediction_mean(mean)
    variance = np.asarray(variance, dtype=np.float64)
    if variance.shape != mean.shape or np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("Expected positive finite measurement marginal variances matching the prediction shape")
    truth = _after_initial_frame(query_truth, mean.shape, "query_truth") * MILLIMETERS_PER_METER
    observations = _after_initial_frame(query_observations, mean.shape, "query_observations") * MILLIMETERS_PER_METER
    tasks = _task_names(meta, len(mean))
    channels = _target_channels(tasks)
    means_mm = mean[..., :4] * MILLIMETERS_PER_METER
    variance_mm2 = variance[..., :4] * MILLIMETERS_PER_METER**2
    error = _squared_target_distance(means_mm - truth, channels)
    observed_error = observations - means_mm
    radius = NORMAL_95_RADIUS * np.sqrt(variance_mm2)
    coordinate_mask = channels[:, None, None, :]
    nll_coordinates = 0.5 * (np.log(2.0 * np.pi * variance_mm2) + np.square(observed_error) / variance_mm2)
    coordinates = coordinate_mask.sum(axis=-1)
    nll = (nll_coordinates * coordinate_mask).sum(axis=-1) / coordinates
    covered = ((np.abs(observed_error) <= radius) * coordinate_mask).sum(axis=-1) / coordinates
    width = (2.0 * radius * coordinate_mask).sum(axis=-1) / coordinates

    all_queries = np.ones(error.shape[:2], dtype=bool)
    groups = _groups(meta, tasks, mean.shape[1])
    task_masks = {task: all_queries & (tasks[:, None] == task) for task in np.unique(tasks)}
    pair_masks = {"overall": all_queries, **groups}
    paired_distances = {
        name: _pair_distances(means_mm, truth, channels, rows)
        for name, rows in _matched_rows(meta, tasks).items()
    }

    def report(mask):
        return _prediction_report(mask, error, nll, covered, width)

    def comparisons(masks):
        return {key: _pair_report(distances, masks) for key, distances in paired_distances.items()}

    return {
        "overall": report(groups["unperturbed"]),
        "groups": {key: report(mask) for key, mask in groups.items()},
        "by_task": {
            task: {
                "overall": report(task_mask & groups["unperturbed"]),
                "groups": {key: report(mask & task_mask) for key, mask in groups.items()},
                **comparisons({key: mask & task_mask for key, mask in pair_masks.items()}),
            }
            for task, task_mask in task_masks.items()
        },
        **comparisons(pair_masks),
    }


def _rmse_pair_summary(mse, bootstrap, query_count, initial_count):
    full, ablated = np.sqrt(mse) if mse is not None else (None, None)
    interval = None
    if bootstrap is not None:
        scores = np.sqrt(bootstrap)
        interval = np.quantile(scores[:, 1] - scores[:, 0], (0.025, 0.975)).tolist()
    return {
        "query_pairs": int(query_count),
        "initial_clusters": int(initial_count),
        "full_rmse_mm": float(full) if full is not None else None,
        "ablated_rmse_mm": float(ablated) if ablated is not None else None,
        "rmse_reduction_mm": float(ablated - full) if mse is not None else None,
        "rmse_reduction_95_interval_mm": interval,
    }


def paired_endpoint_rmse(full_squared, ablated_squared, meta, *, mask=None, seed=0, bootstrap_samples=2000):
    """Resample paired initial states within tasks using mm² terminal errors.

    Each initial state has equal weight within its task. Each represented task
    has equal weight overall. Positive reductions favor the complete model.
    """
    full = np.asarray(full_squared, dtype=np.float64)
    ablated = np.asarray(ablated_squared, dtype=np.float64)
    if full.ndim != 2 or full.shape != ablated.shape:
        raise ValueError("Endpoint squared errors must be matching [history, query] arrays")
    if mask is None:
        include = np.ones(full.shape, dtype=bool)
    else:
        include = np.asarray(mask, dtype=bool)
        if include.shape == full.shape[:1]:
            include = np.broadcast_to(include[:, None], full.shape)
        if include.shape != full.shape:
            raise ValueError("Expected a per-history or per-query endpoint bootstrap mask")
    if bootstrap_samples < 0:
        raise ValueError("Bootstrap sample count must be nonnegative")
    pairs = np.stack((full, ablated), axis=-1)
    if not np.isfinite(pairs[include]).all() or np.any(pairs[include] < 0):
        raise ValueError("Selected squared errors must be finite and nonnegative")

    tasks = _task_names(meta, len(full))
    initial = _column(meta, "initial_id", len(full))
    rng = np.random.default_rng(seed)
    task_mse, task_draws, task_reports = [], [], {}
    clusters = 0
    for task in np.unique(tasks):
        selected = include & (tasks[:, None] == task)
        ids = np.unique(initial[np.any(selected, axis=1)])
        if not len(ids):
            task_reports[task] = _rmse_pair_summary(None, None, 0, 0)
            continue
        grouped = np.stack([pairs[selected & (initial[:, None] == index)].mean(axis=0) for index in ids])
        clusters += len(grouped)
        mse = grouped.mean(axis=0)
        draws = None
        if len(grouped) >= 2 and bootstrap_samples >= 2:
            sampled = rng.integers(len(grouped), size=(bootstrap_samples, len(grouped)))
            draws = grouped[sampled].mean(axis=1)
            task_draws.append(draws)
        task_mse.append(mse)
        task_reports[task] = _rmse_pair_summary(mse, draws, selected.sum(), len(grouped))

    estimate = np.mean(task_mse, axis=0) if task_mse else None
    bootstrap = np.mean(task_draws, axis=0) if task_draws and len(task_draws) == len(task_mse) else None
    return {
        **_rmse_pair_summary(estimate, bootstrap, include.sum(), clusters),
        "by_task": task_reports,
    }


def paired_query_nll_gains(query_by_family, *, complete):
    """Summarize lower-is-better NLL gains with families paired within each task.

    Give families equal weight within a task and give represented tasks equal
    weight. Keep point estimates for partial evaluation, but only compute
    intervals for a complete evaluation with at least two families per task.
    """
    conditions = ("prior", "matched", "swapped")
    names = ("prior_minus_matched_nll", "swapped_minus_matched_nll")
    seed, samples = 137, 10000
    quantiles = (0.025, 0.975)
    gains_by_family, task_gains = {}, []
    for task, families in sorted(query_by_family.items()):
        gains_by_family[task] = family_gains = {}
        grouped = []
        for family, scores in sorted(families.items()):
            context = f"{task}/{family}"
            try:
                counts = [scores[condition]["predictions"] for condition in conditions]
                nll = [float(scores[condition]["nll"]) for condition in conditions]
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Invalid prior, matched, or swapped query scores for {context}") from error
            if (any(not isinstance(count, (int, np.integer)) or isinstance(count, bool) for count in counts)
                    or counts[0] <= 0 or len(set(counts)) != 1):
                raise ValueError(f"Paired query scores need equal positive prediction counts for {context}")
            gains = (nll[0] - nll[1], nll[2] - nll[1])
            if not np.isfinite(nll).all() or not np.isfinite(gains).all():
                raise ValueError(f"Nonfinite paired query NLL for {context}")
            family_gains[family] = dict(zip(names, gains))
            grouped.append(gains)
        if grouped:
            task_gains.append(np.asarray(grouped, dtype=np.float64))

    families_per_task = {task: len(families) for task, families in gains_by_family.items()}
    estimates = np.mean([grouped.mean(axis=0) for grouped in task_gains], axis=0) if task_gains else (None, None)
    intervals = None
    if complete and min(families_per_task.values(), default=0) >= 2:
        rng = np.random.default_rng(seed)
        task_draws = []
        for grouped in task_gains:
            sampled = rng.integers(len(grouped), size=(samples, len(grouped)))
            task_draws.append(grouped[sampled].mean(axis=1))
        intervals = np.quantile(np.mean(task_draws, axis=0), quantiles, axis=0)
    paired_report = {
        "complete": bool(complete),
        "task_count": len(task_gains),
        "family_count": sum(families_per_task.values()),
        "families_per_task": families_per_task,
        "bootstrap": {
            "unit": "family",
            "strata": "task",
            "method": "paired_percentile",
            "seed": seed,
            "samples": samples,
            "quantiles": list(quantiles),
            "performed": intervals is not None,
        },
    }
    for index, name in enumerate(names):
        paired_report[name] = {
            "mean": float(estimates[index]) if estimates[index] is not None else None,
            "ci95": intervals[:, index].tolist() if intervals is not None else None,
        }
    return gains_by_family, paired_report
