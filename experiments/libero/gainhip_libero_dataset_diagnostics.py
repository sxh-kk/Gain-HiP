"""Summarize measured same-action effects in one LIBERO collection split."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_scene import LiberoScene
from experiments.libero.gainhip_libero_train_data import LiberoEpisodeDataset


QUANTILES = (0.25, 0.5, 0.75, 0.9)
METRIC_NAMES = ("target_position_mm", "eef_position_mm", "observation_noise_scaled_l2")


def _field(archive, name, shape, path, *, boolean=False):
    values = archive[name]
    if values.shape != shape or not np.isfinite(values).all() or (boolean and values.dtype != np.bool_):
        raise ValueError(f"Invalid {name} in {path}, expected shape {shape}")
    return values


def _read_shard(path, dataset, cases):
    phases, count = len(protocol.PHASES), len(cases)
    obs_size, truth_size = len(dataset.observation_names), len(LiberoScene.truth_names)
    horizons = (
        ("history", len(protocol.HISTORY_NAMES), protocol.HISTORY_STEPS),
        ("query", len(dataset.query_names), protocol.QUERY_STEPS),
    )
    with np.load(path, allow_pickle=False) as archive:
        if archive["manifest_sha256"].item() != dataset.manifest_sha256:
            raise ValueError(f"LIBERO manifest provenance mismatch in {path}")
        if (
            tuple(archive["observation_names"].tolist()) != dataset.observation_names
            or tuple(archive["truth_names"].tolist()) != LiberoScene.truth_names
            or not np.array_equal(archive["observation_noise_std"], dataset.observation_noise_std)
        ):
            raise ValueError(f"LIBERO sensor or truth schema mismatch in {path}")
        for field, key in (("physics_ids", "id"), ("physics_gain", "gain"),
                           ("physics_factor", "factor"), ("physics_held_out", "held_out")):
            if not np.array_equal(archive[field], [case[key] for case in cases]):
                raise ValueError(f"LIBERO physics assignment mismatch for {field} in {path}")
        arrays = {"nominal_success": _field(archive, "nominal_success", (), path, boolean=True).item()}
        for kind, variants, steps in horizons:
            branch_shape = (phases, count, variants)
            action = _field(archive, f"{kind}_action", (*branch_shape, steps, 7), path)
            observation = _field(archive, f"{kind}_observation", (*branch_shape, steps + 1, obs_size), path)
            truth = _field(archive, f"{kind}_truth", (*branch_shape, steps + 1, truth_size), path)[..., :obs_size]
            if not np.array_equal(action, np.broadcast_to(action[:, :1], action.shape)):
                raise ValueError(f"Issued {kind} actions differ across physics in {path}")
            initial = truth[..., 0, :]
            if not np.array_equal(initial, np.broadcast_to(initial[:, :1], initial.shape)):
                raise ValueError(f"Clean {kind} starts differ across physics in {path}")
            arrays[f"{kind}_truth"] = truth
            arrays[f"{kind}_observation"] = observation
            if kind == "query":
                for key in ("engaged", "success"):
                    arrays[key] = _field(archive, f"query_{key}", (*branch_shape, steps + 1), path, boolean=True)
            if kind == "history" and dataset.split == "test":
                ids = archive["state_perturbed_physics_ids"].tolist()
                case_axes = {case["id"]: axis for axis, case in enumerate(cases)}
                nominal = next(case["id"] for case in cases if case["gain"] == case["factor"] == 1)
                held_out = next(case["id"] for case in cases if case["held_out"])
                if len(ids) != 2 or set(ids) != {nominal, held_out}:
                    raise ValueError(f"Invalid speed-pair IDs in {path}")
                axes = [case_axes[case_id] for case_id in ids]
                speed_action = _field(archive, "state_perturbed_action", (phases, 2, 1, steps, 7), path)
                speed_truth = _field(archive, "state_perturbed_truth", (phases, 2, 1, steps + 1, truth_size), path)
                speed_truth = speed_truth[:, :, 0, :, :obs_size]
                if (
                    not np.array_equal(speed_action[:, :, 0], np.take(action[:, :, 0], axes, axis=1))
                    or not np.array_equal(speed_truth[:, :, 0], np.take(truth[:, :, 0, 0], axes, axis=1))
                ):
                    raise ValueError(f"Speed perturbation changed issued actions or initial pose in {path}")
                arrays["speed_delta"] = speed_truth[:, :, -1] - np.take(truth[:, :, 0, -1], axes, axis=1)
                arrays["speed_levels"] = tuple("nominal" if case_id == nominal else "held_out" for case_id in ids)
    return arrays


def _magnitudes(delta, noise):
    return np.stack((
        1000 * np.linalg.norm(delta[..., :3], axis=-1),
        1000 * np.linalg.norm(delta[..., 4:7], axis=-1),
        np.linalg.norm(delta / noise, axis=-1),
    ), axis=-1).reshape(-1, len(METRIC_NAMES))


def _quantiles(parts):
    array = np.concatenate(parts, axis=0)
    summaries = np.quantile(array, QUANTILES, axis=0)
    return {"pairs": len(array), **{name: values.tolist() for name, values in zip(METRIC_NAMES, summaries.T)}}


def _candidate_coverage(success, engaged):
    return Counter(
        candidates=int(np.prod(success.shape[:-1])),
        success_at_start=int(np.count_nonzero(success[..., 0])),
        success_after_start=int(np.count_nonzero(success[..., 1:].any(axis=-1))),
        success_at_endpoint=int(np.count_nonzero(success[..., -1])),
        contact_after_start=int(np.count_nonzero(engaged[..., 1:].any(axis=-1))),
    )


def summarize_split(root, split, *, tasks=None, allow_partial=False):
    dataset = LiberoEpisodeDataset(root, split, tasks=tasks, allow_partial=allow_partial)
    noise = dataset.observation_noise_std
    initial_ids = dataset.manifest["splits"]["test" if split == "openwam" else split]
    records = {}
    for task in dataset.tasks:
        cases = protocol.physics_cases(dataset.manifest["factors"][task], split)
        nominal = next(axis for axis, case in enumerate(cases) if case["gain"] == case["factor"] == 1)
        contrasts = []
        for axis, case in enumerate(cases):
            if case["factor"] == 1 and case["gain"] != 1:
                contrasts.append((axis, "command_gain", str(case["gain"])))
            if case["gain"] == 1 and case["factor"] != 1:
                contrasts.append((axis, "physical_factor", str(case["factor"])))
        by_phase = {}
        for phase in protocol.PHASES:
            by_phase[phase] = {
                "measurements": defaultdict(list), "query_all": Counter(), "query_nominal": Counter(),
            }
        loaded = nominal_successes = 0
        for initial_id in initial_ids:
            path = dataset.root / dataset.source / split / task / f"init-{initial_id:02d}.npz"
            if allow_partial and not path.is_file():
                continue
            arrays = _read_shard(path, dataset, cases)
            loaded += 1
            nominal_successes += int(arrays["nominal_success"])
            for phase_index, phase in enumerate(protocol.PHASES):
                phase_record = by_phase[phase]
                measures = phase_record["measurements"]
                for horizon in ("history", "query"):
                    end = arrays[f"{horizon}_truth"][phase_index, :, :, -1]
                    observed = arrays[f"{horizon}_observation"][phase_index, nominal, :, -1]
                    measures[(horizon, "measurement_noise", "nominal")].append(_magnitudes(observed - end[nominal], noise))
                    for axis, intervention, level in contrasts:
                        measures[(horizon, intervention, level)].append(_magnitudes(end[axis] - end[nominal], noise))
                if split == "test":
                    for level, delta in zip(arrays["speed_levels"], arrays["speed_delta"][phase_index]):
                        measures[("history", "initial_speed", level)].append(_magnitudes(delta, noise))
                success, engaged = arrays["success"][phase_index], arrays["engaged"][phase_index]
                phase_record["query_all"].update(_candidate_coverage(success, engaged))
                phase_record["query_nominal"].update(_candidate_coverage(success[nominal], engaged[nominal]))

        phases = {}
        for phase, group in by_phase.items():
            effects = {"history": {}, "query": {}}
            for (horizon, intervention, level), parts in sorted(group["measurements"].items()):
                effects[horizon].setdefault(intervention, {})[level] = _quantiles(parts)
            phases[phase] = {
                "effects": effects,
                "query_coverage": {"all": dict(group["query_all"]), "nominal": dict(group["query_nominal"])},
            }
        records[task] = {
            "shards": loaded, "expected_shards": len(initial_ids), "nominal_rollout_successes": nominal_successes,
            "anchor_phases": phases,
        }
    return {
        "split": split, "policy_source": dataset.source, "manifest_sha256": dataset.manifest_sha256,
        "shards": sum(record["shards"] for record in records.values()),
        "expected_shards": sum(record["expected_shards"] for record in records.values()),
        "smoke_only": bool(dataset.manifest.get("smoke_only", False)),
        "quantiles": QUANTILES,
        "endpoint_control_steps": {"history": protocol.HISTORY_STEPS, "query": protocol.QUERY_STEPS},
        "observation_noise_std": dict(zip(dataset.observation_names, noise.tolist())),
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/libero_gainhip_v1"))
    parser.add_argument("--split", required=True, choices=(*protocol.SPLITS, "openwam"))
    parser.add_argument("--tasks", nargs="+", choices=protocol.TASK_NAMES)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = summarize_split(args.dataset, args.split, tasks=args.tasks, allow_partial=args.allow_partial)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
