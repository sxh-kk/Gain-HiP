"""Evaluate candidate-specific mean corrections on fixed-start drawer replays."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v2_experiment as v2_exp


TASK = "open_the_middle_drawer_of_the_cabinet"
TASK_INDEX = protocol.TASK_NAMES.index(TASK)
ANCHOR = protocol.PHASES.index("engaged")
GAIN_PROBE = v2.HISTORY_PROBES.index("gain")
GAINS = (1.0, 0.85)
FEEDBACK_STEPS = tuple(int(step) for step in v2.FEEDBACK_STEPS)
HORIZON = 32
OPENING = 3
MIN_GAP_MM = 5.0
BOOTSTRAP_SAMPLES = 10000
OUTPUT = v2_exp.OUTPUT.with_name("libero_candidate_corrections")


@dataclass
class Pools:
    initial_ids: list[int]
    reference: np.ndarray
    history_actions: np.ndarray
    history_observations: np.ndarray
    candidate_actions: np.ndarray
    opening_mm: np.ndarray
    goal_mm: np.ndarray


def freeze_protocol(args):
    sources = {}
    folders = {"v2_reference": args.v2_dataset, "independent": args.independent_dataset}
    for name, root in folders.items():
        manifest_path = root / "manifest.json"
        manifest = v1.json_read(manifest_path)
        np.testing.assert_allclose(manifest["gains"], GAINS, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(manifest["feedback_steps"], FEEDBACK_STEPS)
        sources[name] = {
            "dataset": str(root),
            "manifest_sha256": protocol.file_digest(manifest_path),
            "initial_ids": manifest["splits"]["test"][TASK],
        }
    reference = sources["v2_reference"]
    independent = sources["independent"]
    independent_manifest = v1.json_read(args.independent_dataset / "manifest.json")
    if independent_manifest["source_v2_manifest_sha256"] != reference["manifest_sha256"]:
        raise ValueError("The independent dataset must use the original v2 collection protocol")
    training_path = args.v2_dataset / "training-manifest.json"
    training = v1.json_read(training_path)["splits"]
    training_ids = training["train"][TASK] + training["validation"][TASK]
    all_v2_ids = training_ids + reference["initial_ids"]
    if set(all_v2_ids) & set(independent["initial_ids"]):
        raise ValueError("The independent initial IDs overlap with v2")
    paths = [v1.anchor_path(args.v2_dataset, "fastwam", TASK, initial) for initial in all_v2_ids]
    paths += [v1.anchor_path(args.independent_dataset, "fastwam", TASK, initial)
              for initial in independent["initial_ids"]]
    v2.check_anchor_set({TASK: paths})

    design = {
        "task": TASK,
        "anchor": protocol.PHASES[ANCHOR],
        "history_probe": v2.HISTORY_PROBES[GAIN_PROBE],
        "gains": list(GAINS),
        "damping_multiplier": 1.0,
        "history_speed_delta_m_s": 0.0,
        "feedback_steps": list(FEEDBACK_STEPS),
        "horizon": HORIZON,
        "candidate_names": list(v2.QUERY_NAMES),
        "outcome": "drawer opening at the fixed query horizon in mm",
        "decision_cost": "squared distance to target drawer opening in mm^2",
        "arms": ["zero_feedback", "common_correction", "candidate_correction"],
        "minimum_direction_gap_mm": MIN_GAP_MM,
        "minimum_winner_swap_gap_each_gain_mm": MIN_GAP_MM,
        "oracle_gain_weights": [0.5, 0.5],
        "bootstrap_unit": "original initial state with both gains and all candidates",
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "primary_split": "independent",
        "sources": sources,
        "v2_training_manifest_sha256": protocol.file_digest(training_path),
        "checkpoint_sha256": {
            str(seed): protocol.file_digest(args.checkpoints / f"seed-{seed}-full.pt")
            for seed in v2_exp.SEEDS
        },
    }
    path = args.output / "analysis-protocol.json"
    if path.exists():
        if v1.json_read(path) != design:
            raise ValueError(f"The evaluation differs from the frozen design in {path}")
    else:
        protocol.json_write(path, design)
    return design


def load_pools(source):
    root = Path(source["dataset"])
    fields = ("reference", "history_actions", "history_observations", "candidate_actions", "opening_mm", "goal_mm")
    columns = {name: [] for name in fields}
    for initial in source["initial_ids"]:
        path = root / "test" / TASK / f"init-{initial:02d}.npz"
        with np.load(path, allow_pickle=False) as shard:
            if shard["manifest_sha256"].item() != source["manifest_sha256"]:
                raise ValueError(f"Unexpected manifest for {path}")
            np.testing.assert_allclose(shard["gains"], GAINS, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(shard["feedback_steps"], FEEDBACK_STEPS)
            if shard["factors"][0] != 1.0 or shard["velocity_delta"][0] != 0.0:
                raise ValueError(f"Expected nominal damping and history speed in {path}")
            history_actions = shard["history_action"][ANCHOR, :, 0, 0, GAIN_PROBE]
            history_observations = shard["history_observation"][ANCHOR, :, 0, 0, GAIN_PROBE]
            candidates = shard["query_action"][ANCHOR, :, 0]
            truth = shard["query_truth"][ANCHOR, :, 0]
            if candidates.shape[:3] != (len(GAINS), len(v2.QUERY_NAMES), HORIZON):
                raise ValueError(f"Unexpected candidate shape in {path}")
            np.testing.assert_array_equal(history_actions[0], history_actions[1])
            np.testing.assert_array_equal(candidates[0], candidates[1])
            starts = truth[:, :, 0, :9]
            np.testing.assert_allclose(starts, np.broadcast_to(starts[0, 0], starts.shape), atol=2e-6, rtol=0)
            row = {
                "reference": shard["reference_obs"][ANCHOR],
                "history_actions": history_actions,
                "history_observations": history_observations,
                "candidate_actions": candidates[0],
                "opening_mm": truth[:, :, HORIZON, OPENING].astype(np.float64) * 1000.0,
                "goal_mm": shard["goal"][ANCHOR, OPENING] * 1000.0,
            }
        for name in fields:
            columns[name].append(row[name])
    arrays = {name: np.stack(values) for name, values in columns.items()}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise FloatingPointError(f"Non-finite observations or truth from {root}")
    return Pools(source["initial_ids"], **arrays)


@torch.no_grad()
def predict(model, pools):
    dtype = model.observation_location.dtype
    repetitions = len(GAINS)
    references = torch.as_tensor(pools.reference, dtype=dtype).repeat_interleave(repetitions, dim=0)
    actions = torch.as_tensor(pools.candidate_actions, dtype=dtype).repeat_interleave(repetitions, dim=0)
    history = [torch.as_tensor(values, dtype=dtype).flatten(0, 1)
               for values in (pools.history_actions, pools.history_observations)]
    tasks = torch.full((len(references),), TASK_INDEX, dtype=torch.long)
    mask = torch.zeros(history[1].shape[1], dtype=torch.bool)
    mask[list(FEEDBACK_STEPS)] = True
    forecasts = {}
    for name, observed in (("zero_feedback", torch.zeros_like(mask)), ("candidate_correction", mask)):
        posterior = model.filter_history(references, *history, observed, tasks)
        mean, _ = model.query_predictions(references, posterior, actions, tasks,
                                          joint_start=False, include_sensor=False)
        end = model.denormalize(mean[:, :, -1], tasks)[..., OPENING]
        forecasts[name] = end.to(torch.float64).numpy().reshape(pools.opening_mm.shape) * 1000.0
    if not all(np.isfinite(values).all() for values in forecasts.values()):
        raise FloatingPointError("Non-finite frozen model predictions")

    zero = forecasts["zero_feedback"]
    full = forecasts["candidate_correction"]
    np.testing.assert_allclose(zero[:, 0], zero[:, 1], atol=1e-6, rtol=0)
    forecasts["common_correction"] = zero + (full - zero).mean(axis=-1, keepdims=True)
    return forecasts


def pair_response(opening):
    response = opening[:, 1] - opening[:, 0]
    left, right = np.triu_indices(response.shape[-1], k=1)
    return response[:, left] - response[:, right]


def oracle(pools):
    distance = np.abs(pools.opening_mm - pools.goal_mm[:, None, None])
    cost = np.square(distance)
    best = cost.argmin(axis=-1)
    best_cost = cost.min(axis=-1)
    opposite_winner_dist = np.take_along_axis(distance, best[:, ::-1, None], axis=-1)[..., 0]
    margins = opposite_winner_dist - distance.min(axis=-1)
    swaps = best[:, 0] != best[:, 1]
    meaningful = (margins >= MIN_GAP_MM).all(axis=-1)
    blind = cost.mean(axis=1).argmin(axis=-1)
    blind_cost = np.take_along_axis(cost, blind[:, None, None], axis=-1)[..., 0]
    headroom = (blind_cost - best_cost).mean(axis=-1)
    summary = {
        "winner_swaps": int(swaps.sum()),
        "meaningful_winner_swaps": int(meaningful.sum()),
        "mean_gain_information_headroom_mm2": float(headroom.mean()),
        "winner_indices": best.tolist(),
        "swap_margins_mm": margins.tolist(),
        "meaningful_swap_initial_ids": np.asarray(pools.initial_ids)[meaningful].tolist(),
        "blind_winner_indices": blind.tolist(),
        "headroom_by_initial_mm2": headroom.tolist(),
    }
    return cost, best, meaningful, summary


def decision_results(regrets, choices, best, keep):
    if not keep.any():
        return None
    stats = v2_exp.PairedStatistics(np.full(int(keep.sum()), TASK_INDEX), samples=BOOTSTRAP_SAMPLES)
    contrasts = (("candidate_correction", "zero_feedback"),
                 ("common_correction", "zero_feedback"),
                 ("candidate_correction", "common_correction"))
    return {
        "initial_count": int(keep.sum()),
        "mean_regret_mm2": {name: float(values[keep].mean()) for name, values in regrets.items()},
        "exact_oracle_hits": {name: int((indices[keep] == best[keep]).sum()) for name, indices in choices.items()},
        "both_gains_exact_oracle_hits": {
            name: int((indices[keep] == best[keep]).all(axis=-1).sum()) for name, indices in choices.items()
        },
        "contrasts": {
            f"{arm}_vs_{baseline}": stats.contrast(regrets[arm][keep], regrets[baseline][keep], rmse=False)
            for arm, baseline in contrasts
        },
    }


def evaluate(pools, forecasts, stats, cost, best, meaningful):
    true_response = pair_response(pools.opening_mm)
    model_response = {name: pair_response(values) for name, values in forecasts.items()}
    zero = model_response["zero_feedback"]
    full = model_response["candidate_correction"]
    np.testing.assert_allclose(model_response["common_correction"], zero, atol=1e-10, rtol=0)
    large = np.abs(true_response) >= MIN_GAP_MM
    choices = {name: np.square(values - pools.goal_mm[:, None, None]).argmin(axis=-1)
               for name, values in forecasts.items()}
    regrets = {name: np.take_along_axis(cost, indices[..., None], axis=-1)[..., 0] - cost.min(axis=-1)
               for name, indices in choices.items()}
    return {
        "endpoint_rmse_full_vs_zero_mm": stats.contrast(
            np.square(forecasts["candidate_correction"] - pools.opening_mm),
            np.square(forecasts["zero_feedback"] - pools.opening_mm),
        ),
        "difference_rmse_full_vs_zero_mm": stats.contrast(
            np.square(full - true_response), np.square(zero - true_response),
        ),
        "difference_direction": {
            "pairs_above_threshold": int(large.sum()),
            "candidate_correction_correct": int(((np.sign(full) == np.sign(true_response)) & large).sum()),
        },
        "decision_all": decision_results(regrets, choices, best, np.ones(len(cost), dtype=bool)),
        "decision_meaningful_winner_swaps": decision_results(regrets, choices, best, meaningful),
        "choices": {name: indices.tolist() for name, indices in choices.items()},
        "opening_predictions_mm": {name: values.tolist() for name, values in forecasts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dataset", type=Path, default=v2.OUTPUT)
    parser.add_argument("--independent-dataset", type=Path, default=v2.ROOT / "datasets/libero_gainhip_v3/scoring")
    parser.add_argument("--checkpoints", type=Path, default=v2_exp.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare", action="store_true", help="Record the protocol without reading outcomes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    design = freeze_protocol(args)
    protocol_path = args.output / "analysis-protocol.json"
    print(f"Frozen protocol: {protocol_path}", flush=True)
    if args.prepare:
        return

    v2_manifest = v1.json_read(args.v2_dataset / "manifest.json")
    options = SimpleNamespace(dataset=args.v2_dataset, output=args.checkpoints, device=torch.device("cpu"))
    models = {seed: v2_exp.checkpoint(options, seed, "full", v2_manifest, pilot=False).eval()
              for seed in v2_exp.SEEDS}
    for name, source in design["sources"].items():
        pools = load_pools(source)
        cost, best, meaningful, oracle_summary = oracle(pools)
        stats = v2_exp.PairedStatistics(np.full(len(cost), TASK_INDEX), samples=BOOTSTRAP_SAMPLES)
        report = {
            "analysis_protocol_sha256": protocol.file_digest(protocol_path),
            "evaluator_sha256": protocol.file_digest(Path(__file__)),
            "split": name,
            "initial_ids": source["initial_ids"],
            "opening_truth_mm": pools.opening_mm.tolist(),
            "goal_mm": pools.goal_mm.tolist(),
            "oracle": oracle_summary,
            "seeds": {},
        }
        for seed, model in models.items():
            report["seeds"][str(seed)] = evaluate(pools, predict(model, pools), stats, cost, best, meaningful)
            print(f"{name}: seed {seed} evaluated on {len(cost)} paired initial states", flush=True)
        output = args.output / f"{name}.json"
        protocol.json_write(output, report)
        print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
