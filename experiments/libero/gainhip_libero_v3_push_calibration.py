"""Calibrate push-plate friction on the existing v3 development initial states."""

import argparse
import fcntl
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v2_decisions as decisions
from experiments.libero import gainhip_libero_v3_decisions as v3
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess


TASK = protocol.REPRESENTATIVE_TASKS[-1]
PHYSICS_CELL = (1, 1)
FRICTION_FACTORS = (1.075, 1.10)


def freeze_case(dataset, factor, original, original_digest):
    trial = dataset / "push-calibration" / f"friction-{factor:.3f}"
    trial.mkdir(parents=True, exist_ok=True)
    seeds = original["splits"]["dev"][TASK]
    manifest = {
        **original,
        "source_v3_development_manifest_sha256": original_digest,
        "purpose": "Intermediate friction; preserve gain, history, initial states, and FastWAM seed streams",
        "splits": {"dev": {TASK: seeds}},
        "physics_cells": [list(PHYSICS_CELL)],
        "factors": {TASK: factor},
    }
    path = trial / "manifest.json"
    if path.is_file():
        if v1.json_read(path) != manifest:
            raise ValueError(f"Calibration settings changed after freezing {path}")
    else:
        protocol.json_write(path, manifest)
    for seed in seeds:
        local = v1.anchor_path(trial, "fastwam", TASK, seed)
        original_anchor = v1.anchor_path(dataset, "fastwam", TASK, seed).resolve(strict=True)
        if local.is_symlink() or local.exists():
            if local.resolve(strict=True) != original_anchor:
                raise ValueError(f"Wrong development anchor at {local}")
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            local.symlink_to(original_anchor)
    return trial, manifest, protocol.file_digest(path)


def summarize(rows):
    shares = np.asarray([np.mean(row["success"]) for row in rows])
    oracle_regrets = rows[0]["oracle_horizon_regret"]
    return {
        "pools": len(rows),
        "pools_starting_at_success": sum(row["start_success"] for row in rows),
        "all_success_pools": int(np.sum(shares == 1)),
        "mixed_success_pools": sum(row["mixed_success"] for row in rows),
        "all_failure_pools": int(np.sum(shares == 0)),
        "candidate_success_rate": float(shares.mean()),
        "success_headroom": float(np.mean((shares > 0) - shares)),
        "uniform_regret": float(np.mean([row["uniform_regret"] for row in rows])),
        "oracle_horizon_regret": {name: float(np.mean([row["oracle_horizon_regret"][name] for row in rows]))
                                  for name in oracle_regrets},
    }


def run(args, original, original_digest):
    record = v1.policy_record(args)
    if record != original["primary_policy"] or v1.environment_record() != original["environment"]:
        raise ValueError("FastWAM checkpoint or simulator differs from the completed development run")
    worker = Path(v3.__file__).with_name(f"{v3.WORKER_MODULE.rsplit('.', 1)[1]}.py")
    if protocol.file_digest(worker) != original["policy_worker_sha256"]:
        raise ValueError("FastWAM worker differs from the completed development run")
    trials = {factor: freeze_case(args.dataset, factor, original, original_digest) for factor in FRICTION_FACTORS}
    seeds = original["splits"]["dev"][TASK]
    gain_index, factor_index = PHYSICS_CELL
    original_factor = original["factors"][TASK]
    reference_rows = [
        v3.pool_outcomes(decisions.case_directory(args.dataset, "dev", TASK, seed, gain_index, factor_index),
                         TASK, original, original_digest)
        for seed in seeds
    ]
    rows = {factor: [] for factor in FRICTION_FACTORS}
    source, checkpoint, stats = v1.policy_paths(args)
    with PolicyProcess(args.policy_python, args.source, root=source, checkpoint=checkpoint,
                       stats=stats, model_base=args.model_base, worker_module=v3.WORKER_MODULE) as policy:
        if policy.replan_steps != original["prefix_steps"]:
            raise ValueError("FastWAM replan interval differs from development")
        scene = decisions.DecisionScene(TASK)
        try:
            for index, seed in enumerate(seeds):
                for offset, (factor, (trial, manifest, digest)) in enumerate(trials.items(), 1):
                    start = perf_counter()
                    v2.collect_shard(trial, "dev", TASK, seed, factor, digest)
                    trial_args = argparse.Namespace(**{**vars(args), "dataset": trial})
                    added = decisions.collect_case(trial_args, scene, policy, "dev", TASK, seed,
                                                   gain_index, factor_index, digest)
                    directory = decisions.case_directory(trial, "dev", TASK, seed, gain_index, factor_index)
                    row = v3.pool_outcomes(directory, TASK, manifest, digest)
                    rows[factor].append(row)
                    print(f"push calibration pools {index * len(trials) + offset}/{len(seeds) * len(trials)} "
                          f"friction {factor:.3f} init {seed} ({added} new tails, "
                          f"{sum(row['success'])}/{len(row['success'])} success, {perf_counter() - start:.1f}s)", flush=True)
        finally:
            scene.close()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "source_development_manifest_sha256": original_digest,
        "task": TASK,
        "gain": original["gains"][gain_index],
        "initial_states": seeds,
        "additional_candidate_rollouts": len(seeds) * len(trials) * original["candidates_per_pool"],
        "by_friction": {
            f"{factor:.3f}": summarize(pool_rows)
            for factor, pool_rows in [(original_factor, reference_rows), *rows.items()]
        },
        "success_by_initial": {
            f"{factor:.3f}": [sum(row["success"]) for row in pool_rows]
            for factor, pool_rows in [(original_factor, reference_rows), *rows.items()]
        },
    }
    path = args.output / "push-friction-calibration.json"
    protocol.json_write(path, report)
    print(json.dumps(report), flush=True)
    print(f"Push friction calibration verified at {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=v3.DATASET)
    parser.add_argument("--output", type=Path, default=v3.OUTPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    path = args.dataset / "manifest.json"
    with (args.dataset / ".push-calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = protocol.file_digest(path)
        report = v1.json_read(args.output / "dev-replay-summary.json")
        if report["manifest_sha256"] != digest:
            raise ValueError("The completed development report belongs to a different manifest")
        run(args, v1.json_read(path), digest)


if __name__ == "__main__":
    main()
