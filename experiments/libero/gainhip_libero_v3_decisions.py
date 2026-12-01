"""Collect paired policy continuations and compare scoring horizons for LIBERO v3."""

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
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess
from experiments.libero.gainhip_libero_scene import TASKS


DATASET = v2.ROOT / "datasets" / "libero_gainhip_v3"
OUTPUT = v2.ROOT / "outputs" / "joint_kalman" / "libero_v3"
HORIZONS = (32, 48, 64, 96, 128)
DEV_INITIALS_PER_TASK = 8
PREFIX_STEPS = 10
WORKER_MODULE = "experiments.libero.gainhip_libero_v3_policy_worker"


def freeze_development_manifest(args):
    v2_path = args.v2 / "manifest.json"
    previous = v1.json_read(v2_path)
    plan = {
        task: [
            protocol.deterministic_seed("gainhip-libero-v3", "dev", task, index)
            for index in range(DEV_INITIALS_PER_TASK)
        ]
        for task in protocol.REPRESENTATIVE_TASKS
    }
    previous_seeds = {
        seed
        for split in previous["splits"].values()
        for seeds in split.values()
        for seed in seeds
    }
    seeds = [seed for task_seeds in plan.values() for seed in task_seeds]
    if len(set(seeds)) != len(seeds) or set(seeds) & previous_seeds:
        raise ValueError("Development seeds must be distinct from one another and from v2")
    manifest = {
        "schema_version": 3,
        "source_v2_manifest_sha256": protocol.file_digest(v2_path),
        "collector_sha256": protocol.file_digest(Path(v2.__file__)),
        "decision_sha256": protocol.file_digest(Path(decisions.__file__)),
        "primary_policy": previous["primary_policy"],
        "policy_worker_sha256": protocol.file_digest(Path(__file__).with_name(f"{WORKER_MODULE.rsplit('.', 1)[1]}.py")),
        "environment": previous["environment"],
        "splits": {"dev": plan},
        "gains": previous["gains"],
        "factors": {task: previous["factors"][task] for task in plan},
        "stable_contact_steps": previous["anchor_stable_steps"],
        "feedback_steps": previous["feedback_steps"],
        "physics_cells": [list(cell) for cell in decisions.PHYSICS_CELLS],
        "candidates_per_pool": decisions.CANDIDATES,
        "prefix_steps": PREFIX_STEPS,
        "task_budget": v1.MAX_POLICY_STEPS,
        "scoring_horizons": list(HORIZONS),
    }
    path = args.dataset / "manifest.json"
    if path.exists():
        if v1.json_read(path) != manifest:
            raise ValueError(f"Development protocol differs from the frozen manifest at {path}")
    else:
        protocol.json_write(path, manifest)
    return manifest


def pool_outcomes(directory, task, manifest, digest):
    pool = v1.load_npz(directory / "pool.npz")
    candidates = manifest["candidates_per_pool"]
    if pool["manifest"].item() != digest or pool["decision_sha256"].item() != manifest["decision_sha256"]:
        raise ValueError(f"Candidate pool does not match the frozen protocol: {directory}")
    if pool["action"].shape != (candidates, protocol.QUERY_STEPS, 7):
        raise ValueError(f"Unexpected decision action shape in {directory}")
    goal = pool["goal"]
    kind = TASKS[task]["factor_kind"]
    horizon_scores = [v2.stage_cost(pool["short_truth"][:, -1], goal, kind)]
    terminal_cost, success, steps, traces = [], [], [], []
    for index in range(candidates):
        path = directory / f"tail-{index}.npz"
        tail = v1.load_npz(path)
        trace = tail["trace"]
        done = bool(tail["success"].item())
        elapsed = int(tail["steps"].item())
        if trace.shape != (elapsed + 1, 4) or not np.isfinite(trace).all():
            raise ValueError(f"Invalid continuation trace at {path}")
        prefix_end = min(elapsed, manifest["prefix_steps"]) + 1
        np.testing.assert_allclose(trace[:prefix_end], pool["short_truth"][index, :prefix_end, :4],
                                   atol=3e-5, rtol=1e-5, err_msg=str(path))
        cost = decisions.task_cost(trace[-1], goal, kind, done)
        np.testing.assert_allclose(tail["cost"], cost, rtol=0, atol=1e-10, err_msg=str(path))
        terminal_cost.append(cost)
        success.append(done)
        steps.append(elapsed)
        traces.append(trace)
    for horizon in manifest["scoring_horizons"]:
        endpoint = np.stack([trace[min(horizon, len(trace) - 1)] for trace in traces])
        horizon_scores.append(v2.stage_cost(endpoint, goal, kind))
    score_names = ["open_32", *(f"replan_{h}" for h in manifest["scoring_horizons"])]
    terminal_cost = np.array(terminal_cost)
    regret = terminal_cost - terminal_cost.min()
    return {
        "success": success,
        "steps": steps,
        "start_success": bool(pool["short_success"][:, 0].all()),
        "mixed_success": any(success) and not all(success),
        "uniform_regret": float(regret.mean()),
        "native_first_regret": float(regret[0]),
        "oracle_horizon_regret": {
            name: float(regret[np.argmin(scores)]) for name, scores in zip(score_names, horizon_scores)
        },
    }


def verify_policy_replay(args, policy):
    """Check that staggered placement reproduces archived FastWAM action chunks."""
    previous = v1.json_read(args.v2 / "manifest.json")
    checked = set()
    for task, seed, gain, factor in decisions.case_list(previous, "test"):
        if task in checked:
            continue
        source = args.v2 / "test" / task / f"init-{seed:02d}.npz"
        archived = decisions.case_directory(args.v2, "test", task, seed, gain, factor)
        with np.load(source, allow_pickle=False) as shard:
            location = (decisions.TARGET_ANCHOR, gain, factor, 0, decisions.HISTORY_PROBE)
            snapshot = shard["history_end_snapshot"][location]
            config = {"gain": shard["gains"][gain], "factor": shard["factors"][factor]}
        expected = v1.load_npz(archived / "pool.npz")["action"][0]
        scene = decisions.DecisionScene(task)
        try:
            scene.restore(snapshot, **config)
            seed_key = protocol.deterministic_seed("libero-v2-decision", "test", task, seed, "pool", 0)
            observed = np.clip(policy.predict(scene.camera_observation(), scene.task_instruction, seed=seed_key), -1, 1)
        finally:
            scene.close()
        np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=1e-6, err_msg=task)
        checked.add(task)
        print(f"Staged FastWAM matches the archived v2 action chunk for {task}.", flush=True)


def collect(args, manifest, split="dev"):
    record = v1.policy_record(args)
    if record != manifest["primary_policy"] or v1.environment_record() != manifest["environment"]:
        raise ValueError("FastWAM checkpoint or simulator differs from the v2 runtime")
    root, checkpoint, stats = v1.policy_paths(args)
    digest = protocol.file_digest(args.dataset / "manifest.json")
    plan = manifest["splits"][split]
    label = "development" if split == "dev" else split
    initial_order = [(task, seeds[0]) for task, seeds in plan.items()]
    initial_order.extend((task, seed) for task, seeds in plan.items() for seed in seeds[1:])
    cells = manifest["physics_cells"]
    total = len(initial_order) * len(cells)
    anchor_args = argparse.Namespace(**{**vars(args), "output": args.dataset})
    active_scene = None
    anchor_paths = {task: [] for task in plan}
    index = 0
    with v1.AnchorCollector(anchor_args, record, scene_factory=v2.SeededScene,
                            stable_steps=manifest["stable_contact_steps"]) as anchors:
        try:
            anchors.policy = PolicyProcess(args.policy_python, args.source, root=root, checkpoint=checkpoint,
                                           stats=stats, model_base=args.model_base, worker_module=WORKER_MODULE)
            if anchors.policy.replan_steps != manifest["prefix_steps"]:
                raise ValueError(f"Expected {manifest['prefix_steps']} steps before FastWAM must replan")
            verify_policy_replay(args, anchors.policy)
            for task, seed in initial_order:
                anchor_paths[task].append(anchors.ensure(task, seed))
                v2.collect_shard(args.dataset, split, task, seed, manifest["factors"][task], digest)
                if active_scene is None or active_scene.task != task:
                    if active_scene is not None:
                        active_scene.close()
                    active_scene = decisions.DecisionScene(task)
                for gain, factor in cells:
                    start = perf_counter()
                    added = decisions.collect_case(args, active_scene, anchors.policy, split, task, seed,
                                                   gain, factor, digest)
                    directory = decisions.case_directory(args.dataset, split, task, seed, gain, factor)
                    outcome = pool_outcomes(directory, task, manifest, digest)
                    index += 1
                    print(f"{label} pools {index}/{total} {task} {seed} {gain}{factor} "
                          f"({added} new tails, {sum(outcome['success'])}/{manifest['candidates_per_pool']} success, "
                          f"{perf_counter() - start:.1f}s)", flush=True)
                if index == len(plan) * len(cells):
                    print("Smoke check passed for the first initial state in all three tasks.", flush=True)
        finally:
            if active_scene is not None:
                active_scene.close()
    v2.check_anchor_set(anchor_paths)


def summarize(args, manifest, split="dev"):
    from experiments.libero.gainhip_libero_v2_experiment import PairedStatistics

    digest = protocol.file_digest(args.dataset / "manifest.json")
    plan = manifest["splits"][split]
    cells = manifest["physics_cells"]
    groups = [(task, seed) for task, seeds in plan.items() for seed in seeds]
    rows = []
    for task, seed in groups:
        pools = [pool_outcomes(decisions.case_directory(args.dataset, split, task, seed, gain, factor),
                               task, manifest, digest) for gain, factor in cells]
        rows.append(pools)
    pools = [row for group in rows for row in group]
    stats = PairedStatistics(np.array([protocol.TASK_NAMES.index(task) for task, _ in groups]))
    oracle = {name: np.array([[row["oracle_horizon_regret"][name] for row in group] for group in rows])
              for name in pools[0]["oracle_horizon_regret"]}
    timing = [(done, step) for pool in pools for done, step in zip(pool["success"], pool["steps"])]
    report = {
        "manifest_sha256": digest,
        "initial_states": len(groups),
        "candidate_pools": len(pools),
        "candidate_rollouts": len(timing),
        "successful_rollouts": sum(done for done, _ in timing),
        "successful_by_horizon": {str(h): sum(done and step <= h for done, step in timing) for h in HORIZONS},
        "pools_with_mixed_success": sum(pool["mixed_success"] for pool in pools),
        "pools_starting_at_success": sum(pool["start_success"] for pool in pools),
        "uniform_regret": float(np.mean([pool["uniform_regret"] for pool in pools])),
        "native_first_regret": float(np.mean([pool["native_first_regret"] for pool in pools])),
        "horizons_vs_replan_32": {name: stats.contrast(cost, oracle["replan_32"], rmse=False)
                                  for name, cost in oracle.items()},
        "tasks": {},
    }
    for task in plan:
        task_pools = [row for (label, _), group in zip(groups, rows) if label == task for row in group]
        task_steps = [step for pool in task_pools for done, step in zip(pool["success"], pool["steps"]) if done]
        report["tasks"][task] = {
            "mixed_success_pools": sum(pool["mixed_success"] for pool in task_pools),
            "successful_rollouts": len(task_steps),
            "success_steps_p50_p90": np.percentile(task_steps, [50, 90]).tolist() if task_steps else None,
            "horizon_regret": {name: float(np.mean([pool["oracle_horizon_regret"][name] for pool in task_pools]))
                               for name in oracle},
        }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{split}-replay-summary.json"
    protocol.json_write(path, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("tasks", "horizons_vs_replan_32")}), flush=True)
    print(f"{split} replay and horizon summary verified at {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("run", "summarize"), default="run")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    args.dataset.mkdir(parents=True, exist_ok=True)
    with (args.dataset / ".development.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = freeze_development_manifest(args)
        if args.stage == "run":
            collect(args, manifest)
        summarize(args, manifest)


if __name__ == "__main__":
    main()
