"""Evaluate a single belief-conditioned selection followed by common FastWAM replanning."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero.gainhip_libero_policy_worker import OBSERVATION_KEYS, PolicyProcess
from experiments.libero.gainhip_libero_scene import LiberoScene, TASKS


CANDIDATES = 8
TEST_INITIAL_INDICES = (0, 5, 10, 15)
PHYSICS_CELLS = ((0, 0), (1, 1))
TARGET_ANCHOR = 1
HISTORY_PROBE = 0
TASK_COST_SCALE_M2 = 0.15 ** 2


class DecisionScene(LiberoScene):
    """Render the native policy inputs at each decision and replay low-dimensionally between decisions."""

    def __init__(self, task):
        super().__init__(task, render=True)
        self.camera_observables = [self.env._observables[name] for name in OBSERVATION_KEYS[:2]]
        for observable in self.camera_observables:
            observable.set_enabled(False)

    def camera_observation(self):
        for observable in self.camera_observables:
            observable.set_enabled(True)
        try:
            return self._read_frame()
        finally:
            for observable in self.camera_observables:
                observable.set_enabled(False)


def case_list(manifest, split):
    indices = (0,) if split == "pilot" else TEST_INITIAL_INDICES
    return [
        (task, manifest["splits"][split][task][idx], gain, factor)
        for task in protocol.REPRESENTATIVE_TASKS for idx in indices for gain, factor in PHYSICS_CELLS
    ]


def case_directory(root, split, task, seed, gain, factor):
    return root / "decisions" / split / task / f"init-{seed}-{gain}-{factor}"


def task_cost(truth, goal, kind, success):
    distance = v2.stage_cost(truth, goal, kind)
    return float(not success) + min(float(distance / TASK_COST_SCALE_M2), 0.999)


def finish_episode(scene, policy, prefix, snapshot, gain, factor, seed_parts, remaining):
    scene.restore(snapshot, gain=gain, factor=factor)
    transition = [scene.truth()[:4]]
    step = 0
    active = prefix[:policy.replan_steps]
    while step < remaining and not scene.success:
        if not len(active):
            active = policy.predict(
                scene.camera_observation(), scene.task_instruction,
                seed=protocol.deterministic_seed(*seed_parts, "tail", step),
            )[:policy.replan_steps]
        scene.step(active[0])
        active = active[1:]
        step += 1
        transition.append(scene.truth()[:4])
    return np.stack(transition), scene.success, step


def collect_case(args, scene, policy, split, task, seed, gi, pi, digest):
    directory = case_directory(args.dataset, split, task, seed, gi, pi)
    path = directory / "pool.npz"
    source = args.dataset / split / task / f"init-{seed:02d}.npz"
    source_hash = protocol.file_digest(source)
    with np.load(source, allow_pickle=False) as shard:
        ix = (TARGET_ANCHOR, gi, pi, 0, HISTORY_PROBE)
        end = shard["history_end_snapshot"][ix]
        gain, factor = shard["gains"][gi], shard["factors"][pi]
        goal = shard["goal"][TARGET_ANCHOR]
        history = {name: shard[f"history_{name}"][ix] for name in ("action", "observation", "truth")}
        reference = shard["reference_obs"][TARGET_ANCHOR]
    with np.load(v1.anchor_path(args.dataset, args.source, task, seed), allow_pickle=False) as anchor:
        remaining = v1.MAX_POLICY_STEPS - int(anchor["anchor_step"][TARGET_ANCHOR]) - v2.FEEDBACK_STEPS[-1]
    parts = ("libero-v2-decision", split, task, seed)
    config = {"gain": gain, "factor": factor}
    directory.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        pool = v1.load_npz(path)
        if (pool["manifest"].item() != digest or pool["source_sha256"].item() != source_hash
                or pool["decision_sha256"].item() != protocol.file_digest(Path(__file__))):
            raise ValueError(f"Different dataset or code used to create {path}")
    else:
        scene.restore(end, **config)
        obs = scene.camera_observation()
        actions = np.stack([
            np.clip(policy.predict(obs, scene.task_instruction, seed=protocol.deterministic_seed(*parts, "pool", i)), -1, 1)
            for i in range(CANDIDATES)
        ])
        short = [v1.replay(scene, end, action, **config) for action in actions]
        pool = {
            "action": actions, "short_truth": np.stack([r["truth"] for r in short]),
            "short_success": np.stack([r["success"] for r in short]),
            "history_action": history["action"], "history_observation": history["observation"],
            "history_truth": history["truth"], "reference": reference, "goal": goal,
            "manifest": np.array(digest), "source_sha256": np.array(source_hash),
            "decision_sha256": np.array(protocol.file_digest(Path(__file__))),
            "gain": np.array(gain), "factor": np.array(factor),
        }
        protocol.npz_write(path, **pool)
    repaired = 0
    for i, action in enumerate(pool["action"]):
        outcome = directory / f"tail-{i}.npz"
        if outcome.is_file():
            continue
        trace, success, steps = finish_episode(scene, policy, action, end, gain, factor, parts, remaining)
        if steps >= policy.replan_steps:
            np.testing.assert_allclose(
                trace[:policy.replan_steps + 1], pool["short_truth"][i, :policy.replan_steps + 1, :4],
                atol=3e-5, rtol=1e-5,
            )
        cost = task_cost(trace[-1], goal, scene.factor_kind, success)
        protocol.npz_write(outcome, trace=trace, success=np.array(success), steps=np.array(steps), cost=np.array(cost))
        repaired += 1
    return repaired


def collect(args, manifest, split):
    source, checkpoint_path, stats = v1.policy_paths(args)
    record = manifest["primary_policy"]
    if (v1.git_commit(source) != record["checkout"]
            or protocol.file_digest(checkpoint_path) != record["checkpoint_sha256"]
            or protocol.file_digest(stats) != record["stats_sha256"]):
        raise ValueError("Decision policy differs from the one frozen in the manifest")
    digest = protocol.file_digest(args.dataset / "manifest.json")
    cases = case_list(manifest, split)
    scene = None
    try:
        with PolicyProcess(args.policy_python, args.source, root=source, checkpoint=checkpoint_path,
                           stats=stats, model_base=args.model_base) as policy:
            for index, (task, seed, gi, pi) in enumerate(cases, 1):
                if scene is None or scene.task != task:
                    if scene is not None:
                        scene.close()
                    scene = DecisionScene(task)
                start = perf_counter()
                count = collect_case(args, scene, policy, split, task, seed, gi, pi, digest)
                print(f"{split} full-task candidate tails {index}/{len(cases)} {task} {seed} {gi}{pi} ({count} new) "
                      f"{perf_counter() - start:.1f}s", flush=True)
    finally:
        if scene is not None:
            scene.close()


def score(args, manifest, split):
    import torch

    from experiments.libero import gainhip_libero_v2_experiment as exp

    cases = case_list(manifest, split)
    digest = protocol.file_digest(args.dataset / "manifest.json")
    pools, tails = [], []
    for task, seed, gi, pi in cases:
        path = case_directory(args.dataset, split, task, seed, gi, pi)
        pool = v1.load_npz(path / "pool.npz")
        if pool["manifest"].item() != digest:
            raise ValueError(f"Wrong study manifest for candidate pool {path}")
        pools.append(pool)
        tails.append([v1.load_npz(path / f"tail-{idx}.npz") for idx in range(CANDIDATES)])
    tasks = np.array([protocol.TASK_NAMES.index(task) for task, *_ in cases])
    truths = np.stack([p["short_truth"][:, -1, :4] for p in pools])
    goals = np.stack([p["goal"] for p in pools])[:, None, :]
    weights = np.stack([v2.cost_weights(TASKS[task]["factor_kind"]) for task, *_ in cases])[:, None, :]
    terminal_cost = np.array([[row["cost"].item() for row in tail] for tail in tails])
    successes = np.array([[row["success"].item() for row in tail] for tail in tails], dtype=np.float64)
    oracle = terminal_cost.min(axis=1)
    short_cost = ((truths - goals) ** 2 * weights).sum(axis=-1)
    opt_short = short_cost.min(axis=1)
    rows = np.arange(len(pools))
    stage_best = short_cost.argmin(axis=1)
    full_best = terminal_cost.argmin(axis=1)
    history = {k: torch.as_tensor(np.stack([p[k] for p in pools]), device=args.device)
               for k in ("reference", "action", "history_observation", "history_action")}
    task_tensor = torch.as_tensor(tasks, device=args.device)
    mask = torch.as_tensor(protocol.observation_masks()[v2.BUDGETS.index(8)], device=args.device)
    mask0 = torch.zeros_like(mask)
    # Each consecutive pair shares the original simulator initial state.
    stats = exp.PairedStatistics(tasks[::2])
    def pair(x, y):
        return stats.contrast(x.reshape(-1, len(PHYSICS_CELLS)), y.reshape(-1, len(PHYSICS_CELLS)), rmse=False)
    report = {
        "study_manifest_sha256": digest, "split": split, "groups": len(cases), "initial_count": len(cases) // 2,
        "candidate_rollouts": len(cases) * CANDIDATES, "task_budget": v1.MAX_POLICY_STEPS,
        "true_mean_success_rate": float(successes.mean()), "pools_with_any_success": int(successes.any(axis=1).sum()),
        "pools_where_success_varied": int((successes.min(axis=1) != successes.max(axis=1)).sum()),
        "pool_true_cost_headroom": float(np.mean(terminal_cost.mean(axis=1) - oracle)),
        "pool_short_cost_headroom_m2": float(np.mean(short_cost.mean(axis=1) - opt_short)),
        "stage_oracle_full_task_regret": float(np.mean(terminal_cost[rows, stage_best] - oracle)),
        "stage_oracle_full_task_success": float(np.mean(successes[rows, stage_best])),
        "full_oracle_stage_regret_m2": float(np.mean(short_cost[rows, full_best] - opt_short)),
        "short_query_success_rate": float(np.mean(np.stack([p["short_success"][:, 1:].any(axis=-1) for p in pools]))),
        "physics_cells": [list(cell) for cell in PHYSICS_CELLS], "seeds": {},
    }
    with torch.no_grad():
        for seed in exp.SEEDS:
            expected_scores = {}
            for mode in exp.FITTED_MODES:
                model = exp.checkpoint(args, seed, mode, manifest, split == "pilot")
                for use in (False, True) if mode == "full" else (True,):
                    belief = model.filter_history(
                        history["reference"], history["history_action"], history["history_observation"],
                        mask if use else mask0, task_tensor, mode=mode,
                    )
                    mean, variance = model.query_predictions(
                        history["reference"], belief, history["action"], task_tensor, joint_start=True, include_sensor=False,
                    )
                    mean = model.denormalize(mean[:, :, -1], task_tensor)[..., :4].cpu().numpy()
                    variance = (variance[:, :, -1, :4] * model.observation_scale[task_tensor, None, :4].square()).cpu().numpy()
                    mean_score = ((mean - goals) ** 2 * weights).sum(axis=-1)
                    arm = mode if use else "prior"
                    expected_scores[arm] = mean_score + (variance * weights).sum(axis=-1)
                    expected_scores[f"{arm}_mean"] = mean_score
            selections = {name: values.argmin(axis=-1) for name, values in expected_scores.items()}
            selections["native_first"] = np.zeros(len(cases), dtype=int)
            selections["stage_oracle"] = stage_best
            chosen = {}
            for name, selection in selections.items():
                row = np.arange(len(cases))
                chosen[name] = (terminal_cost[row, selection] - oracle, short_cost[row, selection] - opt_short,
                                successes[row, selection])
            chosen["uniform"] = (terminal_cost.mean(axis=1) - oracle, short_cost.mean(axis=1) - opt_short, successes.mean(axis=1))
            base_cost, base_short, base_success = chosen["full"]
            report["seeds"][str(seed)] = {
                "full_vs": {
                    name: {
                        "full_task_regret": pair(base_cost, cost), "short_stage_regret_m2": pair(base_short, short),
                        "success_gain": pair(-base_success, -success),
                        "success_rate_full": float(base_success.mean()), "success_rate_comparator": float(success.mean()),
                        "chosen_indices": selections.get(name, np.array([], dtype=int)).tolist(),
                    }
                    for name, (cost, short, success) in chosen.items() if name != "full"
                },
                "full_chosen_indices": selections["full"].tolist(),
            }
    archive = args.output / f"{split}-decisions.json"
    protocol.json_write(archive, report)
    print(json.dumps({key: value for key, value in report.items() if key != "seeds"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "test"), required=True)
    parser.add_argument("--stage", choices=("collect", "score"), required=True)
    parser.add_argument("--dataset", type=Path, default=v2.OUTPUT)
    parser.add_argument("--output", type=Path, default=v2.ROOT / "outputs" / "joint_kalman" / "libero_v2")
    parser.add_argument("--v1-checkpoints", type=Path, default=v2.ROOT / "outputs" / "joint_kalman" / "libero_v1")
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    manifest = v1.json_read(args.dataset / "manifest.json")
    if args.stage == "collect":
        collect(args, manifest, args.split)
    else:
        score(args, manifest, args.split)


if __name__ == "__main__":
    main()
