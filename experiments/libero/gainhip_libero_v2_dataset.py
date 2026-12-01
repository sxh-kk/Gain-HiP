"""Collect paired probes and fixed-start queries on independently sampled LIBERO states."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_scene import LiberoScene, TASKS


ROOT = v1.ROOT
OUTPUT = ROOT / "datasets" / "libero_gainhip_v2"
V1_INPUT = ROOT / "datasets" / "libero_gainhip_v1"
STABLE_STEPS = 6
PILOT_STATES = 4
TEST_STATES = 20
SPEED_DELTA = protocol.SPEED_PERTURBATION
GAIN_OPTIONS = (1.0, 0.85)
FACTOR_CANDIDATES = {
    "mass": (1.5, 2.0, 4.0, 8.0),
    "damping": (1.5, 2.0, 3.0, 4.0),
    "friction": (1.025, 1.05, 1.15, 1.5),
}
FEEDBACK_STEPS = np.arange(2, 17, 2)
HISTORY_PROBES = ("gain", "factor")
QUERY_NAMES = ("native", "gentle", "early", "late", "reverse", "fast", "hold_resume", "factor_pulse")
BUDGETS = protocol.OBSERVATION_BUDGETS


class SeededScene(LiberoScene):
    """Reset with the task's BDDL placement sampler and an independent frozen seed."""

    def reset(self, init_id: int):
        self._set_factor(1.0)
        self._gain = 1.0
        self._speed_delta = 0.0
        self._applied_action.fill(0.0)
        random_state = np.random.get_state()
        try:
            self._wrapper.seed(init_id)
            self._wrapper.reset()
        finally:
            np.random.set_state(random_state)
        self.env.robots[0].gripper.current_action.fill(0.0)
        return self._read_frame()


def initial_seed(split, task, index):
    return protocol.deterministic_seed("gainhip-libero-v2", split, task, index)


def configuration(split, tasks, count):
    return {task: [initial_seed(split, task, index) for index in range(count)] for task in tasks}


def collect_anchors(args, plan):
    record = v1.json_read(args.v1 / "manifest.json")["primary_policy"]
    root, checkpoint, stats = v1.policy_paths(args)
    if (v1.git_commit(root) != record["checkout"] or checkpoint.stat().st_size != record["checkpoint_size"]
            or protocol.file_digest(stats) != record["stats_sha256"]
            or protocol.file_digest(Path(v1.__file__).with_name("gainhip_libero_policy.py")) != record["adapter_sha256"]):
        raise ValueError("The requested FastWAM runtime does not match the archived v1 policy")
    if protocol.file_digest(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("The FastWAM checkpoint does not match the archived SHA-256")
    paths = {}
    with v1.AnchorCollector(args, record, scene_factory=SeededScene, stable_steps=STABLE_STEPS) as collector:
        for task, seeds in plan.items():
            paths[task] = [collector.ensure(task, seed) for seed in seeds]
    return paths


def check_anchor_set(paths):
    signatures = set()
    for task, anchor_paths in paths.items():
        for path in anchor_paths:
            with np.load(path, allow_pickle=False) as anchor:
                digest = hashlib.sha256(anchor["nominal_start"].tobytes()).hexdigest()
                if (task, digest) in signatures:
                    raise ValueError(f"Duplicate initial simulator state: {path}")
                signatures.add((task, digest))


def probes(chunk, kind, phase):
    """Eight active steps followed by the same pose-hold protocol."""
    native = np.clip(chunk[:16], -1, 1)
    gain, factor = np.repeat(native[np.newaxis], 2, axis=0)
    gain[:8, :3] *= np.array([1.0, 1.0, 1.10, 1.25, 1.35, 1.25, 1.10, 1.0])[:, None]
    if kind == "mass":
        if phase == 1:
            factor[:8, 2] += np.array([0.15, 0.50, 0.75, 0.75, 0.30, -0.28, -0.38, 0.0])
            factor[:8, -1] = 1.0
        else:
            factor[5:8, 2] += (0.12, 0.30, 0.45)
    elif kind == "damping":
        factor[:8, :3] *= np.array([0.70, 0.70, 0.85, 1.40, 1.60, 1.65, 0.65, 0.65])[:, None]
    else:
        factor[:8, :2] *= np.array([0.85, 0.85, 1.0, 1.5, 1.7, 1.25, 0.50, 0.0])[:, None]
    actions = np.stack((gain, factor))
    actions[:, 8:, :6] = 0.0
    actions[:, 8:, -1] = actions[:, 7:8, -1]
    return np.clip(actions, -1, 1).astype(np.float32)


def queries(chunk, kind, phase):
    _, previous = protocol.action_variants(chunk)
    native = np.clip(chunk, -1, 1)
    fast, coast, pulse = np.repeat(native[np.newaxis], 3, axis=0)
    fast[:, :3] *= 1.3
    coast[8:14, :3] = 0
    coast[14:22, :3] *= 1.35
    pulse[:8] = probes(chunk, kind, phase)[1, :8]
    return np.clip(np.concatenate((native[None], previous, np.stack((fast, coast, pulse)))), -1, 1).astype(np.float32)


def goal_position(scene):
    goal = np.zeros(4, dtype=np.float64)
    if scene.factor_kind == "damping":
        goal[3] = 0.145
    else:
        site_name = {"mass": "basket_1_contain_region", "friction": "main_table_stove_front_region"}[scene.factor_kind]
        goal[:3] = scene.data.site_xpos[scene.model.site(site_name).id]
    return goal


def cost_weights(kind):
    return np.array([0.0, 0.0, 0.0, 1.0]) if kind == "damping" else np.array([1.0, 1.0, 1.0 if kind == "mass" else 0.0, 0.0])


def stage_cost(truth, goal, kind):
    return ((truth[..., :4] - goal) ** 2 * cost_weights(kind)).sum(axis=-1)


def paired_histories(scene, snapshot, commands, factor, *, anchors_key, record_end):
    scales = protocol.noise_scales(scene.observation_names)
    return v1.stack_rows([
        v1.stack_rows([
            v1.stack_rows([
                v1.branch_group(
                    scene, commands, snapshot, {"gain": gain, "factor": physical, "speed_delta": speed},
                    scales, anchors_key, history=record_end,
                )
                for speed in (0.0, SPEED_DELTA)
            ])
            for physical in (1.0, factor)
        ])
        for gain in GAIN_OPTIONS
    ])


def factor_oracle(templates, scale, seed, repetitions=160):
    """Infer gain and factor by marginalizing the two unknown initial speed states."""
    # Templates are [gain, factor, speed, time, sensor].
    means = (templates / scale).reshape(8, -1).astype(np.float64)
    noise = np.random.default_rng(seed).normal(size=(repetitions, means.shape[-1]))
    observed = means[:, None] + noise[None]
    residual = observed[:, :, None] - means[None, None]
    log_likelihood = -0.5 * np.square(residual).sum(axis=-1).reshape(8, repetitions, 2, 2, 2)
    density = np.logaddexp(log_likelihood[..., 0], log_likelihood[..., 1])
    predicted = density.reshape(8, repetitions, 4).argmax(axis=-1)
    truth = np.repeat(np.arange(4), 2)[:, None]
    return np.array([
        np.mean(predicted // 2 == truth // 2),
        np.mean(predicted % 2 == truth % 2),
        np.mean(predicted == truth),
    ])


def pilot_record(scene, path, factor):
    anchor = v1.load_npz(path)
    scales = protocol.noise_scales(scene.observation_names)
    oracle, headroom, feasibility = [], [], []
    for phase, (snapshot, chunk) in enumerate(zip(anchor["snapshot"], anchor["policy_action"])):
        hist = paired_histories(scene, snapshot, probes(chunk, scene.factor_kind, phase), factor,
                                anchors_key=("pilot", path.stem, phase), record_end=False)
        for probe in range(len(HISTORY_PROBES)):
            feedback = hist["truth"][:, :, :, probe, FEEDBACK_STEPS, :9]
            oracle.append((phase, probe, factor_oracle(feedback, scales, protocol.deterministic_seed(path.stem, phase, probe))))
        scene.restore(snapshot)
        goal = goal_position(scene)
        pool = queries(chunk, scene.factor_kind, phase)
        for gain in GAIN_OPTIONS:
            for physical in (1.0, factor):
                truth = np.stack([
                    v1.replay(scene, snapshot, commands, gain=gain, factor=physical)["truth"][-1]
                    for commands in pool
                ])
                cost = stage_cost(truth, goal, scene.factor_kind)
                headroom.append(float(cost.mean() - cost.min()))
    for gain in GAIN_OPTIONS:
        for physical in (1.0, factor):
            result = v1.replay(scene, anchor["nominal_start"], anchor["nominal_action"], gain=gain, factor=physical)
            feasibility.append(bool(result["success"].any()))
    return oracle, headroom, feasibility


def screen_factor(task, paths, factor):
    scene = v1.worker_scene(task)
    replay_errors = [v1.verify_replay(scene, v1.load_npz(path)) for path in paths]
    evaluations = [pilot_record(scene, path, factor) for path in paths]
    oracle = [row for stats, _, _ in evaluations for row in stats]
    accuracy = np.stack([
        np.stack([
            np.mean([row[2] for row in oracle if row[:2] == (phase, probe)], axis=0)
            for probe in range(len(HISTORY_PROBES))
        ])
        for phase in range(len(protocol.PHASES))
    ])
    headroom = np.array([item for _, costs, _ in evaluations for item in costs])
    feasibility = np.asarray([score for _, _, score in evaluations], dtype=bool).sum(axis=0)
    return {
        "factor": factor, "oracle_accuracy": accuracy.tolist(),
        "stage_cost_headroom_m2": float(np.median(headroom)),
        "nominal_command_tape_success_by_configuration": feasibility.tolist(),
        "max_paired_replay_error_std": max(replay_errors),
    }


def calibrate(args, pilot_paths):
    from concurrent.futures import as_completed

    jobs = [
        (task, paths, factor)
        for task, paths in pilot_paths.items()
        for factor in FACTOR_CANDIDATES[TASKS[task]["factor_kind"]]
    ]
    by_task = {task: {} for task in pilot_paths}
    with v1.workers(args.workers) as pool:
        if pool is None:
            for task, paths, factor in jobs:
                result = screen_factor(task, paths, factor)
                by_task[task][factor] = result
                print(f"pilot {TASKS[task]['factor_kind']} {factor:g}: {json.dumps(result)}", flush=True)
        else:
            pending = {pool.submit(screen_factor, *job): (job[0], job[2]) for job in jobs}
            for done in as_completed(pending):
                task, factor = pending[done]
                result = done.result()
                by_task[task][factor] = result
                print(f"pilot {TASKS[task]['factor_kind']} {factor:g}: {json.dumps(result)}", flush=True)
    candidates_by_kind = {}
    for task in pilot_paths:
        kind = TASKS[task]["factor_kind"]
        records = [by_task[task][factor] for factor in FACTOR_CANDIDATES[kind]]
        identifiable = [x for x in records if x["oracle_accuracy"][1][1][1] >= 0.70]
        feasible_identifiable = [x for x in identifiable if x["nominal_command_tape_success_by_configuration"][1] > 0]
        if feasible_identifiable:
            chosen = feasible_identifiable[0]
        elif identifiable:
            chosen = identifiable[0]
        else:
            chosen = max(records, key=lambda row: row["oracle_accuracy"][1][1][1])
        candidates_by_kind[kind] = {"pilot_task": task, "selected": chosen, "alternatives": records}
    protocol.json_write(args.output / "pilot-calibration.json", candidates_by_kind)
    return candidates_by_kind


def collect_shard(output, split, task, seed, physical_factor, digest):
    path = output / split / task / f"init-{seed:02d}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != digest:
                raise ValueError(f"Shard was collected with a different protocol: {path}")
        return path
    anchor_path = v1.anchor_path(output, "fastwam", task, seed)
    anchor = v1.load_npz(anchor_path)
    scene = v1.worker_scene(task)
    scales = protocol.noise_scales(scene.observation_names)
    histories, outcomes, goals = [], [], []
    for phase, (snapshot, chunk) in enumerate(zip(anchor["snapshot"], anchor["policy_action"])):
        key = (split, task, seed, phase)
        scene.restore(snapshot)
        goals.append(goal_position(scene))
        histories.append(paired_histories(
            scene, snapshot, probes(chunk, scene.factor_kind, phase), physical_factor,
            anchors_key=(*key, "history"), record_end=True,
        ))
        commands = queries(chunk, scene.factor_kind, phase)
        outcomes.append(v1.stack_rows([
            v1.stack_rows([
                v1.branch_group(scene, commands, snapshot, {"gain": gain, "factor": factor},
                                scales, (*key, "query"), history=False)
                for factor in (1.0, physical_factor)
            ])
            for gain in GAIN_OPTIONS
        ]))
    fields = {
        f"{prefix}_{name}": values
        for prefix, branches in (("history", histories), ("query", outcomes))
        for name, values in v1.stack_rows(branches).items()
    }
    if not np.array_equal(fields["query_action"], np.broadcast_to(fields["query_action"][:, :1, :1], fields["query_action"].shape)):
        raise ValueError(f"Query actions changed with physics in {path}")
    if np.any(fields["history_action"][..., 8:, :3] != 0):
        raise ValueError(f"Expected no new commanded translation in the late window: {path}")
    if fields["history_truth"].shape != (2, 2, 2, 2, 2, 17, 17) or fields["query_truth"].shape != (2, 2, 2, 8, 33, 17):
        raise ValueError(f"Wrong v2 trajectory shapes in {path}: {fields['history_truth'].shape}, {fields['query_truth'].shape}")
    protocol.npz_write(
        path, manifest_sha256=np.array(digest), anchor_sha256=np.array(protocol.file_digest(anchor_path)),
        reference_obs=anchor["reference_obs"], goal=np.asarray(goals), gains=np.asarray(GAIN_OPTIONS),
        factors=np.array([1.0, physical_factor]), velocity_delta=np.array([0.0, SPEED_DELTA]),
        feedback_steps=FEEDBACK_STEPS, observation_noise_std=scales, nominal_success=anchor["nominal_success"],
        **fields,
    )
    return path


def collect_split(args, manifest, split, *, verify_only=False):
    from concurrent.futures import as_completed

    digest = protocol.file_digest(args.output / "manifest.json")
    jobs = [
        (args.output, split, task, seed, manifest["factors"][task], digest)
        for task, seeds in manifest["splits"][split].items()
        for seed in seeds
    ]
    with v1.workers(1 if verify_only else args.workers) as pool:
        if verify_only:
            pass
        elif pool is None:
            for index, job in enumerate(jobs, 1):
                path = collect_shard(*job)
                print(f"{split} shard {index}/{len(jobs)} {path.parent.name} {path.stem}", flush=True)
        else:
            pending = [pool.submit(collect_shard, *job) for job in jobs]
            for index, task in enumerate(as_completed(pending), 1):
                path = task.result()
                if index == 1 or index == len(jobs) or index % 10 == 0:
                    print(f"{split} shard {index}/{len(jobs)} {path.parent.name} {path.stem}", flush=True)
    def records():
        for _, _, task, seed, _, _ in jobs:
            path = args.output / split / task / f"init-{seed:02d}.npz"
            with np.load(path, allow_pickle=False) as shard:
                if shard["manifest_sha256"].item() != digest:
                    raise ValueError(f"Wrong manifest on disk: {path}")
                if shard["history_truth"].shape != (2, 2, 2, 2, 2, 17, 17) or shard["query_truth"].shape != (2, 2, 2, 8, 33, 17):
                    raise ValueError(f"Invalid counts on disk: {path}")
                anchor = v1.anchor_path(args.output, "fastwam", task, seed)
                if shard["anchor_sha256"].item() != protocol.file_digest(anchor):
                    raise ValueError(f"Wrong anchor SHA-256 on disk: {path}")
                yield {
                    "task": task, "seed": seed, "sha256": protocol.file_digest(path),
                    "nominal_success": bool(shard["nominal_success"]),
                    "short_query_success": int(shard["query_success"][..., 1:].any(axis=-1).sum()),
                }
    rows = list(records())
    summary = {
        "manifest_sha256": digest, "split": split, "shards": len(rows),
        "histories": 32 * len(rows), "fixed_queries": 64 * len(rows),
        "nominal_successes": sum(row["nominal_success"] for row in rows), "shard_records": rows,
    }
    protocol.json_write(args.output / f"{split}-summary.json", summary)
    print({key: value for key, value in summary.items() if key != "shard_records"}, flush=True)


def freeze_manifest(args, pilot):
    manifest_path = args.output / "manifest.json"
    manifest = {
        "schema_version": 2, "environment": v1.environment_record(),
        "anchor_stable_steps": STABLE_STEPS,
        "primary_policy": v1.json_read(args.v1 / "manifest.json")["primary_policy"],
        "v1_training_manifest_sha256": protocol.file_digest(args.v1 / "manifest.json"),
        "collector_sha256": protocol.file_digest(Path(__file__)),
        "splits": {
            "pilot": configuration("pilot", protocol.REPRESENTATIVE_TASKS, PILOT_STATES),
            "test": configuration("test", protocol.TASK_NAMES, TEST_STATES),
        },
        "tasks": list(protocol.TASK_NAMES),
        "gains": list(GAIN_OPTIONS),
        "factors": {task: pilot[TASKS[task]["factor_kind"]]["selected"]["factor"] for task in TASKS},
        "speed_delta": SPEED_DELTA,
        "history_probes": list(HISTORY_PROBES), "query_names": list(QUERY_NAMES),
        "history_steps": 16, "query_steps": 32, "feedback_steps": FEEDBACK_STEPS.tolist(),
        "observations": list(LiberoScene.observation_names),
        "pilot_meaningful_effects": {
            "response_rmse_mm": 1.0,
            "state_false_shift_mm": 0.25,
            "cost_regret_m2": 0.05 * float(np.median([record["selected"]["stage_cost_headroom_m2"]
                                                      for record in pilot.values()])),
        },
    }
    if manifest_path.is_file():
        if v1.json_read(manifest_path) != manifest:
            raise ValueError(f"Refusing to overwrite the frozen protocol at {manifest_path}")
    else:
        protocol.json_write(manifest_path, manifest)
    return manifest


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot-anchors", "formal-anchors", "pilot", "full", "verify"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--v1", type=Path, default=V1_INPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.set_defaults(source="fastwam")
    return parser


def main():
    args = arguments().parse_args()
    if args.stage.endswith("-anchors"):
        split = "pilot" if args.stage == "pilot-anchors" else "test"
        tasks = protocol.REPRESENTATIVE_TASKS if split == "pilot" else protocol.TASK_NAMES
        count = PILOT_STATES if split == "pilot" else TEST_STATES
        plan = configuration(split, tasks, count)
        paths = collect_anchors(args, plan)
        check_anchor_set(paths)
        protocol.json_write(args.output / f"{args.stage}.json", plan)
        print(json.dumps({task: len(points) for task, points in paths.items()}), flush=True)
    elif args.stage == "pilot":
        plan = configuration("pilot", protocol.REPRESENTATIVE_TASKS, PILOT_STATES)
        paths = collect_anchors(args, plan)
        check_anchor_set(paths)
        pilot = calibrate(args, paths)
        manifest = freeze_manifest(args, pilot)
        collect_split(args, manifest, "pilot")
    else:
        manifest = v1.json_read(args.output / "manifest.json")
        if args.stage == "full":
            paths = collect_anchors(args, manifest["splits"]["test"])
            check_anchor_set(paths)
        collect_split(args, manifest, "test", verify_only=args.stage == "verify")


if __name__ == "__main__":
    main()
