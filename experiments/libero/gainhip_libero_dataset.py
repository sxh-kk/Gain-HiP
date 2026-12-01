"""Collect fixed-start, action-matched LIBERO histories and query outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_policy_worker import OBSERVATION_KEYS, PolicyProcess


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "datasets" / "libero_gainhip_v1"
RELEASE = ROOT / ".local" / "fastwam-release"
OPENWAM_RELEASE = ROOT / ".local" / "openwam-release"
OPENWAM_CHECKPOINT = "checkpoint_step_10690.safetensors"
ANCHOR_VERSION = 3
MAX_POLICY_STEPS = 300
MAX_ATTEMPTS = 3
PHYSICAL_KIND_CANDIDATES = {
    "mass": (0.5, 0.75, 1.5, 2.0, 4.0, 8.0, 16.0, 32.0),
    "damping": (0.5, 0.75, 1.5, 2.0, 3.0, 4.0, 4.25, 4.5, 6.0),
    "friction": (0.4, 0.65, 0.9, 0.925, 0.95, 0.975, 1.025, 1.05, 1.075, 1.15, 1.25, 1.5, 2.0),
}
PILOT_SEPARATION_STD = 2.0
PILOT_MILD_HISTORY_DISTANCE = 1.9


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_commit(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def policy_paths(args):
    if args.source == "openwam":
        checkpoint = args.openwam_checkpoint
        if checkpoint.is_dir():
            checkpoint /= OPENWAM_CHECKPOINT
        return args.openwam_root, checkpoint, checkpoint.with_name("normalization_stats.npy")
    stats = args.stats or args.checkpoint.with_name(args.checkpoint.stem + "_dataset_stats.json")
    return args.fastwam_root, args.checkpoint, stats


def policy_record(args):
    root, checkpoint, stats = policy_paths(args)
    record = {
        "source": args.source,
        "checkout": git_commit(root),
        "checkpoint": checkpoint.name,
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_sha256": protocol.file_digest(checkpoint),
        "stats_sha256": protocol.file_digest(stats),
    }
    if args.source == "openwam":
        record["config_sha256"] = protocol.file_digest(checkpoint.with_name("config.yaml"))
    else:
        record["action_scheduler_shift"] = 5.0  # Setting of the original released LIBERO checkpoint.
    record["adapter_sha256"] = protocol.file_digest(Path(__file__).with_name("gainhip_libero_policy.py"))
    return record


def environment_record():
    import libero
    import mujoco
    import robosuite

    try:
        libero_commit = git_commit(Path(libero.__path__[0]))
    except (AttributeError, IndexError, subprocess.CalledProcessError):
        libero_commit = None
    return {
        "libero_commit": libero_commit, "mujoco": mujoco.__version__,
        "robosuite": robosuite.__version__, "control_hz": protocol.CONTROL_HZ,
    }


def simulator_protocol():
    names = ("gainhip_libero_protocol.py", "gainhip_libero_scene.py")
    return {name: protocol.file_digest(Path(__file__).with_name(name)) for name in names}


def anchor_path(output, source, task, init_id):
    return output / "anchors" / source / task / f"init-{init_id:02d}.npz"


def row_path(output, source, split, task, init_id):
    return output / source / split / task / f"init-{init_id:02d}.npz"


class AnchorCollector:
    """Load the inference runtime only if a requested anchor does not exist."""

    def __init__(self, args, record, *, scene_factory=None, stable_steps=2):
        self.args = args
        self.scene_factory = scene_factory
        self.stable_steps = stable_steps
        self.record = np.array(json.dumps(record, sort_keys=True))
        environment = {"runtime": environment_record(), "protocol": simulator_protocol()}
        if scene_factory is not None:
            environment["scene_factory"] = scene_factory.__name__
        if stable_steps != 2:
            environment["stable_steps"] = stable_steps
        self.environment = np.array(json.dumps(environment, sort_keys=True))
        self.policy = None
        self.scene = None
        self.task = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            if self.scene is not None:
                self.scene.close()
        finally:
            if self.policy is not None:
                self.policy.close()

    def ensure(self, task, init_id):
        path = anchor_path(self.args.output, self.args.source, task, init_id)
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                if (stored["version"].item() != ANCHOR_VERSION or stored["policy"].item() != self.record.item()
                        or stored["environment"].item() != self.environment.item()):
                    raise ValueError(f"Existing anchor has different collection settings: {path}")
            return path

        if self.policy is None:
            root, checkpoint, stats = policy_paths(self.args)
            self.policy = PolicyProcess(
                self.args.policy_python, self.args.source, root=root, checkpoint=checkpoint,
                stats=stats, model_base=self.args.model_base,
            )
        if self.task != task:
            from experiments.libero.gainhip_libero_scene import LiberoScene

            if self.scene is not None:
                self.scene.close()
            factory = self.scene_factory or LiberoScene
            self.scene = factory(task, render=True)
            self.task = task
        start = perf_counter()
        for attempt in range(MAX_ATTEMPTS):
            anchors = nominal_anchors(self.scene, self.policy, task, init_id, attempt, stable_steps=self.stable_steps)
            if anchors is not None:
                protocol.npz_write(
                    path, version=np.array(ANCHOR_VERSION), policy=self.record, environment=self.environment, **anchors,
                )
                print(
                    f"anchors {self.args.source} {task} init {init_id:02d}: "
                    f"step {anchors['anchor_step'].tolist()}, success={anchors['nominal_success'].item()}, "
                    f"{perf_counter() - start:.1f}s",
                    flush=True,
                )
                return path
        raise RuntimeError(f"No contact anchors in {MAX_ATTEMPTS} policy runs for {task} init {init_id}")


def nominal_anchors(scene, policy, task, init_id, attempt, *, stable_steps=2):
    """Acquire both task phases, preserving the unmodified policy action source."""
    policy.reset()
    obs = scene.reset(init_id)
    wait = np.zeros(7, dtype=np.float32)
    wait[-1] = -1
    for _ in range(policy.wait_steps):
        obs, _ = scene.step(wait)
    snapshots, contact, planned, commands = [], [], {}, []
    active_actions = np.empty((0, 7), dtype=np.float32)
    first_contact = stable_contact = None
    success = False
    for step in range(MAX_POLICY_STEPS + 1):
        snapshots.append(scene.state())
        contact.append(scene.phase(obs) == "engaged")
        if contact[-1] and first_contact is None:
            first_contact = step
        if stable_contact is None and len(contact) >= stable_steps and all(contact[-stable_steps:]):
            stable_contact = step
        if success or step == MAX_POLICY_STEPS:
            break
        if len(active_actions) == 0:
            planned[step] = policy.predict(
                obs, scene.task_instruction, seed=protocol.deterministic_seed(task, init_id, attempt, step),
            )
            active_actions = planned[step][:policy.replan_steps]
        obs, success = scene.step(active_actions[0])
        commands.append(active_actions[0].copy())
        active_actions = active_actions[1:]
    if first_contact in (None, 0) or stable_contact is None:
        return None

    anchor_steps = (max(0, first_contact - 4), stable_contact)
    values = {
        "snapshot": [], "reference_obs": [], "reference_truth": [], "policy_action": [],
        **{key: [] for key in OBSERVATION_KEYS},
    }
    for step in anchor_steps:
        anchor_obs = scene.restore(snapshots[step])
        chunk = planned.get(step)
        if chunk is None:
            # Reset stateful policy sessions before asking for a plan at an earlier snapshot.
            policy.reset()
            chunk = policy.predict(
                anchor_obs, scene.task_instruction,
                seed=protocol.deterministic_seed(task, init_id, attempt, step, "anchor"),
            )
        protocol.action_variants(chunk)
        values["snapshot"].append(snapshots[step])
        values["reference_obs"].append(scene.observe(anchor_obs))
        values["reference_truth"].append(scene.truth())
        values["policy_action"].append(chunk[:protocol.QUERY_STEPS])
        for key in OBSERVATION_KEYS:
            values[key].append(anchor_obs[key])
    return {
        **{key: np.stack(items) for key, items in values.items()},
        "anchor_step": np.array(anchor_steps),
        "nominal_success": np.array(success),
        "nominal_attempt": np.array(attempt),
        "nominal_control_steps": np.array(len(snapshots) - 1),
        "nominal_start": snapshots[0],
        "nominal_action": np.stack(commands),
    }


def replay(scene, snapshot, actions, *, gain, factor, speed_delta=0, noise=None, store_end=False):
    obs = scene.restore(snapshot, gain=gain, factor=factor, speed_delta=speed_delta)
    states = [scene.observe(obs)]
    truth = [scene.truth()]
    contact = [scene.phase(obs) == "engaged"]
    successes = [scene.success]
    applied = []
    for issued in actions:
        obs, success = scene.step(issued)
        states.append(scene.observe(obs))
        truth.append(scene.truth())
        contact.append(scene.phase(obs) == "engaged")
        successes.append(success)
        applied.append(scene.applied_action.copy())
    states = np.array(states, dtype=np.float32)
    result = {
        "action": actions,
        "applied_action": np.array(applied, dtype=np.float32),
        "observation": states if noise is None else states + noise,
        "truth": np.array(truth, dtype=np.float32),
        "engaged": np.array(contact, dtype=bool),
        "success": np.array(successes, dtype=bool),
    }
    for key in ("action", "applied_action", "observation", "truth"):
        if not np.isfinite(result[key]).all():
            raise FloatingPointError(f"Non-finite values in rollout {key}")
    if store_end:
        result["end_snapshot"] = scene.state()
    return result


def branch_group(scene, actions, snapshot, config, scales, key, *, history):
    rows = []
    for branch, command in enumerate(actions):
        noise = protocol.observation_noise(scales, len(command), protocol.deterministic_seed(*key, branch))
        rows.append(replay(scene, snapshot, command, noise=noise, store_end=history, **config))
    return stack_rows(rows)


def stack_rows(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def independent_signal(values, nuisance):
    """Whitened distance remaining after projecting out local nuisance directions."""
    matrix = np.stack(nuisance, axis=1)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    basis = u[:, s > max(float(s[0]) * 1e-5, 1e-8)]
    residual = values - basis @ (basis.T @ values)
    return float(np.linalg.norm(residual))


def pilot_probes(scene, anchors):
    scales = protocol.noise_scales(scene.observation_names)
    probes = []
    for anchor in anchors:
        for snapshot, chunk in zip(anchor["snapshot"], anchor["policy_action"]):
            histories, queries = protocol.action_variants(chunk)
            for actions in (histories[1], histories[2], queries[1]):
                view = slice(len(actions) // 4, None, len(actions) // 4)
                base = replay(scene, snapshot, actions, gain=1.0, factor=1.0)["observation"]
                by_gain = replay(scene, snapshot, actions, gain=0.85, factor=1.0)["observation"]
                by_state = replay(
                    scene, snapshot, actions, gain=1.0, factor=1.0, speed_delta=protocol.SPEED_PERTURBATION,
                )["observation"]
                g = (by_gain - base) / scales
                z = (by_state - base) / scales
                probes.append((snapshot, actions, view, base, g, z))
    return probes


def measure_factor(scene, anchors, factor, probes=None):
    if probes is None:
        probes = pilot_probes(scene, anchors)
    scales = protocol.noise_scales(scene.observation_names)
    history_scores, query_scores = [], []
    for snapshot, actions, view, base, g, z in probes:
        varied = replay(scene, snapshot, actions, gain=1.0, factor=factor)
        effect = (varied["observation"] - base) / scales
        d4, g4, z4 = (value[view].reshape(-1) for value in (effect, g, z))
        dense, g_dense, z_dense = (value[1:].reshape(-1) for value in (effect, g, z))
        scores = history_scores if len(actions) == protocol.HISTORY_STEPS else query_scores
        scores.append({
            "factor": independent_signal(d4, (g4, z4)),
            "gain": independent_signal(g4, (d4, z4)),
            "dense_factor": independent_signal(dense, (g_dense, z_dense)),
            "contact": bool(varied["engaged"].any()),
            "success": bool(varied["success"].any()),
        })
    feasible = 0
    for anchor in anchors:
        full = replay(scene, anchor["nominal_start"], anchor["nominal_action"], gain=1.0, factor=factor)
        feasible += int(full["success"].any())
    return {
        "factor": factor,
        "history_factor_distance_p75": float(np.quantile([x["factor"] for x in history_scores], 0.75)),
        "history_16_factor_distance_p75": float(np.quantile([x["dense_factor"] for x in history_scores], 0.75)),
        "history_gain_distance_p75": float(np.quantile([x["gain"] for x in history_scores], 0.75)),
        "query_factor_distance_p75": float(np.quantile([x["factor"] for x in query_scores], 0.75)),
        "contact_fraction": float(np.mean([x["contact"] for x in history_scores + query_scores])),
        "candidate_success_count": sum(x["success"] for x in query_scores),
        "nominal_plan_success_count": feasible,
    }


def calibrate_factors(scene, anchors, kind):
    probes = pilot_probes(scene, anchors)
    records = [measure_factor(scene, anchors, factor, probes) for factor in PHYSICAL_KIND_CANDIDATES[kind]]
    feasible = [
        x for x in records if x["contact_fraction"] > 0
        and (x["candidate_success_count"] > 0 or x["nominal_plan_success_count"] > 0)
    ]
    low_candidates = [x for x in feasible if x["factor"] < 1]
    if not low_candidates:
        raise ValueError(f"Pilot needs a feasible {kind} factor below nominal: {records}")
    low = max(low_candidates, key=lambda x: x["history_factor_distance_p75"])
    eligible = [
        x for x in feasible if x["factor"] > 1
        and x["history_16_factor_distance_p75"] >= PILOT_MILD_HISTORY_DISTANCE
        and x["query_factor_distance_p75"] >= PILOT_SEPARATION_STD
    ]
    strong = next((x for x in eligible if x["history_factor_distance_p75"] >= PILOT_SEPARATION_STD), None)
    if len(eligible) < 2 or strong is None:
        raise ValueError(f"Pilot needs two identifiable, feasible {kind} factors above nominal: {records}")
    other = next(x for x in eligible if x is not strong)
    high = sorted((strong, other), key=lambda x: x["factor"])
    if not any(x["history_gain_distance_p75"] >= PILOT_SEPARATION_STD for x in [low, *high]):
        raise ValueError(f"Hidden command gain was confounded with {kind} or initial speed: {records}")
    return [low["factor"], 1.0, *(x["factor"] for x in high)], records


def verify_replay(scene, anchor):
    command, _ = protocol.action_variants(anchor["policy_action"][1])
    snapshot = anchor["snapshot"][1]
    one = replay(scene, snapshot, command[0], gain=1.0, factor=1.0)
    replay(scene, snapshot, command[2], gain=1.15, factor=1.5, speed_delta=protocol.SPEED_PERTURBATION)
    two = replay(scene, snapshot, command[0], gain=1.0, factor=1.0)
    scales = protocol.noise_scales(scene.observation_names)
    error = np.max(np.abs(one["observation"] - two["observation"]) / scales)
    if error >= 0.1 or not np.array_equal(one["success"], two["success"]):
        raise ValueError(f"Snapshot replay failed for {scene.task_instruction}: {error:.6g} noise std")
    return float(error)


_SCENE = None
_SCENE_TASK = None


def worker_scene(task):
    global _SCENE, _SCENE_TASK
    if _SCENE_TASK != task:
        from experiments.libero.gainhip_libero_scene import LiberoScene

        if _SCENE is not None:
            _SCENE.close()
        _SCENE = LiberoScene(task, render=False)
        _SCENE_TASK = task
        if not np.isclose(_SCENE.step_seconds, 1 / protocol.CONTROL_HZ):
            raise ValueError(f"Expected {protocol.CONTROL_HZ} Hz, got {_SCENE.step_seconds} s per step")
    return _SCENE


def collect_shard(output, source, split, task, init_id, factors, digest):
    anchor_file = anchor_path(output, source, task, init_id)
    path = row_path(output, source, split, task, init_id)
    anchor_digest = protocol.file_digest(anchor_file)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != digest or data["anchor_sha256"].item() != anchor_digest:
                raise ValueError(f"Existing shard is from a different collection: {path}")
        return "reused"
    anchor = load_npz(anchor_file)
    scene = worker_scene(task)
    scales = protocol.noise_scales(scene.observation_names)
    query_count = len(protocol.QUERY_NAMES) if split == "test" else len(protocol.QUERY_NAMES) - 1
    cases = protocol.physics_cases(factors, split)
    state_ids = [next(x["id"] for x in cases if x["gain"] == x["factor"] == 1.0)]
    state_ids += [x["id"] for x in cases if x["held_out"]][:1]
    all_histories, all_queries, all_state_perturbations = [], [], []
    physical_details = None
    for phase, (snapshot, chunk) in enumerate(zip(anchor["snapshot"], anchor["policy_action"])):
        commands, queries = protocol.action_variants(chunk)
        histories, outcomes, state_perturbations = [], [], []
        recorded_physics = []
        for case in cases:
            config = {"gain": case["gain"], "factor": case["factor"]}
            key = (source, task, init_id, phase)
            scene.restore(snapshot, **config)
            recorded_physics.append(scene.factor_details())
            histories.append(branch_group(scene, commands, snapshot, config, scales, (*key, "history"), history=True))
            outcomes.append(
                branch_group(scene, queries[:query_count], snapshot, config, scales, (*key, "query"), history=False)
            )
            if split == "test" and case["id"] in state_ids:
                altered = {**config, "speed_delta": protocol.SPEED_PERTURBATION}
                state_perturbations.append(
                    branch_group(scene, commands[:1], snapshot, altered, scales, (*key, "history"), history=True)
                )
        if physical_details is None:
            physical_details = recorded_physics
        all_histories.append(stack_rows(histories))
        all_queries.append(stack_rows(outcomes))
        if state_perturbations:
            all_state_perturbations.append(stack_rows(state_perturbations))

    values = {
        "manifest_sha256": np.array(digest),
        "anchor_sha256": np.array(anchor_digest),
        "physics_ids": np.array([case["id"] for case in cases]),
        "physics_gain": np.array([case["gain"] for case in cases]),
        "physics_factor": np.array([case["factor"] for case in cases]),
        "physics_held_out": np.array([case["held_out"] for case in cases]),
        "physics_details": np.array(json.dumps(physical_details, sort_keys=True)),
        "reference_obs": anchor["reference_obs"],
        "reference_truth": anchor["reference_truth"],
        "nominal_success": anchor["nominal_success"],
        "observation_names": np.array(scene.observation_names),
        "truth_names": np.array(scene.truth_names),
        "observation_noise_std": scales,
        "history_observation_mask": protocol.observation_masks(),
        "history_time_s": np.arange(protocol.HISTORY_STEPS + 1) / protocol.CONTROL_HZ,
        "query_time_s": np.arange(protocol.QUERY_STEPS + 1) / protocol.CONTROL_HZ,
    }
    for prefix, rows in (("history", all_histories), ("query", all_queries), ("state_perturbed", all_state_perturbations)):
        if rows:
            values.update({f"{prefix}_{name}": item for name, item in stack_rows(rows).items()})
    if all_state_perturbations:
        values["state_perturbed_physics_ids"] = np.array([x["id"] for x in cases if x["id"] in state_ids])
    protocol.npz_write(path, **values)
    return "generated"


@contextmanager
def workers(count):
    if count == 1:
        yield None
    else:
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            yield pool


def build_shards(args, rows, factors, digest, record):
    completed = 0
    errors = []
    with workers(args.workers) as pool, AnchorCollector(args, record) as collector:
        pending = {}
        for split, task, init_id in rows:
            key = (split, task, init_id)
            try:
                collector.ensure(task, init_id)
                call = (args.output, args.source, *key, factors[task], digest)
                if pool is None:
                    status = collect_shard(*call)
                    completed += 1
                    print(f"shard {completed}/{len(rows)} {split} {task} {init_id}: {status}", flush=True)
                else:
                    pending[pool.submit(collect_shard, *call)] = key
            except (RuntimeError, ValueError, OSError) as exc:
                errors.append((key, str(exc)))
                print(f"case failed {key}: {exc}", file=sys.stderr, flush=True)
        for future in as_completed(pending):
            key = pending[future]
            try:
                status = future.result()
                completed += 1
                print(f"shard {completed}/{len(rows)} {' '.join(map(str, key))}: {status}", flush=True)
            except Exception as exc:
                errors.append((key, str(exc)))
                print(f"case failed {key}: {exc}", file=sys.stderr, flush=True)
    if errors:
        protocol.json_write(args.output / f"{args.source}-{args.stage}-errors.json", errors)
        raise RuntimeError(f"{len(errors)} of {len(rows)} shard jobs failed; successful shards are ready to resume")


def calibrate_task(task, anchor_files):
    from experiments.libero.gainhip_libero_scene import TASKS, LiberoScene

    kind = TASKS[task]["factor_kind"]
    scene = LiberoScene(task, render=False)
    try:
        anchors = [load_npz(path) for path in anchor_files]
        replay_error = max(verify_replay(scene, anchor) for anchor in anchors)
        factors, records = calibrate_factors(scene, anchors, kind)
    finally:
        scene.close()
    return {
        "factor_kind": kind, "factors": factors, "maximum_replay_error_noise_std": replay_error,
        "calibration": records,
    }


def run_pilot(args, policy):
    from experiments.libero.gainhip_libero_scene import TASKS

    frozen = args.output / "manifest.json"
    if frozen.exists():
        raise FileExistsError(f"{frozen} already exists. Use --stage full to continue collecting.")
    diagnostics = {}
    with workers(min(args.workers, len(protocol.TASK_NAMES))) as pool:
        pending = {}
        with AnchorCollector(args, policy) as collector:
            for task in protocol.TASK_NAMES:
                inputs = [collector.ensure(task, init_id) for init_id in protocol.PILOT_IDS]
                if pool is None:
                    diagnostics[task] = calibrate_task(task, inputs)
                else:
                    pending[pool.submit(calibrate_task, task, inputs)] = task
        failures = {}
        for future in as_completed(pending):
            task = pending[future]
            try:
                diagnostics[task] = future.result()
            except (RuntimeError, ValueError) as exc:
                failures[task] = str(exc)
        protocol.json_write(args.output / "pilot-calibration.json", diagnostics)
        if failures:
            path = args.output / "pilot-calibration-errors.json"
            protocol.json_write(path, failures)
            raise ValueError(f"Pilot calibration failed for {list(failures)}. See {path}.")

    factors = {task: diagnostics[task]["factors"] for task in protocol.TASK_NAMES}
    for task, values in factors.items():
        error = diagnostics[task]["maximum_replay_error_noise_std"]
        print(f"calibrated {task}: {values}, replay {error:.3g} noise std", flush=True)
    manifest = {
        "schema_version": 1,
        "environment": environment_record(),
        "simulator_protocol": simulator_protocol(),
        "primary_policy": policy,
        "tasks": {task: TASKS[task] for task in protocol.TASK_NAMES},
        "factors": factors,
        "gains": protocol.GAINS,
        "splits": protocol.SPLITS,
        "pilot_init_ids": protocol.PILOT_IDS,
        "representative_tasks": protocol.REPRESENTATIVE_TASKS,
        "anchor_phases": protocol.PHASES,
        "history_names": protocol.HISTORY_NAMES,
        "query_names": protocol.QUERY_NAMES,
        "history_steps": protocol.HISTORY_STEPS,
        "query_steps": protocol.QUERY_STEPS,
        "observation_budgets": protocol.OBSERVATION_BUDGETS,
        "pilot_minimum_separation_std": PILOT_SEPARATION_STD,
        "pilot_mild_history_distance": PILOT_MILD_HISTORY_DISTANCE,
        "speed_perturbation": protocol.SPEED_PERTURBATION,
        "nominal_attempts": MAX_ATTEMPTS,
    }
    candidate = args.output / "pilot-manifest.json"
    protocol.json_write(candidate, manifest)
    rows = [("pilot", task, init_id) for task in protocol.REPRESENTATIVE_TASKS for init_id in protocol.PILOT_IDS]
    digest = protocol.file_digest(candidate)
    build_shards(args, rows, factors, digest, policy)
    summary = verify_rows(args.output, "fastwam", rows, digest, factors)
    protocol.json_write(args.output / "pilot-summary.json", summary)
    candidate.replace(frozen)
    print(f"Frozen {frozen} after validating the pilot", flush=True)


def verify_rows(output, source, rows, digest, factors):
    manifest = {
        "policy_source": source, "manifest_sha256": digest, "expected_shards": len(rows),
        "verified_shards": 0, "missing": [], "splits": {},
    }
    for split, task, init_id in rows:
        path = row_path(output, source, split, task, init_id)
        if not path.exists():
            manifest["missing"].append(str(path.relative_to(output)))
            continue
        anchor_file = anchor_path(output, source, task, init_id)
        cases = protocol.physics_cases(factors[task], split)
        count = len(cases)
        query_count = len(protocol.QUERY_NAMES) if split == "test" else len(protocol.QUERY_NAMES) - 1
        with np.load(path, allow_pickle=False) as data:
            if str(data["manifest_sha256"].item()) != digest or str(data["anchor_sha256"].item()) != protocol.file_digest(anchor_file):
                raise ValueError(f"Provenance mismatch in {path}")
            records = manifest["splits"].setdefault(split, {
                "initial_states": 0, "histories": 0, "queries": 0, "history_control_steps": 0,
                "query_control_steps": 0, "nominal_successes": 0, "query_successes": 0,
                "history_contacts": 0, "query_contacts": 0,
            })
            observation_size = len(data["observation_names"])
            truth_size = len(data["truth_names"])
            for key, dtype in (("id", int), ("gain", float), ("factor", float), ("held_out", bool)):
                stored_key = "physics_ids" if key == "id" else f"physics_{key}"
                if not np.array_equal(data[stored_key], np.array([case[key] for case in cases], dtype=dtype)):
                    raise ValueError(f"Wrong physics assignment for {stored_key} in {path}")
            gains = data["physics_gain"][None, :, None, None, None]
            for prefix, variants, length in (
                ("history", len(protocol.HISTORY_NAMES), protocol.HISTORY_STEPS),
                ("query", query_count, protocol.QUERY_STEPS),
            ):
                actions = data[f"{prefix}_action"]
                applied = data[f"{prefix}_applied_action"]
                obs = data[f"{prefix}_observation"]
                truth = data[f"{prefix}_truth"]
                expected = (len(protocol.PHASES), count, variants, length)
                observed_shape = (*expected[:-1], length + 1)
                if (actions.shape != (*expected, 7) or obs.shape != (*observed_shape, observation_size)
                        or truth.shape != (*observed_shape, truth_size)):
                    raise ValueError(f"Wrong {prefix} shape in {path}: {actions.shape}, {obs.shape}")
                if not np.array_equal(actions, np.broadcast_to(actions[:, :1], actions.shape)):
                    raise ValueError(f"Actions differ across physics cases in {path}")
                translated = np.clip(actions[..., :3] * gains, -1, 1).astype(np.float32)
                if not np.array_equal(applied[..., :3], translated) or not np.array_equal(applied[..., 3:], actions[..., 3:]):
                    raise ValueError(f"Actuation gain mismatch in {path}")
                if not np.isfinite(obs).all() or not np.isfinite(truth).all():
                    raise ValueError(f"Non-finite values in {prefix} data in {path}")
                initial_observations = obs[:, :, :, 0]
                if not np.array_equal(initial_observations, np.broadcast_to(initial_observations[:, :1], initial_observations.shape)):
                    raise ValueError(f"Reference observations differ across physics cases in {path}")
                records["histories" if prefix == "history" else "queries"] += int(np.prod(expected[:-1]))
                records[f"{prefix}_control_steps"] += int(np.prod(expected))
                records[f"{prefix}_contacts"] += int(np.count_nonzero(data[f"{prefix}_engaged"].any(axis=-1)))
            if np.any(data["history_observation_mask"].sum(axis=1) != protocol.OBSERVATION_BUDGETS):
                raise ValueError(f"Observation budgets do not match in {path}")
            if split == "test":
                state = data["state_perturbed_observation"]
                if state.shape != (2, 2, 1, protocol.HISTORY_STEPS + 1, observation_size):
                    raise ValueError(f"Incorrect state-perturbation pair shape in {path}: {state.shape}")
                perturbed_truth = data["state_perturbed_truth"]
                if (perturbed_truth.shape != (*state.shape[:-1], truth_size) or not np.isfinite(perturbed_truth).all()
                        or not np.isfinite(state).all()):
                    raise ValueError(f"Non-finite state-perturbation data in {path}")
                nominal = next(case["id"] for case in cases if case["gain"] == case["factor"] == 1)
                held_out = next(case["id"] for case in cases if case["held_out"])
                if not np.array_equal(data["state_perturbed_physics_ids"], sorted((nominal, held_out))):
                    raise ValueError(f"Wrong state-perturbation physics assignment in {path}")
                indices = [np.flatnonzero(data["physics_ids"] == idx).item() for idx in data["state_perturbed_physics_ids"]]
                if not np.array_equal(state[:, :, 0, 0], data["history_observation"][:, indices, 0, 0]):
                    raise ValueError(f"Initial speed observation mismatch in {path}")
                if not np.array_equal(data["state_perturbed_action"][:, :, 0], data["history_action"][:, indices, 0]):
                    raise ValueError(f"Initial speed command mismatch in {path}")
                truth_diff = perturbed_truth[:, :, 0, 0] - data["history_truth"][:, indices, 0, 0]
                names = data["truth_names"].tolist()
                if task == protocol.TASK_NAMES[4]:
                    speed = truth_diff[..., names.index("drawer_opening_m_s")]
                else:
                    velocities = [names.index(f"target_v{axis}_m_s") for axis in "xyz"]
                    shift = truth_diff[..., velocities]
                    if task == protocol.TASK_NAMES[5]:
                        if not np.allclose(shift[..., 2], 0, atol=1e-6):
                            raise ValueError(f"Plate velocity perturbation is outside the table plane in {path}")
                        speed = np.linalg.norm(shift, axis=-1)
                    else:
                        if not np.allclose(shift[..., :2], 0, atol=1e-6):
                            raise ValueError(f"Mass-task velocity perturbation is outside the vertical axis in {path}")
                        speed = shift[..., 2]
                if not np.allclose(speed, protocol.SPEED_PERTURBATION, atol=1e-6):
                    raise ValueError(f"Wrong target speed perturbation in {path}")
                records["histories"] += 4
                records["history_control_steps"] += 4 * protocol.HISTORY_STEPS
            records["initial_states"] += 1
            records["nominal_successes"] += int(data["nominal_success"].item())
            records["query_successes"] += int(np.count_nonzero(data["query_success"].any(axis=-1)))
        manifest["verified_shards"] += 1
    return manifest


def formal_rows(manifest, source, tasks):
    if source == "openwam":
        return [
            ("openwam", task, init_id)
            for task in manifest["representative_tasks"] if task in tasks
            for init_id in manifest["splits"]["test"]
        ]
    return [
        (split, task, init_id)
        for split, init_ids in manifest["splits"].items()
        for task in manifest["tasks"] if task in tasks
        for init_id in init_ids
    ]


def run_formal(args, *, verify_only=False):
    manifest_path = args.output / "manifest.json"
    manifest = json_read(manifest_path)
    if simulator_protocol() != manifest["simulator_protocol"]:
        raise ValueError("The current simulator and action protocol do not match the frozen dataset")
    digest = protocol.file_digest(manifest_path)
    rows = formal_rows(manifest, args.source, args.tasks)
    if not rows:
        raise ValueError(f"No tasks requested for policy source {args.source}")
    if not verify_only:
        policy = policy_record(args)
        if environment_record() != manifest["environment"]:
            raise ValueError("The simulation environment does not match the pilot manifest")
        if args.source == "fastwam" and policy != manifest["primary_policy"]:
            raise ValueError("The policy does not match the frozen pilot manifest")
        if args.source == "openwam":
            record_file = args.output / "openwam-policy.json"
            if record_file.exists() and json_read(record_file) != policy:
                raise ValueError("The OpenWAM policy does not match the saved evaluation provenance")
            if not record_file.exists():
                protocol.json_write(record_file, policy)
        build_shards(args, rows, manifest["factors"], digest, policy)
    summary = verify_rows(args.output, args.source, rows, digest, manifest["factors"])
    name = f"{args.source}-summary.json" if set(args.tasks) == set(protocol.TASK_NAMES) else f"{args.source}-partial-summary.json"
    protocol.json_write(args.output / name, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "missing"}, ensure_ascii=False, indent=2), flush=True)
    if summary["missing"]:
        raise RuntimeError(f"{len(summary['missing'])} shards are missing. See {args.output / name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("anchors", "pilot", "full", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", choices=("fastwam", "openwam"), default="fastwam")
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.add_argument("--openwam-root", type=Path, default=ROOT / ".local" / "OpenWAM")
    parser.add_argument("--openwam-checkpoint", type=Path, default=OPENWAM_RELEASE / OPENWAM_CHECKPOINT)
    parser.add_argument("--tasks", nargs="+", choices=protocol.TASK_NAMES, default=protocol.TASK_NAMES)
    parser.add_argument("--initial-states", type=int, nargs="+", help="Initial-state IDs for the anchors stage")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "anchors":
        record = policy_record(args)
        with AnchorCollector(args, record) as collector:
            for task in args.tasks:
                for init_id in args.initial_states or protocol.PILOT_IDS:
                    collector.ensure(task, init_id)
    elif args.stage == "pilot":
        if args.source != "fastwam":
            parser.error("The collection pilot uses the primary Fast-WAM policy")
        run_pilot(args, policy_record(args))
    else:
        run_formal(args, verify_only=args.stage == "verify")


if __name__ == "__main__":
    main()
