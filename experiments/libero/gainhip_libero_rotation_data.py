"""Collect shared-command probes and fixed-start queries under paired XY rotations."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS, initial_seed
from experiments.libero.gainhip_libero_pilot_collect import (
    PANELS,
    POLICY_PYTHON,
    RUNTIME,
    WAN_MODEL,
    WARMUP_ACTION,
    PilotScene,
    PilotTrace,
    advance,
    digest_arrays,
    policy_plan,
    rotate_xy,
)
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess


PANEL = "bowl-rotation"
WARMUP_STEPS = 30
PROBE_STEPS = 10
QUERY_STEPS = 16
QUERY_ROTATION_DEGREES = 25.0


def replay(scene, anchor, angle, commands, phase, *, panel=PANEL):
    scene.rotation_degrees = angle
    scene.set_video_capture(False)
    obs = scene.restore(anchor)
    trace = PilotTrace(video=False)
    trace.observe(scene, obs)
    obs = advance(scene, trace, obs, commands, phase, panel=panel)
    if len(trace.actions) != len(commands):
        raise ValueError(f"{phase} ended before its fixed {len(commands)}-step horizon")
    return obs, trace


def collect_family(scene, worker, family_seed, policy_seed, path, *, panel=PANEL):
    _, physics = PANELS[panel]
    cases = (physics["low"], physics["high"])
    scene.rotation_degrees = 0.0
    scene.set_video_capture(False)
    obs = scene.reset(family_seed)
    warmup = PilotTrace(video=False)
    warmup.observe(scene, obs)
    obs = advance(scene, warmup, obs, np.repeat(WARMUP_ACTION[None], WARMUP_STEPS, axis=0), "warmup", panel=panel)
    if len(warmup.actions) != WARMUP_STEPS or scene.success:
        raise ValueError(f"Unexpected early success while warming up family {family_seed}")
    anchor = scene.state()
    probe = policy_plan(worker, scene, obs, family_seed, policy_seed, WARMUP_STEPS)
    probe_commands = probe[0][:PROBE_STEPS]
    obs, _ = replay(scene, anchor, physics["nominal"], probe_commands, "nominal_probe", panel=panel)
    query = policy_plan(worker, scene, obs, family_seed, policy_seed, WARMUP_STEPS + PROBE_STEPS)
    if len(query[0]) < QUERY_STEPS:
        raise ValueError("FastWAM action chunk is shorter than the fixed query horizon")
    base_query = query[0][:QUERY_STEPS].copy()
    alternate_query = base_query.copy()
    alternate_query[:, :2] = [rotate_xy(command[:2], QUERY_ROTATION_DEGREES) for command in base_query]
    query_commands = np.clip(np.stack((base_query, alternate_query)), scene.action_low, scene.action_high)
    if np.array_equal(query_commands[0], query_commands[1]):
        raise ValueError(f"Queries have identical clipped commands in family {family_seed}")

    probes, queries = [], []
    for angle in cases:
        _, trace = replay(scene, anchor, angle, probe_commands, "probe", panel=panel)
        probes.append(trace)
        queries.append([replay(scene, anchor, angle, commands, "query", panel=panel)[1]
                        for commands in query_commands])

    probe_actions = np.asarray([trace.actions for trace in probes], dtype=np.float32)
    probe_observations = np.asarray([trace.observations for trace in probes], dtype=np.float32)
    query_actions = np.asarray([[trace.actions for trace in group] for group in queries], dtype=np.float32)
    query_observations = np.asarray([[trace.observations for trace in group] for group in queries], dtype=np.float32)
    np.testing.assert_array_equal(probe_actions[0], probe_actions[1])
    np.testing.assert_array_equal(query_actions[0], query_actions[1])
    reference = np.broadcast_to(probe_observations[0, 0], (2, 2, 9))
    np.testing.assert_allclose(query_observations[:, :, 0], reference, rtol=0, atol=1e-7)
    np.testing.assert_allclose(probe_observations[:, 0], reference[0], rtol=0, atol=1e-7)
    if any(np.array_equal(commands[:PROBE_STEPS], probe_actions[0]) for commands in query_actions[0]):
        raise ValueError(f"A query repeats the probe in family {family_seed}")
    protocol.npz_write(
        path, anchor=anchor, anchor_sha256=np.asarray(digest_arrays(anchor)), case_angles_degrees=np.asarray(cases),
        probe_actions=probe_actions, probe_observations=probe_observations,
        probe_applied_actions=np.asarray([trace.applied for trace in probes], dtype=np.float32),
        query_actions=query_actions, query_observations=query_observations,
        query_applied_actions=np.asarray([[trace.applied for trace in group] for group in queries], dtype=np.float32),
        policy_plan_seeds=np.asarray([probe[1], query[1]]), policy_input_sha256=np.asarray([probe[2], query[2]]),
    )


def freeze_manifest(args, seeds):
    from libero.libero import get_libero_path

    task, physics = PANELS[args.panel]
    spec = COLLECTION_TASKS[task]
    manifest = {
        "schema": "libero-rotation-fixed-start-v1", "task": task, "cases": [physics["low"], physics["high"]],
        "train": seeds[:args.train_families], "validation": seeds[args.train_families:],
        "root_seed": args.root_seed, "policy_seed": args.policy_seed, "shards": args.shards,
        "warmup_steps": WARMUP_STEPS, "probe_steps": PROBE_STEPS, "query_steps": QUERY_STEPS,
        "query_rotation_degrees": QUERY_ROTATION_DEGREES,
        "sha256": {key: protocol.file_digest(path) for key, path in (
            ("checkpoint", args.checkpoint), ("stats", args.stats),
            ("fastwam_config", args.fastwam_root / "configs/sim_libero.yaml"),
            ("bddl", Path(get_libero_path("bddl_files")) / spec.bddl_path),
        )},
    }
    with (args.output / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = args.output / "manifest.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"Existing dataset has a different frozen collection protocol: {path}")
        else:
            protocol.json_write(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=tuple(panel for panel in PANELS if panel.endswith("-rotation")), default=PANEL)
    parser.add_argument("--families", type=int, default=32)
    parser.add_argument("--train-families", type=int, default=24)
    parser.add_argument("--root-seed", type=int, default=20261210)
    parser.add_argument("--policy-seed", type=int, default=137)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--render-device", type=int, default=-1)
    parser.add_argument("--policy-python", type=Path, default=POLICY_PYTHON)
    parser.add_argument("--fastwam-root", type=Path, default=RUNTIME / "FastWAM-adm")
    parser.add_argument("--checkpoint", type=Path, default=RUNTIME / "fastwam-release/libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path, default=RUNTIME / "fastwam-release/libero_uncond_2cam224_dataset_stats.json")
    parser.add_argument("--wan-model", type=Path, default=WAN_MODEL)
    args = parser.parse_args()
    if not 0 < args.train_families < args.families:
        parser.error("Leave one or more families in both training and validation")
    if not 0 <= args.shard_index < args.shards <= args.families:
        parser.error("Shard index must be in [0, shards), with one or more families per shard")
    if any(not 0 <= seed < 2**32 for seed in (args.root_seed, args.policy_seed)):
        parser.error("Root and policy seeds must be unsigned 32-bit integers")

    task, _ = PANELS[args.panel]
    seeds = [initial_seed(args.root_seed, "pilot", task, index) for index in range(args.families)]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    freeze_manifest(args, seeds)
    with (args.output / f".shard-{args.shard_index}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [(seed, records / f"family-{seed}.npz") for seed in seeds[args.shard_index::args.shards]]
        pending = [(seed, path) for seed, path in pending if not path.is_file()]
        if not pending:
            return
        scene = PilotScene(task, render=True, task_spec=COLLECTION_TASKS[task], camera_size=224,
                           render_device=args.render_device, official_initial_states=False)
        try:
            with PolicyProcess(args.policy_python, "fastwam", root=args.fastwam_root, checkpoint=args.checkpoint,
                               stats=args.stats, model_base=args.wan_model.parent, wan_model=args.wan_model) as worker:
                if (worker.wait_steps, worker.replan_steps) != (WARMUP_STEPS, PROBE_STEPS):
                    raise ValueError("FastWAM warmup and replan settings must match the collection protocol")
                for seed, path in pending:
                    collect_family(scene, worker, seed, args.policy_seed, path, panel=args.panel)
                    print(f"Saved {path}", flush=True)
        finally:
            scene.close()


if __name__ == "__main__":
    main()
