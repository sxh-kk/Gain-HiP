"""Collect the prospective 200-initial-state drawer paired-decision cohort."""

import argparse
from concurrent.futures import FIRST_COMPLETED, wait
import fcntl
from pathlib import Path
import sys

import numpy as np

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_drawer_repair_data as repair
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v3_decisions as v3
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess


TASK = repair.TASK
DATASET = v2.ROOT / "datasets" / "libero_gainhip_drawer_decision"
TARGET = 200
RESERVE = 20
ANCHOR = protocol.PHASES.index("engaged")
PROBE = v2.HISTORY_PROBES.index("gain")
OPENING = 3


def archived_cohorts(v2_root):
    for root, name in (
        (v2_root, "manifest.json"), (v2_root, "training-manifest.json"),
        (v3.DATASET, "manifest.json"), (v3.DATASET / "scoring", "manifest.json"),
        (repair.DATASET, "manifest.json"),
    ):
        for split in v1.json_read(root / name)["splits"].values():
            yield root, split.get(TASK, [])


def freeze_manifest(args):
    source = args.v2 / "manifest.json"
    reference = v1.json_read(source)
    used = {initial for _, ids in archived_cohorts(args.v2) for initial in ids}
    initials = [
        protocol.deterministic_seed("gainhip-libero-drawer-decision", "prospective-v1", TASK, index)
        for index in range(TARGET + RESERVE)
    ]
    if len(set(initials)) != len(initials) or used.intersection(initials):
        raise ValueError("Prospective initial IDs must be distinct from all previous drawer cohorts")
    manifest = {
        "task": TASK,
        "target_initial_states": TARGET,
        "ordered_initial_ids": initials,
        "replacement_rule": "Only when the pinned policy cannot obtain a stable contact anchor after three runs",
        "source_v2_manifest_sha256": protocol.file_digest(source),
        "source_drawer_repair_manifest_sha256": protocol.file_digest(repair.DATASET / "manifest.json"),
        "simulator": v1.simulator_protocol(),
        "environment": reference["environment"],
        "primary_policy": reference["primary_policy"],
        "anchor_stable_steps": reference["anchor_stable_steps"],
        "query_anchor": protocol.PHASES[ANCHOR],
        "history_probe": v2.HISTORY_PROBES[PROBE],
        "history_speed_delta_m_s": 0.0,
        "damping_multiplier": 1.0,
        "gain_levels": list(v2.GAIN_OPTIONS),
        "feedback_steps": reference["feedback_steps"],
        "query_names": list(v2.QUERY_NAMES),
        "query_steps": protocol.QUERY_STEPS,
    }
    path = args.output / "manifest.json"
    if path.is_file():
        if v1.json_read(path) != manifest:
            raise ValueError(f"Collection differs from the frozen protocol in {path}")
    else:
        protocol.json_write(path, manifest)
    return manifest


def replay_path(root, initial):
    return root / "test" / TASK / f"init-{initial:02d}.npz"


def collect_replay(root, initial, digest):
    path = replay_path(root, initial)
    anchor = v1.anchor_path(root, "fastwam", TASK, initial)
    anchor_sha = protocol.file_digest(anchor)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != digest or data["anchor_sha256"].item() != anchor_sha:
                raise ValueError(f"Existing replay has different inputs: {path}")
        return

    saved = v1.load_npz(anchor)
    scene = v1.worker_scene(TASK)
    snapshot = saved["snapshot"][ANCHOR]
    chunk = saved["policy_action"][ANCHOR]
    scene.restore(snapshot)
    goal = v2.goal_position(scene)[OPENING]
    history = v2.probes(chunk, scene.factor_kind, ANCHOR)[PROBE]
    candidates = v2.queries(chunk, scene.factor_kind, ANCHOR)
    scales = protocol.noise_scales(scene.observation_names)
    key = ("test", TASK, initial, ANCHOR)
    feedback = protocol.observation_noise(scales, len(history), protocol.deterministic_seed(*key, "history", PROBE))
    histories, series = [], []
    for gain in v2.GAIN_OPTIONS:
        probe = v1.replay(scene, snapshot, history, gain=gain, factor=1.0, noise=feedback)
        histories.append(probe["observation"])
        result = [v1.replay(scene, snapshot, action, gain=gain, factor=1.0)["truth"] for action in candidates]
        series.append(np.stack(result))
    truth = np.stack(series)
    starts = truth[..., 0, :9]
    np.testing.assert_allclose(starts, np.broadcast_to(starts[0, 0], starts.shape), atol=2e-6, rtol=0)
    np.testing.assert_allclose(starts[0, 0], saved["reference_obs"][ANCHOR], atol=2e-6, rtol=0)
    protocol.npz_write(
        path, manifest_sha256=np.array(digest), anchor_sha256=np.array(anchor_sha),
        reference_obs=saved["reference_obs"][ANCHOR], goal=np.array(goal), history_action=history,
        history_observation=np.stack(histories), query_action=candidates, opening_truth=truth[..., OPENING],
    )


def verify(args, manifest, initials, excluded):
    if len(initials) != TARGET:
        raise ValueError(f"Only {len(initials)} eligible initial states were generated")
    previous = {v1.anchor_path(root, "fastwam", TASK, initial)
                for root, ids in archived_cohorts(args.v2) for initial in ids}
    fresh = [v1.anchor_path(args.output, "fastwam", TASK, initial) for initial in initials]
    v2.check_anchor_set({TASK: fresh + sorted(path for path in previous if path.is_file())})
    digest = protocol.file_digest(args.output / "manifest.json")
    records = []
    for initial, anchor in zip(initials, fresh):
        path = replay_path(args.output, initial)
        with np.load(path, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != digest or data["anchor_sha256"].item() != protocol.file_digest(anchor):
                raise ValueError(f"Replay provenance mismatch at {path}")
            if (data["opening_truth"].shape != (2, len(v2.QUERY_NAMES), protocol.QUERY_STEPS + 1)
                    or data["query_action"].shape != (len(v2.QUERY_NAMES), protocol.QUERY_STEPS, 7)
                    or data["history_observation"].shape != (2, protocol.HISTORY_STEPS + 1, 9)):
                raise ValueError(f"Invalid replay shape at {path}")
        records.append({"initial": initial, "sha256": protocol.file_digest(path)})
    summary = {
        "manifest_sha256": digest, "initial_ids": initials, "excluded_initial_ids": excluded,
        "histories": len(initials) * len(manifest["gain_levels"]),
        "queries": len(initials) * len(manifest["gain_levels"]) * len(manifest["query_names"]),
        "records": records,
    }
    protocol.json_write(args.output / "test-summary.json", summary)
    print(f"Verified {len(initials)} fresh initial states and {summary['queries']} paired query replays", flush=True)


def collect(args, manifest):
    record = v1.policy_record(args)
    if record != manifest["primary_policy"] or v1.environment_record() != manifest["environment"]:
        raise ValueError("The prospective test requires the archived v2 simulator and policy")
    root, checkpoint, stats = v1.policy_paths(args)
    digest = protocol.file_digest(args.output / "manifest.json")
    exclusions_file = args.output / "contact-exclusions.json"
    excluded = v1.json_read(exclusions_file) if exclusions_file.is_file() else []
    initials, pending = [], set()
    done_count = 0

    def collect_finished(futures):
        nonlocal done_count
        for future in futures:
            future.result()
            done_count += 1
            if done_count == 1 or done_count % 10 == 0:
                print(f"Prospective paired replays {done_count}/{TARGET} archived", flush=True)

    with v1.workers(args.workers) as pool, v1.AnchorCollector(
        args, record, scene_factory=v2.SeededScene, stable_steps=manifest["anchor_stable_steps"],
    ) as anchors:
        for initial in manifest["ordered_initial_ids"]:
            if initial in excluded:
                continue
            if anchors.policy is None and not v1.anchor_path(args.output, "fastwam", TASK, initial).is_file():
                anchors.policy = PolicyProcess(
                    args.policy_python, args.source, root=root, checkpoint=checkpoint, stats=stats,
                    model_base=args.model_base, worker_module=v3.WORKER_MODULE,
                )
            try:
                anchors.ensure(TASK, initial)
            except RuntimeError as error:
                if not str(error).startswith(f"No contact anchors in {v1.MAX_ATTEMPTS} policy runs for"):
                    raise
                excluded.append(initial)
                protocol.json_write(exclusions_file, excluded)
                print(f"Initial {initial} has no stable contact anchor; using the next frozen ID", flush=True)
                continue
            initials.append(initial)
            if pool is None:
                collect_replay(args.output, initial, digest)
                done_count += 1
                if done_count == 1 or done_count % 10 == 0:
                    print(f"Prospective paired replays {done_count}/{TARGET} archived", flush=True)
            else:
                pending.add(pool.submit(collect_replay, args.output, initial, digest))
                ready = {future for future in pending if future.done()}
                pending -= ready
                collect_finished(ready)
                if len(pending) >= 2 * args.workers:
                    ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect_finished(ready)
            if len(initials) == TARGET:
                break
        collect_finished(pending)
    verify(args, manifest, initials, excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare", action="store_true")
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = freeze_manifest(args)
        print(f"Frozen 200-state prospective cohort: {args.output / 'manifest.json'}", flush=True)
        if not args.prepare:
            collect(args, manifest)


if __name__ == "__main__":
    main()
