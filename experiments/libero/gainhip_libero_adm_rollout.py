"""Run paired FastWAM/ADM drawer rollouts on the original validation initial states."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_adm import DRAWER, PRIOR, load_adm
from experiments.libero.gainhip_libero_adm_data import (
    DRAWER_CACHE, FULL137_CHECKPOINT, FULL137_SHA256, OnlineDrawerBelief, load_drawer_filter,
)
from experiments.libero.gainhip_libero_adm_train import (
    FASTWAM_PYTHON, FASTWAM_SHA256, STATS_SHA256, add_fastwam_args,
)
from experiments.libero.gainhip_libero_collect import CAMERA_KEYS, CollectionScene, Trace, save_trace
from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS, DEFAULT_ROOT, load_manifest
from experiments.libero.gainhip_libero_policy_worker import OBSERVATION_KEYS, PolicyProcess


CASES = ("nominal", "gain_low", "gain_high")
WAIT_STEPS = 30
MAX_TOTAL_STEPS = 300
CAMERA_SIZE = 224
WAIT_COMMAND = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inventory(args):
    manifest = load_manifest(args.dataset / "manifest.json")
    if protocol.file_digest(args.gainhip) != FULL137_SHA256:
        raise ValueError("Drawer rollouts require the pinned Full seed 137 checkpoint")
    splits = torch.load(args.gainhip, map_location="cpu", weights_only=True)["splits"]
    if splits["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Full 137 family split belongs to a different collection")
    spec = COLLECTION_TASKS[DRAWER]
    task = next(task for task in manifest["tasks"] if task["name"] == DRAWER)
    cases = {case["id"]: case for case in task["physics_cases"]}
    records = args.dataset / "records" / spec.suite / DRAWER
    families = {}
    for family in splits["families"]["validation"][DRAWER]:
        root = records / family
        marker = root / "pair-complete.json"
        if not marker.is_file():
            continue
        data = _read_json(marker)
        archive = root / "anchors.npz"
        if (data["manifest_sha256"] != manifest["manifest_sha256"] or data["cases"] != list(cases)
                or data["anchor_sha256"] != protocol.file_digest(archive)):
            raise ValueError(f"Inconsistent paired drawer archive in {root}")
        families[family] = (archive, data["anchor_sha256"])
    if args.num_families > len(families):
        raise ValueError(f"Requested {args.num_families} paired development families, found {len(families)}")
    if args.family is not None:
        if args.family not in families:
            raise ValueError(f"{args.family} has no original paired development snapshot")
        families = {args.family: families[args.family]}
    else:
        families = dict(list(families.items())[:args.num_families])
    return manifest["manifest_sha256"], families, {case: cases[case] for case in CASES}


def _policy_input_digest(obs):
    digest = hashlib.sha256()
    for key in OBSERVATION_KEYS:
        digest.update(np.ascontiguousarray(obs[key]).tobytes())
    return digest.hexdigest()


def _reset_and_warmup(scene, family, snapshot, case, trace):
    scene.set_video_capture(trace.video)
    scene.reset(int(family.partition("-")[2]))
    obs = scene.restore(snapshot, gain=case["gain"], factor=case["factor"])
    trace.applied_physics = scene.factor_details()
    trace.observe(scene, obs)
    for _ in range(WAIT_STEPS):
        if scene.success:
            break
        obs = trace.step(scene, WAIT_COMMAND, phase="warmup")
    if not scene.success and not trace.video:
        # Force one post-warmup frame after the camera-independent settling period.
        scene.set_video_capture(True)
        obs = scene._read_frame()
    return obs


def _rollout(scene, worker, live, family, snapshot, case, *, use_adm, seed, video, max_steps, check=None):
    start = perf_counter()
    trace = Trace(video)
    instruction = scene.task_instruction
    worker.reset()
    obs = _reset_and_warmup(scene, family, snapshot, case, trace)
    initial = {"sim_observation": np.asarray(trace.observations)}
    if not scene.success:
        first_input = {key: obs[key].copy() for key in OBSERVATION_KEYS}
        initial["policy_input"] = first_input
    if check is not None:
        np.testing.assert_array_equal(initial["sim_observation"], check["sim_observation"])
        if ("policy_input" in initial) != ("policy_input" in check):
            raise RuntimeError(f"Warm-up terminated inconsistently for {family}/{case['id']}")
        if "policy_input" in initial:
            for key in OBSERVATION_KEYS:
                if key not in CAMERA_KEYS:
                    np.testing.assert_array_equal(first_input[key], check["policy_input"][key])
            raster_diff = [np.abs(first_input[key].astype(np.int16) - check["policy_input"][key])
                           for key in CAMERA_KEYS]
            initial["rgb_values_re_rounded"] = sum(int(np.count_nonzero(values)) for values in raster_diff)
            initial["max_rgb_value_difference"] = max(int(values.max()) for values in raster_diff)
            # Repeated EGL rendering can round a few pixels differently at the same state.
            # The exact same first packet isolates the zero-feedback adapter comparison.
            initial["policy_input"] = check["policy_input"]

    beliefs = np.full((max_steps + 1, 5), np.nan, dtype=np.float32)
    chunks, replans, seeds, inference_seconds = [], [], [], []
    if not scene.success:
        belief = live.reset(scene.observe(obs)).numpy()
        beliefs[len(trace.actions)] = belief
    while len(trace.actions) < max_steps and not scene.success:
        t = len(trace.actions)
        noise_seed = protocol.deterministic_seed(seed, family, "fastwam-drawer", t - WAIT_STEPS)
        infer_start = perf_counter()
        policy_input = obs if chunks else initial["policy_input"]
        chunk = worker.predict(policy_input, instruction, seed=noise_seed, belief=belief if use_adm else None)
        inference_seconds.append(perf_counter() - infer_start)
        if len(chunk) < worker.replan_steps:
            raise ValueError(f"Policy returned {len(chunk)} actions for chunk execution of {worker.replan_steps}")
        if not chunks and check is not None:
            np.testing.assert_array_equal(chunk, check["first_chunk"], err_msg=(
                f"The initial zero-feedback actions differ for {family}/{case['id']}"))
        replans.append(t)
        chunks.append(chunk)
        seeds.append(noise_seed)
        count = min(worker.replan_steps, max_steps - t)
        for within_chunk, action in enumerate(chunk[:count], start=1):
            scene.set_video_capture(video or within_chunk == count)
            obs = trace.step(scene, action, phase="policy")
            belief = live.update(trace.actions[-1], scene.observe(obs)).numpy()
            beliefs[len(trace.actions)] = belief
            if scene.success:
                break

    steps = len(trace.actions)
    initial["first_chunk"] = chunks[0] if chunks else None
    diagnostics = {
        "belief": beliefs[:steps + 1], "replan_control_index": np.asarray(replans, dtype=np.int32),
        "replan_seed": np.asarray(seeds, dtype=np.int64),
        "action_chunk": np.stack(chunks) if chunks else np.empty((0, 32, 7), dtype=np.float32),
    }
    opening = np.asarray(trace.observations)[:, 3]
    metrics = {
        "native_success": scene.success, "first_success_step": steps if scene.success else None,
        "total_control_steps": steps, "policy_steps": max(0, steps - WAIT_STEPS),
        "initial_opening_m": opening[0].item(), "final_opening_m": opening[-1].item(),
        "max_opening_m": opening.max().item(), "replans": len(chunks),
        "wall_seconds": perf_counter() - start, "inference_seconds": sum(inference_seconds),
    }
    return trace, initial, diagnostics, metrics


def _paired(scene, worker, live, family, inventory, case, args, run_id):
    archive, sha = inventory
    target = args.output / "pairs" / family / case["id"]
    if target.exists():
        previous = _read_json(target / "pair.json")
        if previous["protocol_sha256"] != run_id:
            raise ValueError(f"Existing pair was generated with a different protocol: {target}")
        return previous
    with np.load(archive, allow_pickle=False) as arrays:
        snapshot = arrays["reset_snapshot"]
    target.parent.mkdir(parents=True, exist_ok=True)
    pair = {"family": family, "case": case, "anchor_sha256": sha, "protocol_sha256": run_id, "arms": {}}
    initial = None
    with TemporaryDirectory(prefix=".pair-", dir=target.parent) as directory:
        staging = Path(directory) / "record"
        staging.mkdir()
        for arm, use_adm in (("baseline", False), ("adm", True)):
            trace, arm_start, diagnostics, metrics = _rollout(
                scene, worker, live, family, snapshot, case, use_adm=use_adm, seed=args.seed,
                video=args.video, max_steps=args.max_total_steps, check=initial,
            )
            initial = arm_start
            pair["arms"][arm] = metrics
            save_trace(staging / arm, trace, scene, {"family": family, "case": case, "arm": arm,
                                                      "source_snapshot_sha256": sha, **metrics})
            protocol.npz_write(staging / arm / "policy.npz", **diagnostics)
            print(f"{family}/{case['id']} {arm}: success={metrics['native_success']} "
                  f"steps={metrics['total_control_steps']} opening={metrics['final_opening_m']:.4f} m "
                  f"elapsed={metrics['wall_seconds']:.1f}s", flush=True)
        pair.update(first_policy_input_sha256=_policy_input_digest(initial["policy_input"])
                    if "policy_input" in initial else None,
                    first_action_exact=True if initial["first_chunk"] is not None else None,
                    first_chunk_exact=True if initial["first_chunk"] is not None else None,
                    repeat_render_rgb_values_different=initial.get("rgb_values_re_rounded"),
                    repeat_render_max_rgb_difference=initial.get("max_rgb_value_difference"))
        protocol.json_write(staging / "pair.json", pair)
        staging.rename(target)
    return pair


def _comparison(rows):
    baseline, adm = ([row["arms"][arm] for row in rows] for arm in ("baseline", "adm"))
    base_success = np.asarray([metric["native_success"] for metric in baseline], dtype=bool)
    adm_success = np.asarray([metric["native_success"] for metric in adm], dtype=bool)
    return {
        "pairs": len(rows), "baseline_successes": int(base_success.sum()), "adm_successes": int(adm_success.sum()),
        "adm_only_successes": int((adm_success & ~base_success).sum()),
        "baseline_only_successes": int((base_success & ~adm_success).sum()),
        "adm_success_rate_delta": float(adm_success.mean() - base_success.mean()),
        "adm_mean_final_opening_delta_m": float(np.mean([a["final_opening_m"] - b["final_opening_m"]
                                                          for b, a in zip(baseline, adm)])),
        "adm_mean_max_opening_delta_m": float(np.mean([a["max_opening_m"] - b["max_opening_m"]
                                                        for b, a in zip(baseline, adm)])),
        "first_chunks_checked": sum(row["first_chunk_exact"] is not None for row in rows),
        "first_chunks_exact": sum(row["first_chunk_exact"] is True for row in rows),
    }


def _summarize(args, families, cases, run_spec, run_id, *, require_complete):
    rows = []
    for family in families:
        for case in cases:
            path = args.output / "pairs" / family / case / "pair.json"
            if path.is_file():
                row = _read_json(path)
                if row["protocol_sha256"] != run_id:
                    raise ValueError(f"Pair uses a different protocol: {path}")
                rows.append(row)
    expected = len(families) * len(cases)
    if require_complete and len(rows) != expected:
        raise RuntimeError(f"Only {len(rows)} of {expected} requested pairs are complete")
    if not rows:
        return
    result = {"protocol": run_spec, "expected_pairs": expected, "complete_pairs": len(rows),
              "families": list(families), "pairs": rows, "overall": _comparison(rows),
              "by_gain": {case: _comparison([row for row in rows if row["case"]["id"] == case])
                          for case in cases if any(row["case"]["id"] == case for row in rows)}}
    name = "summary.json" if args.family is None else f"summary-{args.family}.json"
    protocol.json_write(args.output / name, result)


def _sim_smoke(scene, live, families, cases, output):
    import mujoco
    import robosuite

    output.mkdir(parents=True, exist_ok=True)
    results = []
    for family, (archive, sha) in families.items():
        with np.load(archive, allow_pickle=False) as arrays:
            snapshot = arrays["reset_snapshot"]
        initial_observation = None
        for case in cases.values():
            start = perf_counter()
            trace = Trace(False)
            obs = _reset_and_warmup(scene, family, snapshot, case, trace)
            if scene.success or len(trace.actions) != WAIT_STEPS:
                raise RuntimeError(f"Expected a closed drawer after release warm-up in {family}/{case['id']}")
            if any(obs[key].shape != (CAMERA_SIZE, CAMERA_SIZE, 3) for key in CAMERA_KEYS):
                raise RuntimeError(f"Missing two rendered RGB views in {family}/{case['id']}")
            if initial_observation is None:
                initial_observation = trace.observations[0]
            np.testing.assert_array_equal(initial_observation, trace.observations[0])
            rgb_digest = _policy_input_digest(obs)
            prior = live.reset(scene.observe(obs)).numpy()
            np.testing.assert_array_equal(prior, np.asarray(PRIOR, dtype=np.float32))
            for _ in range(3):
                obs = trace.step(scene, np.array([0.08, 0, 0, 0, 0, 0, -1], dtype=np.float32), phase="smoke")
                posterior = live.update(trace.actions[-1], scene.observe(obs)).numpy()
                if not np.isfinite(posterior).all() or np.array_equal(prior, posterior):
                    raise RuntimeError("The online drawer posterior did not update on actual control feedback")
            expected_applied = (case["gain"] * trace.actions[-1][:3].astype(np.float64)).astype(np.float32)
            np.testing.assert_array_equal(trace.applied[-1][:3], expected_applied)
            results.append({"family": family, "case": case, "anchor_sha256": sha, "warmup_steps": WAIT_STEPS,
                            "executed_nonzero_steps": 3, "first_policy_input_sha256": rgb_digest,
                            "initial_opening_m": float(initial_observation[3]), "posterior": posterior.tolist(),
                            "wall_seconds": perf_counter() - start})
    protocol.json_write(output / "simulation-smoke.json", {
        "task": DRAWER, "mujoco": mujoco.__version__, "robosuite": robosuite.__version__,
        "torch": str(torch.__version__), "control_hz": protocol.CONTROL_HZ, "cases": results,
    })
    print(f"Restored, rendered and stepped {len(results)} archived validation configurations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_fastwam_args(parser)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gainhip", type=Path, default=FULL137_CHECKPOINT)
    parser.add_argument("--adm", type=Path, default=DRAWER_CACHE.parent / "short-train/adm.pt")
    parser.add_argument("--output", type=Path, default=DRAWER_CACHE.parent / "rollout")
    parser.add_argument("--policy-python", type=Path, default=FASTWAM_PYTHON)
    parser.add_argument("--num-families", type=int, default=3)
    parser.add_argument("--family")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--max-total-steps", type=int, default=MAX_TOTAL_STEPS)
    parser.add_argument("--render-device", type=int, default=-1)
    parser.add_argument("--video", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sim-smoke", action="store_true")
    modes.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.num_families < 1 or not WAIT_STEPS < args.max_total_steps <= MAX_TOTAL_STEPS:
        parser.error("Choose at least one development family and 31–300 total rollout steps")
    torch.set_num_threads(2)
    manifest_sha, families, cases = _inventory(args)
    if args.sim_smoke:
        model, index = load_drawer_filter(args.dataset, args.gainhip)
        scene = CollectionScene(DRAWER, render=True, camera_size=CAMERA_SIZE, render_device=args.render_device,
                                task_spec=COLLECTION_TASKS[DRAWER], official_initial_states=False)
        try:
            _sim_smoke(scene, OnlineDrawerBelief(model, index), families, cases, args.output)
        finally:
            scene.close()
        return

    _, provenance = load_adm(args.adm, "cpu")
    expected = {"fastwam_sha256": FASTWAM_SHA256, "stats_sha256": STATS_SHA256,
                "gainhip_sha256": FULL137_SHA256, "manifest_sha256": manifest_sha}
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("ADM checkpoint was trained with different FastWAM/Gain-HiP weights or dataset")
    run_spec = {"version": 1, "split": "validation", "task": DRAWER, "cases": CASES, "seed": args.seed,
                "camera_size": CAMERA_SIZE, "warmup_action": WAIT_COMMAND.tolist(), "warmup_steps": WAIT_STEPS,
                "max_total_steps": args.max_total_steps, "video": args.video,
                "adm_sha256": protocol.file_digest(args.adm), **expected}
    run_id = hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        _summarize(args, families, cases, run_spec, run_id, require_complete=True)
        return

    model, index = load_drawer_filter(args.dataset, args.gainhip)
    live = OnlineDrawerBelief(model, index)
    scene = CollectionScene(DRAWER, render=True, camera_size=CAMERA_SIZE, render_device=args.render_device,
                            task_spec=COLLECTION_TASKS[DRAWER], official_initial_states=False)
    try:
        with PolicyProcess(args.policy_python, "fastwam", root=args.fastwam_root, checkpoint=args.fastwam,
                           stats=args.stats, model_base=args.wan.parent, wan_model=args.wan,
                           adm_checkpoint=args.adm) as worker:
            if worker.wait_steps != WAIT_STEPS or worker.replan_steps != 10:
                raise ValueError("FastWAM worker deviates from the release's 30 warm-up and 10 replan steps")
            for family, archive in families.items():
                for case in cases.values():
                    _paired(scene, worker, live, family, archive, case, args, run_id)
                    _summarize(args, families, cases, run_spec, run_id, require_complete=False)
    finally:
        scene.close()
    _summarize(args, families, cases, run_spec, run_id, require_complete=True)


if __name__ == "__main__":
    main()
