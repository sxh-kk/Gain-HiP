"""Run paired FastWAM continuations with continuous estimates of a hidden rotation."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from collect_angles import TEST_MAGNITUDES, TRAIN_ANGLES
from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS, initial_seed
from experiments.libero.gainhip_libero_pilot_collect import (
    POLICY_PYTHON, ROTATION_PANELS, RUNTIME, WAN_MODEL, WARMUP_ACTION, PilotScene, PilotTrace, advance,
    digest_arrays, policy_plan, save_branch,
)
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess
from experiments.libero.gainhip_libero_protocol import file_digest, json_write, npz_write


FAMILIES = 12
ROOT_SEED = 20261214
POLICY_SEED = 137
WARMUP = 30
PROBE = 10
ARMS = ("native", "gainhip", "eef", "sign12", "oracle")
RUN_ROOT = RUNTIME.parent / "runs"
PRIOR_RUNS = ("libero-paper-pilot-ZqvnpALX", "libero-rotation10-HAt5OMD0", "libero-rotation10-scale-wAdaH0I3")
FASTWAM_ROOT = RUNTIME / "FastWAM-adm"
CHECKPOINT = RUNTIME / "fastwam-release/libero_uncond_2cam224.pt"
STATS = RUNTIME / "fastwam-release/libero_uncond_2cam224_dataset_stats.json"


def block_plan(worker, scene, obs, seed, steps):
    return policy_plan(worker, scene, obs, seed, POLICY_SEED, steps)


def estimate(process, trace):
    process.stdin.write(json.dumps([np.asarray(trace.actions[-PROBE:]).tolist(),
                                    np.asarray(trace.observations[-PROBE-1:]).tolist()]) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"Angle estimator exited with code {process.poll()}")
    estimates = json.loads(line)
    if set(estimates) != {"gainhip", "eef", "sign12", "eef_raw"} or not np.isfinite(list(estimates.values())).all():
        raise ValueError(f"Invalid estimates {estimates}")
    return estimates


def run_family(scene, worker, estimator, records, panel, seed, magnitude, budget):
    family_dir = records / f"family-{seed}"
    scene.rotation_degrees = 0.
    scene.set_video_capture(False)
    scene.reset(seed)
    initial = scene.state()
    first_plan = None
    row = {"seed": seed, "magnitude": magnitude, "initial_sha256": digest_arrays(initial), "cases": {}}
    with TemporaryDirectory(prefix=".family-", dir=records) as staging:
        output = Path(staging) / "data"
        npz_write(output / "initial.npz", snapshot=initial)
        for case, angle in (("nominal", 0.), ("low", -magnitude), ("high", magnitude)):
            scene.rotation_degrees = angle
            scene.set_video_capture(False)
            obs = scene.restore(initial)
            prefix = PilotTrace(False, applied_physics={**scene.factor_details(), "rotation_degrees": angle})
            prefix.observe(scene, obs)
            warmup = np.repeat(WARMUP_ACTION[None], WARMUP, axis=0)
            obs = advance(scene, prefix, obs, warmup, "warmup", panel=panel)
            if first_plan is None:
                first_plan = block_plan(worker, scene, obs, seed, WARMUP)
            obs = advance(scene, prefix, obs, first_plan[0][:PROBE], "probe", panel=panel, plan=first_plan)
            elapsed = len(prefix.actions)
            if elapsed != WARMUP + PROBE or scene.success:
                raise ValueError("Unexpected native success during the shared prefix")
            snapshot = scene.state()
            npz_write(output / case / "probe.npz", snapshot=snapshot,
                      issued_action=prefix.actions, applied_action=prefix.applied, sim_observation=prefix.observations)
            estimates = estimate(estimator, prefix) if case != "nominal" else {}
            assumed = {"native": None}
            if case != "nominal":
                assumed.update({name: estimates[name] for name in ("gainhip", "eef", "sign12")}, oracle=angle)
            next_plan = block_plan(worker, scene, obs, seed, elapsed)
            arms = {}
            for name, value in assumed.items():
                trace = copy.deepcopy(prefix)
                scene.set_video_capture(False)
                obs = scene.restore(snapshot)
                np.testing.assert_allclose(scene.observe(obs), trace.observations[-1], rtol=0., atol=1e-7)
                plan = next_plan
                while len(trace.actions) < budget and not trace.success[-1]:
                    span = min(PROBE, budget - len(trace.actions))
                    obs = advance(scene, trace, obs, plan[0][:span], "continuation", panel=panel,
                                  assumed=value, plan=plan)
                    if len(trace.actions) < budget and not trace.success[-1]:
                        plan = block_plan(worker, scene, obs, seed, len(trace.actions))
                arms[name] = save_branch(output / case / name, trace, scene, case=case, arm=name, assumed=value,
                                         prefix_steps=elapsed)
            row["cases"][case] = {"angle": angle, "estimate": estimates, "arms": arms}
        json_write(output / "result.json", row)
        output.rename(family_dir)


def protocol(output):
    from libero.libero import get_libero_path

    protocol = {"train_angles": TRAIN_ANGLES, "test_magnitudes": TEST_MAGNITUDES, "root_seed": ROOT_SEED,
                "policy_seed": POLICY_SEED, "warmup_steps": WARMUP, "probe_steps": PROBE, "arms": ARMS,
                "panels": {}, "references": {"fastwam_checkpoint": file_digest(CHECKPOINT),
                                             "fastwam_stats": file_digest(STATS),
                                             "fastwam_config": file_digest(FASTWAM_ROOT / "configs/sim_libero.yaml")}}
    for name in ("collect_angles.py", "fit_angles.py", "eval_angles.py"):
        protocol["references"][name] = file_digest(output / name)
    for panel, task in ROTATION_PANELS.items():
        fit_dir = output / "fit" / panel
        report = json.loads((fit_dir / "report.json").read_text())
        artifact = file_digest(fit_dir / "angle.pt")
        if report["task"] != task or report["sha256"]["angle"] != artifact:
            raise ValueError(f"Fit is not valid for {panel}")
        seeds = [initial_seed(ROOT_SEED, "pilot", task, index) for index in range(FAMILIES)]
        excluded = set(report["train"] + report["validation"])
        for root in [RUN_ROOT / name for name in PRIOR_RUNS]:
            for path in root.rglob("manifest.json"):
                previous = json.loads(path.read_text())
                if previous.get("task") == task:
                    excluded.update(previous.get("seeds", []))
                    excluded.update(previous.get("train", []))
                    excluded.update(previous.get("validation", []))
        if excluded.intersection(seeds) or len(set(seeds)) != FAMILIES:
            raise ValueError(f"Overlapping initial-state split for {panel}")
        budget = COLLECTION_TASKS[task].max_steps
        bddl = Path(get_libero_path("bddl_files")) / COLLECTION_TASKS[task].bddl_path
        protocol["panels"][panel] = {
            "task": task, "budget": budget, "bddl_sha256": file_digest(bddl), "fit_artifact_sha256": artifact,
            "fit_report_sha256": file_digest(fit_dir / "report.json"),
            "families": [{"seed": value, "magnitude": TEST_MAGNITUDES[index % len(TEST_MAGNITUDES)]}
                         for index, value in enumerate(seeds)],
        }
    path = output / "protocol.json"
    if path.is_file():
        if json.loads(json.dumps(protocol)) != json.loads(path.read_text()):
            raise ValueError("Existing protocol differs")
    else:
        json_write(path, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--panel", choices=ROTATION_PANELS)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.prepare:
        protocol(args.output)
        return
    if args.panel is None or not 0 <= args.shard_index < args.shards <= FAMILIES:
        parser.error("Provide a panel and valid shard")
    settings = json.loads((args.output / "protocol.json").read_text())["panels"][args.panel]
    task, budget = settings["task"], settings["budget"]
    fit_path = args.output / "fit" / args.panel / "angle.pt"
    if file_digest(fit_path) != settings["fit_artifact_sha256"]:
        raise ValueError("Fit changed after freezing the test protocol")
    records = args.output / "test" / args.panel / "records"
    records.mkdir(parents=True, exist_ok=True)
    pending = [row for row in settings["families"][args.shard_index::args.shards]
               if not (records / f"family-{row['seed']}" / "result.json").is_file()]
    if not pending:
        return
    scene = PilotScene(task, render=True, task_spec=COLLECTION_TASKS[task], camera_size=224,
                       render_device=-1, official_initial_states=False)
    command = [str(RUNTIME / "joint-training-venv/bin/python"), "-B", "-u",
               str(Path(__file__).with_name("fit_angles.py")), "--serve", str(fit_path), "--task", task]
    try:
        with PolicyProcess(POLICY_PYTHON, "fastwam", root=FASTWAM_ROOT, checkpoint=CHECKPOINT, stats=STATS,
                           model_base=WAN_MODEL.parent, wan_model=WAN_MODEL) as worker:
            if (worker.wait_steps, worker.replan_steps) != (WARMUP, PROBE):
                raise ValueError("FastWAM configuration no longer matches the probe protocol")
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as estimator:
                for family in pending:
                    seed = family["seed"]
                    run_family(scene, worker, estimator, records, args.panel, seed, family["magnitude"], budget)
                    print(f"Finished {args.panel} family {seed} at ±{family['magnitude']:g}°", flush=True)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
