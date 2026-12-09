"""Collect paired LIBERO development rollouts from new BDDL initial states."""

import argparse
import copy
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_collect import CollectionScene, Trace, save_trace
from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS, DEFAULT_ROOT, initial_seed
from experiments.libero.gainhip_libero_policy_worker import OBSERVATION_KEYS, PolicyProcess


RUNTIME = DEFAULT_ROOT.parent.parent / "runtime"
WAN_MODEL = Path("/gaozt-test1/projects/Wan2.2-TI2V-5B")
POLICY_PYTHON = Path("/gaozt-test1/projects/LocoManiLab/workspaces/fastwam_sonic/envs/fastwam/bin/python")
ROTATION_CASES = {"nominal": 0.0, "low": -12.0, "high": 12.0}
ROTATION_PANELS = {
    "bowl-rotation": "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "milk-rotation": "pick_up_the_milk_and_place_it_in_the_basket",
}
PANELS = {
    "plate-friction": ("push_the_plate_to_the_front_of_the_stove", {"nominal": 1.0, "low": 0.8, "high": 1.25}),
    **{panel: (task, ROTATION_CASES) for panel, task in ROTATION_PANELS.items()},
}
FIXED_ARMS = ("fixed_low", "fixed_high")
WARMUP_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def digest_arrays(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def rotate_xy(xy, degrees):
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([cosine * xy[0] - sine * xy[1], sine * xy[0] + cosine * xy[1]])


class PilotScene(CollectionScene):
    rotation_degrees = 0.0
    applied_xy_clipped = False

    def step(self, issued_array):
        effective = np.asarray(issued_array, dtype=np.float64).copy()
        requested_xy = rotate_xy(effective[:2], self.rotation_degrees)
        effective[:2] = np.clip(requested_xy, self.action_low[:2], self.action_high[:2])
        self.applied_xy_clipped = bool(np.any(requested_xy != effective[:2]))
        return super().step(effective)


@dataclass
class PilotTrace(Trace):
    plans: list = field(default_factory=list)
    plan_steps: list = field(default_factory=list)
    plan_seeds: list = field(default_factory=list)
    plan_input_digests: list = field(default_factory=list)
    issued_clips: list = field(default_factory=list)
    applied_clips: list = field(default_factory=list)

    def arrays(self, step_seconds):
        return {
            **super().arrays(step_seconds),
            "policy_plan": np.asarray(self.plans, dtype=np.float32),
            "policy_plan_step": np.asarray(self.plan_steps, dtype=np.int32),
            "policy_plan_seed": np.asarray(self.plan_seeds, dtype=np.int64),
            "policy_input_sha256": np.asarray(self.plan_input_digests, dtype="U64"),
            "issued_xy_clipped": np.asarray(self.issued_clips, dtype=bool),
            "applied_xy_clipped": np.asarray(self.applied_clips, dtype=bool),
        }


def policy_plan(worker, scene, obs, family_seed, policy_seed, step):
    seed = protocol.deterministic_seed("libero-paper-pilot", policy_seed, scene.task, family_seed, step)
    obs_digest = digest_arrays(*(obs[key] for key in OBSERVATION_KEYS))
    plan = worker.predict(obs, scene.task_instruction, seed=seed)
    if len(plan) < worker.replan_steps:
        raise ValueError("FastWAM generated a chunk shorter than the execution horizon")
    return plan, seed, obs_digest


def advance(scene, trace, obs, commands, phase, *, panel, assumed=None, plan=None):
    if plan is not None:
        actions, seed, obs_digest = plan
        trace.plans.append(actions)
        trace.plan_steps.append(len(trace.actions))
        trace.plan_seeds.append(seed)
        trace.plan_input_digests.append(obs_digest)
    for index, raw in enumerate(commands):
        command = np.clip(raw, scene.action_low, scene.action_high)
        xy = command[:2].copy()
        if assumed is not None:
            if panel in ROTATION_PANELS:
                xy = rotate_xy(xy, -assumed)
            elif scene.phase(obs) == "engaged":
                xy *= np.sqrt(assumed)
        command[:2] = np.clip(xy, scene.action_low[:2], scene.action_high[:2])
        trace.issued_clips.append(bool(np.any(xy != command[:2])))
        scene.set_video_capture(trace.video or index + 1 == len(commands))
        obs = trace.step(scene, command, phase=phase)
        trace.applied_clips.append(scene.applied_xy_clipped)
        if scene.success:
            break
    return obs


def save_branch(path, trace, scene, *, case, arm, assumed, prefix_steps):
    reached = np.flatnonzero(trace.success)
    metadata = {
        "case": case, "arm": arm, "assumed_parameter": assumed, "common_prefix_steps": prefix_steps,
        "instruction": scene.task_instruction,
    }
    save_trace(path, trace, scene, metadata)
    contact = np.flatnonzero(trace.engaged)
    return {
        "path": f"{case}/{arm}", "success": bool(reached.size), "steps": len(trace.actions),
        "first_success_step": int(reached[0]) if reached.size else None,
        "first_contact_step": int(contact[0]) if contact.size else None,
        "contact_steps": int(np.count_nonzero(trace.engaged[1:])),
        "issued_clip_steps": sum(trace.issued_clips), "applied_clip_steps": sum(trace.applied_clips),
    }


def direction_decisions(worker, trace, probe_start, cases):
    """Choose each continuation before observing any of its outcome."""
    count = len(trace.actions) - probe_start
    if count != 10:
        if not trace.success[-1]:
            raise ValueError("Rotation direction requires the complete ten-step probe")
        return {name: {"angle_degrees": None, "branch": "native", "feedback_steps": count}
                for name in ("gainhip_10", "eef_10")}
    issued = np.asarray(trace.actions[probe_start:], dtype=np.float32)
    observations = np.asarray(trace.observations[probe_start:], dtype=np.float32)
    xy = issued[:, :2]
    motion = np.diff(observations[:, 4:6], axis=0)
    cross = np.sum(xy[:, 0] * motion[:, 1] - xy[:, 1] * motion[:, 0])
    estimates = {"gainhip_10": worker.predict_direction(issued, observations),
                 "eef_10": cases["high"] if cross > 0 else cases["low"]}
    branch = {cases["low"]: "fixed_low", cases["high"]: "fixed_high"}
    if estimates["gainhip_10"] not in branch:
        raise ValueError(f"Direction estimate is outside the two frozen alternatives: {estimates['gainhip_10']}")
    return {name: {"angle_degrees": angle, "branch": branch[angle], "feedback_steps": count}
            for name, angle in estimates.items()}


def collect_family(root, panel, scene, worker, seed, settings):
    cases = settings["cases"]
    family = root / f"family-{seed}"
    scene.set_video_capture(settings["video"])
    scene.reset(seed)
    initial = scene.state()
    width = worker.replan_steps
    budget = settings["budget"]
    pack = {"seed": seed, "start_sha256": digest_arrays(initial), "branches": {}, "probe_response": {}}
    with_direction = settings.get("direction_fit") is not None
    if with_direction:
        pack["direction_decisions"] = {}
    with TemporaryDirectory(prefix=".family-", dir=root) as staging:
        path = Path(staging) / "data"
        path.mkdir()
        protocol.npz_write(path / "initial.npz", snapshot=initial)
        first_plan = None
        for case, physical in cases.items():
            factor = physical if panel == "plate-friction" else 1.0
            scene.rotation_degrees = physical if panel in ROTATION_PANELS else 0.0
            scene.set_video_capture(settings["video"] or worker.wait_steps == 0)
            obs = scene.restore(initial, factor=factor)
            prefix = PilotTrace(settings["video"], applied_physics={
                **scene.factor_details(), "rotation_degrees": scene.rotation_degrees,
            })
            prefix.observe(scene, obs)
            if worker.wait_steps and not scene.success:
                warmup = np.repeat(WARMUP_ACTION[None], worker.wait_steps, axis=0)
                obs = advance(scene, prefix, obs, warmup, "warmup", panel=panel)
            start_step = len(prefix.actions)
            if case == "nominal":
                if not all(key in obs for key in OBSERVATION_KEYS):
                    scene.set_video_capture(True)
                    obs = scene.restore(scene.state(), factor=factor)
                first_plan = policy_plan(worker, scene, obs, seed, settings["policy_seed"], start_step)
            if not scene.success:
                obs = advance(scene, prefix, obs, first_plan[0][:width], "probe", panel=panel, plan=first_plan)
            elapsed = len(prefix.actions)
            shared_snapshot = scene.state()
            protocol.npz_write(path / case / "probe.npz", snapshot=shared_snapshot,
                               issued_action=prefix.actions, applied_action=prefix.applied,
                               sim_observation=prefix.observations)
            pack["probe_response"][case] = {
                str(step): (prefix.observations[start_step + step] - prefix.observations[start_step]).tolist()
                for step in (4, 8, width) if start_step + step <= elapsed
            }
            if with_direction and case != "nominal":
                pack["direction_decisions"][case] = direction_decisions(worker, prefix, start_step, cases)
            next_plan = None if scene.success else policy_plan(worker, scene, obs, seed, settings["policy_seed"], elapsed)
            rows = {}
            for arm in ("native",) if case == "nominal" else ("native", *FIXED_ARMS):
                trace = copy.deepcopy(prefix)
                # The exact same executed probe feeds every counterfactual policy arm.
                scene.set_video_capture(False)
                obs = scene.restore(shared_snapshot, factor=factor)
                np.testing.assert_allclose(scene.observe(obs), trace.observations[-1], rtol=0, atol=1e-7)
                plan = next_plan
                assumed = cases[arm.removeprefix("fixed_")] if arm in FIXED_ARMS else None
                while len(trace.actions) < budget and not trace.success[-1]:
                    span = min(width, budget - len(trace.actions))
                    commands = plan[0][:span]
                    obs = advance(scene, trace, obs, commands, "continuation", panel=panel, assumed=assumed, plan=plan)
                    if len(trace.actions) < budget and not trace.success[-1]:
                        plan = policy_plan(worker, scene, obs, seed, settings["policy_seed"], len(trace.actions))
                rows[arm] = save_branch(path / case / arm, trace, scene, case=case, arm=arm,
                                        assumed=assumed, prefix_steps=elapsed)
            pack["branches"][case] = rows
        protocol.json_write(path / "result.json", pack)
        path.rename(family)
    return pack


def summarize(families):
    nominal_success = [row["branches"]["nominal"]["native"]["success"] for row in families]
    nominal = sum(nominal_success)
    results = {}
    inferred_arms = ("gainhip_10", "eef_10") if families and "direction_decisions" in families[0] else ()
    baseline_both = [all(row["branches"][case]["native"]["success"] for case in ("low", "high"))
                     for row in families]
    direction_accuracy = {}
    for arm in ("native", *FIXED_ARMS, "known_parameter", *inferred_arms):
        by_case = {}
        outcomes = []
        for case in ("low", "high"):
            if arm in inferred_arms:
                decisions = [row["direction_decisions"][case][arm] for row in families]
                chosen = [row["branches"][case][decision["branch"]]["success"]
                          for row, decision in zip(families, decisions)]
                eligible = [item for item in decisions if item["angle_degrees"] is not None]
                direction_accuracy.setdefault(arm, {})[case] = {
                    "correct": sum(item["branch"] == f"fixed_{case}" for item in eligible), "count": len(eligible),
                }
            else:
                key = f"fixed_{case}" if arm == "known_parameter" else arm
                chosen = [row["branches"][case][key]["success"] for row in families]
            baseline = [row["branches"][case]["native"]["success"] for row in families]
            by_case[case] = {
                "successes": sum(chosen),
                "lost_relative_to_nominal": sum(ref and not new for ref, new in zip(nominal_success, chosen)),
                "rescued": sum(new and not old for new, old in zip(chosen, baseline)),
                "regressed": sum(old and not new for new, old in zip(chosen, baseline)),
            }
            outcomes.append(chosen)
        both = [low and high for low, high in zip(*outcomes)]
        results[arm] = {"conditions": by_case, "both_successes": sum(both),
                        "both_rescued": sum(new and not old for new, old in zip(both, baseline_both)),
                        "both_regressed": sum(old and not new for new, old in zip(both, baseline_both))}
    fixed = max(FIXED_ARMS, key=lambda arm: (results[arm]["both_successes"],
                sum(case["successes"] for case in results[arm]["conditions"].values())))
    distinct_rescues = sum(any(row["branches"][case][f"fixed_{case}"]["success"]
                               and not row["branches"][case]["native"]["success"]
                               for case in ("low", "high")) for row in families)
    n = len(families)
    checks = {
        "nominal_at_least_80_percent": n > 0 and nominal >= ceil(0.8 * n),
        "known_rescues_in_both_conditions": all(value["rescued"] > 0 for value in
                                                results["known_parameter"]["conditions"].values()),
        "known_rescues_at_least_two_families": distinct_rescues >= 2,
        "known_beats_shared_fixed_on_both_successes": results["known_parameter"]["both_successes"] >
                                                      results[fixed]["both_successes"],
    }
    return {"family_count": n, "nominal_successes": nominal, "arms": results, "best_shared_fixed": fixed,
            "known_rescued_families": distinct_rescues, "followup_checks": checks,
            "supports_followup": all(checks.values()), "direction_accuracy": direction_accuracy}


def panel_report(families, expected_count):
    report = summarize(families)
    complete = len(families) == expected_count
    return {**report, "complete": complete, "expected_family_count": expected_count,
            "supports_followup": complete and report["supports_followup"]}


def collect_panel(args, panel, worker, provenance, direction_fit=None):
    from libero.libero import get_libero_path

    task, cases = PANELS[panel]
    spec = COLLECTION_TASKS[task]
    output = args.output / panel
    records = output / "records"
    records.mkdir(parents=True, exist_ok=True)
    seeds = [initial_seed(args.root_seed, "pilot", task, index) for index in range(args.families)]
    settings = {
        "protocol": "libero-paper-development-screen-v1", "panel": panel, "task": task, "cases": cases,
        "seeds": seeds, "root_seed": args.root_seed, "policy_seed": args.policy_seed, "video": args.video,
        "budget": spec.max_steps, "wait_steps": worker.wait_steps, "replan_steps": worker.replan_steps,
        "shards": args.shards,
        "correction": ("scale XY by sqrt(assumed factor) during measured target contact" if panel == "plate-friction"
                       else "rotate issued XY by minus assumed angle; environment applies actual angle"),
        "known_parameter": "reuse fixed_low in actual low and fixed_high in actual high",
        "bddl_sha256": protocol.file_digest(Path(get_libero_path("bddl_files")) / spec.bddl_path),
        "provenance": provenance,
    }
    if direction_fit is not None:
        if worker.replan_steps != 10 or worker.wait_steps != 30:
            raise ValueError("The rotation direction test requires the frozen 30-step warmup and ten-step probe")
        excluded = set(direction_fit["train_families"] + direction_fit["validation_families"])
        if excluded.intersection(seeds):
            raise ValueError("Rotation evaluation seeds overlap the direction fit or its validation split")
        settings["direction_fit"] = direction_fit
        settings["direction_continuation"] = "choose the exact fixed branch before continuation, then hold its angle"
    if worker.wait_steps < 0 or worker.replan_steps < 1 or worker.wait_steps + worker.replan_steps >= spec.max_steps:
        raise ValueError("The shared warmup and probe must leave time for policy continuation")
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        manifest = output / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != settings:
                raise ValueError(f"Existing run has a different frozen protocol: {manifest}")
        else:
            protocol.json_write(manifest, settings)
    row_paths = {seed: records / f"family-{seed}" / "result.json" for seed in seeds}
    assigned = seeds[args.shard_index::args.shards]
    with (output / f".shard-{args.shard_index}.lock").open("a") as shard_lock:
        fcntl.flock(shard_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        scene = PilotScene(task, render=True, task_spec=spec, camera_size=224, render_device=args.render_device,
                           official_initial_states=False)
        try:
            for seed in assigned:
                if not row_paths[seed].is_file():
                    collect_family(records, panel, scene, worker, seed, settings)
                with (output / ".lock").open("a") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    rows = [json.loads(path.read_text()) for path in row_paths.values() if path.is_file()]
                    report = panel_report(rows, len(seeds))
                    protocol.json_write(output / "summary.json", report)
                print(f"{panel}: {len(rows)}/{len(seeds)} families; nominal {report['nominal_successes']}/{len(rows)}",
                      flush=True)
        finally:
            scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", action="append", choices=PANELS)
    parser.add_argument("--families", type=int, default=12)
    parser.add_argument("--root-seed", type=int, default=20261209)
    parser.add_argument("--policy-seed", type=int, default=137)
    parser.add_argument("--render-device", type=int, default=-1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--direction-fit", type=Path, help="Frozen rotation fit directory with direction.pt and report.json")
    parser.add_argument("--policy-python", type=Path, default=POLICY_PYTHON)
    parser.add_argument("--fastwam-root", type=Path, default=RUNTIME / "FastWAM-adm")
    parser.add_argument("--checkpoint", type=Path, default=RUNTIME / "fastwam-release/libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path, default=RUNTIME / "fastwam-release/libero_uncond_2cam224_dataset_stats.json")
    parser.add_argument("--wan-model", type=Path, default=WAN_MODEL)
    args = parser.parse_args()
    if args.families < 1 or not 0 <= args.root_seed < 2 ** 32 or not 0 <= args.policy_seed < 2 ** 32:
        parser.error("Use at least one family and unsigned 32-bit seeds")
    if not 0 <= args.shard_index < args.shards <= args.families:
        parser.error("Shard index must be in [0, shards), with one or more families per shard")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {key: {"path": str(path.resolve()), "sha256": protocol.file_digest(path)} for key, path in (
        ("checkpoint", args.checkpoint), ("stats", args.stats), ("collector", Path(__file__)),
        ("scene", Path(__file__).with_name("gainhip_libero_scene.py")),
        ("trace", Path(__file__).with_name("gainhip_libero_collect.py")),
        ("fastwam_config", args.fastwam_root / "configs/sim_libero.yaml"),
    )}
    direction = None
    artifact = None
    panels = args.panel or (["bowl-rotation"] if args.direction_fit else ["plate-friction", "bowl-rotation"])
    if args.direction_fit:
        selected = set(panels)
        if len(selected) != 1 or not selected.issubset(ROTATION_PANELS):
            parser.error("--direction-fit requires one rotation panel matching the fitted task")
        panel = panels[0]
        report_path = args.direction_fit / "report.json"
        report = json.loads(report_path.read_text())
        artifact = args.direction_fit / "direction.pt"
        digest = protocol.file_digest(artifact)
        if (report["hashes"]["direction_sha256"] != digest or report["task"] != ROTATION_PANELS[panel]
                or report["cases"] != [-12.0, 12.0]):
            raise ValueError("Direction artifact and fit report do not describe the same rotation experiment")
        direction = {key: report[key] for key in ("selected", "train_families", "validation_families")}
        direction.update(sha256=digest, fit_report_sha256=protocol.file_digest(report_path))
        provenance["direction_worker"] = protocol.file_digest(Path(__file__).with_name("gainhip_libero_policy_worker.py"))
    with PolicyProcess(args.policy_python, "fastwam", root=args.fastwam_root, checkpoint=args.checkpoint,
                       stats=args.stats, model_base=args.wan_model.parent, wan_model=args.wan_model,
                       direction_checkpoint=artifact) as worker:
        for panel in dict.fromkeys(panels):
            collect_panel(args, panel, worker, provenance, direction)


if __name__ == "__main__":
    main()
