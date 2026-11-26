"""Generate the frozen paired Franka Kitchen dataset for Gain-HiP."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import mujoco
import numpy as np

from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import SPEED_RANGE
from experiments.frankaKitchen.joint_kalman_kitchen_closed_loop_exp import continuation_targets
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON, DEFAULT_RESET_SOURCE, OBSERVATION_STD, OPEN_GOAL_RAD, PULL_START, PULL_STEPS, STEPS,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import FEEDBACK, PROBE_END, TEMPLATES
from experiments.frankaKitchen.joint_kalman_kitchen_exp import DEFAULT_MODEL, ROOT
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import hold_schedule
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact


OUTPUT = ROOT / "datasets" / "kitchen_gainhip_v1"
PROBES = ("uniform", "slow_then_fast")
GOALS = np.array([0.87, 0.92])
OFFSET_GRID = np.array([0.014, 0.026, 0.038, 0.050, 0.062])
HOLD_STEPS = 12
QUERY_STEPS = STEPS + HOLD_STEPS
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
DAMPING_SEED = 602031
SPLIT_INPUTS = {
    "train": (48, 603101, 603119),
    "validation": (16, 604313, 604331),
    "test": (32, 605423, 605441),
}
VAL_IDS = (2, 7, 12, 17, 22, 27)
TEST_IDS = (1, 4, 8, 11, 15, 19, 24, 28)
PILOT_PROFILES = 6
PILOT_SEEDS = (606073, 606091)
FAMILIES = ("single_pause", "double_pause")
WORKER_SCENE = None
WORKER_REFERENCE = None


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        json.dump(data, temp, indent=2, allow_nan=False)
        temp.write("\n")
    temporary.replace(path)


def write_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        np.savez_compressed(temp, **arrays)
    temporary.replace(path)


def git_revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def split_physics():
    rng = np.random.default_rng(DAMPING_SEED)
    damping = 0.77 + (np.arange(30) + 0.5 + rng.uniform(-0.35, 0.35, 30)) * (4.52 - 0.77) / 30
    ids = {
        "train": tuple(i for i in range(len(damping)) if i not in VAL_IDS + TEST_IDS),
        "validation": VAL_IDS, "test": TEST_IDS,
    }
    return {
        split: [{"id": i, "damping_nm_s_per_rad": float(damping[i])} for i in used_ids]
        for split, used_ids in ids.items()
    }


def make_reference(sim, controller):
    reset = sim.reset_positions(controller[-1])
    sim.reset_contact_scene(sim.default_damping, reset)
    snapshot = np.empty(mujoco.mj_stateSize(sim.model, STATE))
    mujoco.mj_getState(sim.model, sim.data, snapshot, STATE)
    return {
        "reset_qpos": reset, "reset_qvel": sim.data.qvel.copy(), "reset_snapshot": snapshot,
        "reset_actuator_positions_rad_and_m": reset[sim.actuator_qpos],
        "opening_grid_rad": controller[0], "arm_ik_path_rad": controller[1], "pregrasp_rad": controller[2],
        "closed_door_angle_rad": np.array(sim.reference_angle),
        "open_finger_m": np.array(sim.open_fingers), "closed_finger_m": np.array(sim.closed_fingers),
    }


def make_profiles(sim, controller, split, count, profile_seed, noise_seed, offsets):
    rng = np.random.default_rng(profile_seed)
    nominal_opening = rng.uniform(0.88, 0.98, count)
    probe_tempo = rng.uniform(-0.36, 0.36, count)
    initial_speed = np.column_stack((np.zeros(count), rng.uniform(*SPEED_RANGE, count)))
    query_jitter = rng.uniform(-0.006, 0.006, (count, len(GOALS)))
    query_tempo = rng.uniform(-0.30, 0.30, (count, len(GOALS)))
    single_at = rng.integers(9, 24, (count, len(GOALS)))
    first_at = rng.integers(7, 15, (count, len(GOALS)))
    second_at = rng.integers(19, 26, (count, len(GOALS)))
    first_hold = rng.choice([4, 6, 8], (count, len(GOALS)))
    family = np.zeros((count, len(GOALS)), dtype=np.int8)
    if split != "train":
        family[:] = (np.arange(count)[:, None] + np.arange(len(GOALS))) % len(FAMILIES)

    commands = np.empty((count, len(PROBES), PROBE_END, sim.model.nu))
    arcs = np.empty(commands.shape[:-1])
    openings = GOALS[None, :, None] + query_jitter[..., None] + offsets[None]
    query = np.empty((*openings.shape, QUERY_STEPS, sim.model.nu))
    query_arcs = np.empty(query.shape[:-1])
    windows = np.full((count, len(GOALS), 2, 2), -1, dtype=np.int64)
    arc_grid, ik, _ = controller
    for p, (length, tempo) in enumerate(zip(nominal_opening, probe_tempo)):
        base, base_arc = sim.commands(*controller, length, PULL_STEPS, tempo)
        for h, name in enumerate(PROBES):
            relative = np.array(TEMPLATES[name]).cumsum()
            prepared_opening = -base_arc[PROBE_END - 1] * relative / relative[-1]
            commands[p, h] = base[:PROBE_END]
            commands[p, h, PULL_START:, :7] = np.stack(
                [np.interp(prepared_opening, arc_grid, joint) for joint in ik.T], axis=-1,
            )
            arcs[p, h] = base_arc[:PROBE_END]
            arcs[p, h, PULL_START:] = -prepared_opening
        for g in range(len(GOALS)):
            if family[p, g] == 0:
                holds = ((int(single_at[p, g]), HOLD_STEPS),)
            else:
                hold = int(first_hold[p, g])
                holds = ((int(first_at[p, g]), hold), (int(second_at[p, g]), HOLD_STEPS - hold))
            index, pauses = hold_schedule(STEPS, PULL_START, holds)
            windows[p, g, :len(pauses)] = pauses
            for c, endpoint in enumerate(openings[p, g]):
                base, line = sim.commands(*controller, endpoint, PULL_STEPS, query_tempo[p, g])
                query[p, g, c], query_arcs[p, g, c] = base[index], line[index]

    noise = np.random.default_rng(noise_seed)
    masks = np.zeros((3, PROBE_END), dtype=bool)
    masks[1, PULL_START:PULL_START + 3] = True
    masks[2, PULL_START:PROBE_END] = True
    return {
        "profile_index": np.arange(count), "initial_door_velocity_rad_s": initial_speed,
        "history_commands_rad_and_m": commands, "history_arc_targets_rad": arcs,
        "history_time_seconds": (np.arange(PROBE_END) + 1) * sim.step_seconds,
        "history_sensor_noise_rad": noise.normal(scale=OBSERVATION_STD, size=(count, PROBE_END)),
        "history_observation_mask": masks, "history_observation_budgets": np.array([0, 3, FEEDBACK]),
        "query_commands_rad_and_m": query, "query_arc_targets_rad": query_arcs,
        "query_time_seconds": (np.arange(QUERY_STEPS) + 1) * sim.step_seconds,
        "query_sensor_noise_rad": noise.normal(scale=OBSERVATION_STD, size=query_arcs.shape),
        "query_goal_rad": GOALS, "query_commanded_opening_rad": openings,
        "query_family": family, "query_hold_windows": windows,
    }


def rollout_physics(sim, reference, profiles, physics):
    damping = physics["damping_nm_s_per_rad"]
    controls = profiles["history_commands_rad_and_m"]
    initial_speed = profiles["initial_door_velocity_rad_s"]
    history_shape = (len(controls), len(PROBES), initial_speed.shape[1], PROBE_END)
    angle = np.empty(history_shape)
    velocity = np.empty_like(angle)
    force = np.empty_like(angle)
    robot = np.empty((*history_shape, sim.model.nu))
    snapshots = np.empty((*history_shape[:-1], mujoco.mj_stateSize(sim.model, STATE)))
    for p, h, v in np.ndindex(history_shape[:-1]):
        angle[p, h, v], robot[p, h, v], force[p, h, v], velocity[p, h, v] = sim.trace_joint_commands(
            damping, reference["reset_qpos"], controls[p, h], initial_door_velocity=initial_speed[p, v],
        )
        mujoco.mj_getState(sim.model, sim.data, snapshots[p, h, v], STATE)

    query = profiles["query_commands_rad_and_m"]
    query_angle = np.empty(query.shape[:-1])
    query_velocity = np.empty_like(query_angle)
    query_force = np.empty_like(query_angle)
    query_robot = np.empty_like(query)
    sim.model.dof_damping[sim.velocity_index] = damping
    for row in np.ndindex(query.shape[:3]):
        mujoco.mj_setState(sim.model, sim.data, reference["reset_snapshot"], STATE)
        query_angle[row], query_robot[row], query_force[row], query_velocity[row] = sim.advance_joint_targets(query[row])
    opening = reference["closed_door_angle_rad"] - query_angle[..., -1]
    costs = (opening - GOALS[None, :, None]) ** 2
    return {
        "physical_id": np.array(physics["id"]), "damping_nm_s_per_rad": np.array(damping),
        "history_true_door_angle_rad": angle, "history_true_door_velocity_rad_s": velocity,
        "history_observed_angle_rad": angle + profiles["history_sensor_noise_rad"][:, None, None],
        "history_actual_robot_positions_rad_and_m": robot, "history_finger_door_contact_n": force,
        "history_end_snapshot": snapshots,
        "query_true_door_angle_rad": query_angle, "query_true_door_velocity_rad_s": query_velocity,
        "query_observed_angle_rad": query_angle + profiles["query_sensor_noise_rad"],
        "query_actual_robot_positions_rad_and_m": query_robot, "query_finger_door_contact_n": query_force,
        "query_terminal_opening_rad": opening, "query_squared_cost_rad2": costs,
        "query_oracle_choice": costs.argmin(axis=-1),
    }


def choose_offsets(costs):
    selected, diagnostics = [], []
    for g in range(len(GOALS)):
        options = []
        for start in range(len(OFFSET_GRID) - 2):
            sample = costs[:, :, g, start:start + 3]
            varies = int(np.count_nonzero(np.ptp(sample.argmin(axis=-1), axis=0)))
            options.append((-varies, float(sample.min(axis=-1).mean()), start))
        negative_varied, cost, start = min(options)
        selected.append(OFFSET_GRID[start:start + 3].tolist())
        diagnostics.append({
            "goal_rad": GOALS[g], "profiles_switching_oracle_with_damping": -negative_varied,
            "profiles": costs.shape[1], "oracle_mean_squared_cost_rad2": cost,
        })
    return selected, diagnostics


def validate_live_replay(sim, controller, reference, profiles, record, offsets):
    last_arc = profiles["history_arc_targets_rad"][0, 0, -1]
    targets, _ = continuation_targets(sim, controller, np.array([last_arc]), GOALS[0] + offsets[0], PULL_STEPS - FEEDBACK)
    damping = float(record["damping_nm_s_per_rad"])
    starting_speed = profiles["initial_door_velocity_rad_s"][0, 1]
    history = profiles["history_commands_rad_and_m"][0, 0]
    result = []
    for candidate in (0, targets.shape[1] - 1):
        command = targets[0, candidate]
        trace = sim.trace_joint_commands(
            damping, reference["reset_qpos"], np.concatenate((history, command)), initial_door_velocity=starting_speed,
        )
        mujoco.mj_setState(sim.model, sim.data, record["history_end_snapshot"][0, 0, 1], STATE)
        replay = sim.advance_joint_targets(command)
        for whole, segment in zip(trace, replay):
            np.testing.assert_array_equal(whole[PROBE_END:], segment)
        result.append(float(sim.reference_angle - replay[0][-1]))
    return result


def pilot(output, mjcf, reset_source):
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = output / "manifest.json"
    if manifest_file.exists():
        raise FileExistsError(f"{manifest_file} already freezes this dataset; use --stage full to resume")
    trial_dir = output / "pilot"
    trial_dir.mkdir(exist_ok=True)
    sim = FrankaMicrowaveContact(mjcf, reset_source)
    controller = sim.build_controller()
    reference = make_reference(sim, controller)
    physics = split_physics()
    used = [physics["validation"][i] for i in (0, 3, 5)]
    discovered = make_profiles(
        sim, controller, "validation", PILOT_PROFILES, *PILOT_SEEDS, np.tile(OFFSET_GRID, (len(GOALS), 1)),
    )
    outcomes = []
    write_npz(trial_dir / "profiles.npz", **discovered)
    for level in used:
        data = rollout_physics(sim, reference, discovered, level)
        file = trial_dir / f"physics-{level['id']:02d}.npz"
        write_npz(file, **data)
        outcomes.append(file)
        print(f"Pilot simulated damping {level['damping_nm_s_per_rad']:.6f}", flush=True)
    costs, openings, contact_success = [], [], []
    for file in outcomes:
        with np.load(file) as stored:
            costs.append(stored["query_squared_cost_rad2"])
            openings.append(stored["query_terminal_opening_rad"])
            contact_success.append((stored["history_finger_door_contact_n"][..., PULL_START:] >= CONTACT_THRESHOLD_NEWTON).all())
    offsets, oracle = choose_offsets(np.stack(costs))
    with np.load(outcomes[0]) as saved:
        replayed = validate_live_replay(sim, controller, reference, discovered, saved, np.array(offsets))
    query_opened = np.stack(openings) >= OPEN_GOAL_RAD
    report = {
        "physics": used, "profiles": PILOT_PROFILES, "histories": len(used) * PILOT_PROFILES * 4,
        "queries": int(query_opened.size), "all_history_steps_in_contact": bool(all(contact_success)),
        "query_opened_count": int(query_opened.sum()), "selected_offsets_rad": offsets,
        "candidate_selection": oracle, "live_continuation_final_openings_rad": replayed,
        "snapshot_replay_exact_for_two_candidates": True,
    }
    write_json(trial_dir / "summary.json", report)
    if not all(contact_success) or not query_opened.all() or any(
        row["profiles_switching_oracle_with_damping"] == 0 for row in oracle
    ) or min(replayed) < OPEN_GOAL_RAD:
        raise ValueError(f"Pilot physical checks did not pass; see {trial_dir / 'summary.json'}")
    write_npz(output / "reference.npz", **reference)
    splits = {
        name: {
            "profiles": n, "profile_seed": pseed, "sensor_seed": nseed, "physics": physics[name],
            "profiles_file": f"{name}/profiles.npz",
        }
        for name, (n, pseed, nseed) in SPLIT_INPUTS.items()
    }
    for name, spec in splits.items():
        profile_path = output / spec["profiles_file"]
        profile_path.parent.mkdir(exist_ok=True)
        frozen_profiles = make_profiles(
            sim, controller, name, spec["profiles"], spec["profile_seed"], spec["sensor_seed"], np.array(offsets),
        )
        write_npz(profile_path, **frozen_profiles)
        spec["profile_sha256"] = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        for level in spec["physics"]:
            level["file"] = f"{name}/physics-{level['id']:02d}.npz"
    manifest = {
        "schema_version": 1, "dataset": "Gain-HiP paired Kitchen",
        "mujoco_version": mujoco.__version__, "mjcf": str(mjcf.resolve()), "reset_source": str(reset_source.resolve()),
        "collector_repository_commit": git_revision(ROOT), "kitchen_asset_commit": git_revision(mjcf.parent),
        "collection_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "control_step_seconds": sim.step_seconds, "mujoco_substeps": sim.substeps,
        "integration_state_flag": int(STATE), "warmup_steps": PULL_START,
        "probe_steps": FEEDBACK, "history_steps": PROBE_END, "query_steps": QUERY_STEPS,
        "history_probes": PROBES, "query_families": FAMILIES, "query_goals_rad": GOALS.tolist(),
        "selected_candidate_offsets_rad": offsets, "angle_observation_std_rad": OBSERVATION_STD,
        "damping_seed": DAMPING_SEED, "reference": "reference.npz",
        "reference_sha256": hashlib.sha256((output / "reference.npz").read_bytes()).hexdigest(),
        "pilot": {"report": "pilot/summary.json", "profile_seed": PILOT_SEEDS[0], "sensor_seed": PILOT_SEEDS[1]},
        "splits": splits,
    }
    write_json(manifest_file, manifest)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Froze dataset manifest at {manifest_file}", flush=True)


def worker_start(mjcf, reset_source, reference):
    global WORKER_SCENE, WORKER_REFERENCE
    WORKER_SCENE = FrankaMicrowaveContact(Path(mjcf), Path(reset_source))
    with np.load(reference) as stored:
        WORKER_REFERENCE = {key: stored[key] for key in ("reset_qpos", "reset_snapshot", "closed_door_angle_rad")}


def collect_shard(output, split, profile_file, physics, digest):
    path = output / physics["file"]
    if path.exists():
        with np.load(path) as old:
            if str(old["manifest_sha256"]) == digest and int(old["physical_id"]) == physics["id"]:
                return split, physics["id"], "reused"
        raise ValueError(f"Existing shard belongs to a different manifest: {path}")
    with np.load(profile_file) as data:
        known = {k: data[k] for k in data.files}
    trajectory = rollout_physics(WORKER_SCENE, WORKER_REFERENCE, known, physics)
    write_npz(path, manifest_sha256=np.array(digest), **trajectory)
    return split, physics["id"], "generated"


def summarize_full(output, manifest, digest, elapsed):
    totals = {}
    for split, spec in manifest["splits"].items():
        history_count = contact_count = query_count = open_count = 0
        peak_snapshot = None
        oracles = []
        with np.load(output / spec["profiles_file"]) as profiles:
            family = profiles["query_family"]
            np.testing.assert_array_equal(profiles["history_observation_mask"].sum(axis=-1), [0, 3, FEEDBACK])
        for physics in spec["physics"]:
            with np.load(output / physics["file"]) as data:
                if str(data["manifest_sha256"]) != digest or float(data["damping_nm_s_per_rad"]) != physics["damping_nm_s_per_rad"]:
                    raise ValueError(f"Unexpected physics metadata: {physics['file']}")
                history_contact = (data["history_finger_door_contact_n"][..., PULL_START:] >= CONTACT_THRESHOLD_NEWTON).all(axis=-1)
                if not np.isfinite(data["history_observed_angle_rad"]).all() or not np.isfinite(data["query_observed_angle_rad"]).all():
                    raise FloatingPointError(f"Non-finite samples in {physics['file']}")
                opening = data["query_terminal_opening_rad"]
                if history_contact.shape != (spec["profiles"], 2, 2) or opening.shape != (spec["profiles"], 2, 3):
                    raise ValueError(f"Unexpected dataset axes in {physics['file']}")
                snapshot = data["history_end_snapshot"]
                if snapshot.shape[:-1] != history_contact.shape or not np.isfinite(snapshot).all():
                    raise ValueError(f"Invalid snapshots in {physics['file']}")
                peak_snapshot = snapshot.shape[-1]
                history_count += history_contact.size
                contact_count += int(history_contact.sum())
                query_count += opening.size
                open_count += int((opening >= OPEN_GOAL_RAD).sum())
                oracles.append(data["query_oracle_choice"])
        switched = np.ptp(np.stack(oracles), axis=0) > 0
        totals[split] = {
            "histories": history_count, "queries": query_count, "snapshots": history_count,
            "snapshot_size_float64": peak_snapshot, "histories_contact_on_all_six": contact_count,
            "queries_opened": open_count, "oracle_switching_profile_goal_pairs": int(switched.sum()),
            "profile_goal_pairs": switched.size,
            "query_families": {
                family_name: {"profile_goal_pairs": int((family == f).sum()),
                              "queries": int((family == f).sum()) * len(spec["physics"]) * 3,
                              "oracle_switching_pairs": int((switched & (family == f)).sum())}
                for f, family_name in enumerate(FAMILIES)
            },
        }
    report = {
        "manifest_sha256": digest, "splits": totals, "elapsed_seconds": elapsed,
        "total_histories": sum(x["histories"] for x in totals.values()),
        "total_queries": sum(x["queries"] for x in totals.values()),
        "total_snapshots": sum(x["snapshots"] for x in totals.values()),
    }
    write_json(output / "summary.json", report)
    return report


def full(output, workers):
    start = perf_counter()
    frozen = (output / "manifest.json").read_bytes()
    digest = hashlib.sha256(frozen).hexdigest()
    manifest = json.loads(frozen)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != manifest["collection_script_sha256"]:
        raise ValueError("The collection script differs from the version frozen by the pilot")
    if mujoco.__version__ != manifest["mujoco_version"]:
        raise ValueError("The simulator differs from the version in the frozen manifest")
    ref_file = output / manifest["reference"]
    if hashlib.sha256(ref_file.read_bytes()).hexdigest() != manifest["reference_sha256"]:
        raise ValueError("The fixed starting state differs from the frozen manifest")
    mjcf, reset_source = Path(manifest["mjcf"]), Path(manifest["reset_source"])
    if git_revision(mjcf.parent) != manifest["kitchen_asset_commit"]:
        raise ValueError("The Kitchen assets differ from the frozen manifest")
    tasks = []
    for split, spec in manifest["splits"].items():
        profile_path = output / spec["profiles_file"]
        if hashlib.sha256(profile_path.read_bytes()).hexdigest() != spec["profile_sha256"]:
            raise ValueError(f"Commands or observations in the frozen profile bank have changed: {profile_path}")
        tasks.extend((output, split, profile_path, level, digest) for level in spec["physics"])

    with ProcessPoolExecutor(max_workers=workers, initializer=worker_start, initargs=(mjcf, reset_source, ref_file)) as pool:
        futures = [pool.submit(collect_shard, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            split, physical_id, status = future.result()
            print(f"{index}/{len(tasks)} {split} physics-{physical_id:02d} {status}", flush=True)
    result = summarize_full(output, manifest, digest, perf_counter() - start)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "full"), required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage == "pilot":
        pilot(args.output_dir.resolve(), DEFAULT_MODEL, DEFAULT_RESET_SOURCE)
    else:
        full(args.output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
