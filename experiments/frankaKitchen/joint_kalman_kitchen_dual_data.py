"""Collect paired, state-only six-sample histories and queries for two Kitchen dynamics factors."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_START,
    PULL_STEPS,
)
from experiments.frankaKitchen.joint_kalman_kitchen_damping_inertia_screen_exp import hinge_inertia_at_pose
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact


OUTPUT = OUTPUT_ROOT / "kitchen_dual_dynamics"
HISTORIES = ("steady", "pulse", "mixed")
QUERIES = ("variable_steady", "pulse_then_steady")
DAMPING_LEVELS = (
    (0.77, 1.70, 2.57, 3.50, 4.52), (1.25, 2.90, 4.05), (1.05, 2.20, 3.90),
)
INERTIA_LEVELS = (
    (1.0, 1.25, 1.50, 1.75, 2.0), (1.12, 1.62, 1.90), (1.18, 1.40, 1.84),
)
SPLITS = ("train", "validation", "test")
PROFILES = (18, 10, 14)
SEEDS = (74041, 74113, 74209)
RAMP_DAMPING = (*DAMPING_LEVELS[:2], (1.10, 2.33, 4.20))
RAMP_INERTIA = (*INERTIA_LEVELS[:2], (1.09, 1.45, 1.87))
RAMP_PROFILES = (36, 14, 18)
RAMP_SEEDS = (75129, 75211, 75359)
VELOCITY_STD = 0.025
OBSERVATION_SCALES = np.array([0.05, 0.5])
OBSERVATION_NOISE = np.array([OBSERVATION_STD, VELOCITY_STD]) / OBSERVATION_SCALES
SIG = mujoco.mjtState.mjSTATE_INTEGRATION
PROBE_STEPS = 6
SAMPLES_PER_CONTROL = 4


def setup_profiles(sim, controller, count, rng):
    grid, arm_path, pregrasp = controller
    reset = sim.reset_positions(pregrasp)
    warm, arc = sim.commands(*controller, 0.90, PULL_STEPS, 0.0)
    profile_steps = rng.permutation(np.resize(np.arange(8, 17), count))
    displacements = rng.uniform(0.106, 0.154, count)
    pulse_strengths = rng.uniform(0.87, 1.08, count)
    perturbations = rng.choice((-1.0, 1.0), count) * rng.uniform(0.075, 0.12, count)
    snapshot_size = mujoco.mj_stateSize(sim.model, SIG)
    snapshots = np.empty((count, snapshot_size))
    reference = np.empty((count, 2))
    actions, commands, openings, initial_targets = [], [], [], []
    steady = np.ones(3)
    for p, (warm_steps, move, strength) in enumerate(zip(profile_steps, displacements, pulse_strengths)):
        end = PULL_START + warm_steps
        sim.trace_joint_commands(sim.default_damping, reset, warm[:end])
        mujoco.mj_forward(sim.model, sim.data)
        mujoco.mj_getState(sim.model, sim.data, snapshots[p], SIG)
        reference[p] = sim.data.qpos[sim.position_index], sim.data.qvel[sim.velocity_index]
        start = -arc[end - 1]

        pulse = steady + strength * (np.array([-1.6, 3.8, 0.8]) - steady)
        variable = steady + rng.uniform(0.4, 1.0) * np.array([0.25, -0.35, 0.10])
        query_pulse = steady + 0.88 * strength * (np.array([-1.55, 3.6, 0.95]) - steady)
        increments = np.array([
            np.r_[steady, steady], np.r_[pulse, pulse], np.r_[steady, pulse],
            np.r_[variable, variable[::-1]], np.r_[query_pulse, variable],
        ]) * move / PROBE_STEPS
        target = start + increments.cumsum(axis=-1)
        previous = np.concatenate((np.full_like(target[..., :1], start), target[..., :-1]), axis=-1)
        previous_delta = np.concatenate((np.full_like(increments[..., :1], 0.03), increments[..., :-1]), axis=-1)
        first = np.zeros_like(target)
        first[:, 0] = 1.0
        features = np.stack((
            previous / 0.4, target / 0.4,
            increments / 0.04, previous_delta / 0.04,
            (previous + reference[p, 0]) / 0.12,
            np.full_like(target, reference[p, 1] / 0.6), first,
        ), axis=-1)

        controls = np.empty((*target.shape, sim.model.nu))
        controls[..., :7] = np.stack([np.interp(target, grid, joint) for joint in arm_path.T], axis=-1)
        controls[..., 7:] = sim.closed_fingers
        actions.append(features)
        commands.append(controls)
        openings.append(target)
        initial_targets.append(warm[end - 1])
    return {
        "snapshots": snapshots, "reference_state": reference,
        "action_features": np.array(actions), "joint_commands": np.array(commands),
        "command_opening": np.array(openings), "speed_perturbations": perturbations,
        "warm_pull_steps": profile_steps, "initial_joint_target": np.array(initial_targets),
    }


def collect_split(sim, controller, index, nominal_armature, nominal_inertia, ramp_followup=False):
    damping = RAMP_DAMPING if ramp_followup else DAMPING_LEVELS
    inertia = RAMP_INERTIA if ramp_followup else INERTIA_LEVELS
    counts = RAMP_PROFILES if ramp_followup else PROFILES
    seeds = RAMP_SEEDS if ramp_followup else SEEDS
    d_levels = np.array(damping[index])
    i_levels = np.array(inertia[index])
    rng = np.random.default_rng(seeds[index])
    sim.model.dof_armature[sim.velocity_index] = nominal_armature
    mujoco.mj_setConst(sim.model, sim.scratch)
    setup = setup_profiles(sim, controller, counts[index], rng)
    reference = setup["reference_state"]
    shape = (len(d_levels), len(i_levels), len(reference))
    histories = np.empty((*shape, len(HISTORIES), 2, PROBE_STEPS, 2))
    queries = np.empty((*shape, len(QUERIES), PROBE_STEPS, 2))
    contact = np.empty((*shape, len(HISTORIES) * 2 + len(QUERIES)), dtype=bool)
    targets = setup["joint_commands"]
    sample_index = 0
    if ramp_followup:
        first = np.broadcast_to(setup["initial_joint_target"][:, None, None, :], targets[:, :, :1].shape)
        previous = np.concatenate((first, targets[:, :, :-1]), axis=2)
        fractions = np.array([0.5, 1.0, 1.0, 1.0])
        commands = previous[..., None, :] + (targets - previous)[..., None, :] * fractions[:, None]
        commands = commands.reshape(*targets.shape[:2], -1, targets.shape[-1])
        sample_index = 1
    else:
        commands = np.repeat(targets, SAMPLES_PER_CONTROL, axis=-2)
    control_substeps = sim.substeps
    sim.substeps //= SAMPLES_PER_CONTROL

    def observe(snapshot, targets, initial_speed):
        mujoco.mj_setState(sim.model, sim.data, snapshot, SIG)
        sim.data.qvel[sim.velocity_index] = initial_speed
        angle, _, force, velocity = sim.advance_joint_targets(targets)
        samples = slice(sample_index, None, SAMPLES_PER_CONTROL)
        state = np.stack((angle[samples], velocity[samples]), axis=-1)
        has_contact = (force.reshape(PROBE_STEPS, SAMPLES_PER_CONTROL).max(axis=-1) >= CONTACT_THRESHOLD_NEWTON).all()
        return state, has_contact

    for j, inertia_multiplier in enumerate(i_levels):
        sim.model.dof_armature[sim.velocity_index] = nominal_armature + (inertia_multiplier - 1) * nominal_inertia
        mujoco.mj_setConst(sim.model, sim.scratch)
        for i, damping in enumerate(d_levels):
            sim.model.dof_damping[sim.velocity_index] = damping
            for p, (snapshot, targets) in enumerate(zip(setup["snapshots"], commands)):
                speed = reference[p, 1]
                for h in range(len(HISTORIES)):
                    for v, offset in enumerate((0.0, setup["speed_perturbations"][p])):
                        histories[i, j, p, h, v], contact[i, j, p, h * 2 + v] = observe(
                            snapshot, targets[h], speed + offset,
                        )
                for q in range(len(QUERIES)):
                    idx = len(HISTORIES) + q
                    queries[i, j, p, q], contact[i, j, p, 2 * len(HISTORIES) + q] = observe(
                        snapshot, targets[idx], speed,
                    )
        print(f"{SPLITS[index]} collected inertia {inertia_multiplier:.2f} for all damping settings", flush=True)
    sim.substeps = control_substeps

    h = (histories - reference[None, None, :, None, None, None, :]) / OBSERVATION_SCALES
    q = (queries - reference[None, None, :, None, None, :]) / OBSERVATION_SCALES
    # Common draws preserve matched interventions while exposing the filter to sensor noise.
    h_noise = rng.normal(size=h.shape[2:]) * OBSERVATION_NOISE
    q_noise = rng.normal(size=q.shape[2:]) * OBSERVATION_NOISE
    return {
        **setup, "damping": d_levels, "inertia_scale": i_levels,
        "hinge_inertia_kg_m2": i_levels * nominal_inertia,
        "true_history_state": h, "observed_history_state": h + h_noise[None, None],
        "true_query_state": q, "observed_query_state": q + q_noise[None, None],
        "contact_all_steps": contact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ramp-followup", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or (OUTPUT / "ramp_followup" if args.ramp_followup else OUTPUT)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((OUTPUT_ROOT / "kitchen_formal" / "validation_data.json").read_text(encoding="utf-8"))
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), DEFAULT_RESET_SOURCE)
    controller = sim.build_controller()
    mujoco.mj_resetData(sim.model, sim.data)
    nominal_inertia = hinge_inertia_at_pose(sim, sim.data)
    nominal_armature = float(sim.model.dof_armature[sim.velocity_index])
    for index, split in enumerate(SPLITS):
        record = collect_split(sim, controller, index, nominal_armature, nominal_inertia, args.ramp_followup)
        np.savez_compressed(output / f"{split}_data.npz", **record)
        print(f"{split} all-contact fraction {record['contact_all_steps'].mean():.4f}", flush=True)
    damping = RAMP_DAMPING if args.ramp_followup else DAMPING_LEVELS
    inertia = RAMP_INERTIA if args.ramp_followup else INERTIA_LEVELS
    counts = RAMP_PROFILES if args.ramp_followup else PROFILES
    seeds = RAMP_SEEDS if args.ramp_followup else SEEDS
    delay = sim.step_seconds / (2 if args.ramp_followup else 4)
    design = {
        "histories": HISTORIES, "queries": QUERIES,
        "physical_configuration_split": dict(zip(SPLITS, zip(damping, inertia))),
        "nominal_inertia_kg_m2": nominal_inertia, "command_interval_seconds": sim.step_seconds,
        "samples_seconds_after_start": (np.arange(PROBE_STEPS) * sim.step_seconds + delay).tolist(),
        "joint_target_fractions_in_each_control_window": [0.5, 1.0, 1.0, 1.0] if args.ramp_followup else [1.0] * 4,
        "angle_observation_std_rad": OBSERVATION_STD, "speed_observation_std_rad_s": VELOCITY_STD,
        "profiles_by_split": dict(zip(SPLITS, counts)), "seeds": seeds,
    }
    (output / "data_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
