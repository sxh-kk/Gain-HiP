"""Screen six door-angle samples for separate damping and inertia information."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from experiments.frankaKitchen.joint_kalman_kitchen_action_choice_exp import write_json
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_START,
    PULL_STEPS,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import FEEDBACK, TEMPLATES
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact


PROBES = ("uniform", "mid_acceleration")
DAMPING = np.array([0.77, 2.57, 4.52])
INERTIA_SCALE = np.array([1.0, 1.5, 2.0])
END_OPENINGS = np.linspace(0.14, 0.245, 8)
SPEED_OFFSETS = np.array([-0.12, 0.0, 0.12])
INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
SAMPLES_PER_CONTROL = 4
TRANSIENT_SAMPLE_INDICES = np.array([0, 2, 8, 16, 20, 23])


def probe_commands(sim, controller):
    grid, arm_path, _ = controller
    weights = np.asarray([TEMPLATES[name] for name in PROBES])
    progress = np.cumsum(weights / weights.sum(axis=-1, keepdims=True), axis=-1)
    openings = END_OPENINGS[None, :, None] * progress[:, None, :]
    commands = np.empty((*openings.shape, sim.model.nu))
    commands[..., :7] = np.stack([np.interp(openings, grid, joint) for joint in arm_path.T], axis=-1)
    commands[..., 7:] = sim.closed_fingers
    return commands, openings


def hinge_inertia_at_pose(sim, data):
    mujoco.mj_forward(sim.model, data)
    inertia = np.empty((sim.model.nv, sim.model.nv))
    mujoco.mj_fullM(sim.model, inertia, data.qM)
    return float(inertia[sim.velocity_index, sim.velocity_index])


def simulate_screen(sim, controller, commands):
    reset = sim.reset_positions(controller[-1])
    preparation, _ = sim.commands(*controller, 0.90, PULL_STEPS, 0.0)
    sim.trace_joint_commands(sim.default_damping, reset, preparation[:PULL_START])
    index = sim.velocity_index
    nominal_inertia = hinge_inertia_at_pose(sim, sim.data)
    armature = sim.model.dof_armature[index] + (INERTIA_SCALE - 1.0) * nominal_inertia
    initial_angle = float(sim.data.qpos[sim.position_index])
    speeds = float(sim.data.qvel[index]) + SPEED_OFFSETS
    snapshot = np.empty(mujoco.mj_stateSize(sim.model, INTEGRATION_STATE))
    mujoco.mj_getState(sim.model, sim.data, snapshot, INTEGRATION_STATE)

    # Log angle at quarter intervals while holding exactly the original joint command.
    control_substeps = sim.substeps
    if control_substeps % SAMPLES_PER_CONTROL:
        raise ValueError("Control interval must divide into whole integration steps for sampling")
    sim.substeps = control_substeps // SAMPLES_PER_CONTROL
    sampled_commands = np.repeat(commands, SAMPLES_PER_CONTROL, axis=-2)
    shape = (len(PROBES), len(DAMPING), len(armature), len(END_OPENINGS), len(speeds), sampled_commands.shape[-2])
    angles = np.empty(shape)
    velocities = np.empty_like(angles)
    forces = np.empty_like(angles)
    measured_inertia = np.empty(len(armature))
    for j, value in enumerate(armature):
        sim.model.dof_armature[index] = value
        mujoco.mj_setConst(sim.model, sim.scratch)
        mujoco.mj_setState(sim.model, sim.data, snapshot, INTEGRATION_STATE)
        measured_inertia[j] = hinge_inertia_at_pose(sim, sim.data)
        for i, damping in enumerate(DAMPING):
            sim.model.dof_damping[index] = damping
            for a, probe in enumerate(sampled_commands):
                for p, controls in enumerate(probe):
                    for v, speed in enumerate(speeds):
                        mujoco.mj_setState(sim.model, sim.data, snapshot, INTEGRATION_STATE)
                        sim.data.qvel[index] = speed
                        angles[a, i, j, p, v], _, forces[a, i, j, p, v], velocities[a, i, j, p, v] = (
                            sim.advance_joint_targets(controls)
                        )
    sim.substeps = control_substeps
    np.testing.assert_allclose(measured_inertia, nominal_inertia * INERTIA_SCALE, atol=1e-10, rtol=0)
    return {
        "grasp_snapshot": snapshot, "grasp_door_angle_rad": initial_angle, "initial_door_speed_rad_s": speeds,
        "hinge_armature_kg_m2": armature, "hinge_inertia_kg_m2": measured_inertia,
        "door_angle_rad": angles[..., SAMPLES_PER_CONTROL - 1::SAMPLES_PER_CONTROL],
        "door_speed_rad_s": velocities[..., SAMPLES_PER_CONTROL - 1::SAMPLES_PER_CONTROL],
        "finger_door_normal_force_n": forces.reshape(*shape[:-1], FEEDBACK, SAMPLES_PER_CONTROL).max(axis=-1),
        "sampled_door_angle_rad": angles,
        "sampled_finger_door_normal_force_n": forces,
    }


def remove_direction(vector, direction):
    norm_squared = np.sum(direction ** 2, axis=-1, keepdims=True)
    inner = np.sum(vector * direction, axis=-1, keepdims=True)
    scale = np.divide(inner, norm_squared, out=np.zeros_like(inner), where=norm_squared > 1e-20)
    return vector - scale * direction


def summarize(values):
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def screen_metrics(record):
    """Express half-range local effects in units of the six-sample observation noise."""
    angles = record["door_angle_rad"]
    inertia = record["hinge_inertia_kg_m2"]
    nominal = angles[..., 1, :]
    speed_effect = (angles[..., -1, :] - angles[..., 0, :]) / 2
    damping_effect = np.gradient(nominal, DAMPING, axis=1) * np.ptp(DAMPING) / 2
    inertia_effect = np.gradient(nominal, inertia, axis=2) * np.ptp(inertia) / 2
    damping_without_speed = remove_direction(damping_effect, speed_effect)
    inertia_without_speed = remove_direction(inertia_effect, speed_effect)
    damping_only = remove_direction(damping_without_speed, inertia_without_speed)
    inertia_only = remove_direction(inertia_without_speed, damping_without_speed)
    both = np.stack((damping_without_speed, inertia_without_speed), axis=-1) / OBSERVATION_STD
    singular_values = np.linalg.svd(both, compute_uv=False)
    signals = {
        "speed_raw": speed_effect,
        "damping_raw": damping_effect, "inertia_raw": inertia_effect,
        "damping_with_speed_removed": damping_without_speed, "inertia_with_speed_removed": inertia_without_speed,
        "damping_with_other_effects_removed": damping_only, "inertia_with_other_effects_removed": inertia_only,
    }
    effect_snr = {name: np.linalg.norm(effect, axis=-1) / OBSERVATION_STD for name, effect in signals.items()}
    effect_snr["minimum_joint_singular_value"] = singular_values[..., -1]

    result = {}
    contact = record["finger_door_normal_force_n"] >= CONTACT_THRESHOLD_NEWTON
    for a, name in enumerate(PROBES):
        result[name] = {
            "trajectories": int(contact[a, ..., 0].size),
            "contact_in_all_six_samples": int(contact[a].all(axis=-1).sum()),
            "true_opening_increment_after_six_rad": summarize(
                record["grasp_door_angle_rad"] - angles[a, ..., -1],
            ),
            "snr": {label: summarize(value[a]) for label, value in effect_snr.items()},
            "inertia_snr_above_one_after_removing_other_effects": int(
                (effect_snr["inertia_with_other_effects_removed"][a] >= 1.0).sum(),
            ),
            "local_sensitivity_points": int(effect_snr["inertia_with_other_effects_removed"][a].size),
        }
    return result, effect_snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_damping_inertia_screen")
    args = parser.parse_args()
    start = perf_counter()
    metadata = json.loads((OUTPUT_ROOT / "kitchen_formal" / "validation_data.json").read_text(encoding="utf-8"))
    sim = FrankaMicrowaveContact(Path(metadata["mjcf"]), DEFAULT_RESET_SOURCE)
    controller = sim.build_controller()
    commands, openings = probe_commands(sim, controller)
    record = simulate_screen(sim, controller, commands)
    results, effect_snr = screen_metrics(record)
    sample_times = np.arange(1, FEEDBACK * SAMPLES_PER_CONTROL + 1) * sim.step_seconds / SAMPLES_PER_CONTROL
    transient_angles = record["sampled_door_angle_rad"][..., TRANSIENT_SAMPLE_INDICES]
    transient_forces = record["sampled_finger_door_normal_force_n"][..., TRANSIENT_SAMPLE_INDICES]
    transient_results, transient_snr = screen_metrics({
        **record, "door_angle_rad": transient_angles, "finger_door_normal_force_n": transient_forces,
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "trajectories.npz", **record,
        probes=np.array(PROBES), damping_nm_s_per_rad=DAMPING, commands_rad_and_m=commands,
        commanded_opening_rad=openings, logged_sample_time_seconds=sample_times,
        transient_sample_indices=TRANSIENT_SAMPLE_INDICES,
        **{f"snr_{key}": value for key, value in effect_snr.items()},
        **{f"transient_snr_{key}": value for key, value in transient_snr.items()},
    )
    metrics = {
        "design": {
            "mjcf": metadata["mjcf"], "mujoco_version": mujoco.__version__,
            "grasp_control_steps": PULL_START, "control_step_seconds": sim.step_seconds,
            "feedback_samples": FEEDBACK, "observation_std_rad": OBSERVATION_STD,
            "regular_sample_times_seconds": sample_times[SAMPLES_PER_CONTROL - 1::SAMPLES_PER_CONTROL].tolist(),
            "transient_sample_times_seconds": sample_times[TRANSIENT_SAMPLE_INDICES].tolist(),
            "probe_increment_weights": {name: TEMPLATES[name] for name in PROBES},
            "end_opening_targets_rad": END_OPENINGS.tolist(),
            "grasp_door_angle_rad": record["grasp_door_angle_rad"],
            "initial_grasp_door_speed_rad_s": record["initial_door_speed_rad_s"].tolist(),
            "damping_nm_s_per_rad": DAMPING.tolist(),
            "hinge_armature_kg_m2": record["hinge_armature_kg_m2"].tolist(),
            "hinge_inertia_kg_m2": record["hinge_inertia_kg_m2"].tolist(),
        },
        "probe_results": results,
        "transient_sampling_results": transient_results,
        "elapsed_seconds": perf_counter() - start,
    }
    write_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
