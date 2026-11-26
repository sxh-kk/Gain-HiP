"""Train Gain-HiP on controlled microwave-hinge dynamics from the official Kitchen MJCF."""

import argparse
import ast
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from experiments.joint_kalman_learn_exp import (
    LearnedDynamics,
    endpoint_metrics,
    filter_history,
    query_predictions,
    train,
)


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT.parent / "kitchen_official_assets" / "gymnasium_robotics" / "envs"
DEFAULT_MODEL = ASSETS / "assets" / "kitchen_franka" / "kitchen_assets" / "kitchen_env_model.xml"
DEFAULT_RESET_SOURCE = ASSETS / "franka_kitchen" / "kitchen_env.py"
PULSE_STEPS = 4
COAST_STEPS = 8
QUERY_PROFILES = np.array([
    [0.65, 1.0, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.75, 0.85, -0.3, -0.25, 0.35, 0.0, 0.0],
])
OBSERVATION_STD = 0.002
VELOCITY_JITTER_STD = 0.10
TRAIN_DAMPING_MULTIPLIERS = np.array([0.35, 0.60, 0.90, 1.20, 1.50, 1.80, 2.12, 2.45])
TEST_DAMPING_MULTIPLIERS = np.array([0.475, 1.05, 1.65, 2.28])


def official_reset_positions(source_path):
    """Read the literal Franka Kitchen reset vector from its upstream environment source."""
    source = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(source):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if any(isinstance(target, ast.Attribute) and target.attr == "init_qpos" for target in node.targets):
            return np.asarray(ast.literal_eval(node.value.args[0]), dtype=np.float64)
    raise ValueError(f"Missing Franka Kitchen reset vector in {source_path}")


class KitchenHinge:
    """Replay known torques on the microwave joint within the full Kitchen simulator."""

    def __init__(self, model_path, reset_source):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
            for joint in range(self.model.njnt)
        ]
        candidates = [
            joint for joint, name in enumerate(names)
            if "micro" in name.lower() and self.model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one microwave hinge, got {candidates} in {model_path}")
        joint = candidates[0]
        self.joint_name = names[joint]
        self.position_index = int(self.model.jnt_qposadr[joint])
        self.velocity_index = int(self.model.jnt_dofadr[joint])
        self.limits = self.model.jnt_range[joint].copy()
        self.reference_angle = float(self.limits.mean())
        self.width = float(self.limits[1] - self.limits[0])
        self.default_damping = float(self.model.dof_damping[self.velocity_index])
        self.frictionloss = float(self.model.dof_frictionloss[self.velocity_index])
        self.base_positions = official_reset_positions(reset_source)
        if self.base_positions.shape != self.data.qpos.shape:
            raise ValueError("Upstream reset vector and Kitchen MJCF have different joint coordinates")
        self.arm_targets = self.data.ctrl.copy()
        joint_servos = self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
        joints = self.model.actuator_trnid[joint_servos, 0]
        self.arm_targets[joint_servos] = self.base_positions[self.model.jnt_qposadr[joints]]
        limited = self.model.actuator_ctrllimited.astype(bool)
        self.arm_targets[limited] = self.arm_targets[limited].clip(
            self.model.actuator_ctrlrange[limited, 0], self.model.actuator_ctrlrange[limited, 1]
        )
        self.substeps = max(1, round(0.04 / self.model.opt.timestep))
        self.step_seconds = self.substeps * self.model.opt.timestep

    def rollout(self, damping, torques, angle_offset=0.0, initial_velocity=0.0):
        self.model.dof_damping[self.velocity_index] = damping
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.base_positions
        self.data.qpos[self.position_index] = self.reference_angle + angle_offset
        self.data.qvel[self.velocity_index] = initial_velocity
        self.data.ctrl[:] = self.arm_targets
        mujoco.mj_forward(self.model, self.data)

        angles = np.empty(len(torques))
        for step, torque in enumerate(torques):
            self.data.qfrc_applied[self.velocity_index] = torque
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
            angles[step] = self.data.qpos[self.position_index]
        return angles


def choose_torque(hinge, damping_levels):
    """Find a pulse with a stable interior response across the training damping range."""
    waveform = np.r_[np.ones(PULSE_STEPS), np.zeros(COAST_STEPS)]
    candidates = (hinge.frictionloss + np.geomspace(0.04, 12.0, 13)) * 1.05
    best = None
    for torque in candidates:
        trial = np.array([
            [hinge.rollout(damping, sign * torque * waveform) for damping in damping_levels]
            for sign in (1.0, -1.0)
        ])
        if not np.isfinite(trial).all():
            continue
        excursion = np.max(np.abs(trial - hinge.reference_angle))
        if excursion > 0.33 * hinge.width:
            continue
        spread = float(np.min(np.ptp(trial[:, :, -1], axis=1)))
        if best is None or spread > best["smallest_signed_endpoint_spread_rad"]:
            best = {
                "torque_nm": float(torque),
                "smallest_signed_endpoint_spread_rad": spread,
                "max_angle_excursion_rad": float(excursion),
                "positive_pulse_final_angles_rad": trial[0, :, -1].tolist(),
                "negative_pulse_final_angles_rad": trial[1, :, -1].tolist(),
                "mean_reference_damping_first_step_rad": float(
                    0.5 * (trial[0, 1, 0] - trial[1, 1, 0])
                ),
            }
    if best is None or best["smallest_signed_endpoint_spread_rad"] < 3.0 * OBSERVATION_STD:
        raise RuntimeError("The pulse scan produced too little interior motion to distinguish damping")
    return best


def make_data(hinge, damping_levels, repeats, torque_scale, angle_scale, seed):
    generator = np.random.default_rng(seed)
    dampings = np.repeat(damping_levels, repeats)
    count = len(dampings)
    support_steps = PULSE_STEPS + COAST_STEPS
    branches, query_steps = QUERY_PROFILES.shape
    support_actions = np.zeros((count, 1, support_steps, 1), dtype=np.float32)
    support_clean = np.zeros_like(support_actions)
    query_actions = np.zeros((count, branches, query_steps, 1), dtype=np.float32)
    query_clean = np.zeros_like(query_actions)
    for i, damping in enumerate(dampings):
        sign = generator.choice((-1.0, 1.0))
        support_actions[i, 0, :PULSE_STEPS, 0] = sign * generator.uniform(0.80, 1.12, PULSE_STEPS)
        support_clean[i, 0, :, 0] = hinge.rollout(
            damping, torque_scale * support_actions[i, 0, :, 0],
            angle_offset=generator.uniform(-0.015, 0.015) * hinge.width,
            initial_velocity=generator.normal(scale=VELOCITY_JITTER_STD),
        )
        for branch, profile in enumerate(QUERY_PROFILES):
            query_actions[i, branch, :, 0] = generator.choice((-1.0, 1.0)) * generator.uniform(0.85, 1.15) * profile
            query_clean[i, branch, :, 0] = hinge.rollout(
                damping, torque_scale * query_actions[i, branch, :, 0]
            )
    support_observations = support_clean + generator.normal(scale=OBSERVATION_STD, size=support_clean.shape)
    query_observations = query_clean + generator.normal(scale=OBSERVATION_STD, size=query_clean.shape)
    arrays = (support_actions, support_observations, query_actions, query_observations)
    tensors = (
        torch.from_numpy(support_actions),
        torch.as_tensor((support_observations - hinge.reference_angle) / angle_scale, dtype=torch.float32),
        torch.from_numpy(query_actions),
        torch.as_tensor((query_observations - hinge.reference_angle) / angle_scale, dtype=torch.float32),
    )
    return tensors, (dampings, arrays, support_clean, query_clean)


@torch.no_grad()
def evaluate(model, data, damping_labels, angle_scale):
    support_actions, support_observations, query_actions, query_observations = data
    reference = query_observations[:, :, -1] * angle_scale
    results = {}
    for stage, steps in (("after_pulse", PULSE_STEPS), ("after_coast", PULSE_STEPS + COAST_STEPS)):
        mean, covariance, _, _ = filter_history(
            model, support_actions[:, 0, :steps], support_observations[:, 0, :steps]
        )
        forecast, variance = query_predictions(model, mean, covariance, query_actions)
        endpoint_mean = forecast[:, :, -1] * angle_scale
        endpoint_variance = variance[:, :, -1] * angle_scale ** 2
        results[stage] = {
            "pooled": endpoint_metrics(endpoint_mean, endpoint_variance, reference),
            "by_damping": {},
        }
        for damping in np.unique(damping_labels):
            selected = torch.from_numpy(damping_labels == damping)
            results[stage]["by_damping"][f"{damping:.6g}"] = endpoint_metrics(
                endpoint_mean[selected], endpoint_variance[selected], reference[selected]
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-per-damping", type=int, default=64)
    parser.add_argument("--test-per-damping", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "joint_kalman" / "kitchen_damping")
    args = parser.parse_args()
    if min(args.epochs, args.train_per_damping, args.test_per_damping, args.batch_size) < 1:
        parser.error("epochs, trajectory counts, and batch size must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    hinge = KitchenHinge(args.model, args.reset_source)
    damping_scale = max(0.2, hinge.default_damping)
    training_damping = damping_scale * TRAIN_DAMPING_MULTIPLIERS
    testing_damping = damping_scale * TEST_DAMPING_MULTIPLIERS
    probe = choose_torque(hinge, training_damping[[0, len(training_damping) // 2, -1]])
    torque_scale = probe["torque_nm"]
    angle_scale = max(0.04, probe["max_angle_excursion_rad"])
    print(json.dumps({
        "joint": hinge.joint_name,
        "default_damping": hinge.default_damping,
        "probe_dampings": training_damping[[0, len(training_damping) // 2, -1]].tolist(),
        "sensor_noise_std_rad": OBSERVATION_STD,
        "pulse_probe": probe,
    }, indent=2), flush=True)

    training, training_raw = make_data(
        hinge, training_damping, args.train_per_damping, torque_scale, angle_scale, args.seed + 1
    )
    testing, testing_raw = make_data(
        hinge, testing_damping, args.test_per_damping, torque_scale, angle_scale, args.seed + 2
    )
    model = LearnedDynamics(
        action_size=1,
        dynamics_size=1,
        state_noise=torch.diag(torch.tensor([(0.00035 / angle_scale) ** 2, (0.0012 / angle_scale) ** 2])),
        observation_noise=torch.tensor([[(OBSERVATION_STD / angle_scale) ** 2]]),
        passive_sensitivity=True,
        initial_state_variance=(
            (0.015 * hinge.width / angle_scale) ** 2 / 3.0,
            (VELOCITY_JITTER_STD * hinge.step_seconds / angle_scale) ** 2,
        ),
        velocity_scale=0.06,
    )
    with torch.no_grad():
        model.position_coupling.fill_(1.0)
        model.decay_logit.copy_(torch.logit(torch.tensor(0.88)))
        start_step = probe["mean_reference_damping_first_step_rad"] / angle_scale
        model.control.copy_(torch.tensor([[start_step, 2.0 * start_step]]))
        model.action_sensitivity.mul_(0.20)

    print(f"Training on {len(training_raw[0])} histories; testing on {len(testing_raw[0])} histories", flush=True)
    losses = train(model, training, args.epochs, args.batch_size, args.seed + 3)
    model.eval()
    results = {
        "run": {
            "mjcf": str(args.model.resolve()),
            "mujoco_version": mujoco.__version__,
            "joint": hinge.joint_name,
            "actuation": "generalized hinge torque; Franka position servos held at reset",
            "seed": args.seed,
            "train_histories": len(training_raw[0]),
            "test_histories": len(testing_raw[0]),
            "train_damping": training_damping.tolist(),
            "test_damping": testing_damping.tolist(),
            "damping_model_default": hinge.default_damping,
            "frictionloss": hinge.frictionloss,
            "pulse_steps": PULSE_STEPS,
            "coast_steps": COAST_STEPS,
            "query_steps": QUERY_PROFILES.shape[1],
            "query_actions_per_history": len(QUERY_PROFILES),
            "step_seconds": hinge.step_seconds,
            "fixed_query_angle_rad": hinge.reference_angle,
            "fixed_query_velocity_rad_s": 0.0,
            "angle_scale_rad": angle_scale,
            "torque_scale_nm": torque_scale,
            "sensor_noise_std_rad": OBSERVATION_STD,
            "epochs": args.epochs,
        },
        "physical_probe": probe,
        "training_losses": losses,
        "endpoint_observation_metrics_rad": evaluate(model, testing, testing_raw[0], angle_scale),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "run": results["run"]}, args.output_dir / "model.ckpt")
    saved_data = {}
    for split, (damping, arrays, support_clean, query_clean) in (("train", training_raw), ("test", testing_raw)):
        support_actions, support_y, query_actions, query_y = arrays
        saved_data.update({
            f"{split}_damping": damping,
            f"{split}_support_torque_nm": support_actions * torque_scale,
            f"{split}_support_observed_angle_rad": support_y,
            f"{split}_support_true_angle_rad": support_clean,
            f"{split}_query_torque_nm": query_actions * torque_scale,
            f"{split}_query_observed_angle_rad": query_y,
            f"{split}_query_true_angle_rad": query_clean,
        })
    np.savez_compressed(args.output_dir / "trajectories.npz", **saved_data)
    print(json.dumps(results["endpoint_observation_metrics_rad"], indent=2), flush=True)


if __name__ == "__main__":
    main()
