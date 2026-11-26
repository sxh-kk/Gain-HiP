"""Generate and execute Franka joint targets for a physical microwave handle grasp."""

import mujoco
import numpy as np

from experiments.frankaKitchen.joint_kalman_kitchen_exp import KitchenHinge


APPROACH_STEPS = 6
GRIP_STEPS = 6
RELEASE_STEPS = 6


class FrankaMicrowaveContact(KitchenHinge):
    """Use the official servo actuators and MuJoCo finger-door contacts."""

    def __init__(self, model_path, reset_source):
        super().__init__(model_path, reset_source)
        self.reference_angle = float(self.limits[1])
        self.grasp_depth = 0.028
        self.grasp_yaw = 0.72
        self.wrist_rotation_fraction = 0.10
        self.open_fingers = 0.038
        self.closed_fingers = 0.003

        self.ee = self.model.site("end_effector").id
        self.handle = self.model.site("microhandle_site").id
        door_joint = self.model.joint(self.joint_name).id
        self.door_body = int(self.model.jnt_bodyid[door_joint])
        finger_bodies = [self.model.body(name).id for name in ("panda0_leftfinger", "panda0_rightfinger")]
        self.finger_geom = np.isin(self.model.geom_bodyid, finger_bodies)
        self.door_geom = self.model.geom_bodyid == self.door_body
        self.actuator_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.lower = self.model.jnt_range[:7, 0] + 1e-4
        self.upper = self.model.jnt_range[:7, 1] - 1e-4
        self.scratch = mujoco.MjData(self.model)
        self.scratch.qpos[:] = self.base_positions
        self.scratch.qpos[self.position_index] = self.reference_angle
        mujoco.mj_forward(self.model, self.scratch)
        self.hinge_position = self.scratch.xanchor[door_joint].copy()
        self.hinge_axis = self.scratch.xaxis[door_joint].copy()
        self.handle_at_reset = self.scratch.site_xpos[self.handle].copy()
        door_rotation = self.scratch.xmat[self.door_body].reshape(3, 3)
        inward = door_rotation[:, 1].copy()
        closing_axis = door_rotation[:, 0].copy()
        self.grasp_frame = np.column_stack((np.cross(closing_axis, inward), closing_axis, inward))

    def hinge_rotation(self, angle):
        quaternion = np.r_[np.cos(angle / 2.0), self.hinge_axis * np.sin(angle / 2.0)]
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quaternion)
        return matrix.reshape(3, 3)

    def target_pose(self, angle, approach_clearance=0.0):
        arc = self.hinge_rotation(angle)
        wrist = self.hinge_rotation(self.grasp_yaw + angle * self.wrist_rotation_fraction)
        rotation = wrist @ self.grasp_frame
        handle = self.hinge_position + arc @ (self.handle_at_reset - self.hinge_position)
        position = handle - (self.grasp_depth + approach_clearance) * rotation[:, 2]
        return position, rotation

    def inverse_kinematics(self, position, rotation, guess, angle):
        arm = np.clip(guess, self.lower, self.upper)
        self.scratch.qpos[self.position_index] = angle
        self.scratch.qpos[7:9] = self.open_fingers
        jacobian_position = np.zeros((3, self.model.nv))
        jacobian_rotation = np.zeros_like(jacobian_position)
        quaternion = np.empty(4)
        rotation_weight = 0.16

        def residual(arm_angles):
            self.scratch.qpos[:7] = arm_angles
            mujoco.mj_kinematics(self.model, self.scratch)
            current = self.scratch.site_xmat[self.ee].reshape(3, 3)
            mujoco.mju_mat2Quat(quaternion, (rotation @ current.T).ravel())
            if quaternion[0] < 0.0:
                quaternion[:] *= -1.0
            length = np.linalg.norm(quaternion[1:])
            scale = 2.0 * np.arctan2(length, quaternion[0]) / max(length, 1e-12)
            return np.r_[
                position - self.scratch.site_xpos[self.ee],
                rotation_weight * scale * quaternion[1:],
            ]

        error = residual(arm)
        for _ in range(90):
            if np.linalg.norm(error) < 6e-5:
                break
            mujoco.mj_comPos(self.model, self.scratch)
            mujoco.mj_jacSite(self.model, self.scratch, jacobian_position, jacobian_rotation, self.ee)
            jacobian = np.r_[jacobian_position[:, :7], rotation_weight * jacobian_rotation[:, :7]]
            gradient = jacobian.T @ error
            free = ~(
                ((arm <= self.lower + 1e-6) & (gradient < 0.0))
                | ((arm >= self.upper - 1e-6) & (gradient > 0.0))
            )
            if not free.any():
                break
            free_jacobian = jacobian[:, free]
            step = np.zeros_like(arm)
            step[free] = np.linalg.solve(
                free_jacobian.T @ free_jacobian + 2.5e-5 * np.eye(free.sum()),
                gradient[free],
            )
            step *= min(1.0, 0.2 / max(np.max(np.abs(step)), 1e-12))
            old_error = np.linalg.norm(error)
            for fraction in (1.0, 0.5, 0.2, 0.05):
                proposal = np.clip(arm + fraction * step, self.lower, self.upper)
                next_error = residual(proposal)
                if np.linalg.norm(next_error) < old_error:
                    arm, error = proposal, next_error
                    break
            else:
                break
        return arm, float(np.linalg.norm(error))

    def build_controller(self, max_opening=1.0):
        """Plan an approach and a door-arc sweep in joint space from a fixed reset."""
        target, rotation = self.target_pose(0.0)
        rng = np.random.default_rng(24)
        seeds = [
            self.base_positions[:7],
            np.array([0.6, -1.35, 1.6, -1.8, 0.0, 0.8, 0.6]),
            *rng.uniform(self.lower, self.upper, size=(10, 7)),
        ]
        angles = np.linspace(0.0, -max_opening, 33)
        for seed in seeds:
            grasp, error = self.inverse_kinematics(target, rotation, seed, 0.0)
            if error > 0.007:
                continue
            previous = grasp
            path = [grasp]
            for angle in angles[1:]:
                point, frame = self.target_pose(angle)
                previous, error = self.inverse_kinematics(point, frame, previous, angle)
                if error > 0.012:
                    break
                path.append(previous)
            if len(path) != len(angles):
                continue
            pre_point, pre_frame = self.target_pose(0.0, approach_clearance=0.050)
            pregrasp, error = self.inverse_kinematics(pre_point, pre_frame, grasp, 0.0)
            if error > 0.007:
                continue
            return -angles, np.stack(path), pregrasp
        raise RuntimeError("No inverse-kinematics solution for the Franka microwave sweep")

    def commands(self, opening_grid, path, pregrasp, opening, pull_steps, tempo):
        """Produce actual 9-D position targets for approach, close, pull, and release."""
        approach = np.linspace(pregrasp, path[0], APPROACH_STEPS + 1)[1:]
        grip = np.repeat(path[:1], GRIP_STEPS, axis=0)
        progress = np.linspace(0.0, 1.0, pull_steps + 1)[1:]
        targets = opening * (progress + tempo * progress * (1.0 - progress))
        pull = np.column_stack([
            np.interp(targets, opening_grid, path[:, joint])
            for joint in range(7)
        ])
        release = np.repeat(pull[-1:], RELEASE_STEPS, axis=0)
        finger_targets = np.r_[
            np.full(APPROACH_STEPS, self.open_fingers),
            np.linspace(self.open_fingers, self.closed_fingers, GRIP_STEPS),
            np.full(pull_steps, self.closed_fingers),
            np.linspace(self.closed_fingers, self.open_fingers, RELEASE_STEPS),
        ]
        arm_targets = np.concatenate((approach, grip, pull, release))
        commands = np.column_stack((arm_targets, finger_targets, finger_targets))
        opening_targets = np.r_[np.zeros(APPROACH_STEPS + GRIP_STEPS), targets, np.full(RELEASE_STEPS, opening)]
        return commands, -opening_targets

    def reset_positions(self, pregrasp):
        positions = self.base_positions.copy()
        positions[self.actuator_qpos] = np.r_[pregrasp, self.open_fingers, self.open_fingers]
        positions[self.position_index] = self.reference_angle
        return positions

    def run_joint_commands(self, damping, reset, commands):
        angles, actual_arm, normal_force, _ = self.trace_joint_commands(damping, reset, commands)
        return angles, actual_arm, normal_force

    def trace_joint_commands(self, damping, reset, commands, *, initial_door_velocity=0.0):
        """Reset the full scene, then integrate only the actuated Franka commands."""
        self.reset_contact_scene(damping, reset, initial_door_velocity=initial_door_velocity)
        return self.advance_joint_targets(commands)

    def reset_contact_scene(self, damping, reset, *, initial_door_velocity=0.0):
        self.model.dof_damping[self.velocity_index] = damping
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = reset
        self.data.qvel[self.velocity_index] = initial_door_velocity
        self.data.ctrl[:] = reset[self.actuator_qpos]
        mujoco.mj_forward(self.model, self.data)

    def advance_joint_targets(self, commands):
        """Continue the current scene without resetting the arm or door."""
        angles = np.empty(len(commands))
        velocities = np.empty_like(angles)
        normal_force = np.zeros(len(commands))
        actual_arm = np.empty((len(commands), self.model.nu))
        contact_wrench = np.zeros(6)
        chunk_size = max(1, self.substeps // 4)
        sample_sizes = [min(chunk_size, self.substeps - start) for start in range(0, self.substeps, chunk_size)]
        for step, target in enumerate(commands):
            self.data.ctrl[:] = target
            for sample_size in sample_sizes:
                mujoco.mj_step(self.model, self.data, nstep=sample_size)
                left, right = self.data.contact.geom.T
                touching = (self.door_geom[left] & self.finger_geom[right]) | (self.door_geom[right] & self.finger_geom[left])
                for index in np.flatnonzero(touching):
                    mujoco.mj_contactForce(self.model, self.data, int(index), contact_wrench)
                    normal_force[step] = max(normal_force[step], contact_wrench[0])
            angles[step] = self.data.qpos[self.position_index]
            velocities[step] = self.data.qvel[self.velocity_index]
            actual_arm[step] = self.data.qpos[self.actuator_qpos]
        return angles, actual_arm, normal_force, velocities
