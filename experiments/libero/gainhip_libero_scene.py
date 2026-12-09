"""Replay LIBERO control steps with separate actuation and physics interventions."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np


TASKS = {
    f"pick_up_the_{name}_and_place_it_in_the_basket": {
        "suite": "libero_object", "factor_kind": "mass", "target": f"{name}_1",
    }
    for name in ("alphabet_soup", "cream_cheese", "milk", "orange_juice")
}
TASKS.update({
    "open_the_middle_drawer_of_the_cabinet": {
        "suite": "libero_goal", "factor_kind": "damping", "target": "wooden_cabinet_1",
    },
    "push_the_plate_to_the_front_of_the_stove": {
        "suite": "libero_goal", "factor_kind": "friction", "target": "plate_1",
    },
})
LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SNAPSHOT_VERSION = 1
OBSERVATION_KEY = "gainhip_lowdim"
ENGAGED_KEY = "gainhip_target_engaged"
DRAWER_JOINT = "wooden_cabinet_1_middle_level"
PLATE_GOAL_SITE = "main_table_stove_front_region"
CONTACT_THRESHOLD_N = 0.1


def _read_initial_states(suite, task):
    import torch
    from libero.libero import benchmark, get_libero_path

    benchmark_suite = benchmark.get_benchmark(suite)()
    task_index = benchmark_suite.get_task_names().index(task)
    task_spec = benchmark_suite.get_task(task_index)
    state_path = Path(get_libero_path("init_states")) / task_spec.problem_folder / task_spec.init_states_file
    # The pinned release stores NumPy float64 arrays in its official .pruned_init files.
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(allowed):
        states = torch.load(state_path, map_location="cpu", weights_only=True)
    return benchmark_suite.get_task_bddl_file_path(task_index), task_spec.language, np.asarray(states, dtype=np.float64)


def _is_descendant(model, body_id, root_id):
    while body_id != root_id and body_id:
        body_id = model.body_parentid[body_id]
    return body_id == root_id


def _collision_geoms(model, body_id):
    return frozenset(
        geom_id for geom_id, owner in enumerate(model.geom_bodyid)
        if (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
        and _is_descendant(model, owner, body_id)
    )


def _xml_numbers(values):
    return " ".join(str(float(value)) for value in values)


def _pair_parameters(model, first, second):
    ids = [first, second]
    priority = model.geom_priority[ids]
    if priority[0] != priority[1]:
        top = ids[int(priority.argmax())]
        dimension = model.geom_condim[top]
        friction = model.geom_friction[top]
        solref = model.geom_solref[top]
        solimp = model.geom_solimp[top]
    else:
        dimension = model.geom_condim[ids].max()
        friction = model.geom_friction[ids].max(axis=0)
        weights = model.geom_solmix[ids]
        if weights.sum() == 0:
            weights = np.ones(2)
        ref = model.geom_solref[ids]
        solref = np.average(ref, axis=0, weights=weights) if (ref[:, 0] > 0).all() else ref.min(axis=0)
        solimp = np.average(model.geom_solimp[ids], axis=0, weights=weights)
    return {
        "condim": str(int(dimension)),
        "friction": _xml_numbers(friction[[0, 0, 1, 2, 2]]),
        "solref": _xml_numbers(solref),
        "solimp": _xml_numbers(solimp),
        "margin": str(float(model.geom_margin[ids].max())),
        "gap": str(float(model.geom_gap[ids].max())),
    }


class LiberoScene:
    """One pinned BDDL task with float64, pickle-free, portable replay snapshots.

    `reset` returns the official initial state before any caller-controlled warm-up.
    The low-dimensional observation uses meters in the MuJoCo world frame. Drawer
    opening is the negative of the authored slide joint coordinate and is zero for
    the other tasks. Diagnostic contact and velocity measurements stay in `truth`.
    """

    observation_names = (
        "target_x_m", "target_y_m", "target_z_m", "drawer_opening_m",
        "eef_x_m", "eef_y_m", "eef_z_m", "finger_left_qpos_m", "finger_right_qpos_m",
    )
    truth_names = observation_names + (
        "target_vx_m_s", "target_vy_m_s", "target_vz_m_s", "drawer_opening_m_s",
        "target_robot_contacts", "target_robot_normal_force_n",
        "target_support_contacts", "target_support_normal_force_n",
    )

    def __init__(self, task: str, render: bool = False, *, task_spec=None, camera_size=256, render_device=-1,
                 official_initial_states=True):
        import mujoco
        from libero.libero.envs.env_wrapper import ControlEnv

        self.task = task
        if task_spec is None:
            spec = TASKS[task]
            self.suite = spec["suite"]
            self.factor_kind = spec["factor_kind"]
            self.target = spec["target"]
            factors = (self.target,)
        else:
            if task_spec.name != task:
                raise ValueError("The collection specification must match the LIBERO task")
            self.suite = task_spec.suite
            self.factor_kind = task_spec.factor_kind
            self.target = task_spec.target
            factors = task_spec.factor_targets
        if task in TASKS:
            self._snapshot_task_id = tuple(TASKS).index(task)
        else:
            from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS

            self._snapshot_task_id = len(TASKS) + tuple(COLLECTION_TASKS).index(task)
        self._mujoco = mujoco
        if official_initial_states:
            bddl_path, self.task_instruction, self._initial_states = _read_initial_states(self.suite, task)
        else:
            from libero.libero import get_libero_path

            if task_spec is None:
                raise ValueError("Seeded collection without the official states needs a task specification")
            bddl_path = str(Path(get_libero_path("bddl_files")) / task_spec.bddl_path)
            self.task_instruction = task_spec.language
            self._initial_states = ()
        random_state = np.random.get_state()
        try:
            np.random.seed(0)
            self._wrapper = ControlEnv(
                bddl_file_name=bddl_path, use_camera_obs=render, has_renderer=False,
                has_offscreen_renderer=render, hard_reset=False, ignore_done=True,
                camera_heights=camera_size, camera_widths=camera_size, render_gpu_device_id=render_device,
            )
        finally:
            np.random.set_state(random_state)
        self.env = self._wrapper.env
        self.init_count = len(self._initial_states)
        self.step_seconds = self.env.control_timestep

        if self.factor_kind == "friction":
            self._declare_plate_pairs()
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.action_low, self.action_high = self.env.action_spec
        self.action_dim = self.env.action_dim
        robot = self.env.robots[0]
        controller = robot.controller
        interpolated = controller.interpolator_pos is not None or controller.interpolator_ori is not None
        if self.action_dim != 7 or interpolated or controller.impedance_mode != "fixed" or not controller.use_delta:
            raise RuntimeError("LIBERO replay requires its stock seven-channel OSC_POSE without interpolation")
        self._gripper_state_size = len(robot.gripper.actuators)
        robot.gripper.current_action = np.zeros(self._gripper_state_size)
        self._target_joint = self._find_target_joint()
        self._target_qpos = int(self.model.jnt_qposadr[self._target_joint])
        self._target_dof = int(self.model.jnt_dofadr[self._target_joint])
        self._target_body = int(self.model.jnt_bodyid[self._target_joint])
        self._target_geoms = _collision_geoms(self.model, self._target_body)
        self._robot_geoms = _collision_geoms(self.model, self.model.body("robot0_base").id)
        support = "floor" if self.suite == "libero_object" else "table_collision"
        self._support_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, support)
        self._fixture_bodies = np.array(
            sorted(self.env.obj_body_id[name] for name in self.env.fixtures_dict), dtype=int,
        )
        self._mj_state_flag = mujoco.mjtState.mjSTATE_INTEGRATION
        self._mj_state_size = mujoco.mj_stateSize(self.model, self._mj_state_flag)

        # The cabinet asset places the handle stem at this local position on the sliding body.
        self._target_object_type = mujoco.mjtObj.mjOBJ_BODY
        self._target_object_id = self._target_body
        self._pair_ids = np.empty(0, dtype=int)
        if self.factor_kind == "mass":
            self._nominal_mass = float(self.model.body_mass[self._target_body])
            self._nominal_inertia = self.model.body_inertia[self._target_body].copy()
            self._mass_bodies = np.array([self.env.obj_body_id[target] for target in factors], dtype=int)
            self._mass_targets = tuple(factors)
            self._mass_nominals = self.model.body_mass[self._mass_bodies].copy()
            self._inertia_nominals = self.model.body_inertia[self._mass_bodies].copy()
        elif self.factor_kind == "damping":
            handle_position = np.array([-0.00278, -0.10161, 0.11041])
            self._target_object_type = mujoco.mjtObj.mjOBJ_GEOM
            self._target_object_id = min(
                self._target_geoms, key=lambda g: np.linalg.norm(self.model.geom_pos[g] - handle_position),
            )
            self._nominal_damping = float(self.model.dof_damping[self._target_dof])
            if self._nominal_damping <= 0:
                raise RuntimeError("The pinned LIBERO middle drawer must have positive nominal damping")
        else:
            self._plate_goal_site_id = self.model.site(PLATE_GOAL_SITE).id
            self._pair_ids = np.array([self.model.pair(name).id for name in self._plate_pair_names], dtype=int)
            self._nominal_friction = self.model.pair_friction[self._pair_ids].copy()
        self._applied_action = np.zeros(self.action_dim, dtype=np.float64)
        self._gain = 1.0
        self._factor = 1.0
        self._speed_delta = 0.0
        self.success = False
        self._last_truth = None

    def _declare_plate_pairs(self):
        model = self.env.sim.model._model
        plate_body_id = self.env.obj_body_id[self.target]
        table = model.geom("table_collision")
        names = []
        for geom_id in sorted(_collision_geoms(model, plate_body_id)):
            geom = model.geom(geom_id)
            if any({a, b} == {table.id, geom_id} for a, b in zip(model.pair_geom1, model.pair_geom2)):
                raise RuntimeError(f"Existing explicit plate-table pair for {geom.name}")
            name = f"gainhip_plate_table_{len(names)}"
            SubElement(
                self.env.model.contact, "pair", name=name, geom1=table.name, geom2=geom.name,
                **_pair_parameters(model, table.id, geom_id),
            )
            names.append(name)
        if not names:
            raise RuntimeError("The pinned plate has no collision geoms")
        self._wrapper.reset_from_xml_string(self.env.model.get_xml())
        self._plate_pair_names = names

    def _find_target_joint(self):
        mj = self._mujoco
        if self.factor_kind == "damping":
            joint_id = self.model.joint(DRAWER_JOINT).id
            expected = mj.mjtJoint.mjJNT_SLIDE
        else:
            joint_name, = self.env.objects_dict[self.target].joints
            joint_id = self.model.joint(joint_name).id
            expected = mj.mjtJoint.mjJNT_FREE
        if self.model.jnt_type[joint_id] != expected:
            raise RuntimeError(f"Unexpected target joint type for {self.task}")
        return joint_id

    def _set_factor(self, factor):
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("The physical factor must be finite and positive")
        if factor == self._factor:
            return
        if self.factor_kind == "mass":
            self.model.body_mass[self._mass_bodies] = self._mass_nominals * factor
            self.model.body_inertia[self._mass_bodies] = self._inertia_nominals * factor
            self._mujoco.mj_setConst(self.model, self.data)
        elif self.factor_kind == "damping":
            self.model.dof_damping[self._target_dof] = self._nominal_damping * factor
        else:
            friction = self._nominal_friction.copy()
            friction[:, :2] *= factor
            self.model.pair_friction[self._pair_ids] = friction
        self._factor = float(factor)

    def reset(self, init_id: int):
        if not 0 <= init_id < self.init_count:
            raise IndexError(f"LIBERO initial state {init_id} is outside [0, {self.init_count})")
        self._set_factor(1.0)
        self._gain = 1.0
        self._speed_delta = 0.0
        self._applied_action.fill(0.0)
        random_state = np.random.get_state()
        try:
            self._wrapper.seed(0)
            self.env.reset()
        finally:
            np.random.set_state(random_state)
        self.env.robots[0].gripper.current_action = np.zeros(self._gripper_state_size)
        self._wrapper.set_state(self._initial_states[init_id])
        return self._read_frame()

    def state(self) -> np.ndarray:
        simulator = np.empty(self._mj_state_size, dtype=np.float64)
        self._mujoco.mj_getState(self.model, self.data, simulator, self._mj_state_flag)
        robot = self.env.robots[0]
        controller = robot.controller
        # LIBERO sets fixture poses in mjModel. The gripper action is an integrator
        # in robosuite, and zero orientation commands reuse the prior OSC goal.
        fixtures = self._fixture_bodies
        header = (SNAPSHOT_VERSION, self._snapshot_task_id,
                  self.env.timestep, self.env.cur_time, self.env.done)
        return np.concatenate((
            header, simulator, self.model.body_pos[fixtures].ravel(), self.model.body_quat[fixtures].ravel(),
            controller.initial_joint, controller.goal_pos, controller.goal_ori.ravel(),
            robot.gripper.current_action, self._applied_action,
        ))

    def restore(self, snapshot, *, gain=1.0, factor=1.0, speed_delta=0.0):
        if not np.isfinite(gain) or gain <= 0 or not np.isfinite(speed_delta):
            raise ValueError("Actuation gain must be positive and interventions must be finite")
        values = np.asarray(snapshot, dtype=np.float64)
        robot = self.env.robots[0]
        controller = robot.controller
        fixtures = self._fixture_bodies
        sizes = (5, self._mj_state_size, len(fixtures) * 3, len(fixtures) * 4,
                 controller.initial_joint.size, 3, 9, self._gripper_state_size, self.action_dim)
        if values.shape != (sum(sizes),) or not np.isfinite(values).all():
            raise ValueError("Invalid LIBERO snapshot shape or non-finite state")
        header, simulator, pos, quat, initial_joints, goal_pos, goal_ori, grip, action = np.split(
            values, np.cumsum(sizes[:-1]),
        )
        if header[0] != SNAPSHOT_VERSION or header[1] != self._snapshot_task_id:
            raise ValueError("Snapshot schema or LIBERO task does not match the current scene")

        self._set_factor(factor)
        self._gain = float(gain)
        self._speed_delta = float(speed_delta)
        self.model.body_pos[fixtures] = pos.reshape(-1, 3)
        self.model.body_quat[fixtures] = quat.reshape(-1, 4)
        self._mujoco.mj_setState(self.model, self.data, simulator, self._mj_state_flag)
        self.env.timestep, self.env.cur_time, self.env.done = int(header[2]), float(header[3]), bool(header[4])
        controller.initial_joint = initial_joints.copy()
        controller.goal_pos = goal_pos.copy()
        controller.goal_ori = goal_ori.reshape(3, 3).copy()
        controller.new_update = True
        robot.gripper.current_action = grip.copy()
        self._applied_action = action.copy()
        if speed_delta:
            self._add_target_speed(speed_delta)
        return self._read_frame()

    def _add_target_speed(self, speed_delta):
        if self.factor_kind == "damping":
            self.data.qvel[self._target_dof] -= speed_delta
        elif self.factor_kind == "friction":
            self._mujoco.mj_kinematics(self.model, self.data)
            plate_pos = self.data.qpos[self._target_qpos:self._target_qpos + 2]
            direction = self.data.site_xpos[self._plate_goal_site_id, :2] - plate_pos
            length = np.linalg.norm(direction)
            if length <= 1e-12:
                raise ValueError("The plate is already at the center of the goal region")
            self.data.qvel[self._target_dof:self._target_dof + 2] += speed_delta * direction / length
        else:
            self.data.qvel[self._target_dof + 2] += speed_delta

    @property
    def applied_action(self) -> np.ndarray:
        return self._applied_action.copy()

    def step(self, issued_array):
        command = np.asarray(issued_array, dtype=np.float64)
        if command.shape != (self.action_dim,) or not np.isfinite(command).all():
            raise ValueError(f"Expected a finite normalized action with shape ({self.action_dim},)")
        self._applied_action = command.copy()
        self._applied_action[:3] = np.clip(self._gain * command[:3], self.action_low[:3], self.action_high[:3])
        self._advance_control(self._applied_action)
        obs = self._read_frame()
        return obs, self.success

    def _advance_control(self, action):
        self._wrapper.step(action)

    def _target_contacts(self):
        for idx, contact in enumerate(self.data.contact):
            first, second = contact.geom
            if contact.efc_address < 0:
                continue
            if first in self._target_geoms:
                yield idx, second, contact
            elif second in self._target_geoms:
                yield idx, first, contact

    def _read_frame(self):
        # Use the same end-of-control-step kinematics and sensor values for stepping
        # and restore. Stock periodic camera samples can precede the final substep.
        self.env.sim.forward()
        self.success = bool(self._wrapper.check_success())
        self._wrapper._post_process()
        obs = self.env._get_observations(force_update=True)
        if self.factor_kind == "damping":
            target_pos = self.data.geom_xpos[self._target_object_id]
            opening = -self.data.qpos[self._target_qpos]
            opening_speed = -self.data.qvel[self._target_dof]
        else:
            target_pos = self.data.xpos[self._target_body]
            opening = 0.0
            opening_speed = 0.0
        lowdim = np.concatenate((target_pos, [opening], obs["robot0_eef_pos"], obs["robot0_gripper_qpos"]))
        velocity = np.empty(6, dtype=np.float64)
        self._mujoco.mj_objectVelocity(
            self.model, self.data, self._target_object_type, self._target_object_id, velocity, 0,
        )
        contact_metrics = np.zeros(4, dtype=np.float64)
        force = np.empty(6, dtype=np.float64)
        for idx, other, _ in self._target_contacts():
            if other == self._support_geom:
                offset = 2
            elif other in self._robot_geoms:
                offset = 0
            else:
                continue
            self._mujoco.mj_contactForce(self.model, self.data, idx, force)
            contact_metrics[offset:offset + 2] += (1, force[0])
        self._last_truth = np.concatenate((lowdim, velocity[3:], [opening_speed], contact_metrics))
        obs[OBSERVATION_KEY] = lowdim
        obs[ENGAGED_KEY] = np.array(contact_metrics[1] >= CONTACT_THRESHOLD_N)
        return obs

    def observe(self, obs) -> np.ndarray:
        return obs[OBSERVATION_KEY].copy()

    def truth(self) -> np.ndarray:
        if self._last_truth is None:
            raise RuntimeError("Reset or restore the scene before reading the current state")
        return self._last_truth.copy()

    def phase(self, obs) -> str:
        return "engaged" if obs[ENGAGED_KEY] else "precontact"

    def factor_details(self):
        details = {
            "kind": self.factor_kind, "target": self.target, "gain": self._gain, "factor": self._factor,
            "target_speed_delta_m_s": self._speed_delta,
        }
        if self.factor_kind == "mass":
            details.update(
                mass_kg=float(self.model.body_mass[self._target_body]), nominal_mass_kg=self._nominal_mass,
                inertia_kg_m2=self.model.body_inertia[self._target_body].tolist(),
                nominal_inertia_kg_m2=self._nominal_inertia.tolist(),
            )
            if len(self._mass_targets) > 1:
                details["objects"] = {
                    target: {
                        "mass_kg": float(self.model.body_mass[body]),
                        "inertia_kg_m2": self.model.body_inertia[body].tolist(),
                    }
                    for target, body in zip(self._mass_targets, self._mass_bodies)
                }
        elif self.factor_kind == "damping":
            details.update(
                joint=DRAWER_JOINT, damping_n_s_m=float(self.model.dof_damping[self._target_dof]),
                nominal_damping_n_s_m=self._nominal_damping,
            )
        else:
            active = [contact.friction[:2].tolist() for _, other, contact in self._target_contacts()
                      if other == self._support_geom]
            details.update(
                contact_surface="table_collision", nominal_tangential_friction=self._nominal_friction[:, :2].tolist(),
                configured_tangential_friction=self.model.pair_friction[self._pair_ids, :2].tolist(),
                active_tangential_friction=active,
            )
        return details

    def close(self):
        if self._wrapper is not None:
            self._wrapper.close()
            self._wrapper = None
