"""Scripted LIBERO demonstration teacher operating on privileged simulator geometry.

The teacher emits one native OSC command per observed control step. Callers own
the simulator, perturbations, and task-success verification after release.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


_UP = np.array([0.0, 0.0, 1.0])
_DRAWER_HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.11041])
_OPEN = -1.0
_CLOSED = 1.0


def _unit(vector, fallback):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-9 else np.asarray(fallback, dtype=float)


def _gripper_orientation(approach, jaw_axis):
    """The Panda grip site uses +Z toward the tips and X along the jaw travel."""
    approach = _unit(approach, -_UP)
    jaw_axis = _unit(jaw_axis - approach * np.dot(approach, jaw_axis), [0.0, 1.0, 0.0])
    return np.column_stack((jaw_axis, np.cross(approach, jaw_axis), approach))


class ScriptedLiberoExpert:
    """Closed-loop drawer opening, plate pushing and sequential pick-and-place."""

    def __init__(self, scene, task_spec):
        self.scene = scene
        self.spec = task_spec
        self.model = scene.model
        self.data = scene.data
        self.env = scene.env
        self.robot = self.env.robots[0]
        self.controller = self.robot.controller
        self._eef_site = self.model.site(self.controller.eef_name).id
        self._input_half_range = (self.controller.input_max - self.controller.input_min) / 2.0
        self._input_center = (self.controller.input_max + self.controller.input_min) / 2.0
        self._output_half_range = (self.controller.output_max - self.controller.output_min) / 2.0
        self._output_center = (self.controller.output_max + self.controller.output_min) / 2.0
        self._geom_cache = {}
        self.phase = "uninitialized"
        self.failure_reason = None
        self.stage_index = 0

    @property
    def done(self):
        return self.phase in {"done", "failed"}

    @property
    def stage(self):
        return self.spec.stages[self.stage_index]

    def reset(self, obs=None, *, recovery=False):
        """Start the teacher from the simulator's current state, including a prefix endpoint."""
        complete = bool(self.scene.success)
        self.stage_index = len(self.spec.stages) if complete else 0
        self.failure_reason = None
        self._attempt = 0
        target = self.spec.stages[0].target
        self._confirm_delayed_carton_release = (
            len(self.spec.stages) == 1 and (target == "orange_juice_1" or (recovery and target == "milk_1"))
        )
        self._cookie_bowl_recovery = recovery and self.spec.suite == "libero_spatial" and self.spec.official_index == 6
        self._cookie_alternate_rim = False
        self._cookie_elbow_retreats = 0
        if self._cookie_bowl_recovery:
            self._cookie_elbow = self.model.joint(self.robot.robot_model.joints[3])
        self._allow_plate_reseat = not recovery
        self._plate_reseated = False
        self._enter("done" if complete else "start")

    def _enter(self, phase):
        self.phase = phase
        self._phase_steps = 0

    def _complete_stage(self):
        self.stage_index += 1
        self._attempt = 0
        self._enter("done" if self.stage_index == len(self.spec.stages) else "start")

    def _retry(self, reason):
        self._attempt += 1
        if self._attempt < 3:
            self._enter("recover")
        else:
            self.failure_reason = f"stage {self.stage_index} ({self.stage.kind}): {reason}"
            self._enter("failed")

    def _eef(self):
        return self.data.site_xpos[self._eef_site].copy()

    def _eef_orientation(self):
        return self.data.site_xmat[self._eef_site].reshape(3, 3)

    def _body_id(self, name):
        return self.env.obj_body_id[name]

    def _body_position(self, name):
        return self.data.xpos[self._body_id(name)].copy()

    def _collision_geoms(self, body_id):
        if body_id not in self._geom_cache:
            descendants = {int(body_id)}
            for child in range(int(body_id) + 1, self.model.nbody):
                if self.model.body_parentid[child] in descendants:
                    descendants.add(child)
            self._geom_cache[body_id] = np.asarray([
                g for g, owner in enumerate(self.model.geom_bodyid)
                if owner in descendants and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
            ], dtype=int)
        return self._geom_cache[body_id]

    def _bounds(self, body_id):
        geoms = self._collision_geoms(body_id)
        if geoms.size == 0:
            raise ValueError(f"No collision geometry for LIBERO body {self.model.body(body_id).name}")
        transforms = self.data.geom_xmat[geoms].reshape(-1, 3, 3)
        local = self.model.geom_aabb[geoms]
        centers = self.data.geom_xpos[geoms] + np.einsum("nij,nj->ni", transforms, local[:, :3])
        half_widths = np.einsum("nij,nj->ni", np.abs(transforms), local[:, 3:])
        return (centers - half_widths).min(axis=0), (centers + half_widths).max(axis=0)

    def _site_position(self, name):
        return self.data.site_xpos[self.model.site(name).id].copy()

    def _predicate(self):
        from libero.libero.envs.predicates import get_predicate_fn

        states = self.env.object_states_dict
        test = get_predicate_fn(self.stage.predicate)
        if self.stage.kind == "open_drawer":
            return bool(test(states[self.stage.goal]))
        return bool(test(states[self.stage.target], states[self.stage.goal]))

    def _pose_error(self, xyz, orientation):
        distance = xyz - self._eef()
        rotation = Rotation.from_matrix(orientation @ self._eef_orientation().T).as_rotvec()
        return distance, rotation

    def _move(self, xyz, orientation, gripper, *, max_distance=0.032):
        distance, rotation = self._pose_error(xyz, orientation)
        max_angle = 0.30
        linear = distance * min(0.9, max_distance / max(np.linalg.norm(distance), 1e-9))
        angular = rotation * min(0.85, max_angle / max(np.linalg.norm(rotation), 1e-9))
        desired = np.concatenate((linear, angular))
        native = self._input_center + self._input_half_range * (
            (desired - self._output_center) / self._output_half_range
        )
        command = np.concatenate((native, [gripper]))
        return np.clip(command, self.scene.action_low, self.scene.action_high)

    def _at_pose(self, xyz, orientation, tolerance):
        translation, rotation = self._pose_error(xyz, orientation)
        return np.linalg.norm(translation) < tolerance and np.linalg.norm(rotation) < 0.20

    def _closest_gripper_orientation(self, approach, jaw):
        orientation = _gripper_orientation(approach, jaw)
        alternate = orientation @ np.diag([-1.0, -1.0, 1.0])
        current_inverse = self._eef_orientation().T
        if np.trace(alternate @ current_inverse) > np.trace(orientation @ current_inverse):
            return alternate
        return orientation

    def _advance(self, xyz, gripper, next_phase, *, tolerance=0.012, max_distance=0.032, timeout=65):
        if self._cookie_bowl_recovery:
            recovery_command = self._relieve_cookie_bowl_elbow(xyz, gripper, max_distance)
            if recovery_command is not None:
                return recovery_command
        if self._at_pose(xyz, self._orientation, tolerance):
            self._enter(next_phase)
        elif self._phase_steps >= timeout:
            self._retry(f"timed out in {self.phase}")
        return self._move(xyz, self._orientation, gripper, max_distance=max_distance)

    def _relieve_cookie_bowl_elbow(self, xyz, gripper, max_distance):
        if (self._cookie_elbow_retreats >= 2 or self._phase_steps < 17
                or self.phase not in {"pick_above", "pick_transfer"}):
            return None
        elbow = self.data.qpos[self._cookie_elbow.qposadr[0]]
        error, _ = self._pose_error(xyz, self._orientation)
        if elbow <= self._cookie_elbow.range[1] - 0.025 or np.linalg.norm(error) <= 0.025:
            return None
        if self.phase == "pick_above" and not self._cookie_alternate_rim:
            self._cookie_alternate_rim = True
            self._prepare_pick("pick_above")
            return self._move(self._grasp + 0.095 * _UP, self._orientation, gripper, max_distance=max_distance)

        # Back toward the base without demanding a vertical wrist at its current reach.
        eef = self._eef()
        toward_base = self.data.xpos[self.model.body("robot0_base").id] - eef
        toward_base[2] = 0.0
        self._cookie_retreat_pose = eef + 0.15 * _unit(toward_base, [-1.0, 0.0, 0.0])
        transfer = self.phase == "pick_transfer"
        self._cookie_retreat_pose[2] += 0.015 if transfer else -0.04
        self._cookie_retreat_orientation = self._eef_orientation().copy()
        self._cookie_retreat_gripper = gripper
        self._cookie_resume_phase = "pick_transfer" if transfer else "pick_descend"
        self._cookie_elbow_retreats += 1
        self._enter("cookie_elbow_release")
        return self._move(self._cookie_retreat_pose, self._cookie_retreat_orientation, gripper, max_distance=0.04)

    def _cookie_elbow_release(self):
        command = self._move(
            self._cookie_retreat_pose, self._cookie_retreat_orientation, self._cookie_retreat_gripper,
            max_distance=0.04,
        )
        elbow = self.data.qpos[self._cookie_elbow.qposadr[0]]
        reached = np.linalg.norm(self._cookie_retreat_pose - self._eef()) < 0.025
        if (elbow < self._cookie_elbow.range[1] - 0.55 and reached) or self._phase_steps >= 23:
            # Reuse the attained tilt so the original vertical wrist command cannot rebind the elbow.
            self._orientation = self._eef_orientation().copy()
            self._enter(self._cookie_resume_phase)
        return command

    def _hold(self, xyz, gripper, ticks, next_phase):
        if self._phase_steps >= ticks:
            self._enter(next_phase)
        return self._move(xyz, self._orientation, gripper, max_distance=0.014)

    def _prepare_pick(self, next_phase="pick_above"):
        stage = self.stage
        body = self._body_id(stage.target)
        origin = self.data.xpos[body]
        bottom, top = self._bounds(body)
        center = (bottom + top) / 2.0
        extent = top - bottom
        base = self.data.xpos[self.model.body("robot0_base").id]
        towards_base = _unit(np.r_[base[:2] - center[:2], 0.0], [-1.0, 0.0, 0.0])
        grasp = center.copy()
        if "bowl" in stage.target:
            # Pinch one side of the rim since the full diameter exceeds the jaw opening.
            rim_angles = (0.0, np.pi / 4.0, -np.pi / 4.0)
            if self._cookie_alternate_rim:
                rim_angles = np.deg2rad((135.0, 180.0, 90.0))
            elif self.spec.suite == "libero_spatial" and self.spec.official_index == 0:
                # The adjacent ramekin blocks the direct approach on some initial states.
                rim_angles = (np.pi / 4.0, 0.0, -np.pi / 4.0)
            yaw = rim_angles[self._attempt]
            jaw = Rotation.from_rotvec(_UP * yaw).apply(towards_base)
            radius = float(np.min(extent[:2]) / 2.0)
            grasp[:2] = center[:2] + jaw[:2] * max(0.014, radius - 0.009)
            grasp[2] = top[2] - 0.012
        elif "mug" in stage.target:
            # The protruding handle biases the full bounding box. Use the tall wall
            # collision boxes to grasp the near side of the cup above its base.
            geoms = self._collision_geoms(body)
            sites = self.data.geom_xpos[geoms]
            sides = sites[
                (sites[:, 2] > top[2] - 0.048) & (self.model.geom_size[geoms].max(axis=1) > 0.025)
            ]
            yaw = (0.0, np.pi / 3.0, -np.pi / 3.0)[self._attempt]
            jaw = Rotation.from_rotvec(_UP * yaw).apply(towards_base)
            if len(sides) >= 3:
                offsets = sides[:, :2] - sides[:, :2].mean(axis=0)
                grasp[:2] = sides[np.argmax(offsets @ jaw[:2]), :2]
            else:
                grasp[:2] = center[:2] + jaw[:2] * max(0.012, extent[:2].min() / 2 - 0.008)
            grasp[2] = top[2] - 0.018
        else:
            # Most upright packages fit between opposing fingers at their upper half.
            axis = self.data.xmat[body].reshape(3, 3)
            local_bounds = np.abs(axis[:, :2]).T @ extent
            jaw = axis[:, int(np.argmin(local_bounds))].copy()
            if np.linalg.norm(jaw[:2]) < 0.4:
                jaw = towards_base.copy()
            jaw[2] = 0.0
            if self._attempt == 1:
                jaw = np.cross(_UP, jaw)
            grasp[2] = max(bottom[2] + 0.014, center[2] + 0.11 * extent[2])
            if stage.target in {"milk_1", "orange_juice_1"}:
                # Lower grasps place the wrist against the sloped carton shoulder.
                grasp[2] += 0.022
            if self._attempt == 2:
                grasp[:2] += 0.007 * towards_base[:2]
        self._orientation = self._closest_gripper_orientation(-_UP, jaw)
        self._grasp = grasp
        self._lift = grasp + 0.13 * _UP
        self._original_object_z = origin[2]
        self._object_bottom_offset = origin[2] - bottom[2]
        self._enter(next_phase)

    def _placement(self):
        stage = self.stage
        if stage.goal_kind == "object":
            target_body = self._body_id(stage.goal)
            point = self.data.xpos[target_body].copy()
            _, top = self._bounds(target_body)
            point[2] = top[2] + self._object_bottom_offset + 0.010
        else:
            point = self._site_position(stage.goal)
            parent_id = self._body_id(stage.goal_parent)
            _, top = self._bounds(parent_id)
            clearance = 0.018 if stage.predicate.lower() == "in" else 0.008
            same_goal = [i for i, other in enumerate(self.spec.stages) if other.goal == stage.goal]
            if len(same_goal) == 2 and stage.predicate.lower() == "in":
                # Put the two objects on either side of the native containment site.
                site = self.model.site(stage.goal)
                horizontal = self.data.site_xmat[site.id].reshape(3, 3)[:, 0]
                side = -1.0 if self.stage_index == same_goal[0] else 1.0
                point[:2] += side * 0.026 * horizontal[:2]
            point[2] = max(point[2], top[2]) + self._object_bottom_offset + clearance
        place = point - self._hold_offset
        clearance_z = max(self._lift[2], place[2] + 0.085)
        return place, np.array([place[0], place[1], clearance_z])

    def _pick_place(self):
        if self.phase == "pick_above":
            above = self._grasp + 0.095 * _UP
            above[2] = max(above[2], min(self._eef()[2], self._grasp[2] + 0.16))
            command = self._advance(above, _OPEN, "pick_descend")
            if self.phase == "pick_descend" and "bowl" in self.stage.target:
                # A tilted bowl can settle into a different pose while the arm approaches.
                self._prepare_pick("pick_descend")
            return command
        if self.phase == "pick_descend":
            return self._advance(self._grasp, _OPEN, "pick_grasp", tolerance=0.010, max_distance=0.018)
        if self.phase == "pick_grasp":
            return self._hold(self._grasp, _CLOSED, 10, "pick_lift")
        if self.phase == "pick_lift":
            command = self._advance(self._lift, _CLOSED, "pick_transfer", tolerance=0.018)
            if self.phase == "pick_transfer":
                object_pos = self._body_position(self.stage.target)
                if object_pos[2] - self._original_object_z < 0.055:
                    self._retry("object did not lift with the gripper")
                else:
                    self._hold_offset = object_pos - self._eef()
                    self._place, self._place_above = self._placement()
            return command
        if self.phase == "pick_transfer":
            # The soup and milk can start on the opposite side of the table from the basket.
            timeout = 90 if self.stage.target in {"alphabet_soup_1", "milk_1"} else 65
            return self._advance(self._place_above, _CLOSED, "place_descend", tolerance=0.014, timeout=timeout)
        if self.phase == "place_descend":
            return self._advance(self._place, _CLOSED, "place_release", tolerance=0.014, max_distance=0.020)
        if self.phase == "place_release":
            return self._hold(self._place, _OPEN, 8, "place_retreat")
        command = self._move(self._place_above, self._orientation, _OPEN)
        if self._phase_steps >= 10 and self._predicate():
            self._complete_stage()
        elif self._phase_steps >= 25:
            self._retry("the released object did not satisfy the native goal")
        return command

    def _carton_is_released(self):
        if not self.scene.success:
            return False
        _, top = self._bounds(self._body_id(self.stage.target))
        if self._eef()[2] < top[2] + 0.06:
            return False
        basket = self._collision_geoms(self._body_id(self.stage.goal_parent))
        contacts = {other for _, other, _ in self.scene._target_contacts()}
        return not contacts.intersection(self.scene._robot_geoms) and bool(contacts.intersection(basket))

    def _confirm_carton_release(self):
        if not self._carton_is_released():
            self._enter("recover")
        elif self._phase_steps >= 10:
            self._complete_stage()
        return self._move(self._carton_retreat, self._orientation, _OPEN)

    def _prepare_drawer(self):
        joint = self.model.joint(self.stage.joint).id
        body = int(self.model.jnt_bodyid[joint])
        candidates = self._collision_geoms(body)
        if not len(candidates):
            raise ValueError("LIBERO drawer sliding body does not have collision geometry")
        handle = min(candidates, key=lambda g: np.linalg.norm(self.model.geom_pos[g] - _DRAWER_HANDLE_LOCAL))
        outward = _unit(self.stage.slide_sign * self.data.xaxis[joint], [-1.0, 0.0, 0.0])
        face = self.data.geom_xpos[handle].copy()
        self._drawer_qpos = int(self.model.jnt_qposadr[joint])
        self._drawer_outward = outward
        # Approach diagonally around the loose plate and below the upper handle.
        yaw, elevation = np.deg2rad(((25.0, 17.0), (20.0, 19.0), (28.0, 14.0))[self._attempt])
        side = np.cross(_UP, outward)
        approach = -np.cos(elevation) * (np.cos(yaw) * outward + np.sin(yaw) * side) - np.sin(elevation) * _UP
        self._orientation = self._closest_gripper_orientation(approach, _UP)
        # The offset also accounts for the pads being behind the grip site.
        self._grasp = face + 0.008 * outward + 0.012 * side + 0.0036 * approach
        self._drawer_approach = self._grasp - 0.11 * approach
        remaining = max(0.0, 0.154 - self.stage.slide_sign * self.data.qpos[self._drawer_qpos])
        self._drawer_pull = self._grasp + (remaining + 0.014) * outward
        self._enter("drawer_approach")

    def _open_drawer(self):
        if self.phase == "drawer_approach":
            return self._advance(self._drawer_approach, _OPEN, "drawer_preshape", tolerance=0.016)
        if self.phase == "drawer_preshape":
            # The stock Panda integrates the grip command. Narrow its opening
            # before crossing the upper handle, then hold that aperture on entry.
            return self._hold(self._drawer_approach, _CLOSED, 4, "drawer_handle")
        if self.phase == "drawer_handle":
            return self._advance(self._grasp, 0.0, "drawer_grasp", tolerance=0.005, max_distance=0.014)
        if self.phase == "drawer_grasp":
            return self._hold(self._grasp, _CLOSED, 11, "drawer_pull")
        if self.phase == "drawer_pull":
            current = self._eef()
            opening = self.stage.slide_sign * self.data.qpos[self._drawer_qpos]
            if self._predicate() and (opening >= 0.148 or self._phase_steps >= 72):
                self._drawer_release = current
                self._enter("drawer_release")
            elif self._phase_steps >= 72:
                self._retry("drawer's native Open predicate remained false after pulling")
            return self._move(self._drawer_pull, self._orientation, _CLOSED, max_distance=0.013)
        if self.phase == "drawer_release":
            return self._hold(self._drawer_release, _OPEN, 9, "drawer_retreat")
        if self._phase_steps >= 8:
            if self._predicate():
                self._complete_stage()
            else:
                self._retry("drawer closed again after release")
        return self._move(self._drawer_release + 0.075 * self._drawer_outward, self._orientation, _OPEN)

    def _prepare_push(self):
        body = self._body_id(self.stage.target)
        bottom, top = self._bounds(body)
        point = self.data.xpos[body].copy()
        self._push_goal = self._site_position(self.stage.goal)
        self._push_radius = 0.5 * min((top - bottom)[:2])
        if point[1] > self._push_goal[1] + 0.002:
            self._prepare_side_push(point)
            return
        # Lower the open fingers into the plate to clear the nearby cabinet.
        approach = Rotation.from_rotvec([-0.04, 0.0, 0.0]).apply(-_UP)
        self._orientation = self._closest_gripper_orientation(approach, [0.0, 1.0, 0.0])
        self._push_start = np.array([point[0], point[1] - 0.005, self._push_goal[2] + 0.023])
        cheese = self._body_position("cream_cheese_1")
        lane = max(point[0] + 0.004, cheese[0] + 0.096)
        self._push_waypoint = np.array([lane, point[1] + 0.065, self._push_start[2]])
        self._push_alongside = np.array([lane, self._push_goal[1] + 0.063, self._push_start[2]])
        self._push_max_y = point[1]
        self._push_progress_tick = 0
        self._enter("push_above")

    def _prepare_side_push(self, point):
        # Point the fingers toward the far side to keep the wrist in reach.
        approach = Rotation.from_rotvec([0.0, -0.55, 0.0]).apply(-_UP)
        self._orientation = self._closest_gripper_orientation(approach, [0.0, 1.0, 0.0])
        self._push_side_start = np.array([
            point[0] + self._push_radius + 0.015,
            point[1] + 0.017,
            self._push_goal[2] + 0.017,
        ])
        self._enter("push_side_above")

    def _side_push_has_stalled(self, point):
        if self._phase_steps == 1 or point[0] < self._push_best_x - 0.004:
            self._push_best_x = point[0]
            self._push_side_progress_tick = self._phase_steps
        return (self._phase_steps - self._push_side_progress_tick >= 13
                and abs(point[1] - self._push_goal[1]) <= 0.036)

    def _reseat_plate_pusher(self, point):
        # Back out of a stalled contact and approach the plate's current outer rim.
        self._plate_reseated = True
        self._push_reseat_lift = self._eef() + 0.056 * _UP
        approach = Rotation.from_rotvec([0.0, -0.34, 0.0]).apply(-_UP)
        self._orientation = self._closest_gripper_orientation(approach, [0.0, 1.0, 0.0])
        self._push_reseat_start = np.array([
            point[0] + self._push_radius + 0.020,
            point[1],
            self._push_goal[2] + 0.012,
        ])
        self._enter("push_reseat_lift")
        return self._move(self._push_reseat_lift, self._orientation, _CLOSED)

    def _push_plate(self):
        if self.phase == "push_above":
            return self._advance(self._push_start + 0.120 * _UP, _OPEN, "push_descend")
        if self.phase == "push_descend":
            error = self._eef() - self._push_start
            if error[2] < 0.004 and np.linalg.norm(error[:2]) < 0.009:
                self._enter("push_forward")
            elif self._phase_steps >= 65:
                self._retry("plate entry was blocked")
            return self._move(self._push_start, self._orientation, _OPEN, max_distance=0.023)
        if self.phase == "push_forward":
            point = self._body_position(self.stage.target)
            if self._predicate():
                self._push_finish = self._eef() + 0.085 * _UP
                self._enter("push_retreat")
                return self._move(self._push_finish, self._orientation, _OPEN)
            if point[1] >= self._push_goal[1] + 0.012:
                self._prepare_side_push(point)
                return self._move(self._push_side_start + 0.114 * _UP, self._orientation, _CLOSED)
            if point[1] > self._push_max_y + 0.006:
                self._push_max_y = point[1]
                self._push_progress_tick = self._phase_steps
            if self._phase_steps - self._push_progress_tick >= 29:
                self._retry("lost open-gripper contact with the plate")
            target = self._push_waypoint
            if self._at_pose(target, self._orientation, 0.014):
                self._push_waypoint = self._push_alongside
            return self._move(target, self._orientation, _OPEN, max_distance=0.019)
        if self.phase == "push_side_above":
            return self._advance(self._push_side_start + 0.114 * _UP, _CLOSED, "push_side_descend")
        if self.phase == "push_side_descend":
            return self._advance(self._push_side_start, _CLOSED, "push_side", tolerance=0.010, max_distance=0.024)
        if self.phase == "push_reseat_lift":
            return self._advance(self._push_reseat_lift, _CLOSED, "push_reseat_above", tolerance=0.019)
        if self.phase == "push_reseat_above":
            return self._advance(self._push_reseat_start + 0.062 * _UP, _CLOSED, "push_reseat_descend",
                                 tolerance=0.018)
        if self.phase == "push_reseat_descend":
            return self._advance(self._push_reseat_start, _CLOSED, "push_side", tolerance=0.011, max_distance=0.022)
        if self.phase == "push_side":
            if self._predicate():
                self._push_finish = self._eef() + 0.085 * _UP
                self._enter("push_retreat")
                return self._move(self._push_finish, self._orientation, _CLOSED)
            target = self._body_position(self.stage.target)
            if self._plate_reseated:
                if self._phase_steps >= 68:
                    self._retry("plate did not slide sideways after reestablishing contact")
                    return self._move(self._eef(), self._orientation, _CLOSED)
                target[0] += self._push_radius - 0.045
                target[2] = self._push_reseat_start[2]
                return self._move(target, self._orientation, _CLOSED, max_distance=0.021)
            if self._allow_plate_reseat and self._side_push_has_stalled(target):
                return self._reseat_plate_pusher(target)
            if self._phase_steps >= 90:
                self._retry("plate did not slide sideways into its native goal region")
            target[0] += self._push_radius - 0.037
            target[1] += 0.017
            target[2] = self._push_side_start[2]
            return self._move(target, self._orientation, _CLOSED, max_distance=0.018)
        if self._phase_steps >= 10:
            if self._predicate():
                self._complete_stage()
            else:
                self._retry("plate left the goal during retreat")
        return self._move(self._push_finish, self._orientation, _OPEN)

    def action(self, obs=None):
        """Read current geometry and return an issued command in native LIBERO units."""
        if self.phase == "uninitialized":
            raise RuntimeError("Reset the scripted expert after resetting or restoring the simulator")
        if self._confirm_delayed_carton_release and self._attempt and not self.done:
            # A carton hooked on a pad can drop into the basket during a retry.
            if self.phase != "carton_retreat" and self._carton_is_released():
                self._carton_retreat = self._eef()
                self._orientation = self._eef_orientation().copy()
                self._enter("carton_retreat")
            if self.phase == "carton_retreat":
                self._phase_steps += 1
                return self._confirm_carton_release()
        while self.phase == "start":
            if self._predicate():
                if self._confirm_delayed_carton_release and self._attempt:
                    self._enter("recover")
                    break
                self._complete_stage()
                continue
            prepare = {
                "pick_place": self._prepare_pick,
                "open_drawer": self._prepare_drawer,
                "push_plate": self._prepare_push,
            }
            prepare[self.stage.kind]()
        if self.done:
            command = np.zeros(7, dtype=np.float64)
            command[-1] = _OPEN
            return command
        self._phase_steps += 1
        if self.phase == "cookie_elbow_release":
            return self._cookie_elbow_release()
        if self.phase == "recover":
            if self._phase_steps == 1:
                self._recovery = self._eef() + 0.10 * _UP
                if self.stage.kind == "open_drawer":
                    self._recovery += 0.09 * self._drawer_outward
            if self._phase_steps >= 15:
                self._enter("start")
            return self._move(self._recovery, self._orientation, _OPEN)
        execute = {"pick_place": self._pick_place, "open_drawer": self._open_drawer, "push_plate": self._push_plate}
        return execute[self.stage.kind]()
