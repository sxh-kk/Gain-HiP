"""Collect successful LIBERO demonstrations and matched command/response branches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_collection_config import (
    COLLECTION_TASKS,
    build_manifest,
    initial_seed,
    load_manifest,
    write_manifest,
)
from experiments.libero.gainhip_libero_scene import LiberoScene


CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
PAIR_PHASES = ("precontact", "contact")
PAIR_VARIANTS = ("probe_original", "probe_pulse", "query_gentle", "query_reverse")
WARMUP_STEPS = 5
RECORD_SCHEMA = 1


class CollectionScene(LiberoScene):
    def set_video_capture(self, enabled):
        for key in CAMERA_KEYS:
            camera = self.env._observables.get(key)
            if camera is not None and camera.is_enabled() != enabled:
                camera.set_enabled(enabled)

    def _advance_control(self, action):
        # _read_frame forces an end-of-step image. Skip the camera sampling inside
        # robosuite.step so collection renders each stored camera frame only once.
        cameras = [self.env._observables[key] for key in CAMERA_KEYS
                   if key in self.env._observables and self.env._observables[key].is_enabled()]
        for camera in cameras:
            camera.set_enabled(False)
        try:
            super()._advance_control(action)
        finally:
            for camera in cameras:
                camera.set_enabled(True)

    def reset(self, seed):
        """Sample a new BDDL initial state before applying episode-level physics."""
        from robosuite.utils.errors import RandomizationError

        self._set_factor(1.0)
        self._gain = 1.0
        self._speed_delta = 0.0
        self._applied_action.fill(0.0)
        prior_rng = np.random.get_state()
        try:
            self._wrapper.seed(seed)
            for attempt in range(5):
                try:
                    self.env.reset()
                    break
                except RandomizationError:
                    if attempt == 4:
                        raise
        finally:
            np.random.set_state(prior_rng)
        self.env.robots[0].gripper.current_action.fill(0.0)
        return self._read_frame()


@dataclass
class Trace:
    video: bool
    observations: list = field(default_factory=list)
    truth: list = field(default_factory=list)
    proprio: list = field(default_factory=list)
    engaged: list = field(default_factory=list)
    success: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    applied: list = field(default_factory=list)
    supervised: list = field(default_factory=list)
    phases: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    failure: str | None = None
    applied_physics: dict | None = None
    expert_control_budget: int | None = None

    def observe(self, scene, obs):
        self.observations.append(scene.observe(obs))
        self.truth.append(scene.truth())
        self.proprio.append(np.concatenate([obs[key] for key in PROPRIO_KEYS]))
        self.engaged.append(scene.phase(obs) == "engaged")
        self.success.append(scene.success)
        if self.video:
            self.frames.append(np.concatenate([obs[key] for key in CAMERA_KEYS], axis=1))

    def step(self, scene, command, *, supervise=False, phase="fixed"):
        action = np.clip(np.asarray(command, dtype=np.float32), scene.action_low, scene.action_high).astype(np.float32)
        obs, _ = scene.step(action)
        self.actions.append(action)
        self.applied.append(scene.applied_action.astype(np.float32))
        self.supervised.append(supervise)
        self.phases.append(phase)
        self.observe(scene, obs)
        return obs

    def arrays(self, step_seconds):
        return {
            "issued_action": np.asarray(self.actions, dtype=np.float32).reshape(-1, 7),
            "applied_action": np.asarray(self.applied, dtype=np.float32).reshape(-1, 7),
            "action_is_expert": np.asarray(self.supervised, dtype=bool),
            "action_phase": np.asarray(self.phases, dtype=str),
            "observation_time_s": np.arange(len(self.observations)) * step_seconds,
            "proprio": np.asarray(self.proprio, dtype=np.float32),
            "sim_observation": np.asarray(self.observations, dtype=np.float32),
            "sim_truth": np.asarray(self.truth, dtype=np.float32),
            "engaged": np.asarray(self.engaged, dtype=bool),
            "native_success": np.asarray(self.success, dtype=bool),
        }


def save_trace(path, trace, scene, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".record-", dir=path.parent) as temporary:
        staging = Path(temporary) / "record"
        staging.mkdir()
        protocol.npz_write(staging / "steps.npz", **trace.arrays(scene.step_seconds))
        if trace.video:
            from imageio_ffmpeg import write_frames

            height, width = trace.frames[0].shape[:2]
            writer = write_frames(
                str(staging / "rgb.mp4"), (width, height), fps=round(1 / scene.step_seconds),
                codec="libx264", quality=None, macro_block_size=1,
                output_params=["-crf", "20", "-threads", "1"],
            )
            writer.send(None)
            try:
                for frame in trace.frames:
                    writer.send(np.ascontiguousarray(frame))
            finally:
                writer.close()
        protocol.json_write(staging / "record.json", {
            **metadata,
            "record_schema": RECORD_SCHEMA,
            "applied_physics": trace.applied_physics,
            "steps": len(trace.actions),
            "observations": len(trace.observations),
            "control_hz": round(1 / scene.step_seconds),
            "expert_control_budget": trace.expert_control_budget,
            "native_success": bool(trace.success[-1]),
            "sim_observation_names": list(scene.observation_names),
            "sim_truth_names": list(scene.truth_names),
            "proprio_keys": list(PROPRIO_KEYS),
            "camera_order_left_to_right": list(CAMERA_KEYS) if trace.video else [],
        })
        staging.rename(path)


def expert_rollout(scene, spec, initial_snapshot, case, *, video, prefix=None, anchors=False):
    from experiments.libero.gainhip_libero_expert import ScriptedLiberoExpert

    scene.set_video_capture(video)
    obs = scene.restore(initial_snapshot, gain=case["gain"], factor=case["factor"])
    record = Trace(video, applied_physics=scene.factor_details(), expert_control_budget=spec.max_steps - WARMUP_STEPS)
    record.observe(scene, obs)
    if anchors:
        record.snapshots.append(scene.state())
    warmup = np.zeros(7, dtype=np.float32)
    warmup[-1] = -1.0
    recovery = prefix is not None
    prefix = np.repeat(warmup[None], WARMUP_STEPS, axis=0) if prefix is None else prefix
    for action in prefix:
        obs = record.step(scene, action, phase="prefix")
        if anchors:
            record.snapshots.append(scene.state())
    if scene.success:
        record.failure = "prefix_completed_task_without_expert_labels"
        return record
    teacher = ScriptedLiberoExpert(scene, spec)
    teacher.reset(obs, recovery=recovery)
    # The recovery prefix is observed interaction. Give the teacher the same
    # control budget after takeover as it has after the regular warm-up.
    for _ in range(record.expert_control_budget):
        if teacher.done:
            break
        action = teacher.action(obs)
        obs = record.step(scene, action, supervise=True, phase=str(teacher.phase))
        if anchors:
            record.snapshots.append(scene.state())
    if not scene.success or not teacher.done or teacher.failure_reason is not None:
        record.failure = teacher.failure_reason or f"time_limit:{teacher.phase}"
    return record


def action_plan(nominal, attempt=0):
    """Generate all probe/query commands once, before seeing shifted responses."""
    contacts = np.flatnonzero(nominal.engaged[WARMUP_STEPS:]) + WARMUP_STEPS
    contacts = contacts[contacts < len(nominal.actions)]
    if not len(contacts):
        return [], None
    contact = int(contacts[0])
    preceding = np.flatnonzero(~np.asarray(nominal.engaged[:contact], dtype=bool))
    if not len(preceding):
        return [], None
    warm = int(preceding[np.argmin(np.abs(preceding - (contact - 4)))])
    commands = np.asarray(nominal.actions, dtype=np.float32)
    hold = np.zeros((protocol.QUERY_STEPS, 7), dtype=np.float32)
    hold[:, -1] = commands[-1, -1]
    padded = np.concatenate((commands, hold))
    plans = []
    for name, step in (("precontact", warm), ("contact", contact)):
        native = padded[step:step + protocol.QUERY_STEPS]
        probes, queries = protocol.action_variants(native)
        plans.append((name, nominal.snapshots[step], {
            "probe_original": probes[0], "probe_pulse": probes[1],
            "query_gentle": queries[0], "query_reverse": queries[-1],
        }))
    recovery = commands[:min(contact + 2, len(commands))].copy()
    axis, offset = ((0, 0.4), (0, -0.3), (1, 0.3), (1, -0.3))[attempt % 4]
    recovery[-min(4, len(recovery)):, axis] += offset
    return plans, recovery.clip(-1.0, 1.0)


def pair_rollout(scene, starting_snapshot, commands, case, video):
    scene.set_video_capture(video)
    obs = scene.restore(starting_snapshot, gain=case["gain"], factor=case["factor"])
    trace = Trace(video, applied_physics=scene.factor_details())
    trace.observe(scene, obs)
    for command in commands:
        trace.step(scene, command)
    return trace


def collect_task(root, task, settings, render_device):
    base = root / "records" / task["suite"] / task["name"]
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect_task_locked(base, task, settings, render_device)


def collect_task_locked(base, task, settings, render_device):
    name = task["name"]
    spec = COLLECTION_TASKS[name]
    source_root = Path(__file__).parent
    source_files = (Path(__file__).name, "gainhip_libero_expert.py", "gainhip_libero_scene.py")
    source_digests = {filename: protocol.file_digest(source_root / filename) for filename in source_files}
    scene = CollectionScene(name, render=settings["expert_video"] or settings["pair_video"], task_spec=spec,
                            camera_size=settings["camera_size"], render_device=render_device,
                            official_initial_states=False)
    cases = task["physics_cases"]
    nominal_case = next(c for c in cases if c["gain"] == c["factor"] == 1.0)
    required = {"regular": settings["regular_per_config"], "recovery": settings["recovery_per_config"]}
    counts = {(case["id"], kind): len(list(base.glob(f"*/{case['id']}/{kind}/record.json")))
              for case in cases for kind in required}
    matched = len(list(base.glob("*/pair-complete.json")))
    try:
        for attempt in range(settings["max_families"]):
            missing_expert = any(counts[c["id"], kind] < limit for c in cases for kind, limit in required.items())
            if not missing_expert and matched >= settings["paired_families"]:
                break
            seed = initial_seed(settings["root_seed"], settings["split"], name, attempt)
            family = base / f"{attempt:05d}-{seed}"
            attempts_path = family / "attempts.json"
            if attempts_path.is_file():
                continue
            family.mkdir(parents=True, exist_ok=True)
            scene.reset(seed)
            snapshot = scene.state()
            nominal = expert_rollout(scene, spec, snapshot, nominal_case, video=settings["expert_video"], anchors=True)
            plans, recovery = action_plan(nominal, attempt)
            anchor_path = family / "anchors.npz"
            if anchor_path.is_file():
                with np.load(anchor_path, allow_pickle=False) as archived:
                    snapshot = archived["reset_snapshot"]
                    plans = [(phase, archived[phase], {label: archived[f"{phase}_{label}"] for label in PAIR_VARIANTS})
                             for phase in PAIR_PHASES]
                    recovery = archived["recovery_commands"]
            metadata = {"suite": spec.suite, "task": name, "instruction": scene.task_instruction,
                        "family": family.name, "seed": seed, "split": settings["split"],
                        "manifest_sha256": settings["manifest_sha256"], "producer_sha256": source_digests}
            attempts = []
            collect_pairs = bool(plans) and matched < settings["paired_families"] and not (family / "pair-complete.json").is_file()
            if collect_pairs:
                if not anchor_path.is_file():
                    variants = {f"{phase}_{label}": commands for phase, _, variants in plans
                                for label, commands in variants.items()}
                    protocol.npz_write(anchor_path, reset_snapshot=snapshot, recovery_commands=recovery, **variants,
                                       **{phase: anchor for phase, anchor, _ in plans})
                anchor_hash = protocol.file_digest(anchor_path)
            for case in cases:
                for kind, limit in required.items():
                    destination = family / case["id"] / kind
                    if counts[case["id"], kind] >= limit or destination.is_dir() or (kind == "recovery" and recovery is None):
                        continue
                    if case == nominal_case and kind == "regular":
                        trace = nominal
                    else:
                        trace = expert_rollout(scene, spec, snapshot, case, video=settings["expert_video"],
                                               prefix=recovery if kind == "recovery" else None)
                    attempts.append({"case": case["id"], "source": kind, "failure": trace.failure,
                                     "steps": len(trace.actions), "native_success": bool(trace.success[-1])})
                    if trace.failure is None:
                        save_trace(destination, trace, scene, {**metadata, "source": kind, "physics": case})
                        counts[case["id"], kind] += 1
                if collect_pairs:
                    for anchor_name, anchor, variants in plans:
                        for label, commands in variants.items():
                            destination = family / case["id"] / anchor_name / label
                            if destination.is_dir():
                                continue
                            trace = pair_rollout(scene, anchor, commands, case, settings["pair_video"])
                            save_trace(destination, trace, scene, {**metadata, "source": label, "anchor": anchor_name,
                                                                  "physics": case, "anchor_sha256": anchor_hash})
            if collect_pairs:
                protocol.json_write(family / "pair-complete.json", {"cases": [c["id"] for c in cases],
                                                                  "anchor_sha256": anchor_hash,
                                                                  "manifest_sha256": settings["manifest_sha256"]})
                matched += 1
            protocol.json_write(attempts_path, {**metadata, "attempts": attempts,
                                                "nominal_failure": nominal.failure, "paired": collect_pairs})
            if attempt < 3 or (attempt + 1) % 5 == 0:
                print(f"{name}: family {attempt + 1}, expert {sum(counts.values())}, paired {matched}", flush=True)
    finally:
        scene.close()
    return name


def _verify_encoded_rgb(video, *, expected_size, control_hz, expected_frames):
    import re
    import subprocess

    from imageio_ffmpeg import get_ffmpeg_exe

    # Decode to FFmpeg's null sink. Input metadata and the decoded count come from the same pass.
    result = subprocess.run(
        [get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-nostats", "-progress", "pipe:1", "-xerror",
         "-i", str(video), "-map", "0:v:0", "-vf", "null", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace",
    )
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        detail = f" ({reason[-1]})" if reason else ""
        raise ValueError(f"Could not decode RGB video {video}{detail}")
    header = result.stderr.partition("Stream mapping:")[0]
    stream = re.search(r"^\s*Stream #0:\d+[^\n]*: Video: (.+)$", header, re.MULTILINE)
    size = re.search(r",\s*(\d+)x(\d+)(?=\s|,|$)", stream[1]) if stream else None
    fps = re.search(r",\s*(\d+(?:\.\d+)?) fps\b", stream[1]) if stream else None
    if size is None or fps is None:
        raise ValueError(f"Missing encoded RGB dimensions or frame rate in {video}")
    encoded_size = (int(size[1]), int(size[2]))
    if encoded_size != expected_size:
        raise ValueError(f"Encoded RGB dimensions in {video} are {encoded_size}, expected {expected_size}")
    encoded_fps = float(fps[1])
    if encoded_fps != control_hz:
        raise ValueError(f"Encoded RGB frame rate in {video} is {encoded_fps:g} Hz, expected {control_hz} Hz")
    progress = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    frames = progress.get("frame", "")
    if progress.get("progress") != "end" or not frames.isdigit():
        raise ValueError(f"Missing decoded RGB frame count for {video}")
    if int(frames) != expected_frames:
        raise ValueError(f"Decoded RGB frame count in {video} is {frames}, expected {expected_frames}")


def checked_record(path, case, settings, decode_video, *, anchor_hash=None,
                   archived_commands=None, recovery_commands=None):
    with (path / "record.json").open(encoding="utf-8") as stream:
        details = json.load(stream)
    anchor = path.parent.name if path.name in PAIR_VARIANTS else None
    family = path.parents[2 if anchor else 1]
    task = family.parent.name
    attempt = int(family.name.partition("-")[0])
    seed = initial_seed(settings["root_seed"], settings["split"], task, attempt)
    expected_metadata = {
        "record_schema": RECORD_SCHEMA,
        "physics": case,
        "source": path.name,
        "manifest_sha256": settings["manifest_sha256"],
        "anchor_sha256": anchor_hash,
        "anchor": anchor,
        "suite": family.parent.parent.name,
        "task": task,
        "family": f"{attempt:05d}-{seed}",
        "seed": seed,
        "split": settings["split"],
    }
    if (family.name != expected_metadata["family"]
            or any(details.get(key) != value for key, value in expected_metadata.items())):
        raise ValueError(f"Configuration or seed metadata mismatch in {path}")
    physics = details["applied_physics"]
    if (physics["gain"], physics["factor"]) != (case["gain"], case["factor"]):
        raise ValueError(f"Incorrect applied physics in {path}")
    nominal_fields = {
        "mass": ("mass_kg", "inertia_kg_m2"),
        "damping": ("damping_n_s_m",),
        "friction": ("tangential_friction",),
    }
    for key in nominal_fields[physics["kind"]]:
        applied_key = "configured_tangential_friction" if key == "tangential_friction" else key
        if not np.allclose(physics[applied_key], case["factor"] * np.asarray(physics[f"nominal_{key}"])):
            raise ValueError(f"Incorrect simulator coefficient {key} in {path}")
    with np.load(path / "steps.npz", allow_pickle=False) as archive:
        issued, applied = archive["issued_action"], archive["applied_action"]
        steps = details["steps"]
        if (steps < 1 or details["control_hz"] != protocol.CONTROL_HZ or details["observations"] != steps + 1
                or issued.shape != (steps, 7) or applied.shape != issued.shape or not np.isfinite(issued).all()):
            raise ValueError(f"Invalid commands in {path}")
        if archived_commands is not None and not np.array_equal(issued, archived_commands):
            raise ValueError(f"Issued commands differ from the archived anchor commands in {path}")
        expected = issued.copy()
        expected[:, :3] = np.clip(expected[:, :3] * case["gain"], -1, 1)
        if not np.allclose(expected, applied, atol=1e-6, rtol=0):
            raise ValueError(f"Invalid applied gain in {path}")
        for key in ("proprio", "sim_observation", "sim_truth", "observation_time_s", "native_success", "engaged"):
            if len(archive[key]) != steps + 1 or not np.isfinite(archive[key]).all():
                raise ValueError(f"Observation and action lengths disagree for {key} in {path}")
        if not np.allclose(archive["observation_time_s"], np.arange(steps + 1) / protocol.CONTROL_HZ, rtol=0, atol=1e-8):
            raise ValueError(f"Observation timestamps do not match the control clock in {path}")
        success = archive["native_success"]
        if (success.shape != (steps + 1,) or success.dtype != np.dtype(bool)
                or details["native_success"] != bool(success[-1])):
            raise ValueError(f"Native success metadata differs from the recorded predicate in {path}")
        expert = details["source"] in {"regular", "recovery"}
        supervised = archive["action_is_expert"]
        phases = archive["action_phase"]
        if (supervised.shape != (steps,) or supervised.dtype != np.dtype(bool) or phases.shape != (steps,)
                or bool(supervised.any()) != expert
                or (expert and not success[-1])):
            raise ValueError(f"Invalid action supervision or terminal success in {path}")
        if expert:
            prefix_steps = int(np.argmax(supervised))
            if (prefix_steps == 0 or not supervised[prefix_steps:].all()
                    or not np.all(phases[:prefix_steps] == "prefix")
                    or np.isin(phases[prefix_steps:], ("prefix", "fixed")).any()):
                raise ValueError(f"Expert actions do not follow an unsupervised prefix in {path}")
            if recovery_commands is not None and not np.array_equal(issued[:prefix_steps], recovery_commands):
                raise ValueError(f"Recovery prefix differs from the archived commands in {path}")
        elif not np.all(phases == "fixed"):
            raise ValueError(f"Matched replay contains a non-fixed action phase in {path}")
        effect = archive["sim_observation"]
        initial_proprio = archive["proprio"][0]
    video_required = settings["expert_video" if expert else "pair_video"]
    expected_cameras = list(CAMERA_KEYS) if video_required else []
    if details.get("camera_order_left_to_right") != expected_cameras:
        raise ValueError(f"Unexpected RGB camera order in {path}")
    if video_required:
        video = path / "rgb.mp4"
        if not video.is_file() or not video.stat().st_size:
            raise ValueError(f"Missing RGB data: {video}")
        if decode_video:
            camera_size = settings["camera_size"]
            _verify_encoded_rgb(
                video,
                expected_size=(2 * camera_size, camera_size),
                control_hz=details["control_hz"],
                expected_frames=steps + 1,
            )
    return effect, initial_proprio


def verify_task(root, task, settings, decode_video):
    base = root / "records" / task["suite"] / task["name"]
    cases = task["physics_cases"]
    pairs = sorted(base.glob("*/pair-complete.json"))
    recovery_prefixes = {}
    response_delta = {case["id"]: 0.0 for case in cases[1:]}
    for pair in pairs:
        pair_record = json.loads(pair.read_text(encoding="utf-8"))
        anchor_path = pair.parent / "anchors.npz"
        anchor_hash = protocol.file_digest(anchor_path)
        if (pair_record["manifest_sha256"] != settings["manifest_sha256"] or pair_record["anchor_sha256"] != anchor_hash
                or pair_record["cases"] != [case["id"] for case in cases]):
            raise ValueError(f"Invalid matched family manifest in {pair.parent}")
        with np.load(anchor_path, allow_pickle=False) as archived:
            recovery_prefixes[pair.parent] = archived["recovery_commands"]
            for anchor in PAIR_PHASES:
                initial_obs, initial_proprio = None, None
                for variant in PAIR_VARIANTS:
                    commands = archived[f"{anchor}_{variant}"]
                    expected_steps = protocol.HISTORY_STEPS if variant.startswith("probe_") else protocol.QUERY_STEPS
                    if commands.shape != (expected_steps, 7):
                        raise ValueError(f"Invalid command horizon for {anchor}_{variant} in {anchor_path}")
                    nominal_case = cases[0]
                    nominal, proprio = checked_record(
                        pair.parent / nominal_case["id"] / anchor / variant, nominal_case, settings, decode_video,
                        anchor_hash=anchor_hash, archived_commands=commands,
                    )
                    if initial_obs is None:
                        initial_obs, initial_proprio = nominal[0], proprio
                    for case in cases:
                        path = pair.parent / case["id"] / anchor / variant
                        if case == nominal_case:
                            response, start_proprio = nominal, proprio
                        else:
                            response, start_proprio = checked_record(
                                path, case, settings, decode_video,
                                anchor_hash=anchor_hash, archived_commands=commands,
                            )
                        if (not np.allclose(response[0], initial_obs, rtol=0, atol=1e-6)
                                or not np.allclose(start_proprio, initial_proprio, rtol=0, atol=1e-6)):
                            raise ValueError(f"Matching did not restore a common state and proprioception in {path}")
                        if case != nominal_case:
                            displacement = (response - response[0]) - (nominal - nominal[0])
                            delta = float(np.max(np.abs(displacement)))
                            response_delta[case["id"]] = max(response_delta[case["id"]], delta)
    counts = {}
    for case in cases:
        counts[case["id"]] = {}
        for kind in ("regular", "recovery"):
            records = sorted(base.glob(f"*/{case['id']}/{kind}/record.json"))
            for record in records:
                prefix = recovery_prefixes.get(record.parents[2]) if kind == "recovery" else None
                checked_record(record.parent, case, settings, decode_video, recovery_commands=prefix)
            counts[case["id"]][kind] = len(records)
    max_response_delta = max(response_delta.values(), default=0.0)
    shift_response = {kind: max((response_delta[c["id"]] for c in cases[1:] if c["kind"] == kind), default=0.0)
                      for kind in ("gain", "factor", "joint")}
    complete = (len(pairs) >= settings["paired_families"]
                and (not pairs or all(delta > 1e-5 for delta in shift_response.values()))
                and all(counts[c["id"]][kind] >= settings[f"{kind}_per_config"]
                        for c in cases for kind in ("regular", "recovery")))
    return {"counts": counts, "paired_families": len(pairs), "max_matched_response_delta_m": max_response_delta,
            "max_response_delta_by_case_m": response_delta, "max_response_delta_by_shift_m": shift_response,
            "complete": complete}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=tuple(COLLECTION_TASKS))
    parser.add_argument("--regular-per-config", type=int, default=40)
    parser.add_argument("--recovery-per-config", type=int, default=10)
    parser.add_argument("--paired-families", type=int, default=20)
    parser.add_argument("--max-families", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel task collectors or verifiers")
    parser.add_argument("--camera-size", type=int, default=224)
    parser.add_argument("--render-device", type=int, default=-1)
    parser.add_argument("--render-devices", type=int, nargs="+", help="Distribute task workers across these EGL devices")
    parser.add_argument("--root-seed", type=int, default=20261207)
    parser.add_argument("--split", default="train", choices=("train", "pilot"))
    parser.add_argument("--no-video", action="store_true", help="Numerical smoke runs only")
    parser.add_argument("--pair-video", action="store_true", help="Also record RGB for every paired branch")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Freeze the manifest without starting simulation")
    parser.add_argument("--decode-video", action="store_true", help="Verify every saved video frame count")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be a positive integer")
    root = args.output.absolute()
    manifest_path, settings_path = root / "manifest.json", root / "collection.json"
    if args.verify_only:
        manifest = load_manifest(manifest_path)
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if (any(settings[key] != manifest[key] for key in ("manifest_sha256", "root_seed", "split"))
                or settings["regular_per_config"] + settings["recovery_per_config"] != manifest["episodes_per_config"]):
            raise ValueError(f"Collection settings disagree with the manifest under {root}")
    else:
        if (min(args.regular_per_config, args.recovery_per_config, args.paired_families) < 0
                or args.max_families < 1 or args.camera_size < 2 or args.camera_size % 2
                or not args.regular_per_config + args.recovery_per_config):
            parser.error("Positive collection size, attempt limit and even camera dimensions are required")
        existing_tasks = ([task["name"] for task in load_manifest(manifest_path)["tasks"]]
                          if manifest_path.is_file() else args.tasks)
        manifest = build_manifest(episodes_per_config=args.regular_per_config + args.recovery_per_config,
                                  root_seed=args.root_seed, task_names=existing_tasks, split=args.split)
        settings = {"manifest_sha256": manifest["manifest_sha256"], "root_seed": args.root_seed,
                    "split": args.split, "regular_per_config": args.regular_per_config,
                    "recovery_per_config": args.recovery_per_config, "paired_families": args.paired_families,
                    "camera_size": args.camera_size, "expert_video": not args.no_video,
                    "pair_video": args.pair_video and not args.no_video, "max_families": args.max_families}
        root.mkdir(parents=True, exist_ok=True)
        if settings_path.is_file():
            previous = json.loads(settings_path.read_text(encoding="utf-8"))
            settings["max_families"] = max(previous["max_families"], args.max_families)
            if {**previous, "max_families": settings["max_families"]} != settings:
                raise ValueError(f"Collection settings are already frozen under {root}")
        write_manifest(manifest_path, manifest)
        protocol.json_write(settings_path, settings)
        if args.plan_only:
            print(f"Frozen collection plan: {manifest_path}", flush=True)
            return 0
    tasks = [task for task in manifest["tasks"] if args.tasks is None or task["name"] in args.tasks]
    if not tasks:
        raise ValueError("No requested tasks are in the manifest")
    if not args.verify_only:
        devices = args.render_devices or [args.render_device]
        scheduled = [(task, devices[index % len(devices)]) for index, task in enumerate(tasks)]
        if args.workers == 1:
            for task, device in scheduled:
                collect_task(root, task, settings, device)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
                jobs = [executor.submit(collect_task, root, task, settings, device) for task, device in scheduled]
                for job in jobs:
                    job.result()
    verification_workers = min(args.workers, len(tasks))
    if verification_workers == 1:
        results = {task["name"]: verify_task(root, task, settings, args.decode_video) for task in tasks}
    else:
        with ProcessPoolExecutor(max_workers=verification_workers, mp_context=mp.get_context("spawn")) as executor:
            jobs = {task["name"]: executor.submit(verify_task, root, task, settings, args.decode_video) for task in tasks}
            results = {task_name: job.result() for task_name, job in jobs.items()}
    report = {"manifest_sha256": settings["manifest_sha256"], "decode_video": args.decode_video, "tasks": results,
              "complete": len(tasks) == len(manifest["tasks"]) and all(r["complete"] for r in results.values())}
    if len(tasks) == len(manifest["tasks"]):
        report_name = "verification.json"
    elif len(tasks) == 1:
        report_name = f"verification-{tasks[0]['name']}.json"
    else:
        selection = protocol.deterministic_seed(*sorted(results))
        report_name = f"verification-subset-{selection:08x}.json"
    report_path = root / report_name
    protocol.json_write(report_path, report)
    print(f"Verified {sum(r['complete'] for r in results.values())}/{len(results)} requested tasks. {report_path}", flush=True)
    return 0 if all(r["complete"] for r in results.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
