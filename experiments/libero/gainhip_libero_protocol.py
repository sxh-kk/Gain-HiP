"""Frozen collection settings and deterministic action and observation variants."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zlib

import numpy as np


TASK_NAMES = (
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "pick_up_the_milk_and_place_it_in_the_basket",
    "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "open_the_middle_drawer_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
)
REPRESENTATIVE_TASKS = (TASK_NAMES[1], TASK_NAMES[4], TASK_NAMES[5])
SPLITS = {"train": tuple(range(20, 50)), "validation": tuple(range(10, 20)), "test": tuple(range(10))}
PILOT_IDS = SPLITS["validation"][:4]
GAINS = (0.70, 0.85, 1.00, 1.15)
HISTORY_STEPS = 16
QUERY_STEPS = 32
CONTROL_HZ = 20
HISTORY_NAMES = ("original", "acceleration_pulse", "pause_resume")
QUERY_NAMES = ("gentle_motion", "early_acceleration", "late_acceleration", "reverse_resume")
PHASES = ("before_contact", "engaged")
OBSERVATION_BUDGETS = (0, 4, 8, 16)
SPEED_PERTURBATION = 0.15


def deterministic_seed(*components):
    return zlib.crc32("/".join(map(str, components)).encode("utf-8"))


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path, data):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        except BaseException:
            temp_path.unlink()
            raise
    temp_path.replace(path)


def npz_write(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    temp_path = Path(name)
    try:
        np.savez_compressed(temp_path, **arrays)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def physics_cases(factors, split):
    cases = []
    for gain_id, gain in enumerate(GAINS):
        for factor_id, factor in enumerate(factors):
            held_out = gain < 1.0 and factor_id >= 2
            if split in ("pilot", "openwam"):
                include = gain_id in (2, 3) and factor_id in (1, 2)
            else:
                include = split == "test" or not held_out
            if include:
                cases.append({"id": 4 * gain_id + factor_id, "gain": gain, "factor": factor, "held_out": held_out})
    return cases


def observation_masks():
    masks = np.zeros((len(OBSERVATION_BUDGETS), HISTORY_STEPS + 1), dtype=bool)
    for row, budget in zip(masks, OBSERVATION_BUDGETS):
        if budget:
            stride = HISTORY_STEPS // budget
            row[stride::stride] = True
    return masks


def action_variants(policy_actions):
    """Keep the planned gripper and rotation commands while changing translational excitation."""
    actions = np.asarray(policy_actions[:QUERY_STEPS], dtype=np.float32)
    if actions.shape != (QUERY_STEPS, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected {QUERY_STEPS} finite 7-D policy commands, got {actions.shape}")
    data = np.clip(actions, -1, 1)
    base = data[:HISTORY_STEPS]
    probe = np.broadcast_to(base, (len(HISTORY_NAMES), *base.shape)).copy()
    probe[1, 1:9, :3] *= (1 + 0.45 * np.sin(np.linspace(0, np.pi, 8)))[:, None]
    probe[2, 3:7, :3] = 0
    probe[2, 7:11, :3] *= 1.25

    query = np.broadcast_to(data, (len(QUERY_NAMES), *data.shape)).copy()
    schedule = np.cos(np.linspace(0, np.pi, QUERY_STEPS, dtype=np.float32))[:, None]
    query[0, :, :3] *= 0.75
    query[1, :, :3] *= 1.10 + 0.35 * schedule
    query[2, :, :3] *= 0.95 - 0.35 * schedule
    query[3, 2:6, :3] *= -0.40
    query[3, 6:12, :3] *= 1.30
    return np.clip(probe, -1, 1), np.clip(query, -1, 1)


def observation_noise(scales, steps, seed):
    return np.random.default_rng(seed).normal(size=(steps + 1, len(scales))).astype(np.float32) * scales


def noise_scales(names):
    values = []
    for name in names:
        if "quat" in name:
            values.append(0.003)
        elif "gripper" in name or name.startswith("finger_"):
            values.append(0.0004)
        elif "velocity" in name or "vel" in name:
            values.append(0.01)
        else:
            values.append(0.0015)
    return np.asarray(values, dtype=np.float32)
