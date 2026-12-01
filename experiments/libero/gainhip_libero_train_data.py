"""Load one feedback history and its matched fixed-start queries from LIBERO v1."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_scene import LiberoScene


@dataclass(frozen=True)
class _Shard:
    path: Path
    task: str
    initial_id: int
    cases: tuple


class LiberoEpisodeDataset:
    """Map-style dataset with model inputs, training targets, and evaluation metadata.

    Each item joins one history to all queries with the same anchor and physics
    case. The initial pose comes from the shared reference observation. History
    and query observations retain their time-zero row. The four history masks
    describe feedback after control steps, so all mask rows exclude time zero.
    """

    task_names = protocol.TASK_NAMES
    observation_names = LiberoScene.observation_names
    observation_budgets = protocol.OBSERVATION_BUDGETS

    def __init__(self, root, split, *, tasks=None, include_state_perturbed=False, allow_partial=False):
        if split not in (*protocol.SPLITS, "openwam"):
            raise ValueError(f"Unknown LIBERO split: {split}")
        if include_state_perturbed and split != "test":
            raise ValueError("State-perturbed histories are available in the Fast-WAM test split")
        self.root = Path(root)
        self.split = split
        self.source = "openwam" if split == "openwam" else "fastwam"
        self.include_state_perturbed = include_state_perturbed
        raw_manifest = (self.root / "manifest.json").read_bytes()
        self.manifest = json.loads(raw_manifest)
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        self._check_manifest()
        available_tasks = (
            self.manifest["representative_tasks"] if split == "openwam" else self.manifest["tasks"]
        )
        requested = set(available_tasks if tasks is None else tasks)
        if not requested or requested.difference(available_tasks):
            raise ValueError(f"Unavailable tasks for LIBERO {split}: {sorted(requested.difference(available_tasks))}")
        self.tasks = tuple(task for task in self.task_names if task in requested)
        self.query_names = protocol.QUERY_NAMES if split == "test" else protocol.QUERY_NAMES[:-1]
        self._onehot = np.eye(len(self.task_names), dtype=np.float32)
        self._shards, self._index = self._make_index(allow_partial)
        self._arrays = {}
        with np.load(self._shards[0].path, allow_pickle=False) as shard:
            self.observation_noise_std = shard["observation_noise_std"].astype(np.float32)
        if (
            self.observation_noise_std.shape != (len(self.observation_names),)
            or not np.isfinite(self.observation_noise_std).all()
            or (self.observation_noise_std <= 0).any()
        ):
            raise ValueError(f"Invalid observation noise in {self._shards[0].path}")

    def _check_manifest(self):
        manifest = self.manifest
        if manifest.get("schema_version") != 1:
            raise ValueError("Expected a LIBERO v1 collection manifest")
        sequence_fields = {
            "anchor_phases": protocol.PHASES,
            "history_names": protocol.HISTORY_NAMES,
            "query_names": protocol.QUERY_NAMES,
            "observation_budgets": protocol.OBSERVATION_BUDGETS,
            "gains": protocol.GAINS,
        }
        for field, expected in sequence_fields.items():
            if tuple(manifest[field]) != expected:
                raise ValueError(f"Unexpected {field} in the LIBERO collection manifest")
        for field, expected in (("history_steps", protocol.HISTORY_STEPS), ("query_steps", protocol.QUERY_STEPS)):
            if manifest[field] != expected:
                raise ValueError(f"Unexpected {field} in the LIBERO collection manifest")
        if set(manifest["tasks"]).difference(self.task_names):
            raise ValueError("The LIBERO collection manifest contains unknown tasks")

    def _make_index(self, allow_partial):
        shards, episodes, missing = [], [], []
        initial_ids = self.manifest["splits"]["test" if self.split == "openwam" else self.split]
        for task in self.tasks:
            factors = self.manifest["factors"][task]
            if len(factors) != 4 or len(set(factors)) != 4 or factors[1] != 1.0:
                raise ValueError(f"Unexpected LIBERO physical factors for {task}: {factors}")
            cases = tuple(protocol.physics_cases(factors, self.split))
            for initial_id in initial_ids:
                shard_path = self.root / self.source / self.split / task / f"init-{initial_id:02d}.npz"
                if not shard_path.is_file():
                    missing.append(shard_path)
                    continue
                shard_id = len(shards)
                shards.append(_Shard(shard_path, task, initial_id, cases))
                for phase in range(len(protocol.PHASES)):
                    for case_axis in range(len(cases)):
                        for history in range(len(protocol.HISTORY_NAMES)):
                            episodes.append((shard_id, phase, case_axis, history, False))
                    if self.include_state_perturbed:
                        for perturb_axis in range(2):
                            episodes.append((shard_id, phase, perturb_axis, 0, True))
        if not shards or (missing and not allow_partial):
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} LIBERO {self.split} shards, first at {missing[0]}")
            raise ValueError(f"No LIBERO {self.split} episodes requested")
        return shards, episodes

    def __len__(self):
        return len(self._index)

    def _read_arrays(self, shard):
        phases, cases = len(protocol.PHASES), len(shard.cases)
        histories, queries = len(protocol.HISTORY_NAMES), len(self.query_names)
        history_steps, query_steps = protocol.HISTORY_STEPS, protocol.QUERY_STEPS
        obs_size, truth_size = len(self.observation_names), len(LiberoScene.truth_names)
        shapes = {
            "reference_obs": (phases, obs_size),
            "history_action": (phases, cases, histories, history_steps, 7),
            "history_observation": (phases, cases, histories, history_steps + 1, obs_size),
            "history_truth": (phases, cases, histories, history_steps + 1, truth_size),
            "history_observation_mask": (len(self.observation_budgets), history_steps + 1),
            "query_action": (phases, cases, queries, query_steps, 7),
            "query_observation": (phases, cases, queries, query_steps + 1, obs_size),
            "query_truth": (phases, cases, queries, query_steps + 1, truth_size),
            "query_success": (phases, cases, queries, query_steps + 1),
        }
        if self.include_state_perturbed:
            shapes.update({
                "state_perturbed_action": (phases, 2, 1, history_steps, 7),
                "state_perturbed_observation": (phases, 2, 1, history_steps + 1, obs_size),
                "state_perturbed_truth": (phases, 2, 1, history_steps + 1, truth_size),
            })
        arrays = {}
        with np.load(shard.path, allow_pickle=False) as archive:
            if archive["manifest_sha256"].item() != self.manifest_sha256:
                raise ValueError(f"Shard belongs to a different LIBERO manifest: {shard.path}")
            self._check_channels(archive, shard.path)
            for identifier, field in (("id", "physics_ids"), ("gain", "physics_gain"),
                                      ("factor", "physics_factor"), ("held_out", "physics_held_out")):
                if not np.array_equal(archive[field], [case[identifier] for case in shard.cases]):
                    raise ValueError(f"Unexpected {field} in LIBERO shard {shard.path}")
            for name, shape in shapes.items():
                values = archive[name]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {name} in LIBERO shard {shard.path}, expected shape {shape}")
                if name.endswith("_truth"):
                    arrays[name] = values[..., :obs_size].astype(np.float32)
                elif name in ("history_observation_mask", "query_success"):
                    if values.dtype != np.bool_:
                        raise ValueError(f"Expected Boolean {name} in LIBERO shard {shard.path}")
                    arrays[name] = values
                else:
                    arrays[name] = values.astype(np.float32, copy=False)
            if not np.array_equal(arrays["history_observation_mask"], protocol.observation_masks()):
                raise ValueError(f"Unexpected observation masks in LIBERO shard {shard.path}")
            if self.include_state_perturbed:
                arrays["state_perturbed_case_axes"] = self._perturbed_case_axes(archive, shard)
        return arrays

    def _check_channels(self, archive, path):
        if (
            tuple(archive["observation_names"].tolist()) != self.observation_names
            or tuple(archive["truth_names"].tolist()) != LiberoScene.truth_names
            or not np.array_equal(archive["observation_noise_std"], self.observation_noise_std)
        ):
            raise ValueError(f"Inconsistent observation or truth channels in LIBERO shard {path}")

    @staticmethod
    def _perturbed_case_axes(archive, shard):
        case_axes = {case["id"]: axis for axis, case in enumerate(shard.cases)}
        nominal = next(case["id"] for case in shard.cases if case["gain"] == case["factor"] == 1.0)
        held_out = next(case["id"] for case in shard.cases if case["held_out"])
        ids = archive["state_perturbed_physics_ids"].tolist()
        if len(ids) != 2 or set(ids) != {nominal, held_out}:
            raise ValueError(f"Unexpected state-perturbed physics IDs in LIBERO shard {shard.path}")
        return tuple(case_axes[case_id] for case_id in ids)

    def __getitem__(self, index):
        shard_id, phase, case_axis, history, perturbed = self._index[index]
        shard = self._shards[shard_id]
        if shard_id not in self._arrays:
            self._arrays[shard_id] = self._read_arrays(shard)
        arrays = self._arrays[shard_id]
        history_selector = (phase, case_axis, history)
        history_prefix = "history"
        if perturbed:
            history_prefix = "state_perturbed"
            case_axis = arrays["state_perturbed_case_axes"][case_axis]
        query_selector = (phase, case_axis)
        case = shard.cases[case_axis]
        task_id = self.task_names.index(shard.task)
        return {
            "inputs": {
                "initial_obs": arrays["reference_obs"][phase].copy(),
                "history_actions": arrays[f"{history_prefix}_action"][history_selector].copy(),
                "history_observations": arrays[f"{history_prefix}_observation"][history_selector].copy(),
                "history_masks": arrays["history_observation_mask"].copy(),
                "query_actions": arrays["query_action"][query_selector].copy(),
                "task_onehot": self._onehot[task_id].copy(),
            },
            "targets": {
                "history_truth": arrays[f"{history_prefix}_truth"][history_selector].copy(),
                "query_truth": arrays["query_truth"][query_selector].copy(),
                "query_observations": arrays["query_observation"][query_selector].copy(),
                "query_success": arrays["query_success"][query_selector].copy(),
            },
            "meta": {
                "task": shard.task,
                "task_id": task_id,
                "initial_id": shard.initial_id,
                "anchor_id": phase,
                "phase": protocol.PHASES[phase],
                "physics_id": case["id"],
                "history_id": history,
                "history_variant": protocol.HISTORY_NAMES[history],
                "state_perturbed": perturbed,
                "gain": case["gain"],
                "factor": case["factor"],
                "held_out": case["held_out"],
                "policy_source": self.source,
                "split": self.split,
            },
        }


def collate_episodes(episodes):
    """Stack episodes from a split into model tensors with separate metadata."""
    from torch.utils.data import default_collate

    return default_collate(episodes)
