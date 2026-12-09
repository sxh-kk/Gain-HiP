"""Read the LIBERO-16 episode and matched-query streams for joint training."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero.gainhip_libero_collect import PAIR_PHASES, PAIR_VARIANTS, RECORD_SCHEMA
from experiments.libero.gainhip_libero_collection_config import initial_seed, load_manifest


# Keep the phase recorded with each issued command, including phase changes
# made by the teacher during that command. Padding is outside the vocabulary.
ACTION_PHASES = (
    "prefix", "start", "recover", "done", "failed",
    "drawer_approach", "drawer_preshape", "drawer_handle", "drawer_grasp",
    "drawer_pull", "drawer_release", "drawer_retreat",
    "pick_above", "pick_descend", "pick_grasp", "pick_lift", "pick_transfer",
    "place_descend", "place_release", "place_retreat", "carton_retreat", "cookie_elbow_release",
    "push_above", "push_descend", "push_forward", "push_retreat", "push_side_above",
    "push_side_descend", "push_side", "push_reseat_lift", "push_reseat_above", "push_reseat_descend",
)
ACTION_PHASE_PADDING = -1
_ACTION_PHASE_INDEX = {phase: index for index, phase in enumerate(ACTION_PHASES)}

_SPLITS = ("train", "validation", "test")
_EXPERT_SOURCES = ("regular", "recovery")
_PROBES = tuple(variant for variant in PAIR_VARIANTS if variant.startswith("probe_"))
_QUERIES = tuple(variant for variant in PAIR_VARIANTS if variant.startswith("query_"))
_ACTION_SIZE = 7
_OBSERVATION_SIZE = 9


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require_metadata(details, expected, path):
    if not isinstance(details, dict):
        raise ValueError(f"Expected a metadata object in {path}")
    for key, value in expected.items():
        if details.get(key) != value:
            raise ValueError(f"Invalid {key} in {path}: expected {value!r}, found {details.get(key)!r}")


@dataclass(frozen=True)
class _Clip:
    path: Path
    steps: int
    archived_commands: np.ndarray | None

    def read(self, *, include_action_phase=False):
        with np.load(self.path, allow_pickle=False) as archive:
            actions = archive["issued_action"]
            observations = archive["sim_observation"]
            phases = archive["action_phase"] if include_action_phase else None
        if (actions.shape != (self.steps, _ACTION_SIZE)
                or observations.shape != (self.steps + 1, _OBSERVATION_SIZE)
                or actions.dtype.kind != "f" or observations.dtype.kind != "f"):
            raise ValueError(f"Invalid T/T+1 action and observation arrays in {self.path}")
        if self.archived_commands is not None and not np.array_equal(actions, self.archived_commands):
            raise ValueError(f"Issued commands do not match the archived branch in {self.path}")
        actions = actions.astype(np.float32, copy=False)
        observations = observations.astype(np.float32, copy=False)
        if not np.isfinite(actions).all() or not np.isfinite(observations).all():
            raise ValueError(f"Nonfinite actions or observations in {self.path}")
        if phases is None:
            return actions, observations
        if phases.shape != (self.steps,) or phases.dtype.kind != "U":
            raise ValueError(f"Invalid action phase array in {self.path}")
        try:
            codes = np.fromiter((_ACTION_PHASE_INDEX[phase] for phase in phases),
                                dtype=np.int64, count=self.steps)
        except KeyError as error:
            raise ValueError(f"Unknown action phase {error.args[0]!r} in {self.path}") from error
        return actions, observations, codes


def _clip(path, identity, case, *, anchor=None, anchor_hash=None, commands=None):
    record_path = path / "record.json"
    record = _read_json(record_path)
    _require_metadata(record, {
        **identity,
        "record_schema": RECORD_SCHEMA,
        "source": path.name,
        "physics": case,
        "control_hz": protocol.CONTROL_HZ,
        "anchor": anchor,
        "anchor_sha256": anchor_hash,
    }, record_path)
    if type(record.get("seed")) is not int:
        raise ValueError(f"Seed must be an integer in {record_path}")
    steps = record.get("steps")
    if type(steps) is not int or steps < 1 or record.get("observations") != steps + 1:
        raise ValueError(f"Invalid T/T+1 metadata in {record_path}")
    if commands is not None and steps != len(commands):
        raise ValueError(f"Branch horizon differs from the anchor archive in {record_path}")
    if commands is None and record.get("native_success") is not True:
        raise ValueError(f"Published expert episode did not finish successfully in {record_path}")
    archive = path / "steps.npz"
    if not archive.is_file():
        raise ValueError(f"Published record is missing {archive}")
    return _Clip(archive, steps, commands)


@dataclass(frozen=True)
class _Pair:
    history: _Clip
    queries: tuple[_Clip, ...]
    swapped_history: _Clip


def _matched_family(marker, cases, identity):
    family = marker.parent
    anchor_archive = family / "anchors.npz"
    anchor_hash = protocol.file_digest(anchor_archive)
    _require_metadata(_read_json(marker), {
        "manifest_sha256": identity["manifest_sha256"],
        "anchor_sha256": anchor_hash,
        "cases": list(cases),
    }, marker)

    pairs = []
    with np.load(anchor_archive, allow_pickle=False) as archived:
        for anchor in PAIR_PHASES:
            commands = {variant: archived[f"{anchor}_{variant}"] for variant in PAIR_VARIANTS}
            for variant, values in commands.items():
                steps = protocol.HISTORY_STEPS if variant in _PROBES else protocol.QUERY_STEPS
                if values.shape != (steps, _ACTION_SIZE) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {anchor}/{variant} commands in {anchor_archive}")
            branches = [
                {
                    variant: _clip(family / case_id / anchor / variant, identity, case,
                                   anchor=anchor, anchor_hash=anchor_hash, commands=commands[variant])
                    for variant in PAIR_VARIANTS
                }
                for case_id, case in cases.items()
            ]
            for index, branch in enumerate(branches):
                # A cyclic permutation gives each cell one different, equally represented counterpart.
                other = branches[(index + 1) % len(branches)]
                queries = tuple(branch[name] for name in _QUERIES)
                pairs.extend(_Pair(branch[probe], queries, other[probe]) for probe in _PROBES)
    return pairs


def _read_families(root, task, settings):
    base = root / "records" / task["suite"] / task["name"]
    cases = {case["id"]: case for case in task["physics_cases"]}
    episodes, pairs = {}, {}
    for family in sorted(path for path in base.glob("*") if path.is_dir()):
        records = sorted(family.glob("*/*/record.json"))
        marker = family / "pair-complete.json"
        if not records and not marker.is_file():
            continue
        attempt_text, _, _ = family.name.partition("-")
        if not attempt_text.isascii() or not attempt_text.isdecimal():
            raise ValueError(f"Malformed initial-state family in {family}")
        attempt = int(attempt_text)
        seed = initial_seed(settings["root_seed"], settings["split"], task["name"], attempt)
        if attempt >= settings["max_families"] or family.name != f"{attempt:05d}-{seed}":
            raise ValueError(f"Invalid initial-state family seed or attempt index in {family}")
        identity = {
            "suite": task["suite"],
            "task": task["name"],
            "instruction": task["language"],
            "family": family.name,
            "seed": seed,
            "split": settings["split"],
            "manifest_sha256": settings["manifest_sha256"],
        }
        for record in records:
            case_id, source, _ = record.relative_to(family).parts
            if case_id not in cases or source not in _EXPERT_SOURCES:
                raise ValueError(f"Unexpected expert record path: {record}")
            episodes.setdefault(family.name, []).append(_clip(record.parent, identity, cases[case_id]))
        if marker.is_file():
            pairs[family.name] = _matched_family(marker, cases, identity)
    return episodes, pairs


def _partition(families, fractions, seed, *, min_per_split=False):
    families = np.random.default_rng(seed).permutation(sorted(families))
    quotas = len(families) * fractions
    minimum = (fractions > 0).astype(int) if min_per_split else np.zeros(len(_SPLITS), dtype=int)
    counts = np.maximum(np.floor(quotas).astype(int), minimum)
    while counts.sum() < len(families):
        counts[np.argmax(np.where(fractions > 0, quotas - counts, -np.inf))] += 1
    while counts.sum() > len(families):
        counts[np.argmax(np.where(counts > minimum, counts - quotas, -np.inf))] -= 1
    return np.split(families, np.cumsum(counts)[:-1])


class _Episodes:
    def __init__(self, items):
        self._items = tuple(items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        task, clip = self._items[index]
        actions, observations, phases = clip.read(include_action_phase=True)
        return {"task": task, "actions": actions, "observations": observations, "action_phase": phases}


class _Pairs:
    def __init__(self, items, *, include_swapped):
        self._items = tuple(items)
        self._include_swapped = include_swapped

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        task, family, pair = self._items[index]
        history_actions, history_obs = pair.history.read()
        query_actions, query_obs = zip(*(query.read() for query in pair.queries))
        query_obs = np.stack(query_obs)
        if not np.allclose(query_obs[:, 0], history_obs[0], rtol=0.0, atol=1e-6):
            raise ValueError(f"Probe and queries have different initial observations in {pair.history.path}")
        item = {
            "task": task,
            "history_actions": history_actions,
            "history_observations": history_obs,
            "query_actions": np.stack(query_actions),
            "query_observations": query_obs,
        }
        if self._include_swapped:
            swapped_actions, swapped_obs = pair.swapped_history.read()
            if not np.allclose(swapped_obs[0], history_obs[0], rtol=0.0, atol=1e-6):
                raise ValueError(f"Swapped probe has a different initial observation in {pair.swapped_history.path}")
            item["family"] = family
            item["swapped_history_actions"] = swapped_actions
            item["swapped_history_observations"] = swapped_obs
        return item


class JointData:
    """Index published trials, then split each task by its complete initial-state families.

    Task indices follow manifest order. Every selected task must have a paired family
    in each requested split. Set both holdout fractions to zero for a train-only pilot.
    """

    def __init__(self, root, tasks=None, *, split_seed=137, validation_fraction=0.15, test_fraction=0.15):
        root = Path(root).resolve()
        manifest = load_manifest(root / "manifest.json")
        settings = _read_json(root / "collection.json")
        _require_metadata(settings, {key: manifest[key] for key in ("manifest_sha256", "split", "root_seed")},
                          root / "collection.json")
        self.manifest_sha256 = manifest["manifest_sha256"]
        available = tuple(task["name"] for task in manifest["tasks"])
        selected = available if tasks is None else ((tasks,) if isinstance(tasks, str) else tuple(tasks))
        if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(available):
            raise ValueError("Select distinct tasks present in the collection manifest")
        self.task_names = tuple(name for name in available if name in selected)
        fractions = np.asarray([1 - validation_fraction - test_fraction, validation_fraction, test_fraction])
        if not np.isfinite(fractions).all() or fractions[0] <= 0 or (fractions[1:] < 0).any():
            raise ValueError("Validation and test fractions must be nonnegative and sum to less than one")
        split_count = int(np.count_nonzero(fractions))

        self.splits = {split: {} for split in _SPLITS}
        episode_indices = {split: [] for split in _SPLITS}
        pair_indices = {split: [] for split in _SPLITS}
        task_specs = {task["name"]: task for task in manifest["tasks"]}
        for index, name in enumerate(self.task_names):
            episodes, pairs = _read_families(root, task_specs[name], settings)
            if not episodes:
                raise ValueError(f"{name} has no published expert episodes in {root}")
            if len(pairs) < split_count:
                raise ValueError(f"{name} needs at least {split_count} paired families for the requested splits; "
                                 f"found {len(pairs)} in {root}")
            paired = _partition(pairs.keys(), fractions, protocol.deterministic_seed(split_seed, name, "paired"),
                                min_per_split=True)
            unpaired = _partition(episodes.keys() - pairs.keys(), fractions,
                                  protocol.deterministic_seed(split_seed, name, "unpaired"))
            for split, paired_group, unpaired_group in zip(_SPLITS, paired, unpaired):
                families = sorted(paired_group.tolist() + unpaired_group.tolist())
                self.splits[split][name] = families
                for family in families:
                    episode_indices[split].extend((index, clip) for clip in episodes.get(family, ()))
                    pair_indices[split].extend((index, family, pair) for pair in pairs.get(family, ()))

        self._episodes = {split: _Episodes(episode_indices[split]) for split in _SPLITS}
        self._pairs = {split: _Pairs(pair_indices[split], include_swapped=split != "train") for split in _SPLITS}

    def episodes(self, split):
        return self._episodes[split]

    def pairs(self, split):
        return self._pairs[split]


def collate_episodes(items):
    """Pad trajectory batches and mark which transitions are inside each episode."""
    if not items:
        raise ValueError("Cannot collate an empty episode batch")
    lengths = np.asarray([len(item["actions"]) for item in items])
    horizon = int(lengths.max())
    actions = np.zeros((len(items), horizon, _ACTION_SIZE), dtype=np.float32)
    observations = np.zeros((len(items), horizon + 1, _OBSERVATION_SIZE), dtype=np.float32)
    phases = np.full((len(items), horizon), ACTION_PHASE_PADDING, dtype=np.int64)
    for index, (item, length) in enumerate(zip(items, lengths)):
        actions[index, :length] = item["actions"]
        observations[index, :length + 1] = item["observations"]
        phases[index, :length] = item["action_phase"]
    return {
        "task": np.asarray([item["task"] for item in items], dtype=np.int64),
        "actions": actions,
        "observations": observations,
        "action_phase": phases,
        "valid": np.arange(horizon)[None, :] < lengths[:, None],
    }
