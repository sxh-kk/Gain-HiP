"""Frozen task and physics definitions for the LIBERO-16 expert corpus."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SCHEMA_VERSION = 1
PROTOCOL = "gainhip-libero-16-expert"
CONTROL_HZ = 20
DEFAULT_ROOT = Path("/gaozt-test1/sxh/Gain-HiP/datasets/libero-gainhip-16")
DEFAULT_EPISODES_PER_CONFIG = 50
DEFAULT_ROOT_SEED = 20261207
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SPLITS = ("pilot", "train", "validation", "test")


@dataclass(frozen=True, slots=True)
class TaskStage:
    kind: str
    target: str
    goal: str
    predicate: str
    goal_kind: str
    goal_parent: str | None = None
    joint: str | None = None
    slide_sign: int | None = None

    @property
    def bddl_predicate(self):
        if self.predicate == "Open":
            return (self.predicate, self.goal)
        return (self.predicate, self.target, self.goal)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    suite: str
    official_index: int
    name: str
    language: str
    factor_kind: str
    stages: tuple[TaskStage, ...]
    max_steps: int

    @property
    def target(self):
        return self.stages[0].target

    @property
    def factor_targets(self):
        return tuple(stage.target for stage in self.stages)

    @property
    def bddl_path(self):
        return f"{self.suite}/{self.name}.bddl"


@dataclass(frozen=True, slots=True)
class PhysicsCase:
    id: str
    gain: float
    factor: float
    kind: str


def _pick_place(target, goal="basket_1_contain_region", *, predicate="In", goal_parent="basket_1"):
    goal_kind = "region" if goal_parent is not None else "object"
    return TaskStage("pick_place", target, goal, predicate, goal_kind, goal_parent)


_BOWL_TO_PLATE = _pick_place("akita_black_bowl_1", "plate_1", predicate="On", goal_parent=None)
_TASKS = (
    TaskSpec(
        "libero_spatial", 0, "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "Pick the akita black bowl between the plate and the ramekin and place it on the plate",
        "mass", (_BOWL_TO_PLATE,), 220,
    ),
    TaskSpec(
        "libero_spatial", 1, "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "Pick the akita black bowl next to the ramekin and place it on the plate",
        "mass", (_BOWL_TO_PLATE,), 220,
    ),
    TaskSpec(
        "libero_spatial", 2, "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "Pick the akita black bowl from table center and place it on the plate",
        "mass", (_BOWL_TO_PLATE,), 220,
    ),
    TaskSpec(
        "libero_spatial", 6, "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "Pick the akita black bowl next to the cookies box and place it on the plate",
        "mass", (_BOWL_TO_PLATE,), 220,
    ),
    TaskSpec(
        "libero_object", 0, "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "Pick the alphabet soup and place it in the basket",
        "mass", (_pick_place("alphabet_soup_1"),), 280,
    ),
    TaskSpec(
        "libero_object", 1, "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "Pick the cream cheese and place it in the basket",
        "mass", (_pick_place("cream_cheese_1"),), 280,
    ),
    TaskSpec(
        "libero_object", 7, "pick_up_the_milk_and_place_it_in_the_basket",
        "Pick the milk and place it in the basket",
        "mass", (_pick_place("milk_1"),), 280,
    ),
    TaskSpec(
        "libero_object", 9, "pick_up_the_orange_juice_and_place_it_in_the_basket",
        "Pick the orange juice and place it in the basket",
        "mass", (_pick_place("orange_juice_1"),), 280,
    ),
    TaskSpec(
        "libero_goal", 0, "open_the_middle_drawer_of_the_cabinet",
        "Open the middle layer of the drawer",
        "damping",
        (TaskStage(
            "open_drawer", "wooden_cabinet_1", "wooden_cabinet_1_middle_region", "Open", "articulation",
            "wooden_cabinet_1", joint="wooden_cabinet_1_middle_level", slide_sign=-1,
        ),),
        300,
    ),
    TaskSpec(
        "libero_goal", 1, "put_the_bowl_on_the_stove",
        "Put the bowl on the stove",
        "mass", (_pick_place("akita_black_bowl_1", "flat_stove_1_cook_region",
                             predicate="On", goal_parent="flat_stove_1"),), 300,
    ),
    TaskSpec(
        "libero_goal", 5, "push_the_plate_to_the_front_of_the_stove",
        "Push the plate to the front of the stove",
        "friction",
        (TaskStage("push_plate", "plate_1", "main_table_stove_front_region", "On", "region", "main_table"),),
        300,
    ),
    TaskSpec(
        "libero_goal", 8, "put_the_bowl_on_the_plate",
        "Put the bowl on the plate",
        "mass", (_BOWL_TO_PLATE,), 300,
    ),
    TaskSpec(
        "libero_10", 0, "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "put both the alphabet soup and the tomato sauce in the basket",
        "mass", (_pick_place("alphabet_soup_1"), _pick_place("tomato_sauce_1")), 520,
    ),
    TaskSpec(
        "libero_10", 1, "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "put both the cream cheese box and the butter in the basket",
        "mass", (_pick_place("cream_cheese_1"), _pick_place("butter_1")), 520,
    ),
    TaskSpec(
        "libero_10", 4,
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "put the white mug on the left plate and put the yellow and white mug on the right plate",
        "mass",
        (_pick_place("porcelain_mug_1", "plate_1", predicate="On", goal_parent=None),
         _pick_place("white_yellow_mug_1", "plate_2", predicate="On", goal_parent=None)),
        520,
    ),
    TaskSpec(
        "libero_10", 7, "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "put both the alphabet soup and the cream cheese box in the basket",
        "mass", (_pick_place("alphabet_soup_1"), _pick_place("cream_cheese_1")), 520,
    ),
)
COLLECTION_TASKS = {task.name: task for task in _TASKS}
_FACTOR_LEVELS = {
    "mass": (0.75, 1.25, 1.50),
    "damping": (0.75, 1.25, 1.50),
    "friction": (0.90, 1.075, 1.15),
}


def physics_cases(task: TaskSpec | str) -> tuple[PhysicsCase, ...]:
    """Return the ten training interventions in their fixed collection order."""
    if isinstance(task, str):
        task = COLLECTION_TASKS[task]
    low, middle, high = _FACTOR_LEVELS[task.factor_kind]
    gain_low, gain_high = 0.85, 1.15
    return (
        PhysicsCase("nominal", 1.0, 1.0, "nominal"),
        PhysicsCase("gain_low", gain_low, 1.0, "gain"),
        PhysicsCase("gain_high", gain_high, 1.0, "gain"),
        PhysicsCase("factor_low", 1.0, low, "factor"),
        PhysicsCase("factor_mid", 1.0, middle, "factor"),
        PhysicsCase("factor_high", 1.0, high, "factor"),
        PhysicsCase("gain_low_factor_low", gain_low, low, "joint"),
        PhysicsCase("gain_low_factor_high", gain_low, high, "joint"),
        PhysicsCase("gain_high_factor_low", gain_high, low, "joint"),
        PhysicsCase("gain_high_factor_high", gain_high, high, "joint"),
    )


def _canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check_seed(root_seed):
    if type(root_seed) is not int or not 0 <= root_seed < 2 ** 32:
        raise ValueError("root_seed must be an unsigned 32-bit integer")


def initial_seed(root_seed, split, task_name, attempt_index):
    """Return the shared BDDL reset seed for a task and attempt in every physics cell."""
    _check_seed(root_seed)
    if split not in SPLITS or task_name not in COLLECTION_TASKS:
        raise ValueError("Unknown split or LIBERO-16 task in seed request")
    limit = 2 ** 30
    if type(attempt_index) is not int or not 0 <= attempt_index < limit:
        raise ValueError("attempt_index must be a nonnegative integer smaller than 2**30")
    offset = int(_canonical_hash([PROTOCOL, SCHEMA_VERSION, root_seed, task_name])[:8], 16)
    return SPLITS.index(split) * limit + (offset + attempt_index) % limit


def build_manifest(*, episodes_per_config=DEFAULT_EPISODES_PER_CONFIG, root_seed=DEFAULT_ROOT_SEED,
                   task_names=None, split="train"):
    """Build a deterministic plan without importing or starting LIBERO or MuJoCo."""
    _check_seed(root_seed)
    if split not in SPLITS[:2]:
        raise ValueError("This ten-configuration expert plan is for the pilot and train splits")
    if type(episodes_per_config) is not int or episodes_per_config < 1:
        raise ValueError("episodes_per_config must be a positive integer")
    if task_names is None:
        task_names = tuple(COLLECTION_TASKS)
    else:
        task_names = tuple(task_names)
    if not task_names or len(task_names) != len(set(task_names)):
        raise ValueError("Select one or more distinct LIBERO-16 tasks")
    missing = set(task_names) - COLLECTION_TASKS.keys()
    if missing:
        raise ValueError(f"Unknown LIBERO-16 task names: {sorted(missing)}")
    records = []
    for name in task_names:
        task = COLLECTION_TASKS[name]
        records.append({
            **asdict(task),
            "stages": [asdict(stage) for stage in task.stages],
            "target": task.target,
            "factor_targets": list(task.factor_targets),
            "bddl_path": task.bddl_path,
            "physics_cases": [asdict(case) for case in physics_cases(task)],
        })
    configuration_count = sum(len(task["physics_cases"]) for task in records)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "libero_revision": LIBERO_REVISION,
        "control_hz": CONTROL_HZ,
        "split": split,
        "root_seed": root_seed,
        "episodes_per_config": episodes_per_config,
        "summary": {
            "task_count": len(records),
            "configuration_count": configuration_count,
            "requested_successes": configuration_count * episodes_per_config,
            "tasks_per_suite": dict(Counter(task["suite"] for task in records)),
        },
        "tasks": records,
    }
    return {**manifest, "manifest_sha256": _canonical_hash(manifest)}


def validate_manifest(manifest):
    """Require version, contents, ordering, quotas and digest to match the protocol."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported LIBERO-16 collection manifest version")
    try:
        expected = build_manifest(
            episodes_per_config=manifest["episodes_per_config"], root_seed=manifest["root_seed"],
            task_names=[task["name"] for task in manifest["tasks"]], split=manifest["split"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed LIBERO-16 collection manifest") from error
    if _canonical_hash(manifest) != _canonical_hash(expected):
        raise ValueError("Manifest contents or digest do not match the LIBERO-16 collection protocol")


def load_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    validate_manifest(manifest)
    return manifest


def write_manifest(path, manifest):
    """Publish all bytes at once, or verify an existing manifest against this plan."""
    validate_manifest(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                if load_manifest(path) != manifest:
                    raise ValueError(f"Refusing to replace an existing collection plan at {path}") from None
        finally:
            temporary_path.unlink()


def _bddl_forms(source):
    """Read enough of a BDDL document to verify goals, regions, and entity names."""
    root = []
    stack = [root]
    for token in re.findall(r"[^\s()]+|[()]", re.sub(r";[^\n]*", "", source)):
        if token == "(":
            form = []
            stack[-1].append(form)
            stack.append(form)
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced BDDL parentheses")
            stack.pop()
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(root) != 1 or not isinstance(root[0], list):
        raise ValueError("Expected one complete BDDL definition")
    return {form[0]: form[1:] for form in root[0] if isinstance(form, list) and form}


def _bddl_entities(section):
    entities = set()
    type_name = False
    for symbol in section:
        if type_name:
            type_name = False
        elif symbol == "-":
            type_name = True
        else:
            entities.add(symbol)
    return entities


def validate_bddl_text(task, source):
    """Check a task declaration against its official BDDL contents."""
    forms = _bddl_forms(source)
    if " ".join(forms[":language"]) != task.language:
        raise ValueError(f"BDDL language differs for {task.name}")
    entities = _bddl_entities(forms.get(":objects", []) + forms.get(":fixtures", []))
    regions = {
        f"{option[1]}_{region[0]}": option[1]
        for region in forms[":regions"] for option in region[1:] if option[0] == ":target"
    }
    (goal,) = forms[":goal"]
    predicates = goal[1:] if goal[0] == "And" else [goal]
    expected = tuple(stage.bddl_predicate for stage in task.stages)
    if tuple(map(tuple, predicates)) != expected:
        raise ValueError(f"BDDL goal differs for {task.name}: expected {expected}, got {predicates}")
    for stage in task.stages:
        if stage.target not in entities:
            raise ValueError(f"BDDL target {stage.target} is undeclared for {task.name}")
        if stage.goal_kind == "object":
            if stage.goal not in entities:
                raise ValueError(f"BDDL goal object {stage.goal} is undeclared for {task.name}")
        elif regions.get(stage.goal) != stage.goal_parent:
            raise ValueError(f"BDDL goal region {stage.goal} differs for {task.name}")


def validate_bddl(bddl_root, task_names=None):
    for name in COLLECTION_TASKS if task_names is None else task_names:
        task = COLLECTION_TASKS[name]
        path = Path(bddl_root) / task.bddl_path
        validate_bddl_text(task, path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "verify"), default="plan")
    parser.add_argument("--output", type=Path, help="Write an immutable manifest instead of printing the full JSON")
    parser.add_argument("--manifest", type=Path, help="Manifest path for --stage verify")
    parser.add_argument("--bddl-root", type=Path, help="Optional path to LIBERO's libero/libero/bddl_files")
    parser.add_argument("--split", choices=SPLITS[:2], default="train")
    parser.add_argument("--task", action="append", dest="task_names", choices=tuple(COLLECTION_TASKS))
    parser.add_argument("--episodes-per-config", type=int, default=DEFAULT_EPISODES_PER_CONFIG)
    parser.add_argument("--root-seed", type=int, default=DEFAULT_ROOT_SEED)
    args = parser.parse_args()
    if args.stage == "verify":
        if args.manifest is None or args.output is not None:
            parser.error("--stage verify requires --manifest and does not use --output")
        manifest = load_manifest(args.manifest)
    else:
        if args.manifest is not None:
            parser.error("--manifest is for --stage verify")
        manifest = build_manifest(
            episodes_per_config=args.episodes_per_config, root_seed=args.root_seed,
            task_names=args.task_names, split=args.split,
        )
    if args.bddl_root is not None:
        validate_bddl(args.bddl_root, [task["name"] for task in manifest["tasks"]])
    if args.stage == "plan" and args.output is None:
        print(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        if args.output is not None:
            write_manifest(args.output, manifest)
        print(json.dumps({**manifest["summary"], "manifest_sha256": manifest["manifest_sha256"]}))


if __name__ == "__main__":
    main()
