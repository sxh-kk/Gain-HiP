"""Freeze and collect independent scoring-model pools after development calibration."""

import argparse
import fcntl
import sys
from pathlib import Path

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v3_decisions as v3
from experiments.libero.gainhip_libero_v3_push_calibration import TASK as PUSH_TASK


INITIALS_PER_TASK = 20
SCORING_DATASET = v3.DATASET / "scoring"


def freeze_manifest(args):
    development = args.development / "manifest.json"
    previous = v1.json_read(development)
    digest = protocol.file_digest(development)
    replay_path = args.output / "dev-replay-summary.json"
    calibration_path = args.output / "push-friction-calibration.json"
    replay = v1.json_read(replay_path)
    calibration = v1.json_read(calibration_path)
    if replay["manifest_sha256"] != digest or calibration["source_development_manifest_sha256"] != digest:
        raise ValueError("Development and calibration must derive from the same manifest")

    friction, selected = max(calibration["by_friction"].items(),
                             key=lambda item: (item[1]["mixed_success_pools"], item[1]["success_headroom"]))
    tasks = tuple(previous["splits"]["dev"])
    horizon_regret = {task: replay["tasks"][task]["horizon_regret"] for task in tasks}
    horizon_regret[PUSH_TASK] = selected["oracle_horizon_regret"]
    horizons = previous["scoring_horizons"]
    selected_horizons = {
        task: min(horizons, key=lambda horizon: (regret[f"replan_{horizon}"], horizon))
        for task, regret in horizon_regret.items()
    }
    splits = {
        split: {
            task: [protocol.deterministic_seed("gainhip-libero-v3-scoring", split, task, index)
                   for index in range(INITIALS_PER_TASK)]
            for task in tasks
        }
        for split in ("train", "test")
    }
    source = v1.json_read(args.v2 / "manifest.json")
    existing_seeds = {
        seed
        for split in (*source["splits"].values(), *previous["splits"].values())
        for seeds in split.values()
        for seed in seeds
    }
    new_seeds = [seed for split in splits.values() for seeds in split.values() for seed in seeds]
    if len(set(new_seeds)) != len(new_seeds) or set(new_seeds) & existing_seeds:
        raise ValueError("Scoring train/test seeds must be distinct from one another and from development")
    manifest = {
        **previous,
        "source_development_manifest_sha256": digest,
        "source_development_replay_sha256": protocol.file_digest(replay_path),
        "source_push_calibration_sha256": protocol.file_digest(calibration_path),
        "splits": splits,
        "factors": {**previous["factors"], PUSH_TASK: float(friction)},
        "selected_horizon_by_task": selected_horizons,
        "scoring_objective": "Expected geometric cost after the candidate prefix and frozen FastWAM replanning",
        "primary_evaluation": "Actual remaining-task regret in the shared candidate pool",
    }
    path = args.dataset / "manifest.json"
    if path.exists():
        if v1.json_read(path) != manifest:
            raise ValueError(f"Scoring protocol differs from the frozen manifest at {path}")
    else:
        protocol.json_write(path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--stage", choices=("prepare", "run", "summarize"), default="run")
    parser.add_argument("--dataset", type=Path, default=SCORING_DATASET)
    parser.add_argument("--development", type=Path, default=v3.DATASET)
    parser.add_argument("--output", type=Path, default=v3.OUTPUT)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    args.dataset.mkdir(parents=True, exist_ok=True)
    with (args.dataset / ".scoring-data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = freeze_manifest(args)
        print("Frozen scoring windows", manifest["selected_horizon_by_task"], flush=True)
        print("Frozen push friction", manifest["factors"][PUSH_TASK], flush=True)
        if args.stage == "prepare":
            return
        if args.stage == "run":
            v3.collect(args, manifest, args.split)
        v3.summarize(args, manifest, args.split)


if __name__ == "__main__":
    main()
