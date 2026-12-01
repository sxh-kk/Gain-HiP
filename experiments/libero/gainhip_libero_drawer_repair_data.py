"""Collect new fixed-start drawer histories and queries for the repair experiment."""

import argparse
from pathlib import Path
import sys

from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v3_decisions as v3
from experiments.libero.gainhip_libero_policy_worker import PolicyProcess


TASK = "open_the_middle_drawer_of_the_cabinet"
DATASET = v2.ROOT / "datasets" / "libero_gainhip_drawer_repair"
INITIALS = 20


def freeze_manifest(args):
    reference_path = args.v2 / "manifest.json"
    reference = v1.json_read(reference_path)
    used = set()
    for path in (reference_path, args.v2 / "training-manifest.json",
                 v3.DATASET / "manifest.json", v3.DATASET / "scoring" / "manifest.json"):
        for split in v1.json_read(path)["splits"].values():
            used.update(split.get(TASK, []))
    initials = [protocol.deterministic_seed("gainhip-libero-drawer-repair", "fresh-test", TASK, index)
                for index in range(INITIALS)]
    if len(set(initials)) != INITIALS or used.intersection(initials):
        raise ValueError("Fresh drawer initial IDs must be distinct from the archived cohorts")
    manifest = {
        "source_v2_manifest_sha256": protocol.file_digest(reference_path),
        "simulator": v1.simulator_protocol(),
        "collector_sha256": protocol.file_digest(Path(v2.__file__)),
        "environment": reference["environment"],
        "primary_policy": reference["primary_policy"],
        "anchor_stable_steps": reference["anchor_stable_steps"],
        "gains": reference["gains"],
        "factors": {TASK: reference["factors"][TASK]},
        "feedback_steps": reference["feedback_steps"],
        "query_names": reference["query_names"],
        "splits": {"test": {TASK: initials}},
    }
    path = args.output / "manifest.json"
    if path.exists():
        if v1.json_read(path) != manifest:
            raise ValueError(f"The fresh drawer collection differs from {path}")
    else:
        protocol.json_write(path, manifest)
    return manifest


def collect(args, manifest):
    record = v1.policy_record(args)
    if record != manifest["primary_policy"] or v1.environment_record() != manifest["environment"]:
        raise ValueError("The fresh cohort requires the archived v2 policy and simulator")
    root, checkpoint, stats = v1.policy_paths(args)
    digest = protocol.file_digest(args.output / "manifest.json")
    initials = manifest["splits"]["test"][TASK]
    with v1.AnchorCollector(args, record, scene_factory=v2.SeededScene,
                            stable_steps=manifest["anchor_stable_steps"]) as anchors:
        anchors.policy = PolicyProcess(
            args.policy_python, args.source, root=root, checkpoint=checkpoint, stats=stats,
            model_base=args.model_base, worker_module=v3.WORKER_MODULE,
        )
        for index, initial in enumerate(initials, start=1):
            anchors.ensure(TASK, initial)
            v2.collect_shard(args.output, "test", TASK, initial, manifest["factors"][TASK], digest)
            print(f"Fresh drawer replay {index}/{len(initials)} archived", flush=True)
    sources = [(args.output, initials)]
    for source, manifest_name in ((args.v2, "manifest.json"), (args.v2, "training-manifest.json"),
                                  (v3.DATASET / "scoring", "manifest.json")):
        existing = v1.json_read(source / manifest_name)
        for name, split in existing["splits"].items():
            if name != "pilot":
                sources.append((source, split[TASK]))
    paths = [v1.anchor_path(source, "fastwam", TASK, initial)
             for source, ids in sources for initial in ids]
    v2.check_anchor_set({TASK: paths})
    v2.collect_split(args, manifest, "test", verify_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fastwam-root", type=Path, default=v2.ROOT / ".local" / "FastWAM")
    parser.add_argument("--checkpoint", type=Path, default=v1.RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--model-base", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Freeze initial IDs without simulation")
    parser.set_defaults(source="fastwam")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = freeze_manifest(args)
    print(f"Fresh drawer cohort frozen: {args.output / 'manifest.json'}", flush=True)
    if not args.prepare:
        collect(args, manifest)


if __name__ == "__main__":
    main()
