"""Replay archived, fixed-start LIBERO commands under additional actuator angles."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.libero.gainhip_libero_collection_config import COLLECTION_TASKS
from experiments.libero.gainhip_libero_pilot_collect import PilotScene, ROTATION_PANELS, digest_arrays
from experiments.libero.gainhip_libero_protocol import file_digest, json_write, npz_write
from experiments.libero.gainhip_libero_rotation_data import replay


TRAIN_ANGLES = (-18., -12., -6., 6., 12., 18.)
TEST_MAGNITUDES = (9., 15.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=ROTATION_PANELS, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    manifest_path = args.source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    task = ROTATION_PANELS[args.panel]
    if manifest["task"] != task or manifest["cases"] != [-12., 12.] or manifest["probe_steps"] != 10:
        raise ValueError("Unexpected source manifest")
    seeds = manifest["train"] + manifest["validation"]
    if len(set(seeds)) != len(seeds) or not 0 <= args.shard_index < args.shards <= len(seeds):
        raise ValueError("Invalid family split or sharding")
    if args.shard_index == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        json_write(args.output / "manifest.json", {
            "task": task, "cases": TRAIN_ANGLES, "probe_steps": 10, "query_steps": 16,
            "train": manifest["train"], "validation": manifest["validation"],
            "source_manifest_sha256": file_digest(manifest_path),
        })
    scene = PilotScene(task, render=False, task_spec=COLLECTION_TASKS[task], official_initial_states=False)
    try:
        for seed in seeds[args.shard_index::args.shards]:
            path = args.source / "records" / f"family-{seed}.npz"
            output = args.output / "records" / path.name
            if output.is_file():
                continue
            scene.reset(seed)
            with np.load(path, allow_pickle=False) as archive:
                anchor = archive["anchor"]
                if digest_arrays(anchor) != archive["anchor_sha256"].item():
                    raise ValueError(f"Wrong snapshot hash in {path}")
                probe_cmd, query_cmd = archive["probe_actions"][0], archive["query_actions"][0]
                np.testing.assert_array_equal(archive["probe_actions"][1], probe_cmd)
                np.testing.assert_array_equal(archive["query_actions"][1], query_cmd)
                probes, queries = [], []
                for angle in TRAIN_ANGLES:
                    _, probe = replay(scene, anchor, angle, probe_cmd, "probe", panel=args.panel)
                    group = [replay(scene, anchor, angle, cmd, "query", panel=args.panel)[1] for cmd in query_cmd]
                    np.testing.assert_allclose(probe.observations[0], archive["probe_observations"][0, 0],
                                               rtol=0, atol=1e-7)
                    if angle in (-12., 12.):
                        index = int(angle > 0)
                        np.testing.assert_allclose(probe.observations, archive["probe_observations"][index],
                                                   rtol=0, atol=1e-6)
                        np.testing.assert_allclose([row.observations for row in group],
                                                   archive["query_observations"][index], rtol=0, atol=1e-6)
                    probes.append(probe)
                    queries.append(group)
                npz_write(output, case_angles_degrees=np.asarray(TRAIN_ANGLES),
                          anchor_sha256=archive["anchor_sha256"], source_sha256=np.asarray(file_digest(path)),
                          probe_actions=np.asarray([row.actions for row in probes], dtype=np.float32),
                          probe_observations=np.asarray([row.observations for row in probes], dtype=np.float32),
                          query_actions=np.asarray([[row.actions for row in group] for group in queries], dtype=np.float32),
                          query_observations=np.asarray([[row.observations for row in group] for group in queries],
                                                        dtype=np.float32))
            print(f"Replayed {args.panel} family {seed}", flush=True)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
