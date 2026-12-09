"""Fit and serve continuous angle estimates from ten LIBERO feedback steps."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from collect_angles import TRAIN_ANGLES
from experiments.libero.gainhip_libero_adm_data import FULL137_CHECKPOINT, FULL137_SHA256
from experiments.libero.gainhip_libero_protocol import file_digest, json_write
from experiments.libero.gainhip_libero_rotation_fit import (
    ARCHIVE_SHAPES, filter_probe, fine_tune, fit_readout, make_filter, prediction_terms, readout_score,
)


def raw_eef_angle(actions, observations):
    xy = actions[..., :2].astype(np.float64)
    motion = np.diff(observations[..., 4:6], axis=-2).astype(np.float64)
    dot = np.sum(xy * motion, axis=(-2, -1))
    cross = np.sum(xy[..., 0] * motion[..., 1] - xy[..., 1] * motion[..., 0], axis=-1)
    return np.rad2deg(np.arctan2(cross, dot))


def fit(data_path, output):
    manifest_path = data_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if tuple(manifest["cases"]) != TRAIN_ANGLES or file_digest(FULL137_CHECKPOINT) != FULL137_SHA256:
        raise ValueError("Unexpected angle grid or source checkpoint")
    source = torch.load(FULL137_CHECKPOINT, map_location="cpu", weights_only=True)
    task_index = source["task_names"].index(manifest["task"])
    config = {k: source[k] for k in ("observation_location", "observation_scale", "observation_noise_std", "hidden_size")}
    data, eef, archives = {}, {}, {}
    for split in ("train", "validation"):
        seeds = manifest[split]
        rows = {key: [] for key in ARCHIVE_SHAPES}
        for seed in seeds:
            path = data_path / "records" / f"family-{seed}.npz"
            archives[str(seed)] = file_digest(path)
            with np.load(path, allow_pickle=False) as record:
                np.testing.assert_array_equal(record["case_angles_degrees"], TRAIN_ANGLES)
                for key, original in ARCHIVE_SHAPES.items():
                    values = record[key]
                    if values.shape != (len(TRAIN_ANGLES), *original[1:]) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {key} in {path}")
                    rows[key].append(values)
        data[split] = {key: torch.from_numpy(np.concatenate(values)) for key, values in rows.items()}
        data[split]["label"] = torch.tensor(TRAIN_ANGLES).repeat(len(seeds))
        eef[split] = raw_eef_angle(data[split]["probe_actions"].numpy(), data[split]["probe_observations"].numpy())

    calibration = np.polyfit(eef["train"], data["train"]["label"].numpy(), deg=1)
    limit = max(TRAIN_ANGLES)
    models, heads, metrics = {}, {}, {}
    models["frozen"] = make_filter(config, source["state_dict"], "cpu")
    options = argparse.Namespace(seed=137, updates=24, batch_size=16, learning_rate=4e-4)
    models["fine_tuned"] = fine_tune(copy.deepcopy(models["frozen"]), data["train"], task_index, options)
    with torch.no_grad():
        for name, model in models.items():
            outputs = {split: prediction_terms(model, batch, task_index) for split, batch in data.items()}
            heads[name] = fit_readout(outputs["train"][0], data["train"]["label"], penalty=0.01)
            metrics[name] = {
                split: {
                    "mae_deg": (readout_score(latents, heads[name]).clamp(-limit, limit)
                                - data[split]["label"]).abs().mean().item(),
                    "query_nll": query_nll.item(),
                }
                for split, (latents, _, query_nll) in outputs.items()
            }
    selected = min(models, key=lambda name: metrics[name]["validation"]["mae_deg"])
    report = {
        "task": manifest["task"], "cases": TRAIN_ANGLES, "train": manifest["train"], "validation": manifest["validation"],
        "selected": selected, "selection": "lowest validation angle MAE, ties select frozen",
        "models": metrics, "eef_calibration": calibration.tolist(),
        "eef": {split: {
            "raw_mae_deg": float(np.abs(values - data[split]["label"].numpy()).mean()),
            "calibrated_mae_deg": float(np.abs(np.polyval(calibration, values).clip(-limit, limit)
                                               - data[split]["label"].numpy()).mean()),
        } for split, values in eef.items()},
        "sha256": {"source_checkpoint": FULL137_SHA256, "data_manifest": file_digest(manifest_path), "archives": archives},
    }
    output.mkdir(parents=True, exist_ok=True)
    interim = output / "angle.pt.tmp"
    torch.save({"task": manifest["task"], "model_config": config, "task_index": task_index,
                "state_dict": models[selected].state_dict(), "readout": heads[selected],
                "calibration": calibration.tolist(), "limit": limit}, interim)
    interim.replace(output / "angle.pt")
    report["sha256"]["angle"] = file_digest(output / "angle.pt")
    json_write(output / "report.json", report)
    print(json.dumps({key: report[key] for key in ("task", "selected", "models", "eef")}), flush=True)


def make_estimator(path, task):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["task"] != task:
        raise ValueError("Artifact task mismatch")
    model = make_filter(state["model_config"], state["state_dict"], "cpu")
    index = torch.tensor([state["task_index"]], dtype=torch.long)

    @torch.inference_mode()
    def estimate(action, observation):
        action, observation = (np.asarray(value, dtype=np.float32) for value in (action, observation))
        if action.shape != (10, 7) or observation.shape != (11, 9):
            raise ValueError("Expected ten commands and eleven observations")
        posterior = filter_probe(model, torch.from_numpy(action)[None], torch.from_numpy(observation)[None], index)
        gainhip = readout_score(posterior.mean[:, -model.dynamics_size:], state["readout"]).item()
        raw = float(raw_eef_angle(action, observation))
        limit = state["limit"]
        return {"gainhip": float(np.clip(gainhip, -limit, limit)),
                "eef": float(np.clip(np.polyval(state["calibration"], raw), -limit, limit)),
                "sign12": 12. if raw > 0 else -12., "eef_raw": raw}

    return estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve", type=Path)
    parser.add_argument("--task")
    args = parser.parse_args()
    torch.set_num_threads(1 if args.serve else 2)
    if args.serve:
        estimate = make_estimator(args.serve, args.task)
        for line in sys.stdin:
            request = json.loads(line)
            print(json.dumps(estimate(*request), allow_nan=False), flush=True)
    else:
        fit(args.fit, args.output)


if __name__ == "__main__":
    main()
