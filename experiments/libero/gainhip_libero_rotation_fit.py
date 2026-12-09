"""Adapt Gain-HiP to a paired planar-rotation probe and fit a direction readout."""

import argparse
import copy
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from experiments.libero.gainhip_libero_model import LiberoJointFilter
from experiments.libero.gainhip_libero_protocol import file_digest, json_write
from gainhip.losses import gaussian_nll


ANGLES = (-12.0, 12.0)
PROBE_STEPS = 10
QUERY_STEPS = 16
ARCHIVE_SHAPES = {
    "probe_actions": (2, PROBE_STEPS, 7),
    "probe_observations": (2, PROBE_STEPS + 1, 9),
    "query_actions": (2, 2, QUERY_STEPS, 7),
    "query_observations": (2, 2, QUERY_STEPS + 1, 9),
}


def load_data(path, device):
    manifest_path = path / "manifest.json" if path.is_dir() else path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("task"), str) or manifest.get("cases") != list(ANGLES):
        raise ValueError("Expected one LIBERO task and paired cases in [-12, 12] order")
    splits = ("train", "validation")
    seen = set()
    data, archives = {}, {}
    for split in splits:
        seeds = manifest[split]
        if (not isinstance(seeds, list) or not seeds
                or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(set(seeds)) != len(seeds) or seen.intersection(seeds)):
            raise ValueError(f"Expected distinct non-empty initial-state families for {split}")
        seen.update(seeds)
        rows = {name: [] for name in ARCHIVE_SHAPES}
        for seed in seeds:
            archive = manifest_path.parent / "records" / f"family-{seed}.npz"
            with np.load(archive, allow_pickle=False) as saved:
                for name, shape in ARCHIVE_SHAPES.items():
                    value = np.asarray(saved[name], dtype=np.float32)
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError(f"Invalid {name} in {archive}: expected {shape}")
                    rows[name].append(value)
            archives[str(seed)] = file_digest(archive)
        data[split] = {
            name: torch.as_tensor(np.concatenate(values), device=device) for name, values in rows.items()
        }
        data[split]["label"] = torch.tensor([-1.0, 1.0], device=device).repeat(len(seeds))
    return manifest, data, {"manifest_sha256": file_digest(manifest_path), "archive_sha256": archives}


def make_filter(config, state_dict, device):
    model = LiberoJointFilter(**config).to(device)
    model.load_state_dict(state_dict)
    return model.eval()


def filter_probe(model, actions, observations, task):
    mask = torch.ones(PROBE_STEPS + 1, dtype=torch.bool, device=observations.device)
    mask[0] = False
    return model.filter_history(observations[:, 0], actions, observations, mask, task)


def prediction_terms(model, batch, task_index):
    observed = batch["probe_observations"]
    task = torch.full((len(observed),), task_index, dtype=torch.long, device=observed.device)
    probe = filter_probe(model, batch["probe_actions"], observed, task)
    step_nll = gaussian_nll(model.normalize(observed[:, 1:], task), probe.predicted_mean, probe.predicted_variance)
    query = batch["query_observations"].flatten(0, 1)
    query_task = task.repeat_interleave(2)
    # Reset the query state at its observed start and transport only the probe dynamics marginal.
    context = (probe.mean[:, -model.dynamics_size:].repeat_interleave(2, dim=0),
               probe.covariance[:, -model.dynamics_size:, -model.dynamics_size:].repeat_interleave(2, dim=0))
    query_mean, query_variance = model.query_predictions(
        query[:, 0], context, batch["query_actions"].flatten(0, 1), query_task,
    )
    query_nll = gaussian_nll(model.normalize(query[:, 1:], query_task), query_mean, query_variance)
    return probe.mean[:, -model.dynamics_size:], step_nll, query_nll


def fine_tune(model, train, task_index, args):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rng = torch.Generator().manual_seed(args.seed)
    count = len(train["label"])
    for _ in range(args.updates):
        indices = torch.randperm(count, generator=rng)[:args.batch_size].to(train["label"].device)
        batch = {name: values[indices] for name, values in train.items()}
        optimizer.zero_grad(set_to_none=True)
        _, step_nll, query_nll = prediction_terms(model, batch, task_index)
        loss = step_nll + query_nll
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite rotation training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


def fit_readout(features, labels, penalty):
    features, labels = features.double(), labels.double()
    center = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False)
    scale = torch.where(scale > 1e-8, scale, 1.0)
    inputs = (features - center) / scale
    regularizer = penalty * len(inputs) * torch.eye(inputs.shape[-1], dtype=inputs.dtype, device=inputs.device)
    weight = torch.linalg.solve(inputs.T @ inputs + regularizer, inputs.T @ (labels - labels.mean()))
    return {"center": center.cpu(), "scale": scale.cpu(), "weight": weight.cpu(), "bias": labels.mean().cpu()}


def readout_score(features, readout):
    params = {name: value.to(features.device) for name, value in readout.items()}
    return ((features.double() - params["center"]) / params["scale"]) @ params["weight"] + params["bias"]


def direction_metrics(score, labels):
    score, labels = score.detach().cpu(), labels.detach().cpu()
    if not torch.isfinite(score).all():
        raise FloatingPointError("Non-finite rotation direction score")
    predicted = torch.where(score > 0, 1, -1)
    correct = predicted == labels
    return {
        "examples": len(labels),
        "correct": correct.sum().item(),
        "accuracy": correct.double().mean().item(),
        "by_case_accuracy": {
            str(angle): correct[labels == sign].double().mean().item()
            for angle, sign in zip(ANGLES, (-1, 1))
        },
        "families_both_correct": correct.reshape(-1, 2).all(dim=1).sum().item(),
    }


@torch.no_grad()
def evaluate(model, data, task_index, penalty):
    predictions = {split: prediction_terms(model, batch, task_index) for split, batch in data.items()}
    readout = fit_readout(predictions["train"][0], data["train"]["label"], penalty)
    metrics = {}
    for split, (features, step_nll, query_nll) in predictions.items():
        if not torch.isfinite(step_nll + query_nll):
            raise FloatingPointError(f"Non-finite rotation evaluation loss on {split}")
        metrics[split] = {
            **direction_metrics(readout_score(features, readout), data[split]["label"]),
            "one_step_nll": step_nll.item(),
            "query_nll": query_nll.item(),
        }
    return readout, metrics


def baseline_metrics(batch):
    labels = batch["label"]
    # Observation coordinates 4 and 5 are the world-frame end-effector x and y positions.
    commands = batch["probe_actions"][..., :2]
    observed_motion = batch["probe_observations"][..., 4:6].diff(dim=1)
    # The sign of the planar cross product estimates the rotation from command to motion.
    cross = (commands[..., 0] * observed_motion[..., 1] - commands[..., 1] * observed_motion[..., 0]).sum(dim=-1)
    return {
        "constant_negative": direction_metrics(torch.zeros_like(labels), labels),
        "eef_command_motion_cross_product": direction_metrics(cross, labels),
    }


def load_direction_predictor(path):
    """Load a CPU callable (issued_actions[10,7], observations[11,9]) -> signed angle in degrees."""
    path = Path(path)
    artifact = torch.load(path / "direction.pt" if path.is_dir() else path, map_location="cpu", weights_only=True)
    if artifact["schema"] != 1 or tuple(artifact["cases"]) != ANGLES:
        raise ValueError("Unknown rotation readout artifact")
    model = make_filter(artifact["model_config"], artifact["model_state_dict"], "cpu")
    task = torch.tensor([artifact["task_index"]], dtype=torch.long)
    readout = artifact["readout"]

    @torch.inference_mode()
    def direction(issued_actions, observations):
        issued_actions = np.asarray(issued_actions, dtype=np.float32)
        observations = np.asarray(observations, dtype=np.float32)
        if (issued_actions.shape != ARCHIVE_SHAPES["probe_actions"][1:]
                or observations.shape != ARCHIVE_SHAPES["probe_observations"][1:]
                or not np.isfinite(issued_actions).all() or not np.isfinite(observations).all()):
            raise ValueError("Expected 10 finite 7-D commands and 11 finite 9-D observations")
        action = torch.from_numpy(issued_actions.copy()).unsqueeze(0)
        observation = torch.from_numpy(observations.copy()).unsqueeze(0)
        posterior = filter_probe(model, action, observation, task)
        score = readout_score(posterior.mean[:, -model.dynamics_size:], readout).item()
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite rotation direction score")
        return ANGLES[int(score > 0)]

    return direction


def fit(args):
    from experiments.libero.gainhip_libero_adm_data import FULL137_CHECKPOINT, FULL137_SHA256

    checkpoint = (args.checkpoint or FULL137_CHECKPOINT).resolve(strict=True)
    checkpoint_sha256 = file_digest(checkpoint)
    if checkpoint_sha256 != FULL137_SHA256:
        raise ValueError(f"Expected the pinned Full seed 137 checkpoint bytes in {checkpoint}")
    device = torch.device(args.device)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    manifest, data, hashes = load_data(args.data, device)
    task_index = source["task_names"].index(manifest["task"])
    config = {name: source[name] for name in (
        "observation_location", "observation_scale", "observation_noise_std", "hidden_size",
    )}
    frozen = make_filter(config, source["state_dict"], device)
    frozen_head, frozen_metrics = evaluate(frozen, data, task_index, args.penalty)
    tuned = fine_tune(copy.deepcopy(frozen), data["train"], task_index, args)
    tuned_head, tuned_metrics = evaluate(tuned, data, task_index, args.penalty)
    prefer_tuned = tuned_metrics["validation"]["correct"] > frozen_metrics["validation"]["correct"]
    model, head = (tuned, tuned_head) if prefer_tuned else (frozen, frozen_head)
    selected = "fine_tuned" if prefer_tuned else "frozen"
    hashes.update(
        checkpoint_sha256=checkpoint_sha256,
        fitter_sha256=file_digest(Path(__file__)),
        filter_sha256=file_digest(Path(__file__).with_name("gainhip_libero_model.py")),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "direction.pt"
    artifact = {
        "schema": 1, "task": manifest["task"], "task_index": task_index, "cases": list(ANGLES),
        "selected": selected, "model_config": config, "readout": head, "hashes": hashes,
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }
    with NamedTemporaryFile(dir=args.output, suffix=".pt", delete=False) as temp:
        staged = Path(temp.name)
    try:
        torch.save(artifact, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    report = {
        "task": manifest["task"], "cases": list(ANGLES), "train_families": manifest["train"],
        "validation_families": manifest["validation"], "selected": selected,
        "selection": "validation direction accuracy; ties select the frozen filter",
        "frozen": frozen_metrics, "fine_tuned": tuned_metrics,
        "baselines": {split: baseline_metrics(batch) for split, batch in data.items()},
        "hashes": {**hashes, "direction_sha256": file_digest(path)}, "checkpoint": str(checkpoint),
        "fit": {"updates": args.updates, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "ridge_penalty": args.penalty, "seed": args.seed},
    }
    json_write(args.output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Collection directory or its manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional path to the pinned Full seed 137 bytes")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--penalty", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.threads) < 1:
        parser.error("Update count, batch size and thread count must be positive")
    if not all(math.isfinite(value) and value > 0 for value in (args.learning_rate, args.penalty)):
        parser.error("Learning rate and ridge penalty must be finite and positive")
    torch.set_num_threads(args.threads)
    report = fit(args)
    for name in ("frozen", "fine_tuned"):
        metrics = report[name]["validation"]
        print(f"{name}: validation {metrics['correct']}/{metrics['examples']} correct; query NLL {metrics['query_nll']:.4f}")
    print(f"Selected {report['selected']}; saved {args.output / 'direction.pt'}")


if __name__ == "__main__":
    main()
