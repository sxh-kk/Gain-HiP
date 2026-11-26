"""Run a local K^z experiment on the official MTS3 Franka Kitchen data."""

import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from agent.worldModels.gaussianTransformations.state_gain import StateGainUpdate, covariance_features
from agent.worldModels.hipRSSM import hipRSSM
from utils.Losses import gaussian_nll, rmse


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "dataFolder" / "mts3_datasets_processed" / "kitchenData.pkl"
MODEL_CONFIG = Path(__file__).with_name("conf") / "model" / "default_hiprssm.yaml"
POSITION_CHANNELS = tuple(range(9)) + (22,)  # Robot joint positions and microwave door angle.
GAP_STEPS = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "kz")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=256)
    parser.add_argument("--test-limit", type=int, default=64)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--context-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.train_limit, args.test_limit) < 1:
        parser.error("epochs, batch size, and split limits must be positive")
    if args.context_steps < 2 or args.steps < args.context_steps + 2 * GAP_STEPS:
        parser.error("use at least two context observations and ten more steps for recovery evaluation")
    return args


def config_namespace(values):
    return SimpleNamespace(**{
        key: config_namespace(value) if isinstance(value, dict) else value
        for key, value in values.items()
    })


def sample_split(data, split, limit, steps, generator):
    obs = data[f"{split}_obs"]
    if steps > obs.shape[1]:
        raise ValueError(f"{split} sequences contain at most {obs.shape[1]} steps")
    indices = torch.randperm(obs.shape[0], generator=generator)[:limit]
    return tuple(torch.as_tensor(data[f"{split}_{key}"], dtype=torch.float32)[indices, :steps]
                 for key in ("obs", "act", "targets"))


def train(model, split, args, device):
    loader = DataLoader(TensorDataset(*split), batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    score_from = args.context_steps - 1
    losses = []
    for epoch in range(args.epochs):
        total_loss = 0.0
        for observations, actions, targets in loader:
            observations, actions, targets = (tensor.to(device) for tensor in (observations, actions, targets))
            valid = torch.rand_like(observations[..., :1]) > 0.15
            valid[:, :args.context_steps] = True

            optimizer.zero_grad(set_to_none=True)
            mean, variance = model(observations, actions, valid, context_len=args.context_steps)
            loss = gaussian_nll(
                targets[:, score_from:], mean[:, score_from:], variance[:, score_from:].clone()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * observations.shape[0]
        losses.append(total_loss / len(loader.dataset))
        print(f"Epoch {epoch + 1}/{args.epochs}: next-position NLL {losses[-1]:.4f}", flush=True)
    return losses


def decode_beliefs(model, beliefs):
    means = torch.stack([mean for mean, _ in beliefs], dim=1)
    covariances = torch.stack([covariance_features(cov) for _, cov in beliefs], dim=1)
    return model._obsDec(means, covariances)[0]


@torch.no_grad()
def evaluate(model, split, args, device):
    model.eval()
    observations, actions, targets = (tensor.to(device) for tensor in split)
    gap_start = (args.context_steps + args.steps) // 2 - GAP_STEPS
    resume_at = gap_start + GAP_STEPS
    recovery = slice(resume_at, resume_at + GAP_STEPS)
    channels = list(POSITION_CHANNELS)
    valid = torch.ones_like(observations[..., :1], dtype=torch.bool)
    valid[:, gap_start:resume_at] = False
    skip = valid.clone()
    skip[:, resume_at:] = False
    scored = valid.squeeze(-1).clone()
    scored[:, :args.context_steps] = False

    # Paired noise draws and a clean context shared by the gain-on and gain-off runs.
    noise = torch.randn_like(observations[:, args.context_steps:, channels])
    traces = []
    noise_results = {}
    skipped_observation_max_change = 0.0
    for noise_std in (0.0, 0.05, 0.15):
        noisy = observations.clone()
        noisy[:, args.context_steps:, channels] += noise_std * noise
        traces.clear()
        hook = model._obsUpdate.register_forward_hook(
            lambda _module, inputs, output: traces.append((inputs, output))
        )
        try:
            forecast, _ = model(noisy, actions, valid, context_len=args.context_steps)
        finally:
            hook.remove()

        prior = decode_beliefs(model, [inputs[:2] for inputs, _ in traces])
        posterior = decode_beliefs(model, [output for _, output in traces])
        skipped_forecast, _ = model(noisy, actions, skip, context_len=args.context_steps)
        reference = observations[..., channels][scored]
        next_reference = targets[:, recovery, channels]
        noise_results[str(noise_std)] = {
            "same_frame_prior_rmse": rmse(reference, prior[..., channels][scored]).item(),
            "same_frame_posterior_rmse": rmse(reference, posterior[..., channels][scored]).item(),
            "recovery_next_frame_gain_on_rmse": rmse(next_reference, forecast[:, recovery, channels]).item(),
            "recovery_next_frame_gain_off_rmse": rmse(
                next_reference, skipped_forecast[:, recovery, channels]
            ).item(),
        }
        for inputs, output in traces[gap_start:resume_at]:
            prior_mean, prior_cov = inputs[:2]
            posterior_mean, posterior_cov = output
            mean_change = (posterior_mean - prior_mean).abs().max().item()
            cov_change = (covariance_features(posterior_cov) - covariance_features(prior_cov)).abs().max().item()
            skipped_observation_max_change = max(skipped_observation_max_change, mean_change, cov_change)

    prior_mean, prior_cov, obs_mean, obs_var, obs_valid = traces[resume_at][0]
    prior_trace = (prior_cov[0] + prior_cov[1]).sum(dim=-1)
    covariance_reduction = {}
    for scale in (1.0, 4.0, 16.0):
        _, posterior_cov = model._obsUpdate(prior_mean, prior_cov, obs_mean, obs_var * scale, obs_valid)
        posterior_trace = (posterior_cov[0] + posterior_cov[1]).sum(dim=-1)
        covariance_reduction[str(scale)] = (prior_trace - posterior_trace).mean().item()

    return {
        "noise_sweep": noise_results,
        "masked_update_max_change": skipped_observation_max_change,
        "observation_variance_scale_vs_covariance_trace_reduction": covariance_reduction,
    }


def build_model(obs_dim, action_dim, context_steps, device):
    config = config_namespace(yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8")))
    config.hiprssm.context_len = context_steps
    model = hipRSSM(input_shape=[obs_dim], action_dim=action_dim, config=config)
    model._obsUpdate = StateGainUpdate()
    return model.to(device)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    generator = torch.Generator().manual_seed(args.seed)
    # The default input is the dataset published by the MTS3 authors.
    with args.data.open("rb") as source:
        data = pickle.load(source)
    train_split = sample_split(data, "train", args.train_limit, args.steps, generator)
    test_split = sample_split(data, "test", args.test_limit, args.steps, generator)
    del data

    model = build_model(train_split[0].shape[-1], train_split[1].shape[-1], args.context_steps, device)

    print(
        f"{device}: {len(train_split[0])} training sequences, "
        f"{len(test_split[0])} test sequences, {args.steps} steps each",
        flush=True,
    )
    losses = train(model, train_split, args, device)
    metrics = evaluate(model, test_split, args, device)
    metrics["run"] = {
        "device": str(device),
        "seed": args.seed,
        "train_sequences": len(train_split[0]),
        "test_sequences": len(test_split[0]),
        "steps": args.steps,
        "context_steps": args.context_steps,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "position_channels": POSITION_CHANNELS,
    }
    metrics["training_next_frame_nll"] = losses
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "run": metrics["run"]},
        args.output_dir / "model.ckpt",
    )
    summary = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
