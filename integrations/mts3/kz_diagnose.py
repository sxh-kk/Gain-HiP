"""Diagnose K^z with frozen weights and paired predictions from the same prior."""

import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.worldModels.gaussianTransformations.state_gain import covariance_features
from experiments.frankaKitchen.kz_exp import (
    DATA_PATH,
    GAP_STEPS,
    POSITION_CHANNELS,
    ROOT,
    build_model,
    decode_beliefs,
    sample_split,
)
from utils.Losses import rmse


def collect_beliefs(model, split, context_steps, noise_std, device):
    observations, actions = (tensor.to(device) for tensor in split[:2])
    channels = list(POSITION_CHANNELS)
    noisy = observations.clone()
    noisy[:, context_steps:, channels] += noise_std * torch.randn_like(
        noisy[:, context_steps:, channels]
    )
    first_restored_step = (context_steps + observations.shape[1]) // 2
    valid = torch.ones_like(observations[..., :1], dtype=torch.bool)
    valid[:, first_restored_step - GAP_STEPS:first_restored_step] = False
    scored = valid[0, :, 0].clone()
    scored[:context_steps] = False
    priors, posteriors = [], []

    def record_update(_module, inputs, output):
        priors.append(inputs[:2])
        posteriors.append(output)

    hook = model._obsUpdate.register_forward_hook(record_update)
    try:
        _, _, dynamics_mean, dynamics_cov = model(noisy, actions, valid, context_steps, latent=True)
    finally:
        hook.remove()
    return SimpleNamespace(
        observations=observations,
        noisy=noisy,
        actions=actions,
        scored=scored,
        priors=priors,
        posteriors=posteriors,
        first_restored_step=first_restored_step,
        dynamics_mean=dynamics_mean,
        dynamics_cov=dynamics_cov,
    )


def scored_means(beliefs, scored):
    return torch.stack([mean for mean, _ in beliefs], dim=1)[:, scored]


def fit_shared_readout(states):
    channels = list(POSITION_CHANNELS)
    before = scored_means(states.priors, states.scored)
    after = scored_means(states.posteriors, states.scored)
    positions = states.observations[:, states.scored][..., channels]
    inputs = torch.cat((before, after), dim=0).flatten(0, 1).to("cpu", torch.float64)
    targets = torch.cat((positions, positions), dim=0).flatten(0, 1).to("cpu", torch.float64)

    center = inputs.mean(dim=0)
    scale = inputs.std(dim=0, unbiased=False).clamp_min(1e-6)
    target_center = targets.mean(dim=0)
    standardized = (inputs - center) / scale
    n_samples = inputs.shape[0]
    regularizer = 1e-3 * torch.eye(inputs.shape[1], dtype=inputs.dtype)
    weights = torch.linalg.solve(
        standardized.T @ standardized / n_samples + regularizer,
        standardized.T @ (targets - target_center) / n_samples,
    )

    def predict(means):
        standardized_means = (means.to("cpu", torch.float64) - center) / scale
        return standardized_means @ weights + target_center

    return predict


def compare(reference, skipped, updated):
    skip_mse = (reference - skipped).square().flatten(1).mean(dim=1)
    update_mse = (reference - updated).square().flatten(1).mean(dim=1)
    return {
        "gain_off_rmse": skip_mse.mean().sqrt().item(),
        "gain_on_rmse": update_mse.mean().sqrt().item(),
        "fraction_of_sequences_improved": (update_mse < skip_mse).float().mean().item(),
    }


def next_position(model, belief, states, step):
    mean, covariance = belief
    next_mean, next_cov = model._state_predict(
        [mean, states.actions[:, step], states.dynamics_mean],
        [covariance, states.dynamics_cov],
    )
    return model._obsDec(next_mean, covariance_features(next_cov))[0]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "kz" / "model.ckpt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "kz" / "paired_metrics.json")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    torch.manual_seed(run["seed"])
    generator = torch.Generator().manual_seed(run["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with args.data.open("rb") as source:
        data = pickle.load(source)
    train = sample_split(data, "train", run["train_sequences"], run["steps"], generator)
    test = sample_split(data, "test", run["test_sequences"], run["steps"], generator)
    del data

    context_steps = run["context_steps"]
    model = build_model(train[0].shape[-1], train[1].shape[-1], context_steps, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    noise_std = 0.05
    training_beliefs = collect_beliefs(model, train, context_steps, noise_std, device)
    readout = fit_shared_readout(training_beliefs)
    del training_beliefs
    states = collect_beliefs(model, test, context_steps, noise_std, device)

    channels = list(POSITION_CHANNELS)
    reference = states.observations[:, states.scored][..., channels]
    native_before = decode_beliefs(model, states.priors)[:, states.scored][..., channels]
    native_after = decode_beliefs(model, states.posteriors)[:, states.scored][..., channels]
    shared_before = readout(scored_means(states.priors, states.scored))
    shared_after = readout(scored_means(states.posteriors, states.scored))

    restored = states.first_restored_step
    next_reference = states.observations[:, restored + 1, channels]
    next_without = next_position(model, states.priors[restored], states, restored)[:, channels]
    next_with = next_position(model, states.posteriors[restored], states, restored)[:, channels]

    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "readout_train_sequences": len(train[0]),
        "test_sequences": len(test[0]),
        "noise_std": noise_std,
        "context_steps": context_steps,
        "first_restored_step": restored,
        "position_channels": POSITION_CHANNELS,
        "same_frame_original_decoder": compare(reference, native_before, native_after),
        "same_frame_shared_readout": compare(reference.cpu(), shared_before, shared_after),
        "noisy_observation_rmse": rmse(reference, states.noisy[:, states.scored][..., channels]).item(),
        "paired_next_frame_at_recovery": compare(next_reference, next_without, next_with),
    }
    summary = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
