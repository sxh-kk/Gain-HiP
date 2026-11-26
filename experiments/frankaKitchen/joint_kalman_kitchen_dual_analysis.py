"""Quantify response accuracy and diagnose missing inertia transfer in the dual Kitchen run."""

import json

import numpy as np
import torch
from torch import nn

from experiments.frankaKitchen.joint_kalman_kitchen_dual_data import HISTORIES, OBSERVATION_NOISE, OUTPUT
from experiments.frankaKitchen.joint_kalman_kitchen_dual_dynamics_exp import DualDynamics, load_split, paired_loss


AXES = ("damping", "inertia")
SEEDS = (137, 263, 509)


def response_ratios(predicted, target):
    error = (predicted - target) / OBSERVATION_NOISE
    target = target / OBSERVATION_NOISE
    return np.stack([
        np.sqrt(np.mean(np.diff(error, axis=axis) ** 2, axis=(0, 1, 2, 4, 5, 6, 7))
                / np.mean(np.diff(target, axis=axis) ** 2))
        for axis in (0, 1)
    ], axis=-1)


def simulator_reference(path):
    """Compare against a likelihood over the known physical grid and speed variants."""
    with np.load(path) as data:
        truth = data["true_history_state"]
        observed = data["observed_history_state"]
        query = data["true_query_state"]
    d, i, p, h, v, t, n = truth.shape
    target = query[:, :, :, None, None]
    templates = truth.reshape(d * i, p, h, v, t, n).transpose(1, 2, 0, 3, 4, 5)
    input_history = observed.reshape(d * i, p, h, v, t, n).transpose(1, 2, 0, 3, 4, 5)
    query_by_context = query.reshape(d * i, p, *query.shape[-3:]).transpose(1, 0, 2, 3, 4)
    scores = {}
    for steps in (3, 6):
        difference = (
            input_history[:, :, :, :, None, None, :steps] - templates[:, :, None, None, :, :, :steps]
        ) / OBSERVATION_NOISE
        log_weights = -0.5 * np.square(difference).sum(axis=(-1, -2))
        weights = np.exp(log_weights - log_weights.max(axis=(-1, -2), keepdims=True)).sum(axis=-1)
        posterior = weights / weights.sum(axis=-1, keepdims=True)
        prediction = np.einsum("phcvi,piqts->cphvqts", posterior, query_by_context).reshape(
            d, i, p, h, v, *query.shape[-3:],
        )
        scores[str(steps)] = dict(zip(HISTORIES, response_ratios(prediction, target).tolist()))
    return scores


def predict_known_contexts(model, codes, actions):
    d, i, _ = codes.shape
    profiles, queries, steps, _ = actions.shape
    context = codes[:, :, None, None].expand(d, i, profiles, queries, 2)
    state = actions.new_zeros((d, i, profiles, queries, 2))
    path = []
    for action in actions.unbind(dim=-2):
        _, state, _ = model.step_terms(state, context, action.expand(d, i, -1, -1, -1))
        path.append(state)
    return torch.stack(path, dim=-2)


def context_capacity(model_path, data):
    """Fit the latent on half the evaluation queries for diagnosis only."""
    truth = data["query_truth"]
    d, i, profiles, _, _, _ = truth.shape
    actions = data["query_actions"]
    model = DualDynamics(actions.shape[-1])
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)
    predicted = torch.empty_like(truth)
    scale = truth.new_tensor(OBSERVATION_NOISE)
    for parity in (0, 1):
        train = torch.arange(parity, profiles, 2)
        validation = torch.arange(1 - parity, profiles, 2)
        code = nn.Parameter(torch.zeros(d, i, 2))
        optimizer = torch.optim.LBFGS([code], max_iter=100, line_search_fn="strong_wolfe")
        target = truth[:, :, train]

        def loss():
            optimizer.zero_grad()
            mean = predict_known_contexts(model, code, actions[train])
            error = ((mean - target) / scale).square().mean()
            value = 0.15 * error + paired_loss(mean, target) + 0.001 * code.square().mean()
            value.backward()
            return value

        optimizer.step(loss)
        with torch.no_grad():
            predicted[:, :, validation] = predict_known_contexts(model, code, actions[validation])
    return response_ratios(predicted.numpy()[:, :, :, None, None], truth.numpy()[:, :, :, None, None])[0].tolist()


def pooled_response(directory):
    predictions = []
    for seed in SEEDS:
        with np.load(directory / f"seed-{seed}" / "test_forecasts.npz") as data:
            predictions.append(data["query_mean"])
            truth = data["query_truth"]
    predictions = np.stack(predictions)
    errors = (predictions - truth) / OBSERVATION_NOISE
    scaled_truth = truth / OBSERVATION_NOISE
    rng = np.random.default_rng(62773)
    n = truth.shape[2]
    resampled = rng.integers(0, n, size=(4000, n))
    summaries = {}
    for a, label in enumerate(AXES):
        squared_error = np.diff(errors, axis=a + 2) ** 2
        profile_error = squared_error.mean(axis=(0, 2, 3, 6, 7, 8, 9))
        baseline = (np.diff(scaled_truth, axis=a) ** 2).mean(axis=(0, 1, 3, 4, 5, 6, 7))
        ratio = np.sqrt(profile_error.mean(axis=1) / baseline.mean())
        sampled = np.sqrt(profile_error[:, resampled].mean(axis=2) / baseline[resampled].mean(axis=1)[None, :, None])
        interval = np.quantile(sampled, [0.025, 0.975], axis=1)
        summaries[label] = {
            str(step): {
                h: {"ratio": float(ratio[t, k]), "profile_bootstrap_95": interval[:, t, k].tolist()}
                for k, h in enumerate(HISTORIES)
            } for t, step in enumerate((0, 3, 6))
        }
    return summaries


def main():
    torch.set_num_threads(1)
    target = load_split(OUTPUT / "test_data.npz")
    result = {
        "axes": AXES,
        "pooled_three_seeds": pooled_response(OUTPUT),
        "known_simulator_reference": {
            s: simulator_reference(OUTPUT / f"{s}_data.npz") for s in ("validation", "test")
        },
        "privileged_cross_fit_latent_only_diagnostic": {
            "first_model_seed137": context_capacity(OUTPUT / "seed-137" / "model.ckpt", target),
            "paired_calibration_seed137": context_capacity(
                OUTPUT / "paired_calibration" / "seed-137" / "model.ckpt", target,
            ),
        },
    }
    output = OUTPUT / "summary.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
