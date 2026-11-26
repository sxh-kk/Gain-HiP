"""Fit action-conditioned response sensitivities from paired Kitchen trajectories."""

import argparse
import copy
import itertools
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import pad
import numpy as np

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint
from experiments.frankaKitchen.joint_kalman_kitchen_dual_analysis import simulator_reference
from experiments.frankaKitchen.joint_kalman_kitchen_dual_data import HISTORIES, OBSERVATION_NOISE, OUTPUT
from experiments.frankaKitchen.joint_kalman_kitchen_dual_dynamics_exp import (
    batch_inputs, evaluate, filter_two_cutoffs, fixed_queries, load_split, nll, paired_loss,
)


ARCHITECTURES = ((1, 1, False), (1, 1, True), (1, 3, True), (2, 4, True), (2, 6, True), (2, 8, True))
RESIDUAL_DYNAMICS = ((0.98, 0.20, 0.10), (0.92, 0.60, 0.24))


def context_codes(matrix, rank):
    scale = matrix.new_tensor(OBSERVATION_NOISE)
    normalized = (matrix / scale).flatten(1)
    u, _, _ = torch.linalg.svd(normalized, full_matrices=False)
    return u[:, :rank] * len(matrix) ** 0.5


def paired_coefficients(data, damping_rank, inertia_rank, interactions):
    observed = torch.cat((data["history_observed"][..., 0, :, :], data["query_observed"]), dim=3).double()
    d, i = observed.shape[:2]
    mean = observed.mean(dim=(0, 1))
    damping_mean = observed.mean(dim=1)
    damping = context_codes(damping_mean - mean, damping_rank)[:, None].expand(d, i, -1)
    by_inertia = observed - damping_mean[:, None]
    if interactions:
        inertia = context_codes(by_inertia.flatten(0, 1), inertia_rank).reshape(d, i, inertia_rank)
    else:
        inertia = context_codes(by_inertia.mean(dim=0), inertia_rank)[None].expand(d, i, -1)
    features = torch.cat((torch.ones_like(damping[..., :1]), damping, inertia), dim=-1).flatten(0, 1)
    values = observed.flatten(0, 1).flatten(1)
    fit = torch.linalg.lstsq(features, values).solution
    fitted = (features @ fit).reshape_as(observed)
    inertial_error = ((fitted - observed).diff(dim=1) / observed.new_tensor(OBSERVATION_NOISE)).square().mean()
    true_inertial = (observed.diff(dim=1) / observed.new_tensor(OBSERVATION_NOISE)).square().mean()
    return fit.T.reshape(*observed.shape[2:], -1), (inertial_error / true_inertial).sqrt().item()


def causal_features(actions, step):
    initial_opening = actions[:, :, 0, :1] / 0.22
    reference_speed = actions[:, :, 0, 5:6] / 0.30
    issued_increments = actions[:, :, :step + 1, 2] / 0.50
    return torch.cat((initial_opening, reference_speed, issued_increments), dim=-1).flatten(0, 1)


def fit_kernel(actions, coefficients, bandwidth, ridge):
    kernels = []
    for step in range(actions.shape[2]):
        x = causal_features(actions, step)
        y = coefficients[:, :, step].flatten(0, 1).flatten(1)
        k = torch.exp(-torch.cdist(x, x).square() / (2 * bandwidth**2))
        mean = y.mean(dim=0)
        weights = torch.linalg.solve(k + ridge * torch.eye(len(x), dtype=k.dtype), y - mean)
        kernels.append({"centers": x, "offset": mean, "weights": weights})
    return kernels


def encode(data, kernels, bandwidth):
    actions = torch.cat((data["history_actions"], data["query_actions"]), dim=1).double()
    predicted = []
    for step, kernel in enumerate(kernels):
        x = causal_features(actions, step)
        weights = torch.exp(-torch.cdist(x, kernel["centers"]).square() / (2 * bandwidth**2))
        coefficients = kernel["offset"] + weights @ kernel["weights"]
        predicted.append(coefficients.reshape(*actions.shape[:2], -1))
    current = torch.stack(predicted, dim=-2)
    previous = pad(current[:, :, :-1], (0, 0, 1, 0))
    timeline = torch.arange(current.shape[-2], dtype=current.dtype).expand(*current.shape[:-1])
    encoded = torch.cat((current, previous, timeline.unsqueeze(-1)), dim=-1).float()
    return {**data, "history_actions": encoded[:, :len(HISTORIES)], "query_actions": encoded[:, len(HISTORIES):]}


class PairedResponseDynamics(nn.Module):
    """Propagate deviations from a command-conditioned nominal path and response basis."""

    def __init__(self, context_size, steps, residual_dynamics, noise_ratio):
        super().__init__()
        self.state_size = 2
        self.dynamics_size = context_size
        self.initial_state_variance = (0.0, 0.17**2)
        rates = torch.tensor(residual_dynamics[:2])
        self.retention_logits = nn.Parameter(torch.logit(rates))
        self.accumulation = nn.Parameter(torch.atanh(torch.tensor(residual_dynamics[2]) / 0.6))
        self.log_response_scale = nn.Parameter(torch.zeros(context_size))
        self.mean_bias = nn.Parameter(torch.zeros(steps + 1, 2))
        self.log_noise_ratio = nn.Parameter(torch.full((2,), np.log(noise_ratio), dtype=torch.float32))
        self.register_buffer("observation_matrix", torch.eye(2))
        self.register_buffer("observation_noise", torch.diag(torch.tensor(OBSERVATION_NOISE, dtype=torch.float32).square()))

    def predict(self, mean, covariance, action):
        features = 2 * (1 + self.dynamics_size)
        now = action[..., :features].unflatten(-1, (2, 1 + self.dynamics_size))
        before = action[..., features:2 * features].unflatten(-1, (2, 1 + self.dynamics_size))
        time = action[..., -1].long()
        retain, decay = self.retention_logits.sigmoid().unbind()
        zero = torch.zeros_like(retain)
        matrix = torch.stack((retain, 0.6 * self.accumulation.tanh(), zero, decay)).reshape(2, 2)
        bias = 0.025 * self.mean_bias.tanh()
        bias = torch.cat((torch.zeros_like(bias[:1]), bias[1:]), dim=0)
        nominal = now[..., 0] + bias[time + 1] - (before[..., 0] + bias[time]) @ matrix.T
        sensitivity_scale = self.log_response_scale.clamp(-0.85, 0.85).exp()
        sensitivity = (now[..., 1:] - matrix @ before[..., 1:]) * sensitivity_scale
        next_state = mean[..., :2] @ matrix.T + nominal + (
            sensitivity @ mean[..., 2:].unsqueeze(-1)
        ).squeeze(-1)
        q = torch.diag(self.observation_noise.diagonal() * self.log_noise_ratio.clamp(-2.3, 0.7).exp().square())
        return predict_joint(mean, covariance, next_state, matrix.expand(len(mean), -1, -1), sensitivity, q)

    def observation_distribution(self, mean, covariance):
        variance = covariance.diagonal(dim1=-2, dim2=-1)[..., :2] + self.observation_noise.diagonal()
        return mean[..., :2], variance


def validation_score(metrics):
    mixed = metrics["6"]["mixed"]["response_error_relative_to_prior"]
    pulse = metrics["6"]["pulse"]["response_error_relative_to_prior"]
    return 0.25 * mixed["damping"] + 0.25 * mixed["inertia"] + 0.5 * pulse["inertia"]


def choose_architecture(train, validation):
    action = torch.cat((train["history_actions"], train["query_actions"]), dim=1).double()
    scanned = []
    best = None
    for damping, inertia, interactions in ARCHITECTURES:
        coefficients, capacity = paired_coefficients(train, damping, inertia, interactions)
        architecture_best = float("inf")
        for bandwidth, ridge in itertools.product((0.55, 1.05), (0.025, 0.12)):
            kernel = fit_kernel(action, coefficients, bandwidth, ridge)
            validation_input = encode(validation, kernel, bandwidth)
            for residual, noise in itertools.product(RESIDUAL_DYNAMICS, (0.25, 0.6)):
                model = PairedResponseDynamics(damping + inertia, action.shape[-2], residual, noise)
                metrics, _ = evaluate(model, validation_input)
                score = validation_score(metrics)
                setting = {
                    "damping_rank": damping, "inertia_rank": inertia, "keep_interactions": interactions,
                    "kernel_bandwidth": bandwidth, "kernel_ridge": ridge,
                    "residual_dynamics": residual, "noise_ratio": noise, "selection_score": score,
                    "training_inertia_reconstruction_error_ratio": capacity,
                    "validation_six_feedback": {h: m["response_error_relative_to_prior"] for h, m in metrics["6"].items()},
                }
                scanned.append(setting)
                architecture_best = min(architecture_best, score)
                if best is None or score < best[0]["selection_score"]:
                    best = setting, kernel, model
        print(f"Ranks {damping}+{inertia}, interactions={interactions}, "
              f"training inertia residual {capacity:.3f}, validation score {architecture_best:.3f}", flush=True)
    return best, scanned


def fit_online(model, train, validation, epochs):
    generator = torch.Generator().manual_seed(75195)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=1e-4)
    profiles = train["history_actions"].shape[0]
    best_score = float("inf")
    validation_log = []
    for epoch in range(epochs + 1):
        if epoch:
            for subset in torch.randperm(profiles, generator=generator).split(4):
                actions, obs, query, target, shape = batch_inputs(train, subset)
                step3, step6, mean, var = filter_two_cutoffs(model, actions, obs)
                mean3, var3 = fixed_queries(model, step3, query, shape)
                mean6, var6 = fixed_queries(model, step6, query, shape)
                loss = (nll(mean, var, obs) + 0.35 * nll(mean3, var3, target)
                        + 0.65 * nll(mean6, var6, target) + 1.15 * paired_loss(mean6, target))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss in joint calibration")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
        if epoch % 4 == 0 or epoch == epochs:
            metrics, _ = evaluate(model, validation)
            score = validation_score(metrics)
            log = {"epoch": epoch, "score": score, "six_feedback": {
                h: m["response_error_relative_to_prior"] for h, m in metrics["6"].items()
            }}
            validation_log.append(log)
            print(f"Joint calibration {epoch}/{epochs} {log['six_feedback']}", flush=True)
            if score < best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
    model.load_state_dict(best_state)
    return best_epoch, validation_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUTPUT / "ramp_followup")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    train = load_split(args.data_dir / "train_data.npz")
    validation = load_split(args.data_dir / "validation_data.npz")
    (setting, kernels, model), scanned = choose_architecture(train, validation)
    bw = setting["kernel_bandwidth"]
    print(f"Frozen basis selection: {setting}", flush=True)
    selected, fit_log = fit_online(model, encode(train, kernels, bw), encode(validation, kernels, bw), args.epochs)

    test_path = args.data_dir / "test_data.npz"
    test = load_split(test_path)
    metrics, arrays = evaluate(model, encode(test, kernels, bw))
    out = args.data_dir / "paired_response"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"setting": setting, "kernels": kernels, "model_state_dict": model.state_dict(),
                "selected_epoch": selected}, out / "model.ckpt")
    np.savez_compressed(out / "test_forecasts.npz", **arrays)
    result = {
        "selected_pretraining": setting, "validation_search": scanned, "joint_calibration": fit_log,
        "selected_joint_epoch": selected, "test": metrics, "known_simulator_reference": simulator_reference(test_path),
        "elapsed_seconds": perf_counter() - started,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"test_six_feedback": metrics["6"], "ref_six_feedback": result["known_simulator_reference"]["6"],
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
