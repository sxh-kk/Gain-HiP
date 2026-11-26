"""Learn two latent dynamics coordinates and test matched physical query responses."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint
from experiments.frankaKitchen.joint_kalman_kitchen_dual_data import (
    HISTORIES,
    OBSERVATION_NOISE,
    OBSERVATION_SCALES,
    OUTPUT,
)
from experiments.joint_kalman_learn_exp import filter_history, forecast_from_belief


class DualDynamics(nn.Module):
    """Learn an action-conditioned state map and two context sensitivities."""

    def __init__(self, action_size, width=48):
        super().__init__()
        self.state_size = 2
        self.dynamics_size = 2
        self.initial_state_variance = (0.0, 0.17**2)
        self.hidden = nn.Linear(2 + action_size, width)
        self.outputs = nn.Linear(width, 6)
        self.log_process_std = nn.Parameter(torch.tensor([0.03, 0.08]).log())
        self.register_buffer("base", torch.tensor([[1.0, 0.35], [0.0, 0.75]]))
        self.register_buffer("observation_matrix", torch.eye(2))
        self.register_buffer("observation_noise", torch.diag(torch.tensor(OBSERVATION_NOISE, dtype=torch.float32).square()))
        with torch.no_grad():
            self.outputs.weight.mul_(0.28)
            self.outputs.bias.zero_()

    def step_terms(self, state, context, action):
        hidden = torch.tanh(self.hidden(torch.cat((state, action), dim=-1)))
        coefficients = self.outputs(hidden).unflatten(-1, (2, 3))
        nominal = state @ self.base.T + coefficients[..., 0]
        sensitivity = coefficients[..., 1:]
        mean = nominal + (sensitivity @ context.unsqueeze(-1)).squeeze(-1)
        return hidden, mean, sensitivity

    def predict(self, mean, covariance, action):
        state, context = mean.split(2, dim=-1)
        hidden, next_state, sensitivity = self.step_terms(state, context, action)
        output_weights = self.outputs.weight.unflatten(0, (2, 3))
        context_weights = torch.einsum("zlh,bl->bzh", output_weights[:, 1:], context)
        slopes = (output_weights[:, 0] + context_weights) * (1.0 - hidden.square()).unsqueeze(-2)
        jacobian = self.base + slopes @ self.hidden.weight[:, :2]
        process_noise = torch.diag(self.log_process_std.exp().clamp(0.004, 0.35).square())
        return predict_joint(mean, covariance, next_state, jacobian, sensitivity, process_noise)

    def observation_distribution(self, mean, covariance):
        variance = covariance.diagonal(dim1=-2, dim2=-1)[..., :2] + self.observation_noise.diagonal()
        return mean[..., :2], variance


def load_split(path):
    with np.load(path) as data:
        action = torch.from_numpy(data["action_features"]).float()
        return {
            "history_actions": action[:, :len(HISTORIES)],
            "query_actions": action[:, len(HISTORIES):],
            "history_observed": torch.from_numpy(data["observed_history_state"]).float(),
            "query_observed": torch.from_numpy(data["observed_query_state"]).float(),
            "query_truth": torch.from_numpy(data["true_query_state"]).float(),
        }


def response_codes(data):
    """Initialize factor-aligned codes from paired training responses."""
    noise = data["history_observed"].new_tensor(OBSERVATION_NOISE)
    histories = (data["history_observed"][:, :, :, 1, 0] / noise).flatten(2)
    queries = (data["query_observed"] / noise).flatten(2)
    responses = torch.cat((histories, queries), dim=-1)
    factors = []
    for axis in (1, 0):
        marginal = responses.mean(dim=axis)
        centered = marginal - marginal.mean(dim=0)
        projection = torch.linalg.svd(centered, full_matrices=False).U[:, 0]
        factors.append((projection - projection.mean()) / projection.std(unbiased=False))
    return torch.stack(torch.meshgrid(*factors, indexing="ij"), dim=-1)


def pretrain(model, data, epochs, generator, anchors):
    """Fit one-step dynamics with free training-context codes shared across matched commands."""
    histories = data["history_observed"]
    queries = data["query_observed"]
    d, i, p, h, v, t, _ = histories.shape
    h_actions = data["history_actions"].reshape(1, 1, p, h, 1, t, -1).expand(d, i, p, h, v, t, -1)
    q_actions = data["query_actions"].expand(d, i, -1, -1, -1, -1)
    histories = histories.reshape(d * i, -1, t, 2)
    queries = queries.reshape(d * i, -1, t, 2)
    observed = torch.cat((histories, queries), dim=1)
    action = torch.cat((h_actions.reshape(d * i, -1, t, h_actions.shape[-1]),
                        q_actions.reshape(d * i, -1, t, q_actions.shape[-1])), dim=1)
    context_ids = torch.arange(d * i)[:, None, None].expand(*observed.shape[:-1])
    previous = pad(observed[..., :-1, :], (0, 0, 1, 0))
    keep = torch.ones_like(context_ids, dtype=torch.bool)
    perturbed_rows = torch.arange(p * h * v).reshape(p, h, v)[..., 1].flatten()
    keep[:, perturbed_rows, 0] = False
    previous, action, target, context_ids = previous[keep], action[keep], observed[keep], context_ids[keep]
    parameters = list(model.parameters())
    if anchors is None:
        codes = nn.Parameter(torch.randn(d * i, 2, generator=generator))
        parameters.append(codes)
    else:
        latent = anchors.flatten(0, 1)
    optimizer = torch.optim.AdamW(parameters, lr=0.003, weight_decay=1e-5)
    identity = torch.eye(2)
    for epoch in range(epochs):
        running_loss = 0.0
        for idx in torch.randperm(len(target), generator=generator).split(1536):
            if anchors is None:
                centered = codes - codes.mean(dim=0)
                factor = torch.linalg.cholesky(centered.T @ centered / len(codes) + 1e-4 * identity)
                latent = torch.linalg.solve_triangular(factor, centered.T, upper=False).T
            predicted = model.step_terms(previous[idx], latent[context_ids[idx]], action[idx])[1]
            loss = (predicted - target[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 3.0)
            optimizer.step()
            running_loss += loss.item() * len(idx)
        if epoch + 1 in (epochs // 2, epochs):
            print(f"Pretrain {epoch + 1}/{epochs} one-step MSE {running_loss / len(target):.5f}", flush=True)


def batch_inputs(data, profiles):
    histories = data["history_observed"][:, :, profiles]
    d, i, p, h, v, t, _ = histories.shape
    actions = data["history_actions"][profiles].reshape(1, 1, p, h, 1, t, -1)
    actions = actions.expand(d, i, p, h, v, t, -1)
    query_actions = data["query_actions"][profiles]
    q, _, a = query_actions.shape[-3:]
    query_actions = query_actions.reshape(1, 1, p, 1, 1, q, t, a)
    query_actions = query_actions.expand(d, i, p, h, v, q, t, a)
    query_target = data["query_observed"][:, :, profiles, None, None]
    return (
        actions.reshape(-1, t, a), histories.reshape(-1, t, 2), query_actions.reshape(-1, q, t, a),
        query_target, (d, i, p, h, v, q, t, 2),
    )


def filter_two_cutoffs(model, actions, observations):
    snapshots = []

    def capture(prior_mean, prior_covariance, mean, covariance, kz, kl, innovation):
        snapshots.append((mean, covariance))

    prior_mean, prior_covariance, step_mean, step_variance = filter_history(
        model, actions, observations, on_update=capture,
    )
    return snapshots[2], (prior_mean, prior_covariance), step_mean, step_variance


def fixed_queries(model, belief, actions, shape):
    mean, covariance = belief
    candidates = actions.shape[1]
    reset_mean = pad(mean[..., 2:], (2, 0)).repeat_interleave(candidates, dim=0)
    reset_cov = pad(covariance[..., 2:, 2:], (2, 0, 2, 0)).repeat_interleave(candidates, dim=0)
    forecast, variance = forecast_from_belief(model, reset_mean, reset_cov, actions.flatten(0, 1))
    return forecast.reshape(shape), variance.reshape(shape)


def nll(prediction, variance, target):
    return 0.5 * (((prediction - target).square() / variance) + variance.log()).mean()


def paired_loss(prediction, target):
    scaled_residual = (prediction - target) / prediction.new_tensor(OBSERVATION_NOISE)
    scaled_target = target / prediction.new_tensor(OBSERVATION_NOISE)
    losses = []
    for axis in (0, 1):
        normalization = scaled_target.diff(dim=axis).square().mean().clamp_min(1e-4)
        losses.append(scaled_residual.diff(dim=axis).square().mean() / normalization)
    return 0.5 * (losses[0] + losses[1])


def response_errors(predictions, truth):
    scale = predictions.new_tensor(OBSERVATION_NOISE)
    residual = (predictions - truth) / scale
    truth = truth / scale
    results = []
    for axis in (0, 1):
        difference_error = residual.diff(dim=axis)
        difference_truth = truth.diff(dim=axis)
        mse_prediction = difference_error.square().mean(dim=(0, 1, 2, 4, 5, 6, 7))
        mse_prior = difference_truth.square().mean().clamp_min(1e-8)
        results.append((mse_prediction / mse_prior).sqrt())
    return torch.stack(results, dim=-1)


@torch.no_grad()
def evaluate(model, data):
    profiles = torch.arange(data["history_actions"].shape[0])
    actions, history, queries, _, shape = batch_inputs(data, profiles)
    step3, step6, _, _ = filter_two_cutoffs(model, actions, history)
    joint_size = model.state_size + model.dynamics_size
    initial_mean = actions.new_zeros((len(actions), joint_size))
    prior_variances = (*model.initial_state_variance, *((1.0,) * model.dynamics_size))
    initial_cov = torch.diag(actions.new_tensor(prior_variances)).expand(len(actions), -1, -1)
    predictions, variances = [], []
    scores = {}
    reference = data["query_truth"][:, :, :, None, None]
    scale = actions.new_tensor(OBSERVATION_SCALES)
    for step, belief in zip((0, 3, 6), ((initial_mean, initial_cov), step3, step6)):
        mean, variance = fixed_queries(model, belief, queries, shape)
        physical_variance = variance - model.observation_noise.diagonal()
        if not torch.isfinite(mean).all() or (physical_variance < 0).any():
            raise FloatingPointError("Invalid dual dynamics forecast")
        residual = mean - reference
        band = 1.959963984540054 * physical_variance.sqrt()
        rmse = residual.square().mean(dim=(0, 1, 2, 4, 5, 6)).sqrt() * scale
        coverage = (residual.abs() <= band).float().mean(dim=(0, 1, 2, 4, 5, 6))
        width = 2.0 * band.mean(dim=(0, 1, 2, 4, 5, 6)) * scale
        eigen = torch.linalg.eigvalsh(belief[1][..., 2:, 2:]).reshape(*shape[:5], model.dynamics_size)
        response = response_errors(mean, reference)
        scores[str(step)] = {
            label: {
                "response_error_relative_to_prior": dict(zip(("damping", "inertia"), response[h].tolist())),
                "trajectory_state_rmse_angle_rad_speed_rad_s": rmse[h].tolist(),
                "query_95_coverage_angle_speed": coverage[h].tolist(),
                "query_95_width_angle_rad_speed_rad_s": width[h].tolist(),
                "mean_context_covariance_eigenvalues": eigen.mean(dim=(0, 1, 2, 4))[h].tolist(),
            }
            for h, label in enumerate(HISTORIES)
        }
        predictions.append(mean.numpy())
        variances.append(physical_variance.numpy())
    arrays = {
        "query_mean": np.stack(predictions), "query_physical_variance": np.stack(variances),
        "query_truth": reference.numpy(), "stage": np.array([0, 3, 6]),
        "posterior_mean_after_3": step3[0].numpy(), "posterior_covariance_after_3": step3[1].numpy(),
        "posterior_mean_after_6": step6[0].numpy(), "posterior_covariance_after_6": step6[1].numpy(),
    }
    return scores, arrays


def calibrate_paired_rollouts(model, data, anchors, generator):
    """Fit multi-step responses at matched states using observation-derived training codes."""
    observed = torch.cat((data["history_observed"][..., 0, :, :], data["query_observed"]), dim=3)
    actions = torch.cat((data["history_actions"], data["query_actions"]), dim=1)
    d, i, profiles, branches, steps, _ = observed.shape
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=1e-5)
    for epoch in range(100):
        for p in torch.randperm(profiles, generator=generator).split(3):
            target = observed[:, :, p]
            context = anchors[:, :, None, None].expand(d, i, len(p), branches, 2)
            state = target.new_zeros((*target.shape[:-2], 2))
            sequence = []
            for step in range(steps):
                features = actions[p, :, step].expand(d, i, -1, -1, -1)
                _, state, _ = model.step_terms(state, context, features)
                sequence.append(state)
            predicted = torch.stack(sequence, dim=-2)
            residual = (predicted - target) / target.new_tensor(OBSERVATION_NOISE)
            loss = 0.20 * residual.square().mean() + 2.0 * paired_loss(predicted, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        if epoch + 1 in (50, 100):
            print(f"Paired response calibration {epoch + 1}/100 loss {loss.item():.5f}", flush=True)


def fit(model, data, validation, epochs, generator, paired_calibration=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=1e-5)
    profiles = data["history_actions"].shape[0]
    pair_weight = 1.15 if paired_calibration else 0.65
    best_loss = float("inf")
    best_state = None
    log = []
    for epoch in range(epochs + 1):
        running_loss = 0.0
        if epoch:
            model.train()
            for p in torch.randperm(profiles, generator=generator).split(2):
                actions, observations, query_actions, target, shape = batch_inputs(data, p)
                step3, step6, step_mean, step_var = filter_two_cutoffs(model, actions, observations)
                mean3, var3 = fixed_queries(model, step3, query_actions, shape)
                mean6, var6 = fixed_queries(model, step6, query_actions, shape)
                loss = (nll(step_mean, step_var, observations) + 0.35 * nll(mean3, var3, target)
                        + 0.65 * nll(mean6, var6, target) + pair_weight * paired_loss(mean6, target))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite joint training loss")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                running_loss += loss.item() * len(p) / profiles
        if epoch % 4 == 0 or epoch == epochs:
            model.eval()
            notes, _ = evaluate(model, validation)
            effects = notes["6"]["mixed"]["response_error_relative_to_prior"]
            pulse_inertia = notes["6"]["pulse"]["response_error_relative_to_prior"]["inertia"]
            if paired_calibration:
                score = 0.5 * effects["damping"] + 0.25 * (effects["inertia"] + pulse_inertia)
            else:
                score = (effects["damping"] + effects["inertia"]) / 2.0
            log.append({"epoch": epoch, "train_loss": float(running_loss), "validation_mixed_response": effects,
                        "validation_pulse_inertia": pulse_inertia})
            print(f"Joint epoch {epoch}/{epochs}, validation mixed response errors {effects}", flush=True)
            if score < best_loss:
                best_loss = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
    model.load_state_dict(best_state)
    return best_epoch, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--pretrain-epochs", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--paired-calibration", action="store_true")
    args = parser.parse_args()
    start_time = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1000)
    train = load_split(args.data_dir / "train_data.npz")
    validation = load_split(args.data_dir / "validation_data.npz")
    model = DualDynamics(train["history_actions"].shape[-1])
    output_root = args.data_dir / "paired_calibration" if args.paired_calibration else args.data_dir
    out = output_root / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    anchors = response_codes(train) if args.paired_calibration else None
    pretrain(model, train, args.pretrain_epochs, generator, anchors)
    if args.paired_calibration:
        calibrate_paired_rollouts(model, train, anchors, generator)
    selected, log = fit(model, train, validation, args.epochs, generator, args.paired_calibration)
    model.eval()
    torch.save({"model_state_dict": model.state_dict(), "selected_epoch": selected, "seed": args.seed}, out / "model.ckpt")
    test = load_split(args.data_dir / "test_data.npz")
    scores, arrays = evaluate(model, test)
    np.savez_compressed(out / "test_forecasts.npz", **arrays)
    result = {
        "seed": args.seed, "pretrain_epochs": args.pretrain_epochs, "joint_epochs": args.epochs,
        "selected_epoch": selected, "paired_calibration": args.paired_calibration,
        "validation": log, "test": scores, "elapsed_seconds": perf_counter() - start_time,
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
