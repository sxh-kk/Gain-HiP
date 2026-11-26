"""Analyze prediction errors and cross-command context capacity for the ramp follow-up."""

import json

import numpy as np
import torch
from torch import nn

from experiments.frankaKitchen.joint_kalman_kitchen_dual_analysis import response_ratios
from experiments.frankaKitchen.joint_kalman_kitchen_dual_data import HISTORIES, OBSERVATION_NOISE, OUTPUT, PROBE_STEPS
from experiments.frankaKitchen.joint_kalman_kitchen_dual_dynamics_exp import load_split, paired_loss
from experiments.frankaKitchen.joint_kalman_kitchen_paired_response_exp import PairedResponseDynamics, encode


def cross_fit_context(checkpoint, data):
    """Fit codes with query truth on one command subset, then predict another subset."""
    design = checkpoint["setting"]
    context_size = design["damping_rank"] + design["inertia_rank"]
    model = PairedResponseDynamics(context_size, PROBE_STEPS, design["residual_dynamics"], design["noise_ratio"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.requires_grad_(False)
    actions = encode(data, checkpoint["kernels"], design["kernel_bandwidth"])["query_actions"]
    coefficients = actions[..., :2 * (1 + context_size)].unflatten(-1, (2, 1 + context_size))
    nominal = coefficients[..., 0] + 0.025 * model.mean_bias[1:].tanh()
    sensitivity = coefficients[..., 1:] * model.log_response_scale.clamp(-0.85, 0.85).exp()
    truth = data["query_truth"]
    d, i, profiles = truth.shape[:3]
    predicted = torch.empty_like(truth)
    scale = truth.new_tensor(OBSERVATION_NOISE)
    for parity in (0, 1):
        fitted_profiles = torch.arange(parity, profiles, 2)
        tested_profiles = torch.arange(1 - parity, profiles, 2)
        code = nn.Parameter(torch.zeros(d, i, context_size))
        optimizer = torch.optim.LBFGS([code], max_iter=120, line_search_fn="strong_wolfe")

        def predict(profiles_to_use):
            return nominal[profiles_to_use] + torch.einsum("pqtxl,dil->dipqtx", sensitivity[profiles_to_use], code)

        def loss():
            optimizer.zero_grad()
            mean = predict(fitted_profiles)
            target = truth[:, :, fitted_profiles]
            error = ((mean - target) / scale).square().mean()
            loss = 0.15 * error + paired_loss(mean, target) + 0.002 * code.square().mean()
            loss.backward()
            return loss

        optimizer.step(loss)
        with torch.no_grad():
            predicted[:, :, tested_profiles] = predict(tested_profiles)
    return response_ratios(predicted.numpy()[:, :, :, None, None], truth.numpy()[:, :, :, None, None])[0].tolist()


def bootstrap_ratios(path):
    with np.load(path) as archive:
        target = archive["query_truth"] / OBSERVATION_NOISE
        error = archive["query_mean"][2] / OBSERVATION_NOISE - target
    profiles = target.shape[2]
    sample = np.random.default_rng(75379).integers(0, profiles, (4000, profiles))
    output = {}
    for axis, factor in enumerate(("damping", "inertia")):
        per_profile_error = (np.diff(error, axis=axis) ** 2).mean(axis=(0, 1, 4, 5, 6, 7))
        per_profile_baseline = (np.diff(target, axis=axis) ** 2).mean(axis=(0, 1, 3, 4, 5, 6, 7))
        ratios = np.sqrt(per_profile_error[sample].mean(axis=1) / per_profile_baseline[sample].mean(axis=1)[:, None])
        output[factor] = dict(zip(HISTORIES, np.quantile(ratios, [0.025, 0.975], axis=0).T.tolist()))
    return output


def main():
    torch.set_num_threads(1)
    output = OUTPUT / "ramp_followup"
    checkpoint = torch.load(output / "paired_response/model.ckpt", map_location="cpu", weights_only=True)
    full = json.loads((output / "paired_response/metrics.json").read_text(encoding="utf-8"))
    previous = json.loads((output / "seed-137/metrics.json").read_text(encoding="utf-8"))
    result = {
        "order": ["damping", "inertia"],
        "six_feedback_results": {
            "original_two_context": previous["test"]["6"],
            "conditional_response_basis": full["test"]["6"],
            "known_simulator_reference": full["known_simulator_reference"]["6"],
        },
        "privileged_cross_fit_latent_only": cross_fit_context(checkpoint, load_split(output / "test_data.npz")),
        "response_error_ratio_95_paired_intervals": {
            "original_two_context": bootstrap_ratios(output / "seed-137/test_forecasts.npz"),
            "conditional_response_basis": bootstrap_ratios(output / "paired_response/test_forecasts.npz"),
        },
    }
    (output / "diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
