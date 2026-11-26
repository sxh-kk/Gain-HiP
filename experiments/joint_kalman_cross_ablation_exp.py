"""Ablate retained state-dynamics cross covariance using the existing Gain-HiP checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from experiments.joint_kalman_learn_exp import (
    DYNAMICS_SIZE,
    QUERY_STEPS,
    ROOT,
    LearnedDynamics,
    endpoint_metrics,
    filter_history,
    make_episodes,
    query_predictions,
)


RUN_DIR = ROOT / "outputs" / "joint_kalman" / "learned"


@torch.no_grad()
def compare(model, data, excitation_steps, coast_steps):
    actions, observations, query_actions, query_observations = data
    systems, histories = actions.shape[:2]
    matched_query_actions = query_actions.flatten(0, 1).unsqueeze(1)
    reference = query_observations[:, :, -1]
    results = {}
    for stage, steps in (("after_excitation", excitation_steps), ("after_coast", excitation_steps + coast_steps)):
        stage_actions = actions[:, :, :steps].flatten(0, 1)
        stage_observations = observations[:, :, :steps].flatten(0, 1)
        results[stage] = {}
        for label, clear_cross in (("full", False), ("clear_cross", True)):
            mean, covariance, _, _ = filter_history(
                model,
                stage_actions,
                stage_observations,
                update_dynamics=True,
                clear_cross_covariance=clear_cross,
            )
            forecast_mean, forecast_variance = query_predictions(
                model, mean, covariance, matched_query_actions
            )
            endpoint_mean = forecast_mean[:, 0, -1].reshape(systems, histories, -1)
            endpoint_variance = forecast_variance[:, 0, -1].reshape(systems, histories, -1)
            results[stage][label] = {
                "pooled": endpoint_metrics(endpoint_mean, endpoint_variance, reference),
                "by_direction": {
                    f"l{direction + 1}": endpoint_metrics(
                        endpoint_mean[:, direction], endpoint_variance[:, direction], reference[:, direction]
                    )
                    for direction in range(histories)
                },
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN_DIR / "model.ckpt")
    parser.add_argument("--output", type=Path, default=RUN_DIR / "cross_covariance_metrics.json")
    parser.add_argument("--excitation-steps", type=int, default=3)
    parser.add_argument("--coast-steps", type=int, default=5)
    args = parser.parse_args()
    if min(args.excitation_steps, args.coast_steps) < 1:
        parser.error("excitation and coast lengths must be positive")

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    count = checkpoint["run"]["test_systems"]
    seed = checkpoint["run"]["seed"] + 2
    history_gates = torch.eye(DYNAMICS_SIZE).expand(count, -1, -1)
    data = make_episodes(
        history_gates, seed, excitation_steps=args.excitation_steps, coast_steps=args.coast_steps
    )

    model = LearnedDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    results = {
        "run": {
            "checkpoint": str(args.checkpoint.resolve()),
            "data_seed": seed,
            "test_systems": count,
            "excitation_steps": args.excitation_steps,
            "coast_steps": args.coast_steps,
            "query_steps": QUERY_STEPS,
            "fixed_query_state": [0.0, 0.0],
            "matched_queries_per_stage": count * DYNAMICS_SIZE,
            "learned_zero_action_B_frobenius_norm": model.sensitivity_bias.detach().norm().item(),
        },
        "endpoint_observation_metrics": compare(model, data, args.excitation_steps, args.coast_steps),
    }
    summary = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
