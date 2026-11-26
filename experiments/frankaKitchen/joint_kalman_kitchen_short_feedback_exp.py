"""Fine-tune full Gain-HiP on paired short histories, then score cached pause queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics, make_tensors
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import command_features
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import (
    OUTPUT_ROOT,
    PAUSE_STEPS,
    SHORT_CONTACT_PULL_STEPS,
    evaluate,
)
from experiments.joint_kalman_learn_exp import filter_history, query_predictions
from gainhip.losses import gaussian_nll


QUERY_WEIGHTS = (0.35, 1.0, 0.65)
SPEED_PAIR_WEIGHT = 1.0
DAMPING_PAIR_WEIGHT = 2.0
INITIAL_LR = 0.001


def load_split(path, split):
    prefix = f"{split}_"
    with np.load(path) as data:
        return {name.removeprefix(prefix): data[name] for name in data.files if name.startswith(prefix)}


def profile_batches(data):
    """Index each command profile by damping level and history speed."""
    profiles = data["profile_index"]
    damping = data["damping_nm_s_per_rad"]
    levels = np.unique(damping)
    order = np.lexsort((damping, profiles)).reshape(-1, len(levels))
    if np.any(profiles[order] != profiles[order[:, :1]]) or np.any(damping[order] != levels):
        raise ValueError("Training batches need every damping level for each command profile")
    if not np.all(data["commands_rad_and_m"][order] == data["commands_rad_and_m"][order[:, :1]]):
        raise ValueError("Commands must match across each training damping pair")
    indices = 2 * order[..., None] + np.arange(2)
    return torch.from_numpy(indices)


def sweep_mse(error, pull_start):
    return 0.5 * (error[..., pull_start:, :].square().mean() + error[..., -1, :].square().mean())


def query_loss(target, mean, variance, pull_start, focus=None):
    sweep = slice(pull_start, None)
    loss = (
        0.75 * gaussian_nll(target[..., sweep, :], mean[..., sweep, :], variance[..., sweep, :].clone())
        + 0.25 * gaussian_nll(target[..., -1, :], mean[..., -1, :], variance[..., -1, :].clone())
    )
    if focus is not None:
        loss = 0.65 * loss + 0.35 * gaussian_nll(target[focus], mean[focus], variance[focus])
    return loss


def paired_response_losses(predicted, target, pairs_shape, pull_start, pair_variance):
    forecast = predicted.unflatten(0, pairs_shape)
    speed_loss = sweep_mse(forecast[:, :, 1] - forecast[:, :, 0], pull_start) / pair_variance
    # Centered residuals measure the errors of matched damping contrasts.
    residual = forecast - target.unflatten(0, pairs_shape)
    damping_loss = sweep_mse(residual - residual.mean(dim=1, keepdim=True), pull_start) / pair_variance
    return speed_loss, damping_loss


def paired_query_losses(model, means, covariances, commands, target, pairs_shape, pull_start, pair_variance, focus):
    stages = len(QUERY_WEIGHTS)
    predicted, variance = query_predictions(
        model, means, covariances, commands.repeat(stages, 1, 1, 1),
    )
    predicted = predicted.unflatten(0, (stages, len(target)))
    variance = variance.unflatten(0, (stages, len(target)))
    query_nlls = [query_loss(target, mean, var, pull_start, focus) for mean, var in zip(predicted, variance)]

    speed_loss, damping_loss = paired_response_losses(
        predicted[1], target, pairs_shape, pull_start, pair_variance,
    )
    return torch.stack((*query_nlls, speed_loss, damping_loss))


def fine_tune(
    model, data, groups, context_prior, run, epochs, batch_profiles, seed, *,
    additional_queries=(), learning_rate=INITIAL_LR, on_epoch=None,
):
    history_actions, history_angles, query_actions, query_angles = data
    history_actions, history_angles = history_actions[:, 0], history_angles[:, 0]
    pull_start = run["pull_start_before_observation"]
    cuts = (run["low_information_steps"], pull_start + SHORT_CONTACT_PULL_STEPS, run["steps"])
    query_blocks = []
    for actions, angles, focus in ((query_actions, query_angles, None), *additional_queries):
        grouped_truth = angles[groups]
        pair_variance = sweep_mse(grouped_truth - grouped_truth.mean(dim=1, keepdim=True), pull_start)
        query_blocks.append((actions, angles, focus, pair_variance.clamp_min(model.observation_noise[0, 0])))
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.1 * learning_rate)
    history = []
    model.train()
    for epoch in range(epochs):
        totals = np.zeros(6)
        for profiles in torch.randperm(len(groups), generator=generator).split(batch_profiles):
            pairs = groups[profiles]
            indices = pairs.flatten()
            posteriors = []
            observed_steps = 0

            def record_update(_prior_mean, _prior_covariance, mean, covariance, *unused):
                nonlocal observed_steps
                observed_steps += 1
                if observed_steps in cuts:
                    posteriors.append((mean, covariance))

            _, _, history_mean, history_var = filter_history(
                model, history_actions[indices], history_angles[indices],
                context_prior=context_prior, on_update=record_update,
            )
            means, covariances = map(torch.cat, zip(*posteriors))
            history_nll = gaussian_nll(history_angles[indices], history_mean, history_var.clone())
            block_losses = [
                paired_query_losses(
                    model, means, covariances, actions[indices], angles[indices], pairs.shape, pull_start,
                    pair_variance, None if focus is None else focus[indices],
                )
                for actions, angles, focus, pair_variance in query_blocks
            ]
            query_terms = torch.stack(block_losses).mean(dim=0)
            query_nlls = query_terms[:3]
            speed_loss, damping_loss = query_terms[3:]
            loss = (
                history_nll + sum(weight * nll for weight, nll in zip(QUERY_WEIGHTS, query_nlls))
                + SPEED_PAIR_WEIGHT * speed_loss + DAMPING_PAIR_WEIGHT * damping_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            totals += len(profiles) * np.array([
                history_nll.item(), *(nll.item() for nll in query_nlls), speed_loss.item(), damping_loss.item()
            ])

        scheduler.step()
        average = totals / len(groups)
        history.append(dict(zip(
            ("history_nll", "low_information_query_nll", "short_query_nll", "full_query_nll",
             "speed_pair_loss", "damping_pair_loss"),
            average.tolist(),
        )))
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            print(
                f"Epoch {epoch + 1}/{epochs} | history NLL {average[0]:.3f} | "
                f"short query NLL {average[2]:.3f} | speed pair {average[4]:.3f} | "
                f"damping pair {average[5]:.3f}",
                flush=True,
            )
        if on_epoch is not None:
            on_epoch(epoch + 1, model)
    return history, query_blocks[0][3].item()


def evaluate_cached_queries(model, run, tensors_setup, data_path, heldout_dir):
    """Read the old test physics only after training, and reuse its original scorer."""
    testing = load_split(data_path, "test")
    test_run = json.loads((heldout_dir / "metrics.json").read_text(encoding="utf-8"))["run"]
    if test_run["pause_steps"] != PAUSE_STEPS:
        raise ValueError("The cached query pause duration differs from the evaluation protocol")
    with np.load(heldout_dir / "queries.npz") as queries:
        labels = queries["damping_nm_s_per_rad"]
        if (
            not np.array_equal(labels, testing["damping_nm_s_per_rad"])
            or not np.array_equal(queries["profile_index"], testing["profile_index"])
        ):
            raise ValueError("The held-out query and history pairs do not align")
        reset, scale, _, open_finger, closed_finger = tensors_setup
        query = command_features(
            queries["commands_rad_and_m"], queries["arc_targets_rad"], reset, scale, open_finger, closed_finger,
        )
        truth = {"door_angle_rad": queries["door_angle_rad"]}
    history, observations, _, _ = make_tensors(testing, *tensors_setup)
    inputs = history[:, 0], observations[:, 0], query.repeat_interleave(2, dim=0)
    pause_starts = tuple(run["pull_start_before_observation"] + step for step in test_run["pause_after_pull_steps"])
    model.eval()
    return evaluate(model, inputs, truth, run, labels, pause_starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--belief-dir", type=Path, default=OUTPUT_ROOT / "kitchen_joint_belief")
    parser.add_argument("--heldout-dir", type=Path, default=OUTPUT_ROOT / "kitchen_heldout_action")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_short_feedback")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-profiles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=55)
    args = parser.parse_args()
    if min(args.epochs, args.batch_profiles) <= 0:
        parser.error("epochs and batch profiles must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    source = args.belief_dir / "model.ckpt"
    data_path = args.belief_dir / "trajectories.npz"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    training = load_split(data_path, "train")
    reset = np.asarray(run["fixed_reset_actuator_positions_rad_and_m"])
    tensors_setup = (
        reset, np.asarray(run["command_scale_rad_and_m"]), run["fixed_reset_door_angle_rad"],
        reset[7], training["commands_rad_and_m"][..., 7].min(),
    )
    tensors = make_tensors(training, *tensors_setup)
    context_prior = (
        tensors[0].new_tensor([run["initial_context_mean"]]),
        tensors[0].new_tensor([run["initial_context_std"] ** 2]),
    )
    groups = profile_batches(training)
    print(f"Fine-tuning on {groups.numel()} histories across {len(groups)} matched command profiles", flush=True)
    losses, pair_scale = fine_tune(
        model, tensors, groups, context_prior, run, args.epochs, args.batch_profiles, args.seed,
    )
    fine_tune_setup = {
        "source_checkpoint": str(source.resolve()),
        "training_data": str(data_path.resolve()),
        "heldout_queries": str((args.heldout_dir / "queries.npz").resolve()),
        "training_histories": groups.numel(),
        "training_profile_count": len(groups),
        "epochs": args.epochs,
        "batch_profiles": args.batch_profiles,
        "seed": args.seed,
        "query_history_steps": [
            run["low_information_steps"], run["pull_start_before_observation"] + SHORT_CONTACT_PULL_STEPS, run["steps"],
        ],
        "query_nll_weights": QUERY_WEIGHTS,
        "speed_pair_weight": SPEED_PAIR_WEIGHT,
        "damping_pair_weight": DAMPING_PAIR_WEIGHT,
        "pair_normalization_rad2": pair_scale,
        "initial_learning_rate": INITIAL_LR,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "run": run, "fine_tune": fine_tune_setup},
        args.output_dir / "model.ckpt",
    )
    metrics, recorded = evaluate_cached_queries(model, run, tensors_setup, data_path, args.heldout_dir)
    result = {"run": fine_tune_setup, "training_losses": losses, "heldout": metrics}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.output_dir / "heldout_predictions.npz", **recorded)
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
