"""Train independent full Gain-HiP fits on a fixed Kitchen damping and action split."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import (
    LOW_INFORMATION_STEPS,
    KitchenBeliefDynamics,
    evaluate as evaluate_continuous,
    fit_context_prior,
    make_paired_trajectories,
    make_tensors,
    physical_summary as history_summary,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    DEFAULT_MODEL,
    DEFAULT_RESET_SOURCE,
    OBSERVATION_STD,
    PULL_END,
    PULL_START,
    STEPS,
)
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT, evaluate
from experiments.frankaKitchen.joint_kalman_kitchen_short_feedback_exp import fine_tune, profile_batches
from experiments.frankaKitchen.joint_kalman_kitchen_transition_exp import (
    TRAIN_HOLD_POSITIONS,
    TRAIN_HOLD_STEPS,
    action_tensor,
    phase_masks,
    physical_summary,
    simulate_hold_queries,
)
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import train


DAMPING_GRID = np.round(np.linspace(0.68, 4.82, 24), 2)
TEST_INDICES = (1, 5, 9, 13, 17, 21)
VALIDATION_INDICES = (3, 7, 15, 19)
TRAIN_INDICES = tuple(i for i in range(len(DAMPING_GRID)) if i not in (*TEST_INDICES, *VALIDATION_INDICES))
SPLITS = {"train": TRAIN_INDICES, "validation": VALIDATION_INDICES, "test": TEST_INDICES}
DATA_SEEDS = {"train": 10101, "validation": 20202, "test": 30303}
FIT_SEEDS = (137, 263, 509)
PROFILES = 24
WARMUP_EPOCHS = 40
PAIRED_EPOCHS = 44
BATCH_PROFILES = 4
PAIRED_LR = 0.0008
VALIDATION_INTERVAL = 4
TWO_HOLD_SCHEDULES = (((7, 5), (18, 7)), ((11, 7), (23, 5)))
VALIDATION_HOLD_POSITIONS = (8, 11, 14, 17, 20, 23, 25)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record_training_losses(losses):
    # Keep transient non-finite losses as missing diagnostics without losing the completed fit.
    return [{name: value if np.isfinite(value) else None for name, value in epoch.items()} for epoch in losses]


def prepare(out, split, model_path, reset_source):
    sim = FrankaMicrowaveContact(model_path, reset_source)
    controller = sim.build_controller()
    reset = sim.reset_positions(controller[2])
    damping = DAMPING_GRID[list(SPLITS[split])]
    seed = DATA_SEEDS[split]
    data = make_paired_trajectories(sim, controller, reset, damping, PROFILES, seed, split)
    run = {
        "steps": STEPS,
        "pull_start_before_observation": PULL_START,
        "pull_end_after_observation": PULL_END,
        "low_information_steps": LOW_INFORMATION_STEPS,
        "fixed_reset_door_angle_rad": sim.reference_angle,
        "reference_damping_nm_s_per_rad": float(damping[(len(damping) - 1) // 2]),
    }
    if split == "test":
        schedules = [TWO_HOLD_SCHEDULES] * PROFILES
    else:
        positions = TRAIN_HOLD_POSITIONS if split == "train" else VALIDATION_HOLD_POSITIONS
        schedules = [
            tuple(
                ((positions[(profile + 3 * branch) % len(positions)], TRAIN_HOLD_STEPS),)
                for branch in range(2)
            )
            for profile in range(PROFILES)
        ]
    queries = simulate_hold_queries(sim, reset, data, run, schedules, f"{split}-hold")
    if split == "train":
        rng = np.random.default_rng(seed + 1)
        noise = rng.normal(scale=OBSERVATION_STD, size=(PROFILES, *queries["door_angle_rad"].shape[1:]))
        queries["observed_door_angle_rad"] = queries["door_angle_rad"] + noise[queries["profile_index"]]

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}_histories.npz", **data)
    np.savez_compressed(
        out / f"{split}_hold_queries.npz",
        fixed_reset_qpos=reset, fixed_reset_qvel=np.zeros(sim.model.nv), **queries,
    )
    metadata = {
        "run": run,
        "mjcf": str(model_path.resolve()),
        "mujoco_version": mujoco.__version__,
        "step_seconds": sim.step_seconds,
        "data_seed": seed,
        "command_profiles": PROFILES,
        "damping_nm_s_per_rad": damping.tolist(),
        "reset_actuator_positions_rad_and_m": reset[sim.actuator_qpos].tolist(),
        "open_finger_target_m": sim.open_fingers,
        "closed_finger_target_m": sim.closed_fingers,
        "history_physics": history_summary(data, sim.reference_angle),
        "hold_query_physics": physical_summary(queries, sim.reference_angle),
        "hold_schedules_by_profile": schedules,
    }
    write_json(out / f"{split}_data.json", metadata)
    print(f"{split}: saved {len(damping)} damping settings and {PROFILES} matched command profiles", flush=True)


def load_split(out, split):
    with np.load(out / f"{split}_histories.npz") as histories:
        data = dict(histories)
    with np.load(out / f"{split}_hold_queries.npz") as queries:
        holds = dict(queries)
    metadata = json.loads((out / f"{split}_data.json").read_text(encoding="utf-8"))
    if (
        not np.array_equal(data["profile_index"], holds["profile_index"])
        or not np.array_equal(data["damping_nm_s_per_rad"], holds["damping_nm_s_per_rad"])
    ):
        raise ValueError(f"History and query pairs disagree in {split}")
    return data, holds, metadata


def evaluation_inputs(data, hold_queries, setup):
    history, observations, _, _ = make_tensors(data, *setup)
    return (
        (history[:, 0], observations[:, 0], action_tensor(hold_queries, setup)),
        {name: mask[:, None] for name, mask in phase_masks(hold_queries).items()},
    )


def validation_score(short):
    predictive = short["predictive_metrics_rad"]
    paired = short["matched_effects"]
    contrast_error = np.mean([
        effect["endpoint_effect_rmse_rad"] for effect in paired["damping_changes_from_reference"].values()
    ])
    return (
        predictive["endpoint"]["rmse"] + 0.5 * predictive["early_resume"]["rmse"]
        + 0.5 * paired["speed_only_reference_endpoint_shift_rms_rad"] + 0.5 * float(contrast_error)
    )


def fit(out, seed):
    training, train_holds, train_metadata = load_split(out, "train")
    validation, validation_holds, val_metadata = load_split(out, "validation")
    if not np.array_equal(train_holds["fixed_reset_qpos"], validation_holds["fixed_reset_qpos"]):
        raise ValueError("Train and validation query reset snapshots differ")
    reset_commands = np.asarray(train_metadata["reset_actuator_positions_rad_and_m"])
    command_scale = np.maximum(
        np.max(np.abs(training["commands_rad_and_m"] - reset_commands), axis=(0, 1, 2)), 0.005
    )
    setup = (
        reset_commands, command_scale, train_metadata["run"]["fixed_reset_door_angle_rad"],
        train_metadata["open_finger_target_m"], train_metadata["closed_finger_target_m"],
    )
    train_tensors = make_tensors(training, *setup)
    torch.manual_seed(seed)
    model = KitchenBeliefDynamics()
    save_dir = out / f"seed-{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Seed {seed}: training from a fresh initialization", flush=True)
    warmup_losses = train(model, train_tensors, WARMUP_EPOCHS, 96, seed + 1)
    model.eval()
    prior = fit_context_prior(model, train_tensors)
    inference_setup = {
        "initial_context_mean": prior[0].item(),
        "initial_context_std": prior[1].sqrt().item(),
        "command_scale_rad_and_m": command_scale.tolist(),
    }
    print(f"Seed {seed}: fitted prior std {inference_setup['initial_context_std']:.6g}", flush=True)
    train_run = {**train_metadata["run"], **inference_setup}
    val_run = {**val_metadata["run"], **inference_setup}
    val_inputs, val_masks = evaluation_inputs(validation, validation_holds, setup)
    extra = (
        action_tensor(train_holds, setup),
        torch.as_tensor(train_holds["observed_door_angle_rad"][..., None] - setup[2], dtype=torch.float32)
        .repeat_interleave(2, dim=0),
        torch.from_numpy(np.logical_or.reduce(tuple(phase_masks(train_holds).values()))).repeat_interleave(2, dim=0),
    )
    validation_records = []
    best_loss = float("inf")

    def select_checkpoint(epoch, fitted):
        nonlocal best_loss
        if epoch % VALIDATION_INTERVAL:
            return
        fitted.eval()
        metrics, _ = evaluate(
            fitted, val_inputs, validation_holds, val_run, validation_holds["damping_nm_s_per_rad"],
            phase_masks=val_masks, pull_end=PULL_END + TRAIN_HOLD_STEPS,
        )
        fitted.train()
        short = metrics["short_contact"]
        try:
            json.dumps(metrics, allow_nan=False)
        except ValueError:
            validation_records.append({"epoch": epoch, "valid": False, "reason": "non-finite prediction metric"})
            print(f"Seed {seed} | paired epoch {epoch} | skipped non-finite validation metrics", flush=True)
            return
        loss = validation_score(short)
        validation_records.append({"epoch": epoch, "score": loss, "short_contact": short})
        print(f"Seed {seed} | paired epoch {epoch} | validation score {loss:.6f} rad", flush=True)
        if loss < best_loss:
            best_loss = loss
            torch.save({
                "model_state_dict": fitted.state_dict(), "run": train_run, "seed": seed,
                "selected_paired_epoch": epoch, "validation_score": loss,
            }, save_dir / "model.ckpt")

    paired_losses, _ = fine_tune(
        model, train_tensors, profile_batches(training), prior, train_run, PAIRED_EPOCHS,
        BATCH_PROFILES, seed + 2, additional_queries=(extra,), learning_rate=PAIRED_LR, on_epoch=select_checkpoint,
    )
    if not np.isfinite(best_loss):
        raise FloatingPointError(f"No finite validation checkpoint for seed {seed}")
    write_json(save_dir / "fit.json", {
        "seed": seed, "fresh_initialization": True, "warmup_epochs": WARMUP_EPOCHS,
        "paired_epochs": PAIRED_EPOCHS, "paired_learning_rate": PAIRED_LR, "paired_batch_profiles": BATCH_PROFILES,
        "warmup_losses": record_training_losses(warmup_losses), "paired_losses": record_training_losses(paired_losses),
        "validation": validation_records,
    })


def summary_row(checkpoint, metrics, state_score, comparison_damping):
    low, short = metrics["low_information"], metrics["short_contact"]
    low_endpoint = low["predictive_metrics_rad"]["endpoint"]
    short_endpoint = short["predictive_metrics_rad"]["endpoint"]
    resume = short["predictive_metrics_rad"]["early_resume"]
    key = f"{comparison_damping:g}"
    pair = short["matched_effects"]["damping_changes_from_reference"][key]
    return {
        "seed": checkpoint["seed"],
        "selected_epoch": checkpoint["selected_paired_epoch"],
        "before_observation_state_rmse_rad": state_score["history_prior_rmse_rad"],
        "after_observation_state_rmse_rad": state_score["history_posterior_rmse_rad"],
        "before_contact_endpoint_rmse_rad": low_endpoint["rmse"],
        "short_contact_endpoint_rmse_rad": short_endpoint["rmse"],
        "early_resume_rmse_rad": resume["rmse"],
        "early_resume_95_coverage": resume["coverage_95"],
        "early_resume_predictive_std_rad": resume["rms_predictive_std"],
        "speed_only_endpoint_shift_rad": short["matched_effects"]["speed_only_reference_endpoint_shift_rms_rad"],
        "true_damping_endpoint_effect_rad": pair["true_endpoint_effect_rms_rad"],
        "predicted_damping_endpoint_effect_rad": pair["predicted_endpoint_effect_rms_rad"],
        "before_contact_damping_contrast_rmse_rad":
            low["matched_effects"]["damping_changes_from_reference"][key]["endpoint_effect_rmse_rad"],
        "short_contact_damping_contrast_rmse_rad": pair["endpoint_effect_rmse_rad"],
    }


def report(out):
    for seed in FIT_SEEDS:
        if not (out / f"seed-{seed}" / "fit.json").exists():
            raise FileNotFoundError(f"Seed {seed} has not completed training")
    testing, holds, metadata = load_split(out, "test")
    damping = metadata["damping_nm_s_per_rad"]
    comparison_damping = damping[damping.index(metadata["run"]["reference_damping_nm_s_per_rad"]) + 1]
    rows = []
    for seed in FIT_SEEDS:
        seed_dir = out / f"seed-{seed}"
        checkpoint = torch.load(seed_dir / "model.ckpt", map_location="cpu", weights_only=True)
        model = KitchenBeliefDynamics()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        setup = (
            np.asarray(metadata["reset_actuator_positions_rad_and_m"]),
            np.asarray(checkpoint["run"]["command_scale_rad_and_m"]),
            metadata["run"]["fixed_reset_door_angle_rad"],
            metadata["open_finger_target_m"], metadata["closed_finger_target_m"],
        )
        test_run = {
            **metadata["run"],
            "initial_context_mean": checkpoint["run"]["initial_context_mean"],
            "initial_context_std": checkpoint["run"]["initial_context_std"],
        }
        inputs, masks = evaluation_inputs(testing, holds, setup)
        metrics, predictions = evaluate(
            model, inputs, holds, test_run, holds["damping_nm_s_per_rad"],
            phase_masks=masks, pull_end=PULL_END + holds["door_angle_rad"].shape[-1] - STEPS,
        )
        prior = (
            inputs[0].new_tensor([test_run["initial_context_mean"]]),
            inputs[0].new_tensor([test_run["initial_context_std"] ** 2]),
        )
        continuity, _ = evaluate_continuous(
            model, testing, make_tensors(testing, *setup), setup[2], test_run["reference_damping_nm_s_per_rad"], prior,
        )
        row = summary_row(checkpoint, metrics, continuity["conditions"]["both"], comparison_damping)
        rows.append(row)
        write_json(seed_dir / "test.json", {"summary": row, "heldout": metrics, "continuous": continuity})
        np.savez_compressed(seed_dir / "test_predictions.npz", **predictions)

    aggregate = {}
    for name in rows[0]:
        if name not in ("seed", "selected_epoch"):
            values = [row[name] for row in rows]
            aggregate[name] = {"mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
    result = {
        "data": {
            split: json.loads((out / f"{split}_data.json").read_text(encoding="utf-8"))
            for split in SPLITS
        },
        "reference_damping_nm_s_per_rad": metadata["run"]["reference_damping_nm_s_per_rad"],
        "comparison_damping_nm_s_per_rad": comparison_damping,
        "per_seed": rows,
        "aggregate": aggregate,
    }
    write_json(out / "metrics.json", result)
    print(json.dumps({"per_seed": rows, "aggregate": aggregate}, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "fit", "report"), default="all")
    parser.add_argument("--split", choices=tuple(SPLITS))
    parser.add_argument("--seed", type=int, choices=FIT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "kitchen_formal")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reset-source", type=Path, default=DEFAULT_RESET_SOURCE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("all", "prepare"):
        for split in (SPLITS if args.split is None else (args.split,)):
            prepare(args.output_dir, split, args.model, args.reset_source)
    if args.stage in ("all", "fit"):
        for seed in (FIT_SEEDS if args.seed is None else (args.seed,)):
            fit(args.output_dir, seed)
    if args.stage in ("all", "report"):
        report(args.output_dir)


if __name__ == "__main__":
    main()
