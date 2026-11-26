"""Compare three and six early observations in the frozen Kitchen v1 live controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from experiments.frankaKitchen.gainhip_kitchen_dataset import OUTPUT as DATASET, write_json, write_npz
from experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp import OUTPUT as FIT_OUTPUT
from experiments.frankaKitchen.joint_kalman_kitchen_belief_exp import KitchenBeliefDynamics
from experiments.frankaKitchen.joint_kalman_kitchen_closed_loop_exp import (
    INTEGRATION_STATE, REPLAN_EVERY, run_closed_loop,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_exp import (
    CONTACT_THRESHOLD_NEWTON, PULL_END, PULL_START, STEPS, command_features,
)
from experiments.frankaKitchen.joint_kalman_kitchen_contact_probe_exp import PROBE_END
from experiments.frankaKitchen.joint_kalman_kitchen_formal_exp import FIT_SEEDS
from experiments.frankaKitchen.joint_kalman_kitchen_heldout_action_exp import OUTPUT_ROOT
from experiments.frankaKitchen.kitchen_contact_control import FrankaMicrowaveContact
from experiments.joint_kalman_learn_exp import filter_history


OUTPUT = OUTPUT_ROOT / "kitchen_v1_closed_loop"
BUDGETS = (3, 6)
NOISE_SEED = 608719
REPLAN_AFTER = tuple(range(PROBE_END, PULL_END, REPLAN_EVERY))


def load_scene_cases(dataset, manifest, digest, pilot):
    split = "validation" if pilot else "test"
    spec = manifest["splits"][split]
    levels = spec["physics"][:1] if pilot else spec["physics"]
    profiles = spec["profiles"] if not pilot else 2
    profile_file = dataset / spec["profiles_file"]
    if hashlib.sha256(profile_file.read_bytes()).hexdigest() != spec["profile_sha256"]:
        raise ValueError("The frozen test commands or noise have changed")
    with np.load(profile_file) as archive:
        commands = archive["history_commands_rad_and_m"][:profiles]
        arc = archive["history_arc_targets_rad"][:profiles]
        offsets = archive["query_commanded_opening_rad"][:profiles] - archive["query_goal_rad"][None, :, None]
        initial_speed = archive["initial_door_velocity_rad_s"][:profiles]
        masks = dict(zip(archive["history_observation_budgets"].tolist(), archive["history_observation_mask"]))
    for budget in BUDGETS:
        expected = (PULL_START <= np.arange(PROBE_END)) & (np.arange(PROBE_END) < PULL_START + budget)
        np.testing.assert_array_equal(masks[budget], expected)

    angle, observed, snapshot = [], [], []
    for phys in levels:
        with np.load(dataset / phys["file"]) as record:
            if str(record["manifest_sha256"]) != digest or int(record["physical_id"]) != phys["id"]:
                raise ValueError(f"Unexpected frozen case data in {phys['file']}")
            angle.append(record["history_true_door_angle_rad"][:profiles, ..., -1])
            observed.append(record["history_observed_angle_rad"][:profiles])
            snapshot.append(record["history_end_snapshot"][:profiles])
    observed = np.stack(observed)
    snapshots = np.stack(snapshot)
    shape = observed.shape[:-1]
    count = int(np.prod(shape))
    levels = np.array([level["damping_nm_s_per_rad"] for level in levels])
    noise = np.random.default_rng(NOISE_SEED + int(pilot)).normal(
        scale=manifest["angle_observation_std_rad"], size=(profiles, STEPS - PROBE_END),
    )
    cases = {
        "damping": np.broadcast_to(levels[:, None, None, None], shape).reshape(count),
        "commands": np.broadcast_to(commands[None, :, :, None], (*shape, *commands.shape[2:])).reshape(
            count, PROBE_END, commands.shape[-1],
        ),
        "arcs": np.broadcast_to(arc[None, :, :, None], (*shape, PROBE_END)).reshape(count, PROBE_END),
        "observations": observed.reshape(count, PROBE_END),
        "snapshots": snapshots.reshape(count, -1),
        "history_end_angle": np.stack(angle).reshape(count),
        "initial_speed": np.broadcast_to(initial_speed[None, :, None, :], shape).reshape(count),
        "offsets": np.broadcast_to(offsets[None, :, None, None], (*shape, *offsets.shape[1:])).reshape(
            count, *offsets.shape[1:],
        ),
        "noise": np.broadcast_to(noise[None, :, None, None, :], (*shape, noise.shape[-1])).reshape(count, -1),
        "case_shape": np.array(shape),
    }
    return cases


@torch.no_grad()
def history_belief(model, actions, observations, context_prior, budget):
    cut = PULL_START + budget
    mean, cov, _, _ = filter_history(
        model, actions[:, :cut], observations[:, :cut], observe_after=PULL_START, context_prior=context_prior,
    )
    for action in actions[:, cut:].unbind(dim=1):
        mean, cov = model.predict(mean, cov, action)
    return mean, cov


def run_task(dataset, case_file, output, fit_dir, manifest, digest, run_id, seed, goal_index, prior_spec):
    goal = manifest["query_goals_rad"][goal_index]
    path = output / f"seed-{seed}_goal-{goal:.2f}.npz"
    if path.exists():
        with np.load(path) as old:
            if str(old["run_id"]) == run_id:
                return seed, goal, "reused"
        raise ValueError(f"Existing trajectory is from another experiment: {path}")

    torch.set_num_threads(1)
    checkpoint = torch.load(fit_dir / f"seed-{seed}" / "model.ckpt", map_location="cpu", weights_only=True)
    if checkpoint["dataset_manifest_sha256"] != digest:
        raise ValueError(f"The model for seed {seed} was trained on another dataset")
    model = KitchenBeliefDynamics()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with np.load(dataset / manifest["reference"]) as ref:
        controller = tuple(ref[k] for k in ("opening_grid_rad", "arm_ik_path_rad", "pregrasp_rad"))
        setup = (ref["reset_actuator_positions_rad_and_m"], np.array(checkpoint["run"]["command_scale_rad_and_m"]),
                 float(ref["closed_door_angle_rad"]), float(ref["open_finger_m"]), float(ref["closed_finger_m"]))
    sim = FrankaMicrowaveContact(Path(manifest["mjcf"]), Path(manifest["reset_source"]))
    if sim.step_seconds != manifest["control_step_seconds"]:
        raise ValueError("The simulator control interval does not match the dataset")
    with np.load(case_file) as raw:
        cases = dict(raw)
    start, scale, closed, open_finger, closed_finger = setup
    actions = command_features(cases["commands"], cases["arcs"], start, scale, open_finger, closed_finger)
    observed = torch.as_tensor(cases["observations"][..., None] - closed, dtype=actions.dtype)
    prior = (actions.new_tensor([prior_spec["mean"]]), actions.new_tensor([prior_spec["std"] ** 2]))
    prior_beliefs = [history_belief(model, actions, observed, prior, budget) for budget in BUDGETS]
    results = {}
    for budget, belief in zip(BUDGETS, prior_beliefs):
        print(f"Seed {seed} goal {goal:.2f} initial feedback {budget} started", flush=True)
        trace = run_closed_loop(
            sim, controller, cases, cases["snapshots"], model, belief, setup, goal,
            cases["offsets"][:, goal_index], cases["noise"],
        )
        mae = np.abs(trace["final_error_rad"]).mean()
        print(f"Seed {seed} goal {goal:.2f} initial feedback {budget} finished, MAE {mae:.6f} rad", flush=True)
        results.update({f"feedback_{budget}_{key}": value for key, value in trace.items()})
    write_npz(path, run_id=np.array(run_id), **results)
    return seed, goal, "generated"


def paired_scores(signed_errors):
    first, second = np.moveaxis(signed_errors, 2, 0)
    abs_difference = np.abs(first) - np.abs(second)
    cost_difference = np.square(first) - np.square(second)
    d, p = first.shape[2:4]
    rng = np.random.default_rng(NOISE_SEED + 2)
    levels = rng.integers(0, d, (4000, d, 1))
    profiles = rng.integers(0, p, (4000, 1, p))

    def resample(values):
        grouped = values.mean(axis=(0, 1, 4, 5))
        return np.quantile(grouped[levels, profiles].mean(axis=(1, 2)), [0.025, 0.975]).tolist()

    return {
        "paired_rollouts": int(first.size),
        "three_feedback": {
            "goal_mae_rad": float(np.abs(first).mean()),
            "goal_bias_rad": float(first.mean()),
            "mean_actual_task_cost_rad2": float(np.square(first).mean()),
        },
        "six_feedback": {
            "goal_mae_rad": float(np.abs(second).mean()),
            "goal_bias_rad": float(second.mean()),
            "mean_actual_task_cost_rad2": float(np.square(second).mean()),
        },
        "goal_mae_reduction_rad": float(abs_difference.mean()),
        "task_cost_reduction_rad2": float(cost_difference.mean()),
        "goal_mae_reduction_crossed_95_interval_rad": resample(abs_difference),
        "task_cost_reduction_crossed_95_interval_rad2": resample(cost_difference),
        "fraction_six_lower_error": float((abs_difference > 1e-10).mean()),
        "fraction_equal_error": float((np.abs(abs_difference) <= 1e-10).mean()),
    }


def summarize(output, cases, design, elapsed, closed_angle):
    shape = tuple(cases["case_shape"])
    seeds, goals = design["seeds"], design["goals_rad"]
    errors = np.empty((len(seeds), len(goals), len(BUDGETS), *shape))
    choice_difference, contact, angle_estimation = [], [], []
    for i, seed in enumerate(seeds):
        for j, goal in enumerate(goals):
            with np.load(output / f"seed-{seed}_goal-{goal:.2f}.npz") as data:
                errors_by_budget = []
                for b, budget in enumerate(BUDGETS):
                    label = f"feedback_{budget}_"
                    errors[i, j, b] = data[label + "final_error_rad"].reshape(shape)
                    true_angle = np.stack((cases["history_end_angle"], data[label + "angle_rad"][:, REPLAN_EVERY - 1]))
                    angle_mean = closed_angle + data[label + "joint_mean"][:2, :, 0]
                    errors_by_budget.append(np.square(angle_mean - true_angle))
                    contact.append(data[label + "finger_contact_force_n"][:, :PULL_END - PROBE_END] >= CONTACT_THRESHOLD_NEWTON)
                angle_estimation.append(errors_by_budget)
                choice_difference.append(data["feedback_3_choice"] != data["feedback_6_choice"])
    result = {
        "design": design,
        "all": paired_scores(errors),
        "speed_disturbed": paired_scores(errors[..., 1:]),
        "zero_initial_speed": paired_scores(errors[..., :1]),
        "by_goal": {f"{g:.2f}": paired_scores(errors[:, j:j + 1]) for j, g in enumerate(goals)},
        "by_probe": {name: paired_scores(errors[..., h:h + 1, :]) for h, name in enumerate(design["probes"])},
        "by_seed": {str(s): paired_scores(errors[i:i + 1]) for i, s in enumerate(seeds)},
        "fraction_choices_differ_by_replan": np.stack(choice_difference).mean(axis=(0, 2)).tolist(),
        "angle_estimation_rmse_rad_initial_and_after_six_new_observations": dict(zip(
            map(str, BUDGETS), np.sqrt(np.array(angle_estimation).mean(axis=(0, 3))).tolist(),
        )),
        "pull_step_contact_fraction": float(np.mean(contact)),
        "elapsed_seconds": elapsed,
    }
    write_json(output / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--fit-dir", type=Path, default=FIT_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    started = perf_counter()
    raw = (args.dataset / "manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if (
        manifest["mujoco_version"] != mujoco.__version__
        or manifest["integration_state_flag"] != int(INTEGRATION_STATE)
        or (manifest["warmup_steps"], manifest["history_steps"]) != (PULL_START, PROBE_END)
    ):
        raise ValueError("The simulator or history timing does not match the data")
    prior_source = args.fit_dir / "empirical_prior_diagnostic.json"
    prior_archive = json.loads(prior_source.read_text(encoding="utf-8"))
    if prior_archive["dataset_manifest_sha256"] != digest:
        raise ValueError("The empirical prior was fitted on a different dataset")
    priors = {
        item["seed"]: {"mean": item["training_prior_mean"], "std": item["training_prior_std"]}
        for item in prior_archive["records"]
    }
    output = args.output / "pilot" if args.pilot else args.output
    output.mkdir(parents=True, exist_ok=True)
    seeds = FIT_SEEDS[:1] if args.pilot else FIT_SEEDS
    goal_indices = (0,) if args.pilot else tuple(range(len(manifest["query_goals_rad"])))
    cases = load_scene_cases(args.dataset, manifest, digest, args.pilot)
    design = {
        "dataset_manifest_sha256": digest, "dataset": str(args.dataset.resolve()),
        "split": "validation" if args.pilot else "test",
        "seeds": seeds, "goals_rad": [manifest["query_goals_rad"][j] for j in goal_indices],
        "probes": manifest["history_probes"], "damping_nm_s_per_rad": np.unique(cases["damping"]).tolist(),
        "case_shape": cases["case_shape"].tolist(), "initial_snapshots": len(cases["snapshots"]),
        "checkpoints_sha256": {str(s): hashlib.sha256(
            (args.fit_dir / f"seed-{s}" / "model.ckpt").read_bytes()).hexdigest() for s in seeds},
        "prior_source": str(prior_source.resolve()), "training_empirical_priors": {str(s): priors[s] for s in seeds},
        "initial_observation_budgets": BUDGETS, "physical_history_steps": PROBE_END,
        "replan_after_control_steps": REPLAN_AFTER, "continuation_steps": STEPS - PROBE_END,
        "pull_steps": PULL_END - PROBE_END, "subsequent_observations_per_control_step": 1,
        "candidate_source": "frozen per-profile query endpoints with a live pull and release continuation",
        "control_step_seconds": manifest["control_step_seconds"], "sensor_noise_seed": NOISE_SEED + int(args.pilot),
    }
    run_id = hashlib.sha256(json.dumps(design, sort_keys=True).encode("utf-8")).hexdigest()
    design["run_id"] = run_id
    write_json(output / "design.json", design)
    case_file = output / "paired_cases.npz"
    write_npz(case_file, **cases)
    tasks = [
        (args.dataset, case_file, output, args.fit_dir, manifest, digest, run_id, seed, j, priors[seed])
        for seed in seeds for j in goal_indices
    ]
    if args.pilot:
        run_task(*tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_task, *task) for task in tasks]
            for n, future in enumerate(as_completed(futures), start=1):
                seed, goal, status = future.result()
                print(f"{n}/{len(tasks)} seed {seed} goal {goal:.2f} {status}", flush=True)
    with np.load(args.dataset / manifest["reference"]) as ref:
        closed = float(ref["closed_door_angle_rad"])
    result = summarize(output, cases, design, perf_counter() - started, closed)
    print(json.dumps({k: result[k] for k in ("all", "speed_disturbed", "by_goal", "elapsed_seconds")}, indent=2), flush=True)
    print(f"Saved Kitchen v1 live results to {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
