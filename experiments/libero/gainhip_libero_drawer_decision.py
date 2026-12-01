"""Train and test gain-matched candidate selection on a prospective drawer cohort."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.libero import gainhip_libero_candidate_corrections as cc
from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_drawer_decision_data as collection
from experiments.libero import gainhip_libero_drawer_repair as repair
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_train as train
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v2_experiment as v2_exp


OUTPUT = v2_exp.OUTPUT.with_name("libero_drawer_decision")
WEIGHTS = {"trajectory": 0.0, "ranking_025": 0.25, "ranking_1": 1.0, "ranking_4": 4.0}
EPOCHS = 32
BATCH_SIZE = 6
LEARNING_RATE = 3e-4
COST_SCALE_FLOOR_M2 = 1e-6
BASELINES = ("zero_feedback", "common_correction", "swapped_posterior")
MATCHED = "matched_posterior"
ARMS = (MATCHED, *BASELINES)


def freeze_protocol(args):
    previous_path = args.repair / "repair-protocol.json"
    previous = v1.json_read(previous_path)
    collection_path = args.dataset / "manifest.json"
    fresh = v1.json_read(collection_path)
    if fresh["target_initial_states"] != collection.TARGET or fresh["query_steps"] != cc.HORIZON:
        raise ValueError("Expected the frozen 200-state drawer cohort at the specified horizon")
    source_checkpoints = {}
    for seed in v2_exp.SEEDS:
        checkpoint = args.repair / f"seed-{seed}-bounded_nll.pt"
        source_checkpoints[str(seed)] = protocol.file_digest(checkpoint)
        if previous["source_checkpoints"][str(seed)] != protocol.file_digest(args.checkpoints / f"seed-{seed}-full.pt"):
            raise ValueError("The original v2 model changed after the drawer repair")
    design = {
        "repair_protocol_sha256": protocol.file_digest(previous_path),
        "collection_manifest_sha256": protocol.file_digest(collection_path),
        "model_sha256": previous["model_source_sha256"],
        "source_checkpoint_sha256": source_checkpoints,
        "training_cohorts": {name: previous["cohorts"][name] for name in ("train", "development")},
        "query_position_limit": previous["opening_position_limit"],
        "fit": {
            "seed_ids": list(v2_exp.SEEDS), "loss_weights": WEIGHTS, "epochs": EPOCHS,
            "batch_size_initials": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "training_candidates": [v2.QUERY_NAMES[i] for i in repair.FIT_CANDIDATES],
            "trajectory_loss": "original Gaussian trajectory NLL, four 8-feedback batches per 0-feedback batch",
            "ranking_loss": "Huber error of predicted versus true cost gaps against the best training candidate, normalized by training RMS",
            "checkpoint_rule": "lowest development mean 0/8-feedback trajectory NLL plus 8-feedback ranking loss",
            "ranking_weight_rule": "lowest mean development posterior selection regret across the three seeds; lower weight breaks ties",
        },
        "evaluation": {
            "initial_states": collection.TARGET, "horizon": cc.HORIZON, "gain_levels": list(cc.GAINS),
            "feedback_steps": list(cc.FEEDBACK_STEPS), "candidate_names": list(v2.QUERY_NAMES),
            "score": "squared predicted difference from the target opening",
            "realized_regret": "selected candidate true squared opening error minus minimum in the same pool",
            "arms": list(ARMS), "tie_rule": "first candidate in the frozen order",
            "common_rule": "apply the mean posterior-minus-prior correction to every candidate, then project into the same joint limits",
            "minimum_flip_gap_each_gain_mm": cc.MIN_GAP_MM,
            "bootstrap_unit": "original initial state, averaging paired differences across the two gains and fixed seeds",
            "bootstrap_samples": cc.BOOTSTRAP_SAMPLES,
            "pass_rule": "Ranking model matched posterior must beat prior and common correction: each pooled 95% lower bound above zero and all three seed point estimates positive",
        },
    }
    model_file = Path(repair.train.__file__).with_name("gainhip_libero_model.py")
    if protocol.file_digest(model_file) != design["model_sha256"]:
        raise ValueError("The bounded dynamics model changed after the drawer repair")
    path = args.output / "decision-protocol.json"
    if path.is_file():
        if v1.json_read(path) != design:
            raise ValueError(f"Evaluation differs from {path}")
    else:
        protocol.json_write(path, design)
    return design


def design_digest(args):
    return protocol.file_digest(args.output / "decision-protocol.json")


def load_base(args, seed):
    source = SimpleNamespace(v2=args.v2, checkpoints=args.checkpoints, output=args.repair, device=args.device)
    return repair.load_repair(source, seed, "bounded_nll")


def gap_targets(data, ids, candidates):
    opening = data.opening[ids][:, :, candidates, -1]
    cost = (opening - data.goal[ids, None, None]).square()
    best = cost.argmin(dim=-1, keepdim=True)
    return best, cost - cost.gather(-1, best)


def objective(model, data, ids, history, feedback, limit, scale):
    task = data.task[:2 * len(ids)]
    reference = data.reference[ids].repeat_interleave(2, dim=0)
    belief = repair.posterior(model, data, ids, history) if feedback else None
    issued = data.issued[ids][:, :, repair.FIT_CANDIDATES].flatten(0, 1)
    measured = data.observed[ids][:, :, repair.FIT_CANDIDATES].flatten(0, 1)
    means, variance = model.query_predictions(reference, belief, issued, task, position_limit=limit)
    nll = train.trajectory_nll(model, means, variance, measured, task)
    if not feedback:
        return nll, nll.new_zeros(())
    opening = model.denormalize(means[..., -1, :], task)[..., cc.OPENING]
    cost = (opening.reshape(len(ids), 2, -1) - data.goal[ids, None, None]).square()
    best, target = gap_targets(data, ids, repair.FIT_CANDIDATES)
    error = (cost - cost.gather(-1, best) - target) / scale
    gap = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="sum")
    return nll, gap / (2 * len(ids) * (len(repair.FIT_CANDIDATES) - 1))


@torch.no_grad()
def validation(model, data, limit, scale):
    model.eval()
    ids = torch.arange(len(data), device=data.reference.device)
    zero, _ = objective(model, data, ids, repair.GAIN_HISTORY, False, limit, scale)
    full, gap = objective(model, data, ids, repair.GAIN_HISTORY, True, limit, scale)
    nll = float((zero + full) * 0.5)
    return {"score": nll + float(gap), "nll": nll, "gap": float(gap)}


def checkpoint_path(args, seed, arm):
    return args.output / f"seed-{seed}-{arm}.pt"


def fit(args, design, seed):
    learn = repair.DrawerData(design["training_cohorts"]["train"], args.device)
    dev = repair.DrawerData(design["training_cohorts"]["development"], args.device)
    limit = design["query_position_limit"]
    _, gaps = gap_targets(learn, torch.arange(len(learn), device=args.device), repair.FIT_CANDIDATES)
    scale = gaps.square().mean().sqrt().clamp_min(COST_SCALE_FLOOR_M2)
    digest = design_digest(args)
    with (args.output / f".fit-{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm, weight in WEIGHTS.items():
            path = checkpoint_path(args, seed, arm)
            record = path.with_suffix(".json")
            if path.is_file() and record.is_file():
                saved = v1.json_read(record)
                if (saved["protocol_sha256"] != digest or len(saved["curve"]) != EPOCHS + 1
                        or saved["checkpoint_sha256"] != protocol.file_digest(path)):
                    raise ValueError(f"Existing fit is inconsistent with the frozen protocol: {path}")
                print(f"Seed {seed} {arm} already verified", flush=True)
                continue
            model = load_base(args, seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
            generator = torch.Generator().manual_seed(seed)
            initial = validation(model, dev, limit, scale)
            curve = [{"epoch": 0, **initial}]
            best = curve[0]
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            print(f"Seed {seed} {arm} initial development score {best['score']:.4f}", flush=True)
            for epoch in range(1, EPOCHS + 1):
                model.train()
                batches = torch.randperm(len(learn), generator=generator).split(BATCH_SIZE)
                for step, ids in enumerate(batches):
                    history = (epoch - 1 + step) % learn.histories.shape[2]
                    feedback = (epoch - 1 + step) % 5 != 0
                    nll, gap = objective(model, learn, ids.to(args.device), history, feedback, limit, scale)
                    loss = nll + weight * gap
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite {arm} objective at seed {seed}, epoch {epoch}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    optimizer.step()
                status = {"epoch": epoch, **validation(model, dev, limit, scale)}
                if not np.isfinite(status["score"]):
                    raise FloatingPointError(f"Non-finite {arm} development score at seed {seed}, epoch {epoch}")
                curve.append(status)
                if status["score"] < best["score"]:
                    best = status
                    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                if epoch % 8 == 0:
                    print(f"Seed {seed} {arm} {epoch}/{EPOCHS}; best epoch {best['epoch']}", flush=True)
            temporary = path.with_suffix(".tmp")
            torch.save({"seed": seed, "arm": arm, "epoch": best["epoch"], "protocol_sha256": digest,
                        "state_dict": state}, temporary)
            temporary.replace(path)
            protocol.json_write(record, {
                "protocol_sha256": digest, "checkpoint_sha256": protocol.file_digest(path),
                "best": best, "curve": curve, "gap_scale_mm2": float(scale) * 1e6,
            })


def load_fitted(args, seed, arm):
    path = checkpoint_path(args, seed, arm)
    metadata = v1.json_read(path.with_suffix(".json"))
    digest = design_digest(args)
    if metadata["protocol_sha256"] != digest or metadata["checkpoint_sha256"] != protocol.file_digest(path):
        raise ValueError(f"Checkpoint provenance mismatch: {path}")
    saved = torch.load(path, map_location=args.device, weights_only=True)
    if (saved["seed"], saved["arm"], saved["protocol_sha256"]) != (seed, arm, digest):
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    model = load_base(args, seed)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


@torch.no_grad()
def forecast(model, data, limit, candidates=None):
    all_results = {arm: [] for arm in ARMS}
    for ids in torch.arange(len(data), device=data.reference.device).split(20):
        task = data.task[:2 * len(ids)]
        reference = data.reference[ids]
        issued = data.issued[ids]
        if candidates is not None:
            issued = issued[:, :, candidates]
        if not torch.equal(issued[:, 0], issued[:, 1]):
            raise ValueError("The gain pair must share issued query actions")
        belief = repair.posterior(model, data, ids, repair.GAIN_HISTORY)
        prior_task = task[:len(ids)]
        prior, _ = model.query_predictions(reference, None, issued[:, 0], prior_task,
                                           include_sensor=False, position_limit=limit)
        posterior, _ = model.query_predictions(reference.repeat_interleave(2, dim=0), belief,
                                               issued.flatten(0, 1), task,
                                               include_sensor=False, position_limit=limit)
        # Evaluate the prior once so rounding cannot change the choice under one gain.
        zero = model.denormalize(prior[..., -1, :], prior_task)[..., cc.OPENING].double().cpu().numpy() * 1000.0
        zero = np.broadcast_to(zero[:, None], (len(ids), 2, issued.shape[2]))
        matched = (model.denormalize(posterior[..., -1, :], task)[..., cc.OPENING]
                   .reshape(zero.shape).double().cpu().numpy() * 1000.0)
        common = zero + (matched - zero).mean(axis=-1, keepdims=True)
        common = np.clip(common, 1000.0 * limit[1], 1000.0 * limit[2])
        batch = {MATCHED: matched, "zero_feedback": zero, "common_correction": common,
                 "swapped_posterior": matched[:, ::-1]}
        for arm, array in batch.items():
            if not np.isfinite(array).all():
                raise FloatingPointError(f"Non-finite evaluation opening for {arm}")
            all_results[arm].append(array)
    return {arm: np.concatenate(chunks) for arm, chunks in all_results.items()}


def scores(predictions, truth_mm, goal_mm):
    true_cost = np.square(truth_mm - goal_mm[:, None, None])
    floor = true_cost.min(axis=-1)
    indices = {arm: np.square(opening - goal_mm[:, None, None]).argmin(axis=-1)
               for arm, opening in predictions.items()}
    regrets = {arm: np.take_along_axis(true_cost, choice[..., None], axis=-1)[..., 0] - floor
               for arm, choice in indices.items()}
    return indices, regrets


def freeze_selection(args, design):
    path = args.output / "selected-checkpoints.json"
    if path.is_file():
        saved = v1.json_read(path)
        if saved["protocol_sha256"] != design_digest(args):
            raise ValueError("The selected checkpoints belong to a different design")
        for arm, seeds in saved["selected_checkpoint_sha256"].items():
            for seed, digest in seeds.items():
                if protocol.file_digest(checkpoint_path(args, seed, arm)) != digest:
                    raise ValueError(f"Selected checkpoint changed: {seed} {arm}")
        return saved
    dev = repair.DrawerData(design["training_cohorts"]["development"], args.device)
    truth = dev.opening[:, :, repair.FIT_CANDIDATES, -1].double().cpu().numpy() * 1000.0
    goal = dev.goal.double().cpu().numpy() * 1000.0
    detail = {}
    for arm in WEIGHTS:
        detail[arm] = {}
        for seed in v2_exp.SEEDS:
            model = load_fitted(args, seed, arm)
            prediction = forecast(model, dev, design["query_position_limit"], candidates=repair.FIT_CANDIDATES)
            _, result = scores(prediction, truth, goal)
            detail[arm][str(seed)] = {name: float(value.mean()) for name, value in result.items()}
    ranking = min((arm for arm, weight in WEIGHTS.items() if weight > 0),
                  key=lambda arm: (np.mean([x[MATCHED] for x in detail[arm].values()]), WEIGHTS[arm]))
    chosen = {"trajectory": "trajectory", "ranking": ranking}
    saved = {
        "protocol_sha256": design_digest(args), "selected": chosen, "ranking_weight": WEIGHTS[ranking],
        "development_regret_mm2": detail,
        "selected_checkpoint_sha256": {arm: {str(seed): protocol.file_digest(checkpoint_path(args, seed, arm))
                                              for seed in v2_exp.SEEDS} for arm in chosen.values()},
    }
    protocol.json_write(path, saved)
    print(f"Checkpoints sealed without reading the prospective cohort: {chosen}", flush=True)
    return saved


class FormalDrawerData:
    def __init__(self, args, design):
        manifest = v1.json_read(args.dataset / "manifest.json")
        summary_path = args.dataset / "test-summary.json"
        summary = v1.json_read(summary_path)
        if summary["manifest_sha256"] != design["collection_manifest_sha256"]:
            raise ValueError("The completed cohort does not match the frozen collection")
        excluded = set(summary["excluded_initial_ids"])
        allowed = [initial for initial in manifest["ordered_initial_ids"] if initial not in excluded][:collection.TARGET]
        if len(allowed) != collection.TARGET or allowed != summary["initial_ids"]:
            raise ValueError("The formal cohort must contain the first 200 eligible frozen seeds")
        if len(summary["records"]) != collection.TARGET:
            raise ValueError("Formal replay verification is incomplete")
        self.initials = allowed
        self.summary_sha256 = protocol.file_digest(summary_path)
        self.excluded = summary["excluded_initial_ids"]
        rows = []
        for initial, record in zip(allowed, summary["records"]):
            path = collection.replay_path(args.dataset, initial)
            if record["initial"] != initial or record["sha256"] != protocol.file_digest(path):
                raise ValueError(f"Formal replay record is invalid: {path}")
            with np.load(path, allow_pickle=False) as source:
                fields = ("reference_obs", "history_action", "history_observation", "query_action", "opening_truth", "goal")
                rows.append([source[name] for name in fields])
        references, histories, readings, issued, truth, goal = [np.stack(column) for column in zip(*rows)]
        if not np.allclose(goal, 0.145, rtol=0, atol=1e-7):
            raise ValueError("Formal replay target differs from the frozen 145 mm goal")
        for name, values in (
            ("reference", references), ("histories", np.repeat(histories[:, None, None], 2, axis=1)),
            ("sensed", readings[:, :, None]), ("issued", np.repeat(issued[:, None], 2, axis=1)),
        ):
            setattr(self, name, torch.as_tensor(values, dtype=torch.float32, device=args.device))
        self.truth_mm = truth[..., -1].astype(np.float64) * 1000.0
        self.goal_mm = goal.astype(np.float64) * 1000.0
        self.task = torch.full((2 * len(self),), cc.TASK_INDEX, dtype=torch.long, device=args.device)
        self.mask = torch.zeros(self.sensed.shape[-2], dtype=torch.bool, device=args.device)
        self.mask[list(cc.FEEDBACK_STEPS)] = True

    def __len__(self):
        return len(self.initials)

    def oracle(self):
        view = cc.Pools(self.initials, self.reference.cpu().numpy(), self.histories[:, :, 0].cpu().numpy(),
                        self.sensed[:, :, 0].cpu().numpy(), self.issued[:, 0].cpu().numpy(),
                        self.truth_mm, self.goal_mm)
        _, best, flip, report = cc.oracle(view)
        return best, flip, report


def summarize(regrets, indices, best, keep):
    if not keep.any():
        return None
    stats = v2_exp.PairedStatistics(np.full(int(keep.sum()), cc.TASK_INDEX), samples=cc.BOOTSTRAP_SAMPLES)
    values = {arm: r[keep] for arm, r in regrets.items()}
    return {
        "initial_states": int(keep.sum()),
        "mean_regret_mm2": {arm: float(data.mean()) for arm, data in values.items()},
        "paired_vs": {arm: stats.contrast(values[MATCHED], values[arm], rmse=False) for arm in BASELINES},
        "exact_oracle_hits": {arm: int((choice[keep] == best[keep]).sum()) for arm, choice in indices.items()},
    }


def aggregate(regrets_by_seed, keep):
    if not keep.any():
        return None
    stats = v2_exp.PairedStatistics(np.full(int(keep.sum()), cc.TASK_INDEX), samples=cc.BOOTSTRAP_SAMPLES)
    averaged = {arm: np.mean([r[arm][keep] for r in regrets_by_seed.values()], axis=0) for arm in ARMS}
    return {
        "initial_states": int(keep.sum()),
        "mean_regret_mm2": {arm: float(data.mean()) for arm, data in averaged.items()},
        "paired_vs": {arm: stats.contrast(averaged[MATCHED], averaged[arm], rmse=False) for arm in BASELINES},
    }


def evaluate(args, design):
    selection = freeze_selection(args, design)
    data = FormalDrawerData(args, design)
    best, flip, oracle = data.oracle()
    all_initials = np.ones(len(data), dtype=bool)
    limit = design["query_position_limit"]
    report = {
        "protocol_sha256": design_digest(args), "collection_summary_sha256": data.summary_sha256,
        "selected_checkpoints_sha256": protocol.file_digest(args.output / "selected-checkpoints.json"),
        "initial_ids": data.initials, "excluded_initial_ids": data.excluded,
        "oracle": oracle, "opening_truth_mm": data.truth_mm.tolist(), "goal_mm": data.goal_mm.tolist(),
        "fits": {},
    }
    models = {}
    for mode, arm in selection["selected"].items():
        predictions, per_seed = {}, {}
        for seed in v2_exp.SEEDS:
            model = load_fitted(args, seed, arm)
            result = forecast(model, data, limit)
            indices, regrets = scores(result, data.truth_mm, data.goal_mm)
            predictions[str(seed)] = regrets
            per_seed[str(seed)] = {
                "all": summarize(regrets, indices, best, all_initials),
                "meaningful_flip": summarize(regrets, indices, best, flip),
                "choices": {name: x.tolist() for name, x in indices.items()},
                "opening_prediction_mm": {name: x.tolist() for name, x in result.items()},
            }
            print(f"Formal {mode}, seed {seed}, {len(data)} independent paired initial states", flush=True)
        all_results = aggregate(predictions, all_initials)
        gate = {
            arm: {
                "positive_pooled_interval": all_results["paired_vs"][arm]["paired_95_ci"][0] > 0,
                "positive_point_estimate_at_every_seed": all(
                    x["all"]["paired_vs"][arm]["improvement"] > 0 for x in per_seed.values()
                ),
            }
            for arm in ("zero_feedback", "common_correction")
        }
        models[mode] = predictions
        report["fits"][mode] = {
            "fit_arm": arm, "by_seed": per_seed, "all": all_results,
            "meaningful_flip": aggregate(predictions, flip),
            "decision_gate": gate, "passes": all(all(row.values()) for row in gate.values()),
        }
    stats = v2_exp.PairedStatistics(np.full(len(data), cc.TASK_INDEX), samples=cc.BOOTSTRAP_SAMPLES)
    fit_regrets = {name: np.stack([rs[MATCHED] for rs in seeds.values()]) for name, seeds in models.items()}
    report["matched_ranking_vs_trajectory"] = stats.contrast(
        fit_regrets["ranking"].mean(axis=0), fit_regrets["trajectory"].mean(axis=0), rmse=False,
    )
    report["matched_ranking_vs_trajectory_by_seed"] = {
        str(seed): stats.contrast(fit_regrets["ranking"][i], fit_regrets["trajectory"][i], rmse=False)
        for i, seed in enumerate(v2_exp.SEEDS)
    }
    path = args.output / "formal-evaluation.json"
    protocol.json_write(path, report)
    print(f"Formal outcome: {path}; ranked-model gate {report['fits']['ranking']['passes']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "fit", "select", "evaluate"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=collection.DATASET)
    parser.add_argument("--repair", type=Path, default=repair.OUTPUT)
    parser.add_argument("--checkpoints", type=Path, default=v2_exp.OUTPUT)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--seed", action="append", choices=v2_exp.SEEDS, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    design = freeze_protocol(args)
    print(f"Frozen decision protocol: {args.output / 'decision-protocol.json'}", flush=True)
    if args.stage == "fit":
        for seed in args.seed or v2_exp.SEEDS:
            fit(args, design, seed)
    elif args.stage == "select":
        freeze_selection(args, design)
    elif args.stage == "evaluate":
        evaluate(args, design)


if __name__ == "__main__":
    main()
