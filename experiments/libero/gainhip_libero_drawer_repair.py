"""Evaluate bounded drawer rollouts and fine-tune with matched gain-response supervision."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import torch
from torch.nn import functional as F

from experiments.libero import gainhip_libero_candidate_corrections as cc
from experiments.libero import gainhip_libero_dataset as v1
from experiments.libero import gainhip_libero_drawer_repair_data as repair_data
from experiments.libero import gainhip_libero_protocol as protocol
from experiments.libero import gainhip_libero_train as train
from experiments.libero import gainhip_libero_v2_dataset as v2
from experiments.libero import gainhip_libero_v2_experiment as v2_exp


OUTPUT = v2_exp.OUTPUT.with_name("libero_drawer_repair")
DEVELOPMENT = v2.ROOT / "datasets/libero_gainhip_v3/scoring"
ASSET = v2.ROOT / ".local/LIBERO/libero/libero/assets/articulated_objects/wooden_cabinet.xml"
HORIZONS = (8, 16, 32)
FIT_WEIGHTS = {"bounded_nll": 0.0, "bounded_paired": 1.0}
FIT_CANDIDATES = tuple(i for i, name in enumerate(v2.QUERY_NAMES) if name != "reverse")
EPOCHS = 32
BATCH_SIZE = 6
LEARNING_RATE = 3e-4
GAIN_HISTORY = cc.GAIN_PROBE


def freeze_protocol(args):
    old = v1.json_read(args.v2 / "training-manifest.json")
    dev = v1.json_read(args.development / "manifest.json")
    fresh = v1.json_read(args.fresh / "manifest.json")
    cohorts = {}
    for name, root, split, settings in (
        ("train", args.v2, "train", old), ("development", args.development, "train", dev),
        ("fresh", args.fresh, "test", fresh),
    ):
        cohorts[name] = {
            "root": str(root), "split": split, "initial_ids": settings["splits"][split][cc.TASK],
            "manifest_sha256": protocol.file_digest(root / "manifest.json"),
        }
    ids = [initial for source in cohorts.values() for initial in source["initial_ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Repair training, development, and fresh evaluation must use disjoint initial IDs")
    joint = ElementTree.parse(ASSET).find(".//joint[@name='middle_level']")
    if joint is None or joint.attrib.get("limited") != "true":
        raise ValueError("The archived middle drawer must have a limited slide joint")
    lower, upper = map(float, joint.attrib["range"].split())
    if v1.git_commit(v2.ROOT / ".local/LIBERO") != fresh["environment"]["libero_commit"]:
        raise ValueError("The drawer range must come from the archived simulator asset")
    design = {
        "cohorts": cohorts,
        "opening_position_limit": [cc.OPENING, -upper, -lower],
        "asset_sha256": protocol.file_digest(ASSET),
        "model_source_sha256": protocol.file_digest(Path(train.__file__).with_name("gainhip_libero_model.py")),
        "v2_training_manifest_sha256": protocol.file_digest(args.v2 / "training-manifest.json"),
        "source_checkpoints": {str(seed): protocol.file_digest(args.checkpoints / f"seed-{seed}-full.pt")
                               for seed in v2_exp.SEEDS},
        "training": {
            "arms": FIT_WEIGHTS, "epochs": EPOCHS, "batch_size_initials": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "query_names": [v2.QUERY_NAMES[i] for i in FIT_CANDIDATES],
            "nll": "original v2 trajectory Gaussian NLL; four 8-feedback batches per zero-feedback batch",
            "paired": "smooth L1 on centered two-gain opening responses, scaled by training RMS at each horizon",
            "checkpoint_selection": "development mean of 0- and 8-feedback trajectory NLL plus 8-feedback paired loss",
        },
        "evaluation": {
            "horizons": list(HORIZONS), "phase": "engaged", "gains": list(cc.GAINS), "damping_multiplier": 1.0,
            "feedback_steps": list(cc.FEEDBACK_STEPS), "history_speed_delta_m_s": 0.0, "history_probe": "gain",
            "candidate_names": list(v2.QUERY_NAMES), "minimum_gap_mm": cc.MIN_GAP_MM,
            "bootstrap_samples": cc.BOOTSTRAP_SAMPLES,
        },
    }
    path = args.output / "repair-protocol.json"
    if path.exists():
        if v1.json_read(path) != design:
            raise ValueError(f"The run differs from the frozen repair protocol at {path}")
    else:
        protocol.json_write(path, design)
    return design


class DrawerData:
    def __init__(self, source, device):
        self.initials = source["initial_ids"]
        rows = []
        for initial in self.initials:
            path = Path(source["root"]) / source["split"] / cc.TASK / f"init-{initial:02d}.npz"
            with np.load(path, allow_pickle=False) as f:
                if f["manifest_sha256"].item() != source["manifest_sha256"]:
                    raise ValueError(f"Unexpected dataset manifest in {path}")
                np.testing.assert_allclose(f["gains"], cc.GAINS, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(f["feedback_steps"], cc.FEEDBACK_STEPS)
                if f["factors"][0] != 1.0 or f["velocity_delta"][0] != 0.0:
                    raise ValueError(f"Expected nominal damping and first history speed in {path}")
                histories = f["history_action"][cc.ANCHOR, :, 0]
                sensed = f["history_observation"][cc.ANCHOR, :, 0]
                issued = f["query_action"][cc.ANCHOR, :, 0]
                applied = f["query_applied_action"][cc.ANCHOR, :, 0]
                expected = issued.copy()
                expected[..., :3] *= np.asarray(cc.GAINS)[:, None, None, None]
                np.testing.assert_array_equal(histories[0], histories[1])
                np.testing.assert_array_equal(issued[0], issued[1])
                np.testing.assert_allclose(applied, expected, atol=1e-7, rtol=1e-7)
                query = f["query_truth"][cc.ANCHOR, :, 0]
                start = query[..., 0, :9]
                np.testing.assert_allclose(start, np.broadcast_to(start[0, 0], start.shape), atol=2e-6, rtol=0)
                rows.append((
                    f["reference_obs"][cc.ANCHOR], histories.reshape(2, -1, *histories.shape[-2:]),
                    sensed.reshape(2, -1, *sensed.shape[-2:]), issued, applied,
                    f["query_observation"][cc.ANCHOR, :, 0, :, 1:],
                    query[..., 1:, cc.OPENING], f["goal"][cc.ANCHOR, cc.OPENING],
                ))
        fields = ("reference", "histories", "sensed", "issued", "applied", "observed", "opening", "goal")
        for name, values in zip(fields, zip(*rows)):
            joined = np.stack(values)
            if not np.isfinite(joined).all():
                raise FloatingPointError(f"Non-finite {name} for {source['root']}")
            dtype = torch.float64 if name == "goal" else torch.float32
            setattr(self, name, torch.as_tensor(joined, dtype=dtype, device=device))
        self.task = torch.full((2 * len(self.initials),), cc.TASK_INDEX, dtype=torch.long, device=device)
        self.mask = torch.zeros(self.sensed.shape[-2], dtype=torch.bool, device=device)
        self.mask[list(cc.FEEDBACK_STEPS)] = True

    def __len__(self):
        return len(self.initials)

    def scoring_pools(self):
        return cc.Pools(
            self.initials, self.reference.cpu().numpy(), self.histories[:, :, GAIN_HISTORY].cpu().numpy(),
            self.sensed[:, :, GAIN_HISTORY].cpu().numpy(), self.issued[:, 0].cpu().numpy(),
            self.opening[..., -1].double().cpu().numpy() * 1000.0,
            self.goal.double().cpu().numpy() * 1000.0,
        )


def posterior(model, data, ids, history, *, nominal_only=False):
    actions = data.histories[ids, :, history]
    readings = data.sensed[ids, :, history]
    if nominal_only:
        belief = model.filter_history(data.reference[ids], actions[:, 0], readings[:, 0],
                                      data.mask, data.task[:len(ids)])
        return belief.mean.repeat_interleave(2, dim=0), belief.covariance.repeat_interleave(2, dim=0)
    return model.filter_history(data.reference[ids].repeat_interleave(2, dim=0), actions.flatten(0, 1),
                                readings.flatten(0, 1), data.mask, data.task[:2 * len(ids)])


def centered_response(opening):
    response = opening[:, 1] - opening[:, 0]
    return response - response.mean(dim=1, keepdim=True)


def objective(model, data, ids, history, feedback, limit, scales):
    task = data.task[:2 * len(ids)]
    reference = data.reference[ids].repeat_interleave(2, dim=0)
    belief = posterior(model, data, ids, history) if feedback else None
    actions = data.issued[ids][:, :, FIT_CANDIDATES].flatten(0, 1)
    means, variance = model.query_predictions(reference, belief, actions, task, position_limit=limit)
    observations = data.observed[ids][:, :, FIT_CANDIDATES].flatten(0, 1)
    nll = train.trajectory_nll(model, means, variance, observations, task)
    if not feedback:
        return nll, nll.new_zeros(())
    steps = [step - 1 for step in HORIZONS]
    opening = model.denormalize(means[..., steps, :], task)[..., cc.OPENING]
    opening = opening.reshape(len(ids), 2, len(FIT_CANDIDATES), len(HORIZONS))
    truth = data.opening[ids][:, :, FIT_CANDIDATES][..., steps]
    error = (centered_response(opening) - centered_response(truth)) / scales
    return nll, F.smooth_l1_loss(error, torch.zeros_like(error))


def load_v2(args, seed):
    settings = SimpleNamespace(dataset=args.v2, output=args.checkpoints, device=args.device)
    return v2_exp.checkpoint(settings, seed, "full", v1.json_read(args.v2 / "manifest.json"), pilot=False)


@torch.no_grad()
def validation(model, data, limit, scales):
    ids = torch.arange(len(data), device=data.reference.device)
    model.eval()
    zero, _ = objective(model, data, ids, GAIN_HISTORY, False, limit, scales)
    fitted, paired = objective(model, data, ids, GAIN_HISTORY, True, limit, scales)
    nll = float((zero + fitted) * 0.5)
    return {"score": nll + float(paired), "nll": nll, "paired": float(paired)}


def fit(args, design, seed):
    learn = DrawerData(design["cohorts"]["train"], args.device)
    dev = DrawerData(design["cohorts"]["development"], args.device)
    limit = design["opening_position_limit"]
    truth = learn.opening[:, :, FIT_CANDIDATES][..., [h - 1 for h in HORIZONS]]
    scales = centered_response(truth).square().mean(dim=(0, 1)).sqrt().clamp_min(0.001)
    digest = protocol.file_digest(args.output / "repair-protocol.json")
    for name, weight in FIT_WEIGHTS.items():
        model = load_v2(args, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
        generator = torch.Generator().manual_seed(seed)
        best = validation(model, dev, limit, scales)
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_epoch = 0
        curve = [{"epoch": 0, **best}]
        print(f"Seed {seed} {name} start: {best}", flush=True)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for step, ids in enumerate(torch.randperm(len(learn), generator=generator).split(BATCH_SIZE)):
                history = (epoch - 1 + step) % learn.histories.shape[2]
                feedback = (epoch - 1 + step) % 5 != 0
                nll, paired = objective(model, learn, ids.to(args.device), history, feedback, limit, scales)
                loss = nll + weight * paired
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss for seed {seed} in {name} at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            current = validation(model, dev, limit, scales)
            if not np.isfinite(current["score"]):
                raise FloatingPointError(f"Non-finite development score for seed {seed} in {name}")
            curve.append({"epoch": epoch, **current})
            if current["score"] < best["score"]:
                best_epoch, best = epoch, current
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if epoch % 4 == 0:
                print(f"Seed {seed} {name} {epoch}/{EPOCHS}: {current}; best epoch {best_epoch}", flush=True)
        path = args.output / f"seed-{seed}-{name}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"state_dict": best_state, "seed": seed, "arm": name, "protocol_sha256": digest,
                    "epoch": best_epoch}, temporary)
        temporary.replace(path)
        protocol.json_write(path.with_suffix(".json"), {
            "protocol_sha256": digest, "checkpoint_sha256": protocol.file_digest(path),
            "best_epoch": best_epoch, "best": best, "curve": curve,
            "training_response_scale_mm": (scales.cpu() * 1000.0).tolist(),
        })


def load_repair(args, seed, arm):
    path = args.output / f"seed-{seed}-{arm}.pt"
    log = v1.json_read(path.with_suffix(".json"))
    digest = protocol.file_digest(args.output / "repair-protocol.json")
    if log["protocol_sha256"] != digest or log["checkpoint_sha256"] != protocol.file_digest(path):
        raise ValueError(f"Unmatched repair checkpoint {path}")
    saved = torch.load(path, weights_only=True, map_location=args.device)
    if (saved["seed"], saved["arm"], saved["protocol_sha256"]) != (seed, arm, digest):
        raise ValueError(f"Invalid repair checkpoint identity in {path}")
    model = load_v2(args, seed)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


@torch.no_grad()
def forecast(model, data, limit):
    ids = torch.arange(len(data), device=data.reference.device)
    refs = data.reference.repeat_interleave(2, dim=0)
    issued = data.issued.flatten(0, 1)
    applied = data.applied.flatten(0, 1)
    beliefs = posterior(model, data, ids, GAIN_HISTORY)
    fixed_nominal = posterior(model, data, ids, GAIN_HISTORY, nominal_only=True)

    def opening(belief, actions):
        means, _ = model.query_predictions(refs, belief, actions, data.task, include_sensor=False,
                                            position_limit=limit)
        selected = means[..., [step - 1 for step in HORIZONS], :]
        values = model.denormalize(selected, data.task)[..., cc.OPENING]
        return values.reshape(*data.opening.shape[:-1], len(HORIZONS)).double().cpu().numpy() * 1000.0

    full = opening(beliefs, issued)
    prior = opening(None, issued)
    applied_result = opening(fixed_nominal, applied)
    if not all(np.isfinite(array).all() for array in (full, prior, applied_result)):
        raise FloatingPointError("Non-finite physical predictions in repair evaluation")
    np.testing.assert_allclose(prior[:, 0], prior[:, 1], atol=1e-6, rtol=0)
    if limit is not None:
        for array in (full, prior, applied_result):
            if array.min() < limit[1] * 1000 - 1e-3 or array.max() > limit[2] * 1000 + 1e-3:
                raise ValueError("A projected drawer position is outside its joint range")
    return {
        "candidate_correction": full,
        "zero_feedback": prior,
        "common_correction": prior + (full - prior).mean(axis=2, keepdims=True),
        "applied_with_fixed_nominal": applied_result,
    }


def difference_metrics(truth, prediction, stats):
    y = [cc.pair_response(truth[..., i]) for i in range(len(HORIZONS))]
    pred = [cc.pair_response(prediction[..., i]) for i in range(len(HORIZONS))]
    by_step = {}
    for step, target, forecast_at_step in zip(HORIZONS, y, pred):
        active = np.abs(target) >= cc.MIN_GAP_MM
        agreement = target * forecast_at_step
        by_step[str(step)] = {
            "difference_rmse_vs_zero_response_mm": stats.contrast(
                np.square(forecast_at_step - target), np.square(target),
            ),
            "pairs_above_threshold": int(active.sum()),
            "correct_direction": int((active & (agreement > 0)).sum()),
            "opposite_direction": int((active & (agreement < 0)).sum()),
            "ties": int((active & (forecast_at_step == 0)).sum()),
        }
    flips = (np.abs(y[1]) >= cc.MIN_GAP_MM) & (np.abs(y[2]) >= cc.MIN_GAP_MM) & (y[1] * y[2] < 0)
    return {
        "by_step": by_step,
        "true_16_to_32_reversals": int(flips.sum()),
        "reversals_correct_at_both_steps": int((flips & (y[1] * pred[1] > 0) & (y[2] * pred[2] > 0)).sum()),
    }


def comparison(data, truth, scored, stats, cost, improved, baseline):
    answer = {}
    for key in ("candidate_correction", "applied_with_fixed_nominal"):
        measured = cc.pair_response(truth[..., -1])
        errors = [np.square(cc.pair_response(scored[name][key][..., -1]) - measured)
                  for name in (improved, baseline)]
        answer[f"{key}_difference_rmse_mm"] = stats.contrast(*errors)
    regrets = []
    goal = data.goal.cpu().numpy()[:, None, None]
    for name in (improved, baseline):
        rank = np.square(scored[name]["candidate_correction"][..., -1] - goal * 1000).argmin(axis=-1)
        regrets.append(np.take_along_axis(cost, rank[..., None], axis=-1)[..., 0] - cost.min(axis=-1))
    answer["candidate_correction_regret_mm2"] = stats.contrast(*regrets, rmse=False)
    return answer


def evaluate(args, design, name, fitted):
    source = design["cohorts"][name]
    if name == "fresh":
        summary = v1.json_read(Path(source["root"]) / "test-summary.json")
        if summary["manifest_sha256"] != source["manifest_sha256"] or summary["shards"] != len(source["initial_ids"]):
            raise ValueError("Fresh replay collection must finish verification before evaluation")
    data = DrawerData(source, args.device)
    pools = data.scoring_pools()
    truth = data.opening[..., [step - 1 for step in HORIZONS]].double().cpu().numpy() * 1000.0
    cost, best, meaningful, oracle = cc.oracle(pools)
    stats = v2_exp.PairedStatistics(np.full(len(data), cc.TASK_INDEX), samples=cc.BOOTSTRAP_SAMPLES)
    result = {
        "protocol_sha256": protocol.file_digest(args.output / "repair-protocol.json"),
        "cohort": name, "initial_ids": data.initials, "horizons": list(HORIZONS),
        "oracle": oracle, "true_opening_at_horizons_mm": truth.tolist(), "goal_mm": pools.goal_mm.tolist(), "seeds": {},
    }
    limit = design["opening_position_limit"]
    for seed in v2_exp.SEEDS:
        base = load_v2(args, seed).eval()
        scored = {"original": forecast(base, data, None), "bounded_frozen": forecast(base, data, limit)}
        contrasts = [("bounded_frozen", "original")]
        if fitted:
            for arm in FIT_WEIGHTS:
                scored[arm] = forecast(load_repair(args, seed, arm), data, limit)
            contrasts += [("bounded_paired", "bounded_nll"), ("bounded_paired", "original")]
        arm_report = {}
        for arm, values in scored.items():
            decision = cc.evaluate(
                pools, {key: forecasts[..., -1] for key, forecasts in values.items()
                        if key != "applied_with_fixed_nominal"}, stats, cost, best, meaningful,
            )
            arm_report[arm] = {
                "decision": decision,
                "candidate_correction": difference_metrics(truth, values["candidate_correction"], stats),
                "applied_with_fixed_nominal": difference_metrics(truth, values["applied_with_fixed_nominal"], stats),
                "opening_at_horizons_mm": {key: x.tolist() for key, x in values.items()},
            }
        result["seeds"][str(seed)] = {
            "arms": arm_report,
            "contrasts": {f"{arm}_vs_{baseline}": comparison(data, truth, scored, stats, cost, arm, baseline)
                          for arm, baseline in contrasts},
        }
        print(f"{name}: seed {seed} evaluated on {len(data)} original initial states", flush=True)
    path = args.output / f"{name}-{'evaluation' if fitted else 'frozen'}.json"
    protocol.json_write(path, result)
    print(f"Results: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "fit", "diagnose", "evaluate"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--v2", type=Path, default=v2.OUTPUT)
    parser.add_argument("--checkpoints", type=Path, default=v2_exp.OUTPUT)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--fresh", type=Path, default=repair_data.DATASET)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--seed", action="append", choices=v2_exp.SEEDS, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    design = freeze_protocol(args)
    print(f"Frozen repair protocol: {args.output / 'repair-protocol.json'}", flush=True)
    if args.stage == "fit":
        for seed in args.seed or v2_exp.SEEDS:
            fit(args, design, seed)
    elif args.stage == "diagnose":
        evaluate(args, design, "development", fitted=False)
    elif args.stage == "evaluate":
        evaluate(args, design, "fresh", fitted=True)


if __name__ == "__main__":
    main()
