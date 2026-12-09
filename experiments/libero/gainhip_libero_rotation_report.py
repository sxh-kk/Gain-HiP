"""Independently audit held-out rotation rollouts and report paired task effects."""

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
import torch

from experiments.libero.gainhip_libero_protocol import file_digest, json_write
from experiments.libero.gainhip_libero_rotation_fit import ARCHIVE_SHAPES, load_direction_predictor


TASKS = {
    "bowl-rotation": "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "milk-rotation": "pick_up_the_milk_and_place_it_in_the_basket",
}
CASES = {"nominal": 0.0, "low": -12.0, "high": 12.0}
FIXED = ("fixed_low", "fixed_high")
INFERRED = ("gainhip_10", "eef_10")
METHODS = ("native", *FIXED, "known_parameter", *INFERRED)
WARMUP, PROBE = 30, 10
PREFIX = WARMUP + PROBE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def rotated(xy, degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return xy @ np.array([[c, s], [-s, c]])


def prior_seeds(paths, panel, task):
    found = {}
    for root in paths:
        candidates = ({root} if root.is_file() else {
            root / "manifest.json", root / panel / "manifest.json",
            root / "test" / panel / "manifest.json", root / "train-data" / "manifest.json",
            root / "train-data" / panel / "manifest.json",
        })
        for path in sorted(candidates):
            if not path.is_file():
                continue
            manifest = read_json(path)
            if manifest.get("task") == task:
                found[str(path)] = sorted(set(manifest.get("seeds", [])) | set(manifest.get("train", []))
                                          | set(manifest.get("validation", [])))
    return found


def audit_fit(run, panel, task, test, counts, earlier):
    train_dir = run / "train-data" / panel
    fit_dir = run / "fit" / panel
    # The first single-task pilot stored these directories without a panel layer.
    if not train_dir.is_dir():
        train_dir = run / "train-data"
    if not fit_dir.is_dir():
        fit_dir = run / "fit"
    train_path = train_dir / "manifest.json"
    train = read_json(train_path)
    report_path, artifact_path = fit_dir / "report.json", fit_dir / "direction.pt"
    report = read_json(report_path)
    train_ids, dev_ids, test_ids = train["train"], train["validation"], test["seeds"]
    all_ids = train_ids + dev_ids + test_ids
    require(train["task"] == report["task"] == test["task"] == task, f"{panel}: task mismatch")
    require(train["cases"] == report["cases"] == [CASES["low"], CASES["high"]] and test["cases"] == CASES,
            f"{panel}: rotation support mismatch")
    require((train["warmup_steps"], train["probe_steps"], train["query_steps"]) == (WARMUP, PROBE, 16)
            and (test["wait_steps"], test["replan_steps"]) == (WARMUP, PROBE), f"{panel}: time protocol mismatch")
    require(tuple(map(len, (train_ids, dev_ids, test_ids))) == counts
            and all(type(seed) is int and seed >= 0 for seed in all_ids)
            and len(set(all_ids)) == sum(counts), f"{panel}: wrong family counts or overlapping initial IDs")
    require(not any(set(all_ids).intersection(ids) for ids in earlier.values()),
            f"{panel}: overlap with a supplied earlier run")
    hashes = report["hashes"]
    artifact_hash = file_digest(artifact_path)
    expected_direction = {
        "selected": report["selected"], "train_families": train_ids, "validation_families": dev_ids,
        "sha256": artifact_hash, "fit_report_sha256": file_digest(report_path),
    }
    require(test["direction_fit"] == expected_direction and report["train_families"] == train_ids
            and report["validation_families"] == dev_ids, f"{panel}: held-out fit provenance mismatch")
    expected_variant = ("fine_tuned" if report["fine_tuned"]["validation"]["correct"] >
                        report["frozen"]["validation"]["correct"] else "frozen")
    require(report["selected"] == expected_variant, f"{panel}: validation selection rule was violated")
    require(hashes["direction_sha256"] == artifact_hash and hashes["manifest_sha256"] == file_digest(train_path),
            f"{panel}: model or training manifest hash mismatch")
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    require(artifact["task"] == task and artifact["selected"] == report["selected"]
            and artifact["cases"] == train["cases"], f"{panel}: artifact metadata mismatch")
    require(artifact["hashes"] == {key: value for key, value in hashes.items() if key != "direction_sha256"},
            f"{panel}: artifact and report hash records differ")
    for key in ("checkpoint", "stats", "fastwam_config"):
        require(train["sha256"][key] == test["provenance"][key]["sha256"], f"{panel}: {key} changed after fitting")
    require(train["sha256"]["bddl"] == test["bddl_sha256"], f"{panel}: scenario changed after fitting")

    archives = set((train_dir / "records").glob("family-*.npz"))
    require(archives == {train_dir / "records" / f"family-{seed}.npz" for seed in train_ids + dev_ids}
            and set(hashes["archive_sha256"]) == {str(seed) for seed in train_ids + dev_ids},
            f"{panel}: unexpected fitting archives")
    anchor_hashes = set()
    for archive in sorted(archives):
        seed = archive.stem.removeprefix("family-")
        require(hashes["archive_sha256"][seed] == file_digest(archive), f"{archive}: hash mismatch")
        with np.load(archive, allow_pickle=False) as data:
            for name, shape in ARCHIVE_SHAPES.items():
                require(data[name].shape == shape and np.isfinite(data[name]).all(), f"{archive}: invalid {name}")
            anchor_hash = array_digest(data["anchor"])
            require(anchor_hash == data["anchor_sha256"].item() and anchor_hash not in anchor_hashes,
                    f"{archive}: duplicate or mismatched fitting anchor")
            anchor_hashes.add(anchor_hash)
            np.testing.assert_array_equal(data["case_angles_degrees"], train["cases"], err_msg=str(archive))
            for kind in ("probe", "query"):
                actions = data[f"{kind}_actions"]
                applied = data[f"{kind}_applied_actions"]
                np.testing.assert_array_equal(actions[0], actions[1], err_msg=str(archive))
                np.testing.assert_array_equal(actions[..., 2:], applied[..., 2:], err_msg=str(archive))
                for index, angle in enumerate(train["cases"]):
                    np.testing.assert_allclose(
                        applied[index, ..., :2], rotated(actions[index, ..., :2], angle).clip(-1, 1),
                        rtol=0, atol=1e-7, err_msg=str(archive),
                    )
            initial = data["probe_observations"][0, 0]
            np.testing.assert_allclose(data["probe_observations"][:, 0], np.broadcast_to(initial, (2, 9)),
                                       rtol=0, atol=1e-7, err_msg=str(archive))
            np.testing.assert_allclose(data["query_observations"][:, :, 0], np.broadcast_to(initial, (2, 2, 9)),
                                       rtol=0, atol=1e-7, err_msg=str(archive))
    return artifact_path, expected_direction


def audit_branch(path, expected, prefix, case, method, budget):
    meta = read_json(path / "record.json")
    assumed = None if method == "native" else CASES[method.removeprefix("fixed_")]
    with np.load(path / "steps.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    issued, applied, observed = (arrays[key] for key in ("issued_action", "applied_action", "sim_observation"))
    n = len(issued)
    require(PREFIX < n <= budget and issued.shape == applied.shape == (n, 7) and observed.shape == (n + 1, 9)
            and all(np.isfinite(value).all() for value in (issued, applied, observed)), f"{path}: invalid rollout")
    physics = meta["applied_physics"]
    require(meta["case"] == case and meta["arm"] == method and meta["assumed_parameter"] == assumed
            and meta["common_prefix_steps"] == PREFIX and meta["steps"] == n and meta["observations"] == n + 1
            and meta["control_hz"] == 20 and physics["rotation_degrees"] == CASES[case]
            and physics["gain"] == physics["factor"] == 1.0 and physics["target_speed_delta_m_s"] == 0.0,
            f"{path}: branch metadata mismatch")
    require(expected["path"] == f"{case}/{method}" and expected["steps"] == n, f"{path}: branch index mismatch")
    np.testing.assert_array_equal(issued[:PREFIX], prefix["issued_action"], err_msg=str(path))
    np.testing.assert_array_equal(applied[:PREFIX], prefix["applied_action"], err_msg=str(path))
    np.testing.assert_array_equal(observed[:PREFIX + 1], prefix["sim_observation"].astype(observed.dtype),
                                  err_msg=str(path))
    np.testing.assert_array_equal(issued[:, 2:], applied[:, 2:], err_msg=str(path))
    np.testing.assert_allclose(applied[:, :2], rotated(issued[:, :2], CASES[case]).clip(-1, 1),
                               rtol=0, atol=1e-7, err_msg=str(path))
    plan_steps, plans = arrays["policy_plan_step"], arrays["policy_plan"]
    np.testing.assert_array_equal(plan_steps, np.arange(WARMUP, n, PROBE), err_msg=str(path))
    require(plans.shape[0] == len(plan_steps) and plans.shape[1] >= PROBE and plans.shape[2] == 7
            and len(arrays["policy_plan_seed"]) == len(arrays["policy_input_sha256"]) == len(plan_steps)
            and np.isfinite(plans).all(), f"{path}: missing valid planning metadata")
    for start, plan in zip(plan_steps, plans):
        commands = plan[:min(PROBE, n - start)].clip(-1, 1).copy()
        if start >= PREFIX and assumed is not None:
            commands[:, :2] = rotated(commands[:, :2], -assumed).clip(-1, 1)
        np.testing.assert_allclose(issued[start:start + len(commands)], commands, rtol=0, atol=1e-7, err_msg=str(path))
    np.testing.assert_array_equal(arrays["action_phase"], ["warmup"] * WARMUP + ["probe"] * PROBE +
                                  ["continuation"] * (n - PREFIX), err_msg=str(path))
    success, engaged = arrays["native_success"], arrays["engaged"]
    require(success.shape == engaged.shape == (n + 1,) and not success[:-1].any()
            and (bool(success[-1]) or n == budget), f"{path}: invalid termination")
    require(bool(success[-1]) == expected["success"] == meta["native_success"]
            and expected["first_success_step"] == (n if success[-1] else None), f"{path}: success mismatch")
    contacts = np.flatnonzero(engaged)
    require(expected["first_contact_step"] == (contacts[0] if contacts.size else None)
            and expected["contact_steps"] == int(engaged[1:].sum())
            and expected["issued_clip_steps"] == int(arrays["issued_xy_clipped"].sum())
            and expected["applied_clip_steps"] == int(arrays["applied_xy_clipped"].sum()),
            f"{path}: contact or clipping count mismatch")
    return bool(success[-1]), [(array_digest(plan), int(seed), digest)
                               for plan, seed, digest in zip(plans[:2], arrays["policy_plan_seed"][:2],
                                                            arrays["policy_input_sha256"][:2])]


def audit_family(path, seed, predict, budget):
    row = read_json(path / "result.json")
    with np.load(path / "initial.npz", allow_pickle=False) as initial:
        snapshot = initial["snapshot"]
    require(row["seed"] == seed and array_digest(snapshot) == row["start_sha256"]
            and np.isfinite(snapshot).all() and snapshot[2] == 0, f"{path}: invalid initial snapshot")
    require(set(row["branches"]) == set(CASES) and set(row["direction_decisions"]) == {"low", "high"},
            f"{path}: incomplete case ledger")
    nominal_plan, shared_commands = None, None
    successes = {name: [] for name in METHODS}
    accepted = {name: [] for name in INFERRED}
    for case, angle in CASES.items():
        arms = ("native",) if case == "nominal" else ("native", *FIXED)
        case_path = path / case
        require(set(row["branches"][case]) == set(arms)
                and {entry.name for entry in case_path.iterdir() if entry.is_dir()} == set(arms),
                f"{case_path}: incomplete branch ledger")
        with np.load(case_path / "probe.npz", allow_pickle=False) as source:
            prefix = {key: source[key] for key in source.files}
        commands, observations = prefix["issued_action"], prefix["sim_observation"]
        require(commands.shape == prefix["applied_action"].shape == (PREFIX, 7)
                and observations.shape == (PREFIX + 1, 9) and prefix["snapshot"][2] == PREFIX
                and all(np.isfinite(value).all() for value in prefix.values()), f"{case_path}: invalid prefix")
        if shared_commands is None:
            shared_commands = commands
        np.testing.assert_array_equal(commands, shared_commands, err_msg=str(case_path))
        np.testing.assert_array_equal(commands[:WARMUP], np.tile([0, 0, 0, 0, 0, 0, -1], (WARMUP, 1)),
                                      err_msg=str(case_path))
        for step in (4, 8, PROBE):
            np.testing.assert_allclose(row["probe_response"][case][str(step)],
                                       observations[WARMUP + step] - observations[WARMUP], rtol=0, atol=1e-7,
                                       err_msg=str(case_path))
        branch_success, case_plans = {}, None
        for method in arms:
            branch_success[method], plans = audit_branch(
                case_path / method, row["branches"][case][method], prefix, case, method, budget,
            )
            if case_plans is None:
                case_plans = plans
            require(plans == case_plans, f"{case_path / method}: probe or first continuation plan changed")
        if case == "nominal":
            nominal_plan, nominal_success = case_plans[0], branch_success["native"]
            continue
        require(case_plans[0] == nominal_plan, f"{case_path}: first shared plan differs from nominal")
        for method in arms:
            successes[method].append(branch_success[method])
        successes["known_parameter"].append(branch_success[f"fixed_{case}"])
        probe_commands = commands[WARMUP:].astype(np.float32)
        probe_observations = observations[WARMUP:].astype(np.float32)
        motion = np.diff(probe_observations[:, 4:6], axis=0)
        cross = np.sum(probe_commands[:, 0] * motion[:, 1] - probe_commands[:, 1] * motion[:, 0])
        inferred = {"gainhip_10": predict(probe_commands, probe_observations),
                    "eef_10": CASES["high"] if cross > 0 else CASES["low"]}
        for method, choice in inferred.items():
            branch = "fixed_high" if choice > 0 else "fixed_low"
            require(row["direction_decisions"][case][method] == {
                "angle_degrees": choice, "branch": branch, "feedback_steps": PROBE,
            }, f"{case_path}: archived {method} choice disagrees with independent causal replay")
            successes[method].append(branch_success[branch])
            accepted[method].append(choice == angle)
    return {"seed": seed, "nominal": nominal_success, "success": successes, "correct": accepted,
            "start_sha256": row["start_sha256"]}


def audit_panel(args, panel, counts):
    path = args.run / "test" / panel
    test = read_json(path / "manifest.json")
    task = TASKS[panel]
    earlier = prior_seeds(args.prior_run, panel, task)
    artifact, provenance = audit_fit(args.run, panel, task, test, counts, earlier)
    predict = load_direction_predictor(artifact)
    records = path / "records"
    require({entry.name for entry in records.glob("family-*")} == {f"family-{seed}" for seed in test["seeds"]},
            f"{panel}: unexpected held-out archives")
    rows = [audit_family(records / f"family-{seed}", seed, predict, test["budget"]) for seed in test["seeds"]]
    require(len({row["start_sha256"] for row in rows}) == len(rows), f"{panel}: duplicate held-out snapshots")
    summary = read_json(path / "summary.json")
    require(summary["complete"] and summary["expected_family_count"] == summary["family_count"] == counts[2],
            f"{panel}: incomplete collector summary")
    for method in METHODS:
        observed = np.asarray([row["success"][method] for row in rows])
        arm = summary["arms"][method]
        for i, case in enumerate(("low", "high")):
            require(arm["conditions"][case]["successes"] == observed[:, i].sum(),
                    f"{panel}: summary success count disagrees for {method}/{case}")
            if method in INFERRED:
                correct = sum(row["correct"][method][i] for row in rows)
                require(summary["direction_accuracy"][method][case] == {"correct": correct, "count": len(rows)},
                        f"{panel}: summary direction count disagrees for {method}/{case}")
        require(arm["both_successes"] == observed.all(axis=1).sum(), f"{panel}: incorrect paired count for {method}")
    require(summary["nominal_successes"] == sum(row["nominal"] for row in rows), f"{panel}: nominal count mismatch")
    return rows, {"task": task, "families": dict(zip(("train", "validation", "test"), counts)),
                  "verified_rollouts": 7 * len(rows), "verified_direction_decisions": 2 * len(rows) * len(INFERRED),
                  "prior_manifest_families": {path: len(seeds) for path, seeds in earlier.items()},
                  "fit": provenance, "heldout_manifest_sha256": file_digest(path / "manifest.json")}


def paired_effect(before, after, strata, draws, rng):
    delta = after.astype(float) - before.astype(float)
    sampled = [rng.choice(delta[index], size=(draws, len(index)), replace=True).mean(axis=1) for index in strata]
    interval = np.quantile(np.mean(sampled, axis=0), [0.025, 0.975])
    estimate = np.mean([delta[index].mean() for index in strata])
    return {"difference_pp": 100.0 * estimate, "ci95_pp": (100.0 * interval).tolist()}


def paired_binary(before, after, strata, draws, rng):
    rescued = int((~before & after).sum())
    regressed = int((before & ~after).sum())
    changed = rescued + regressed
    p_exact = min(1.0, 2.0 * sum(comb(changed, i) for i in range(min(rescued, regressed) + 1)) / 2**changed)
    return {**paired_effect(before, after, strata, draws, rng), "rescued": rescued, "regressed": regressed,
            "two_sided_mcnemar_exact_p": p_exact}


def summarize(groups, draws, rng):
    rows = [row for group in groups for row in group]
    strata = np.split(np.arange(len(rows)), np.cumsum([len(group) for group in groups[:-1]]))
    success = {method: np.asarray([row["success"][method] for row in rows]) for method in METHODS}
    direction = {method: np.asarray([row["correct"][method] for row in rows]) for method in INFERRED}
    dual = {method: values.all(axis=1) for method, values in success.items()}
    metrics = {}
    native = success["native"]
    for method, values in success.items():
        metrics[method] = {
            "successes": int(values.sum()), "conditions": dict(zip(("low", "high"), values.sum(axis=0).tolist())),
            "both_successes": int(dual[method].sum()), "case_rescues": int((~native & values).sum()),
            "case_regressions": int((native & ~values).sum()),
            "both_rescued": int((~dual["native"] & dual[method]).sum()),
            "both_regressed": int((dual["native"] & ~dual[method]).sum()),
        }
    correctness = {
        method: {"correct": int(cases.sum()), "count": cases.size, "accuracy": float(cases.mean()),
                 "conditions": dict(zip(("low", "high"), cases.sum(axis=0).tolist())),
                 "both_correct": int(cases.all(axis=1).sum())} for method, cases in direction.items()
    }
    comparisons = {}
    for before, after in (("native", "gainhip_10"), ("eef_10", "gainhip_10"), ("native", "eef_10")):
        comparison = {
            "both_successes": paired_binary(dual[before], dual[after], strata, draws, rng),
            "mean_condition_success": paired_effect(success[before].mean(axis=1), success[after].mean(axis=1),
                                                     strata, draws, rng),
            "conditions": {
                case: paired_binary(success[before][:, i], success[after][:, i], strata, draws, rng)
                for i, case in enumerate(("low", "high"))
            },
        }
        if before in direction and after in direction:
            comparison["direction_accuracy"] = paired_effect(direction[before].mean(axis=1),
                                                               direction[after].mean(axis=1), strata, draws, rng)
            comparison["both_directions_correct"] = paired_binary(direction[before].all(axis=1),
                                                                  direction[after].all(axis=1), strata, draws, rng)
        comparisons[f"{after}_minus_{before}"] = comparison
    return {"families": len(rows), "nominal_successes": sum(row["nominal"] for row in rows),
            "arms": metrics, "direction_accuracy": correctness, "paired": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Report path (default: RUN/verification.json)")
    parser.add_argument("--prior-run", type=Path, action="append", default=[])
    parser.add_argument("--panel", action="append", choices=TASKS)
    parser.add_argument("--train-families", type=int, default=40)
    parser.add_argument("--validation-families", type=int, default=12)
    parser.add_argument("--test-families", type=int, default=24)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    counts = (args.train_families, args.validation_families, args.test_families)
    if min(*counts, args.draws) < 1:
        parser.error("Family counts and bootstrap draws must be positive")
    for path in args.prior_run:
        if not path.exists() or path.resolve() == args.run.resolve():
            parser.error(f"Expected a separate existing prior-run path: {path}")
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    grouped, audits, by_task = {}, {}, {}
    for panel in dict.fromkeys(args.panel or TASKS):
        rows, audits[panel] = audit_panel(args, panel, counts)
        grouped[panel] = rows
        by_task[panel] = summarize([rows], args.draws, rng)
    pooled = summarize(list(grouped.values()), args.draws, rng)
    result = {"audit": audits, "by_task": by_task, "pooled": pooled, "per_family": grouped,
              "scope": "New initial families at training angles -12 and +12 degrees",
              "readout": "First ten issued actions and associated causal observation frames after common warmup",
              "uncertainty": {"bootstrap": "paired family resampling within each task, equally weighted tasks",
                              "draws": args.draws, "seed": args.seed, "confidence": 0.95,
                              "exact_test": "two-sided exact McNemar for binary paired endpoints"}}
    output = args.output or args.run / "verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    json_write(output, result)
    for label, summary in [*by_task.items(), ("pooled", pooled)]:
        counts = ", ".join(f"{method} {summary['arms'][method]['both_successes']}/{summary['families']}"
                           for method in ("native", "eef_10", "gainhip_10"))
        print(f"{label}: both conditions successful: {counts}")
        for comparison in ("gainhip_10_minus_native", "gainhip_10_minus_eef_10"):
            effect = summary["paired"][comparison]["both_successes"]
            lower, upper = effect["ci95_pp"]
            print(f"  {comparison}: {effect['difference_pp']:+.2f} pp [{lower:+.2f}, {upper:+.2f}]")
    print(f"Audited {sum(audit['verified_rollouts'] for audit in audits.values())} rollouts; saved {output}")


if __name__ == "__main__":
    main()
