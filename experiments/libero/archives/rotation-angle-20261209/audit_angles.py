"""Verify paired branches, replay angle inference, and summarize native success."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_angles import ARMS, PROBE, WARMUP
from fit_angles import make_estimator
from experiments.libero.gainhip_libero_protocol import file_digest, json_write
from experiments.libero.gainhip_libero_rotation_report import array_digest, paired_binary, require, rotated


PREFIX = WARMUP + PROBE
ESTIMATORS = ("gainhip", "eef", "sign12", "eef_raw")


def read(path):
    return json.loads(path.read_text())


def audit_branch(path, prefix, case, angle, assumed, expected, budget):
    meta = read(path / "record.json")
    with np.load(path / "steps.npz", allow_pickle=False) as saved:
        a = {name: saved[name] for name in saved.files}
    issued, applied, obs, success = (a[key] for key in
                                    ("issued_action", "applied_action", "sim_observation", "native_success"))
    n = len(issued)
    arm_name = path.name
    require(PREFIX < n <= budget and issued.shape == applied.shape == (n, 7) and obs.shape == (n+1, 9)
            and all(np.isfinite(value).all() for value in (issued, applied, obs)),
            f"{path}: invalid trajectory")
    require(meta["case"] == case and meta["arm"] == arm_name and meta["assumed_parameter"] == assumed
            and meta["applied_physics"]["rotation_degrees"] == angle and meta["control_hz"] == 20
            and meta["common_prefix_steps"] == PREFIX and meta["steps"] == expected["steps"] == n,
            f"{path}: invalid branch metadata")
    np.testing.assert_array_equal(issued[:PREFIX], prefix["issued_action"], err_msg=str(path))
    np.testing.assert_array_equal(applied[:PREFIX], prefix["applied_action"], err_msg=str(path))
    np.testing.assert_array_equal(obs[:PREFIX+1], prefix["sim_observation"].astype(obs.dtype), err_msg=str(path))
    np.testing.assert_array_equal(issued[:, 2:], applied[:, 2:], err_msg=str(path))
    np.testing.assert_allclose(applied[:, :2], rotated(issued[:, :2], angle).clip(-1, 1),
                               rtol=0, atol=1e-7, err_msg=str(path))
    steps, plans = a["policy_plan_step"], a["policy_plan"]
    np.testing.assert_array_equal(steps, np.arange(WARMUP, n, PROBE), err_msg=str(path))
    require(len(steps) == len(plans) == len(a["policy_plan_seed"]) == len(a["policy_input_sha256"]),
            f"{path}: invalid replan metadata")
    for start, plan in zip(steps, plans):
        cmd = plan[:min(PROBE, n - start)].clip(-1, 1)
        if start >= PREFIX and assumed is not None:
            cmd[:, :2] = rotated(cmd[:, :2], -assumed).clip(-1, 1)
        np.testing.assert_allclose(issued[start:start+len(cmd)], cmd, rtol=0, atol=1e-7, err_msg=str(path))
    require(success.shape == (n+1,) and not success[:-1].any() and (bool(success[-1]) or n == budget)
            and bool(success[-1]) == meta["native_success"] == expected["success"],
            f"{path}: inconsistent native termination")
    return [(array_digest(plan), int(seed), digest) for plan, seed, digest in
            zip(plans[:2], a["policy_plan_seed"][:2], a["policy_input_sha256"][:2])]


def audit_family(path, planned, settings, estimate):
    row = read(path / "result.json")
    magnitude = planned["magnitude"]
    require(row["seed"] == planned["seed"] and row["magnitude"] == magnitude,
            f"{path}: unexpected family assignment")
    with np.load(path / "initial.npz", allow_pickle=False) as saved:
        require(array_digest(saved["snapshot"]) == row["initial_sha256"], f"{path}: snapshot digest mismatch")
    expected_probe = None
    expected_plan = None
    for case, angle in (("nominal", 0.), ("low", -magnitude), ("high", magnitude)):
        conditions = row["cases"][case]
        arms = ("native",) if case == "nominal" else ARMS
        require(conditions["angle"] == angle and set(conditions["arms"]) == set(arms),
                f"{path}: missing or incorrect arms")
        with np.load(path / case / "probe.npz", allow_pickle=False) as saved:
            prefix = {name: saved[name] for name in saved.files}
        if expected_probe is None:
            expected_probe = prefix["issued_action"]
        np.testing.assert_array_equal(prefix["issued_action"], expected_probe, err_msg=str(path))
        estimated = {}
        if case != "nominal":
            estimated = estimate(prefix["issued_action"][-PROBE:], prefix["sim_observation"][-PROBE-1:])
            for method, value in estimated.items():
                np.testing.assert_allclose(value, conditions["estimate"][method], rtol=0, atol=1e-7, err_msg=str(path))
        prior_plan = None
        for arm in arms:
            assumed = {"native": None, "oracle": angle, **estimated}[arm]
            branch_plan = audit_branch(path / case / arm, prefix, case, angle, assumed,
                                       conditions["arms"][arm], settings["budget"])
            if prior_plan is None:
                prior_plan = branch_plan
            if expected_plan is None:
                expected_plan = branch_plan[0]
            require(branch_plan == prior_plan and branch_plan[0] == expected_plan,
                    f"{path}: first plan mismatch")
    return row


def metrics(rows):
    cases = [row["cases"][case] for row in rows for case in ("low", "high")]
    truth = np.asarray([case["angle"] for case in cases])
    angles = {}
    for method in ESTIMATORS:
        estimates = np.asarray([case["estimate"][method] for case in cases])
        errors = estimates - truth
        angles[method] = {"mae_deg": float(np.abs(errors).mean()), "rmse_deg": float(np.sqrt(np.mean(errors**2))),
                          "correct_signs": int(np.sum(np.sign(estimates) == np.sign(truth))), "total": len(cases),
                          "bias_deg": float(errors.mean())}
    outcomes = {}
    for method in ARMS:
        success = np.asarray([case["arms"][method]["success"] for case in cases]).reshape(-1, 2)
        outcomes[method] = {"both_successes": int(success.all(axis=1).sum()), "any_sign": int(success.sum()),
                            "negative_successes": int(success[:,0].sum()), "positive_successes": int(success[:,1].sum())}
    return {"families": len(rows), "nominal_successes": sum(row["cases"]["nominal"]["arms"]["native"]["success"]
                                                          for row in rows),
            "angle_estimates": angles, "native_outcomes": outcomes}


def summarize(output):
    protocol = read(output / "protocol.json")
    rows, panels = [], {}
    for panel, settings in protocol["panels"].items():
        fit_dir = output / "fit" / panel
        require(file_digest(fit_dir / "angle.pt") == settings["fit_artifact_sha256"]
                and file_digest(fit_dir / "report.json") == settings["fit_report_sha256"], f"{panel}: fit changed")
        predictor = make_estimator(fit_dir / "angle.pt", settings["task"])
        report = read(fit_dir / "report.json")
        records = output / "train-data" / panel / "records"
        require({path.name for path in records.glob("family-*.npz")} ==
                {f"family-{seed}.npz" for seed in report["train"] + report["validation"]},
                f"{panel}: unexpected training records")
        for seed, digest in report["sha256"]["archives"].items():
            require(file_digest(records / f"family-{seed}.npz") == digest, f"{panel}: training data changed")
        family_dir = output / "test" / panel / "records"
        planned = settings["families"]
        require({path.name for path in family_dir.glob("family-*")} == {f"family-{p['seed']}" for p in planned},
                f"{panel}: unexpected test families")
        current = [audit_family(family_dir / f"family-{p['seed']}", p, settings, predictor) for p in planned]
        require(len({row["initial_sha256"] for row in current}) == len(current), f"{panel}: duplicate initial state")
        offset = len(rows)
        rows.extend(current)
        panels[panel] = {**metrics(current), "indices": list(range(offset, len(rows))), "selected_fit": report["selected"]}
    strata = [np.asarray(data.pop("indices")) for data in panels.values()]
    dual = {arm: np.asarray([all(row["cases"][case]["arms"][arm]["success"] for case in ("low", "high"))
                             for row in rows], dtype=bool) for arm in ARMS}
    comparisons = {}
    for base, method in (("native", "gainhip"), ("native", "eef"), ("eef", "gainhip"), ("sign12", "gainhip")):
        comparisons[f"{method}_minus_{base}"] = paired_binary(dual[base], dual[method], strata, 20000,
                                                              np.random.default_rng(137))
    angle_errors = {
        arm: np.asarray([np.mean([abs(row["cases"][case]["estimate"][arm] - row["cases"][case]["angle"])
                                  for case in ("low", "high")]) for row in rows])
        for arm in ("gainhip", "eef")
    }
    delta = angle_errors["gainhip"] - angle_errors["eef"]
    rng = np.random.default_rng(137)
    sampled = [rng.choice(delta[index], size=(20000, len(index)), replace=True).mean(axis=1) for index in strata]
    angle_mae_diff = {"gainhip_minus_eef_deg": float(np.mean([delta[index].mean() for index in strata])),
                      "ci95_deg": np.quantile(np.mean(sampled, axis=0), [0.025, 0.975]).tolist()}
    results = {"protocol_sha256": file_digest(output / "protocol.json"),
               "angle_mae_comparison": angle_mae_diff,
               "verified_nominal_and_perturbed_rollouts": len(rows) * (1 + 2*len(ARMS)),
               "panels": panels, "all": metrics(rows),
               "by_magnitude": {str(mag): metrics([row for row in rows if row["magnitude"] == mag])
                                for mag in protocol["test_magnitudes"]},
               "dual_success_comparisons": comparisons}
    json_write(output / "verification.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(args.output)
