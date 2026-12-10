"""Train case-balanced Gain-HiP on live prefixes and sealed paired LIBERO data."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint
from experiments.libero.gainhip_libero_model import LiberoJointFilter, predictor_from_checkpoint
from experiments.libero.gainhip_libero_train import trajectory_nll_terms


SEEDS = (137, 271, 509)
PANELS = ("bowl-rotation", "milk-rotation")
CASES = ("nominal", "xyz-gain-030", "xyz-gain-050", "xyz-gain-drop-step80",
         "osc-stiffness-015", "all-offset-pos010", "hand-force-20n", "grasp-force-35n")
GATES = (50, 90, 120)
TIMED = "xyz-gain-drop-step80"
GRASP = "grasp-force-35n"
UPDATES = 4200
INTERVAL = 150
LR = 3e-4
ACTIVE_HISTORY = 16
CORPUS_HISTORY = 50
HORIZON = 10
FIXED_HORIZONS = (10, 32)
EEF_METRIC = "eef_rmse_mm"
OBJECT_METRIC = "object_rmse_mm"
EEF_SCALE = 0.02
FORECAST_WEIGHT = 0.2
STEP_WEIGHT = 0.1
SOURCE_WEIGHTS = (1.0, 0.5, 0.25)
SPLITS = ("train", "dev")


@dataclass
class Trace:
    source: str
    identity: str
    task: str
    family: int
    issued: np.ndarray
    observation: np.ndarray
    anchors: tuple
    activated: tuple


@dataclass
class Probe:
    identity: str
    task: str
    issued: np.ndarray
    observation: np.ndarray
    query: np.ndarray
    target: np.ndarray


@dataclass
class ForecastBatch:
    reference: torch.Tensor
    warm_action: torch.Tensor
    warm_observation: torch.Tensor
    warm_lengths: tuple
    history_action: torch.Tensor
    history_observation: torch.Tensor
    future_action: torch.Tensor
    target: torch.Tensor
    task: torch.Tensor


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, *, tensor=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        if tensor:
            torch.save(value, temporary)
        else:
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def describe(path):
    return {"path": str(path), "sha256": digest(path)}


def sources(seed, original_run, balanced_fit):
    before = original_run / "pretrain" / "gainhip" / f"seed-{seed}" / "best.pt"
    after = original_run / "estimators" / "gainhip" / f"seed-{seed}" / "best.pt"
    balanced_seed = balanced_fit / f"seed-{seed}"
    selected = read(balanced_seed / "summary.json")["selected"]
    # Previous summaries record the exporting machine's path. The filename and digest
    # identify the checkpoint alongside the summary in the user-supplied location.
    balanced = balanced_seed / Path(selected["path"]).name
    require(digest(balanced) == selected["sha256"], "Balanced 0.50 reference digest changed")
    return {"pretrain": describe(before), "old_adapted": describe(after), "balanced050": describe(balanced)}


def model_sources():
    dependencies = {
        "experiments/libero/gainhip_libero_model.py": predictor_from_checkpoint,
        "experiments/libero/gainhip_libero_train.py": trajectory_nll_terms,
        "agent/worldModels/gaussianTransformations/joint_kalman.py": predict_joint,
    }
    return {name: describe(Path(inspect.getfile(obj)).resolve()) for name, obj in dependencies.items()}


def register(output, paper_source, original_run, balanced_fit, dynamics_process_noise_std=0.0):
    output, paper_source, original_run, balanced_fit = (
        Path(path).resolve() for path in (output, paper_source, original_run, balanced_fit)
    )
    require(np.isfinite(dynamics_process_noise_std) and dynamics_process_noise_std >= 0.0,
            "Dynamics process-noise std must be finite and non-negative")
    native, corpus = paper_source / "native", paper_source / "corpus"
    files = {"native": native / "index.json", "native_manifest": native / "manifest.json",
             "corpus_train": corpus / "train_index.json", "corpus_dev": corpus / "dev_index.json",
             "original_eval_manifest": original_run / "eval" / "manifest.json"}
    checks = {name: describe(path) for name, path in files.items()}
    original = read(files["original_eval_manifest"])
    require({case["id"] for case in original["cases"]} == set(CASES), "Original case roster changed")
    value = {
        "protocol": "gainhip-full-paper-suite-multihorizon-dev-v2",
        "source_code_sha256": digest(__file__),
        "model_source": model_sources(),
        "input_files": checks,
        "task_names": original["tasks"],
        "panels": list(PANELS),
        "cases": list(CASES),
        "seeds": list(SEEDS),
        "upstream_checkpoints": {str(seed): sources(seed, original_run, balanced_fit) for seed in SEEDS},
        "dynamics_process_noise_std": float(dynamics_process_noise_std),
        "optimizer": {"type": "AdamW", "learning_rate": LR, "weight_decay": 1e-5, "grad_clip": 5.0},
        "max_updates": UPDATES,
        "dev_candidate_interval": INTERVAL,
        "schedule": "Both tasks and one case per update. Each cycle visits all eight cases. "
                    "The same native family per task is followed across all cases in each cycle. "
                    "Source records cycle through per-stratum permutations before repetition, "
                    "with applicable windows and probe feedback lengths rotated within the source record.",
        "native_horizon": HORIZON,
        "native_anchor_candidates": list(GATES),
        "trajectory_history": "Full native history or trailing 50 observed controls on corpus windows; "
                              "backpropagate through the final 16 feedback controls.",
        "grasp_handling": "Realized load is used to choose and audit additional post-onset windows. "
                          "When actual load occurs add the first observed post-onset window. "
                          "A positive-priority window has known previous-step load and continued load in its forecast. "
                          "Trajectories without load are retained for pre-load motion and coverage.",
        "timed_handling": "Prefer native t90/120; corpus windows prefer observed post-drop history. "
                         "If a short trace ends before a complete post-drop window, retain its available windows.",
        "source_weights": dict(zip(("native", "corpus_episode", "fixed_query"), SOURCE_WEIGHTS)),
        "objective": {"eef_square_scale_m": EEF_SCALE, "forecast_nll": FORECAST_WEIGHT,
                      "history_one_step_nll": STEP_WEIGHT, "paired_query_steps": 32,
                      "paired_feedback_steps": [4, 8, 16]},
        "selection": {
            "native": {"horizon": HORIZON, "metrics": [EEF_METRIC],
                       "nominal_reference": "better of same-seed pretrain and balanced050",
                       "shift_reference": "same-seed old adapted per case"},
            "fixed_query": {"horizons": list(FIXED_HORIZONS), "metrics": [EEF_METRIC, OBJECT_METRIC],
                            "feedback_steps": 16,
                            "state": "Restart at the shared observation and carry only the dynamics marginal.",
                            "nominal_and_shift_reference": "same-seed old adapted per case"},
            "criterion": "For each metric and horizon keep the nominal ratio and the equal mean of seven shifted "
                         "ratios. Prefer trained candidates whose ten ratios are <= 1, minimizing their mean, "
                         "then native nominal, then earliest update. If none passes, minimize the worst ratio, "
                         "then the mean, then native nominal, then earliest update. Development data only.",
        },
    }
    path = output / "manifest.json"
    if path.exists():
        require(read(path) == value, "Fit is already registered against a different source or dataset")
    else:
        write(path, value)
    return value


def archive(base, entry):
    path = (base / entry["path"]).resolve()
    require(path.is_relative_to(base), f"Indexed data outside source root: {path}")
    require(digest(path) == entry["sha256"], f"Data file digest mismatch: {path}")
    return np.load(path, allow_pickle=False)


def trace_windows(data, case, source):
    steps = len(data["issued_action"])
    observed = data["sim_observation"]
    require(observed.shape == (steps + 1, 9), "Trace observations do not align with commands")
    end = steps - HORIZON
    if end < ACTIVE_HISTORY:
        return (), ()
    if source == "native":
        requested = GATES
    else:
        requested = (*GATES, max(ACTIVE_HISTORY, steps // 2), end)
    anchors = {int(v) for v in requested if ACTIVE_HISTORY <= v <= end}
    if not anchors:
        anchors.add(min(end, max(ACTIVE_HISTORY, steps // 2)))
    if case == TIMED:
        post = np.flatnonzero(np.asarray(data["xyz_gain"]) < 0.999)
        if len(post):
            first = max(ACTIVE_HISTORY, int(post[0]) + 1)
            if first <= end:
                if source == "native":
                    later = {v for v in anchors if v >= max(first, 90)}
                    anchors = later or {first}
                else:
                    anchors = {v for v in anchors if v >= first} | {first}
    active = ()
    if case == GRASP:
        loads = np.asarray(data["loaded_substeps"])
        loaded = np.flatnonzero(loads > 0)
        if len(loaded):
            first = max(ACTIVE_HISTORY, int(loaded[0]) + 1)
            if first <= end:
                anchors.add(first)
            active = tuple(a for a in sorted(anchors) if loads[a-1] > 0 and np.any(loads[a:a+HORIZON] > 0))
    return tuple(sorted(anchors)), active


def trace_entry(base, entry, task_names, source):
    panel, task = entry["panel"], task_names[entry["panel"]]
    with archive(base, entry) as data:
        if source == "native":
            for key, value in (("panel", panel), ("task", task), ("seed", int(entry["seed"])),
                               ("case", entry["case"]), ("split", entry["split"])):
                require(data[key].item() == value, f"Incorrect {key}: {entry}")
        issued = np.array(data["issued_action"], dtype=np.float32)
        observed = np.array(data["sim_observation"], dtype=np.float32)
        require(issued.ndim == 2 and issued.shape[1] == 7 and observed.shape == (len(issued) + 1, 9), "Bad trace shape")
        require(np.isfinite(issued).all() and np.isfinite(observed).all(), "Nonfinite trace")
        anchors, active = trace_windows(data, entry["case"], source)
    return Trace(source, entry["path"], task, int(entry["seed"]), issued, observed, anchors, active)


def probe_entry(base, entry, task_names):
    task = task_names[entry["panel"]]
    with archive(base, entry) as data:
        arrays = tuple(np.array(data[key], dtype=np.float32) for key in
                       ("history_actions", "history_observations", "query_actions", "query_observations"))
    shapes = ((16, 7), (17, 9), (2, 32, 7), (2, 33, 9))
    require(all(a.shape == s and np.isfinite(a).all() for a, s in zip(arrays, shapes, strict=True)),
            f"Malformed paired query: {entry}")
    np.testing.assert_allclose(arrays[1][0][None].repeat(2, axis=0), arrays[3][:, 0], atol=1e-6, rtol=0)
    return Probe(entry["path"], task, *arrays)


def load(manifest):
    for entry in manifest["input_files"].values():
        require(digest(entry["path"]) == entry["sha256"], "Registered data index or manifest changed")
    task_names = manifest["task_names"]
    native, traces, probes = (defaultdict(list) for _ in range(3))
    indexes = manifest["input_files"]
    native_manifest = read(indexes["native_manifest"]["path"])
    require(native_manifest["tasks"] == task_names, "Native task list mismatch")
    excluded = []
    native_index = Path(indexes["native"]["path"])
    native_base = native_index.parent.resolve()
    data = read(native_index)
    native_origins = defaultdict(set)
    for entry in data["records"]:
        split, panel, case = entry["split"], entry["panel"], entry["case"]
        require(split in SPLITS and panel in PANELS and case in CASES, "Non-train/dev native archive")
        this = trace_entry(native_base, entry, task_names, "native")
        require(this.anchors, f"Native trajectory too short: {entry}")
        require(this.family not in native_origins[split, panel, case], f"Duplicate native case: {entry}")
        native_origins[split, panel, case].add(this.family)
        native[split, panel, case].append(this)
    for split in SPLITS:
        for panel in PANELS:
            wanted = set(native_manifest["families"][split][panel])
            require(len(wanted) == {"train": 12, "dev": 4}[split], "Native cohort size mismatch")
            for case in CASES:
                require(native_origins[split, panel, case] == wanted, "Incomplete paired native case coverage")
        corpus_index = Path(indexes[f"corpus_{split}"]["path"])
        corpus_base = corpus_index.parent.resolve()
        idx = read(corpus_index)
        require(idx["split"] == split, f"Incorrect corpus split in {corpus_index}")
        for entry in idx["episodes"]:
            case, panel = entry["case"], entry["panel"]
            require(entry["split"] == split and panel in PANELS and case in CASES, f"Bad corpus case: {entry}")
            this = trace_entry(corpus_base, entry, task_names, "corpus")
            if this.anchors:
                traces[split, panel, case].append(this)
            else:
                excluded.append({"split": split, "panel": panel, "case": case, "path": this.identity,
                                 "reason": f"fewer than {ACTIVE_HISTORY + HORIZON} controls", "controls": len(this.issued)})
        for entry in idx["pairs"]:
            case, panel = entry["case"], entry["panel"]
            require(entry["split"] == split and panel in PANELS and case in CASES, f"Bad paired-query case: {entry}")
            probes[split, panel, case].append(probe_entry(corpus_base, entry, task_names))
    for panel in PANELS:
        for case in CASES:
            require(traces["train", panel, case] and probes["train", panel, case],
                    f"Missing training source for {panel}/{case}")
    return native, traces, probes, excluded


def shuffled_cycles(n, count, rng):
    order = []
    for _ in range((count+n-1)//n):
        order.extend(map(int, rng.permutation(n)))
    return order[:count]


def schedule(native, traces, probes, seed):
    rng = np.random.default_rng(seed)
    cycles = UPDATES // len(CASES)
    require(UPDATES == cycles * len(CASES), "Fit must use complete condition cycles")
    training_native = {panel: {case: {r.family: r for r in native["train", panel, case]} for case in CASES}
                       for panel in PANELS}
    ordered_families = {panel: sorted(training_native[panel][CASES[0]]) for panel in PANELS}
    families = {panel: [ordered_families[panel][i] for i in shuffled_cycles(len(ordered_families[panel]), cycles, rng)]
                for panel in PANELS}
    train_traces = {key: sorted(rows, key=lambda row: row.identity)
                    for key, rows in traces.items() if key[0] == "train"}
    train_probes = {key: sorted(rows, key=lambda row: row.identity)
                    for key, rows in probes.items() if key[0] == "train"}
    traces_order = {key: shuffled_cycles(len(rows), cycles, rng) for key, rows in train_traces.items()}
    probes_order = {key: shuffled_cycles(len(rows), cycles, rng) for key, rows in train_probes.items()}
    visits = Counter()
    by_source = defaultdict(Counter)
    updates = []
    schedule_sha = hashlib.sha256()

    def window(item):
        key = item.source, item.identity
        # For observed force exposure place a positive window first so activation is guaranteed.
        candidates = item.activated + tuple(a for a in item.anchors if a not in item.activated)
        value = candidates[visits[key] % len(candidates)]
        visits[key] += 1
        by_source[item.source][item.identity] += 1
        return item, value

    for cycle in range(cycles):
        for case_index in rng.permutation(len(CASES)):
            case = CASES[int(case_index)]
            rows, probe_rows = [], []
            feedback_steps = (4, 8, 16)[cycle % 3]
            for panel in PANELS:
                key = "train", panel, case
                rows.extend((window(training_native[panel][case][families[panel][cycle]]),
                             window(train_traces[key][traces_order[key][cycle]])))
                pair = train_probes[key][probes_order[key][cycle]]
                by_source["probe"][pair.identity] += 1
                probe_rows.append(pair)
            updates.append((rows, probe_rows, feedback_steps))
            schedule_sha.update(json.dumps([(item.identity, t) for item, t in rows]
                                           + [item.identity for item in probe_rows] + [feedback_steps]).encode())
    inventory = {}
    for source, cross in (("native", native), ("corpus", traces), ("probe", probes)):
        expected = {r.identity for key, rows in cross.items() if key[0] == "train" for r in rows}
        require(set(by_source[source]) == expected, f"Full {source} training coverage failed")
        strata = {}
        for (split, panel, case), items in cross.items():
            if split == "train":
                tally = [by_source[source][r.identity] for r in items]
                strata[f"{panel}/{case}"] = {"eligible": len(items), "visited": sum(n > 0 for n in tally),
                                            "total_draws": sum(tally)}
        inventory[source] = {"eligible": len(expected), "visited": len(by_source[source]),
                             "total_draws": sum(by_source[source].values()),
                             "minimum_draws_per_source_record": min(by_source[source].values()),
                             "by_panel_case": strata}
    return updates, schedule_sha.hexdigest(), inventory


def pack(windows, task_names, device):
    inputs = []
    for item, anchor in windows:
        start = 0 if item.source == "native" else max(0, anchor - CORPUS_HISTORY)
        inputs.append((item, anchor, start, anchor - ACTIVE_HISTORY - start))
    length = max(v[3] for v in inputs)
    size = len(inputs)
    warm_action = np.zeros((size, length, 7), dtype=np.float32)
    warm_observation = np.zeros((size, length + 1, 9), dtype=np.float32)
    reference, history_action, history_observation, future_action, targets, indexes = [], [], [], [], [], []
    for i, (item, anchor, start, warm) in enumerate(inputs):
        boundary = start + warm
        warm_action[i, :warm] = item.issued[start:boundary]
        warm_observation[i] = item.observation[boundary]
        warm_observation[i, :warm+1] = item.observation[start:boundary+1]
        reference.append(item.observation[start])
        history_action.append(item.issued[boundary:anchor])
        history_observation.append(item.observation[boundary:anchor+1])
        future_action.append(item.issued[anchor:anchor+HORIZON])
        targets.append(item.observation[anchor+1:anchor+HORIZON+1])
        indexes.append(task_names.index(item.task))
    tensors = [torch.from_numpy(np.asarray(item)).to(device) for item in (
        reference, warm_action, warm_observation, history_action, history_observation, future_action, targets, indexes)]
    return ForecastBatch(*tensors[:3], tuple(row[3] for row in inputs), *tensors[3:])


def mask(length):
    result = torch.ones(length + 1, dtype=torch.bool)
    result[0] = False
    return result


MASKS = {n: mask(n) for n in range(131)}
PROBE_MASKS = {n: torch.ones(n + 1, dtype=torch.bool) for n in (4, 8, 16)}


def warm_start(model, batch):
    length = batch.warm_action.shape[1]
    if not length:
        return None
    with torch.no_grad():
        result = model.filter_history(batch.reference, batch.warm_action, batch.warm_observation,
                                      MASKS[length], batch.task, diagnostics=True)
    device = batch.reference.device
    positions = torch.tensor(batch.warm_lengths, device=device)
    rows = torch.arange(len(positions), device=device)
    last = (positions - 1).clamp_min(0)
    mean = result.trace.posterior_mean[rows, last]
    covariance = result.trace.posterior_covariance[rows, last]
    if min(batch.warm_lengths) == 0:
        pristine = model._initial_belief(model.conditioning(batch.reference, batch.task), batch.task, None)
        mean = torch.where(positions[:, None] > 0, mean, pristine[0])
        covariance = torch.where(positions[:, None, None] > 0, covariance, pristine[1])
    return mean, covariance


def forecast(model, batch):
    history = model.filter_history(batch.reference, batch.history_action, batch.history_observation,
                                   MASKS[ACTIVE_HISTORY], batch.task, initial_joint=warm_start(model, batch))
    mean, var = model.query_predictions(batch.reference, history, batch.future_action, batch.task, joint_start=True)
    return history, mean, var


def forecast_loss(model, batch):
    h, m, v = forecast(model, batch)
    future = trajectory_nll_terms(model, m, v, batch.target, batch.task, drawer_index=-1).mean(dim=1)
    past = trajectory_nll_terms(model, h.predicted_mean, h.predicted_variance, batch.history_observation[:, 1:],
                               batch.task, drawer_index=-1).mean(dim=1)
    xyz = (model.denormalize(m, batch.task)[..., 4:7] - batch.target[..., 4:7]) / EEF_SCALE
    eef = xyz.square().mean(dim=(1, 2))
    losses = eef + FORECAST_WEIGHT * future + STEP_WEIGHT * past
    return losses[::2].mean(), losses[1::2].mean()


def probe_predictions(model, rows, task_names, count, device):
    arrays = (np.stack([getattr(row, field) for row in rows]) for field in ("issued", "observation", "query", "target"))
    actions, obs, query, target = (torch.from_numpy(value).to(device) for value in arrays)
    task = torch.tensor([task_names.index(row.task) for row in rows], device=device)
    posterior = model.filter_history(obs[:, 0], actions[:, :count], obs[:, :count + 1], PROBE_MASKS[count], task)
    mean, variance = model.query_predictions(target[:, 0, 0], posterior, query, task, joint_start=False)
    return mean, variance, target, task


def probe_loss(model, rows, task_names, count, device):
    mean, variance, target, task = probe_predictions(model, rows, task_names, count, device)
    nll = trajectory_nll_terms(model, mean, variance, target[:, :, 1:], task, drawer_index=-1).mean()
    xyz = (model.denormalize(mean[:, :, :HORIZON], task)[..., 4:7] - target[:, :, 1:HORIZON + 1, 4:7]) / EEF_SCALE
    return xyz.square().mean() + FORECAST_WEIGHT * nll


def load_model(info, device, *, dynamics_process_noise_std=None):
    require(digest(info["path"]) == info["sha256"], f"Checkpoint checksum changed: {info['path']}")
    saved = torch.load(info["path"], map_location="cpu", weights_only=True)
    config = saved if dynamics_process_noise_std is None else {
        **saved, "dynamics_process_noise_std": dynamics_process_noise_std,
    }
    return saved, predictor_from_checkpoint(config, device)


def dev_batches(native, task_names, device):
    result = {}
    for case in CASES:
        windows = [(item, anchor) for panel in PANELS for item in native["dev", panel, case] for anchor in item.anchors]
        result[case] = [pack(windows[i:i+32], task_names, device) for i in range(0, len(windows), 32)]
    return result


def metric_summary(sums, count):
    return {"eef_rmse_mm": float(np.sqrt(sums[0]/count) * 1000),
            "object_rmse_mm": float(np.sqrt(sums[1]/count) * 1000),
            "weighted_observation_nll": float(sums[2]/count), "scored_steps": count}


@torch.no_grad()
def evaluate(model, batches, task_names):
    result = {}
    for case, rows in batches.items():
        totals = np.zeros((len(task_names), 3))
        counts = np.zeros(len(task_names), dtype=np.int64)
        for batch in rows:
            _, mean, var = forecast(model, batch)
            residual = model.denormalize(mean, batch.task) - batch.target
            nll = trajectory_nll_terms(model, mean, var, batch.target, batch.task, drawer_index=-1)
            scores = torch.stack((residual[..., 4:7].square().sum(-1), residual[..., :3].square().sum(-1), nll))
            scores = scores.sum(-1).transpose(0, 1).cpu().numpy()
            task_ids = batch.task.cpu().numpy()
            np.add.at(totals, task_ids, scores)
            np.add.at(counts, task_ids, nll.shape[1])
        require(np.count_nonzero(counts) == len(task_names), f"Missing dev task for case: {case}")
        result[case] = metric_summary(totals.sum(axis=0), int(counts.sum()))
        require(all(np.isfinite(value) for value in result[case].values()), f"Non-finite development prediction: {case}")
        result[case]["by_task"] = {name: metric_summary(totals[i], int(counts[i]))
                                   for i, name in enumerate(task_names)}
    return result


@torch.no_grad()
def probe_dev(model, probes, task_names, device):
    result = {f"fixed_{horizon}": {} for horizon in FIXED_HORIZONS}
    for case in CASES:
        records = [row for panel in PANELS for row in probes["dev", panel, case]]
        require(all(probes["dev", panel, case] for panel in PANELS), f"Missing paired dev task for case: {case}")
        totals = {horizon: np.zeros(3) for horizon in FIXED_HORIZONS}
        counts = Counter()
        for offset in range(0, len(records), 32):
            mean, variance, target, task = probe_predictions(model, records[offset:offset+32], task_names, 16, device)
            residual = model.denormalize(mean, task) - target[:, :, 1:]
            nll = trajectory_nll_terms(model, mean, variance, target[:, :, 1:], task, drawer_index=-1)
            for horizon in FIXED_HORIZONS:
                error = residual[:, :, :horizon]
                query_nll = nll[:, :, :horizon]
                totals[horizon] += (error[..., 4:7].square().sum().item(),
                                    error[..., :3].square().sum().item(),
                                    query_nll.sum().item())
                counts[horizon] += query_nll.numel()
        for horizon in FIXED_HORIZONS:
            metrics = metric_summary(totals[horizon], counts[horizon])
            require(all(np.isfinite(value) for value in metrics.values()),
                    f"Non-finite paired dev prediction: {case}/{horizon}")
            result[f"fixed_{horizon}"][case] = {**metrics, "paired_rows": len(records)}
    return result


def development_references(native_baselines, fixed_baseline):
    reference = {"native_10": {case: {EEF_METRIC: native_baselines["old_adapted"][case][EEF_METRIC]}
                              for case in CASES}}
    reference["native_10"]["nominal"][EEF_METRIC] = min(
        native_baselines[name]["nominal"][EEF_METRIC] for name in ("pretrain", "balanced050")
    )
    reference.update({name: {case: {metric: records[case][metric] for metric in (EEF_METRIC, OBJECT_METRIC)}
                             for case in CASES} for name, records in fixed_baseline.items()})
    require(all(np.isfinite(value) and value > 0.0 for group in reference.values()
                for row in group.values() for value in row.values()), "Undefined development reference")
    return reference


def selection_terms(step, native, fixed, references):
    values = {"native_10": native, **fixed}
    case_ratios = {}
    criteria = {}
    for protocol, per_case in references.items():
        case_ratios[protocol] = {
            case: {metric: values[protocol][case][metric] / denominator for metric, denominator in row.items()}
            for case, row in per_case.items()
        }
        criteria[protocol] = {
            metric: {"nominal": ratio,
                     "mean_seven_shifts": float(np.mean([row[metric] for case, row in case_ratios[protocol].items()
                                                       if case != "nominal"]))}
            for metric, ratio in case_ratios[protocol]["nominal"].items()
        }
    all_ratios = [ratio for group in criteria.values() for row in group.values() for ratio in row.values()]
    require(len(all_ratios) == 10 and np.isfinite(all_ratios).all(), "Incomplete or non-finite development criteria")
    nominal = criteria["native_10"][EEF_METRIC]["nominal"]
    shift = criteria["native_10"][EEF_METRIC]["mean_seven_shifts"]
    worst = max(all_ratios)
    return {"step": step, "dev": native, "fixed_query_dev": fixed, "case_ratios": case_ratios,
            "criterion_ratios": criteria, "nominal_ratio": nominal, "shift_mean_ratio": shift,
            "score": float(np.mean(all_ratios)), "worst_ratio": worst, "passes_all_dev_references": worst <= 1.0}


def choose(rows):
    trained = [r for r in rows if r["step"] > 0]
    passing = [r for r in trained if r["passes_all_dev_references"]]
    if passing:
        return min(passing, key=lambda r: (r["score"], r["nominal_ratio"], r["step"])), "all_dev_references_met"
    return (min(trained, key=lambda r: (r["worst_ratio"], r["score"], r["nominal_ratio"], r["step"])),
            "no_trained_candidate_met_all")


def fit(output, seed, device):
    output = Path(output).resolve()
    path = output / "manifest.json"
    manifest = read(path)
    manifest_sha = digest(path)
    require(manifest["source_code_sha256"] == digest(__file__), "Fit source changed after registration")
    require(model_sources() == manifest["model_source"], "Model or loss source changed after registration")
    output = output / f"seed-{seed}"
    output.mkdir(exist_ok=True)
    if (output / "summary.json").exists():
        require(read(output / "summary.json")["fit_manifest_sha256"] == manifest_sha, "Unrelated completed fit")
        print(f"Seed {seed} already completed. See summary.json.", flush=True)
        return
    torch.manual_seed(seed)
    native, corpus, probes, excluded = load(manifest)
    updates, schedule_sha, inventory = schedule(native, corpus, probes, seed)
    coverage = {"schedule_sha256": schedule_sha, "updates_per_condition": UPDATES//len(CASES),
                "eligible_training_coverage": inventory, "short_sequence_exclusions": excluded}
    write(output / "coverage.json", coverage)
    refs = manifest["upstream_checkpoints"][str(seed)]
    dynamics_std = manifest["dynamics_process_noise_std"]
    initial, model = load_model(refs["pretrain"], device, dynamics_process_noise_std=dynamics_std)
    task_names = initial["task_names"]
    require(initial["predictor_kind"] == "gainhip" and initial["training_seed"] == seed, "Wrong pretrain seed")
    dev = dev_batches(native, task_names, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    resume = output / "resume.pt"
    rows, losses = [], []
    start = 0
    if resume.exists():
        progress = torch.load(resume, map_location="cpu", weights_only=True)
        require(progress["fit_manifest_sha256"] == manifest_sha and progress["schedule_sha256"] == schedule_sha,
                "Resume source/schedule mismatch")
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        rows, losses, baselines = progress["rows"], progress["losses"], progress["baselines"]
        fixed_baselines = progress["fixed_baselines"]
        start = progress["step"]
        require(start == rows[-1]["step"] and digest(rows[-1]["path"]) == rows[-1]["sha256"],
                "Resume state does not match last snapshot")
    else:
        baselines, fixed_baselines = {}, {}
        for name in ("pretrain", "old_adapted", "balanced050"):
            saved, baseline = load_model(refs[name], device)
            for key in ("observation_location", "observation_scale", "observation_noise_std"):
                torch.testing.assert_close(initial[key], saved[key], rtol=0, atol=0)
            baselines[name] = evaluate(baseline.eval(), dev, task_names)
            if name != "balanced050":
                fixed_baselines[name] = probe_dev(baseline.eval(), probes, task_names, device)
            del baseline
    criteria = development_references(baselines, fixed_baselines["old_adapted"])
    cohort = read(manifest["input_files"]["native_manifest"]["path"])["families"]
    split_families = {side: {manifest["task_names"][panel]: cohort[side][panel] for panel in PANELS}
                      for side in SPLITS}

    def save(step):
        metrics = evaluate(model.eval(), dev, task_names)
        fixed_metrics = probe_dev(model, probes, task_names, device)
        terms = selection_terms(step, metrics, fixed_metrics, criteria)
        snapshot = output / f"step-{step:04d}.pt"
        payload = {k: v for k, v in initial.items() if k not in {"epoch", "validation_matched_query_nll"}}
        payload.update(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                       optimizer_updates=step, model_training_stage=manifest["protocol"],
                       initialization_sha256=refs["pretrain"]["sha256"], seed=seed,
                       dynamics_process_noise_std=dynamics_std,
                       splits={"families": split_families, "fit_manifest_sha256": manifest_sha},
                       checkpoint_selection=terms, fit_manifest_sha256=manifest_sha)
        write(snapshot, payload, tensor=True)
        rows.append({**terms, **describe(snapshot)})
        write(resume, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                       "fit_manifest_sha256": manifest_sha, "schedule_sha256": schedule_sha,
                       "rows": rows, "losses": losses, "baselines": baselines,
                       "fixed_baselines": fixed_baselines}, tensor=True)
        best = choose(rows)[0]["step"] if step else None
        write(output / "progress.json", {"seed": seed, "updates_completed": step, "best_update": best,
                                          "dev_references": criteria, "checkpoints": rows, "losses": losses})
        print(f"seed {seed} update {step}/{UPDATES} dev nominal {metrics['nominal']['eef_rmse_mm']:.2f} mm, "
              f"worst dev ratio {terms['worst_ratio']:.3f}, "
              f"all references met {terms['passes_all_dev_references']}, best {best}", flush=True)
        model.train()

    if not rows:
        save(0)
    model.train()
    running = torch.zeros(3, device=device)
    for step in range(start+1, UPDATES+1):
        windows, fixed, feedback = updates[step-1]
        optimizer.zero_grad(set_to_none=True)
        native_obj, corpus_obj = forecast_loss(model, pack(windows, task_names, device))
        probe_obj = probe_loss(model, fixed, task_names, feedback, device)
        objective = (native_obj + SOURCE_WEIGHTS[1] * corpus_obj + SOURCE_WEIGHTS[2] * probe_obj) / sum(SOURCE_WEIGHTS)
        objective.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        running += torch.stack((native_obj.detach(), corpus_obj.detach(), probe_obj.detach()))
        if step % INTERVAL == 0:
            values = (running / INTERVAL).tolist()
            require(np.isfinite(values).all() and np.isfinite(grad.item()), f"Nonfinite objective at update {step}")
            losses.append({"step": step, "native": values[0], "corpus_episode": values[1], "fixed_query": values[2],
                           "gradient_norm": grad.item()})
            running.zero_()
            save(step)
    selected, verdict = choose(rows)
    change = max((value.detach().cpu() - initial["state_dict"][key]).abs().max().item()
                 for key, value in model.state_dict().items())
    require(np.isfinite(change) and change > 0, "Missing or nonfinite updates")
    fixed_dev = {"selected": selected["fixed_query_dev"], **fixed_baselines}
    summary = {"seed": seed, "updates": UPDATES, "fit_manifest_sha256": manifest_sha,
               "dynamics_process_noise_std": dynamics_std,
               "source_pretrain": refs["pretrain"], "source_old_adapted": refs["old_adapted"],
               "source_balanced050": refs["balanced050"], "dev_references": criteria, "dev_baselines": baselines,
               "selected": selected, "terminal": rows[-1], "checkpoints": rows,
               "terminal_max_abs_weight_change": change, "checkpoint_selection_status": verdict,
               "coverage": coverage, "losses": losses, "fixed_query_dev": fixed_dev}
    write(output / "summary.json", summary)
    print(f"seed {seed} completed {UPDATES}; selected {selected['step']}, {verdict}, max weight change {change:.5g}", flush=True)


def smoke(device, dynamics_process_noise_std):
    torch.manual_seed(SEEDS[0])
    names = PANELS
    location = torch.zeros((len(names), 9))
    model = LiberoJointFilter(
        location, torch.full_like(location, 0.05), torch.full((9,), 0.001),
        dynamics_process_noise_std=dynamics_process_noise_std,
    ).to(device)
    rng = np.random.default_rng(594)
    action = (rng.standard_normal((130, 7))*0.02).astype(np.float32)
    obs = (location[0][None].numpy() + rng.standard_normal((131, 9)).astype(np.float32)*0.00005)
    a = Trace("native", "synthetic-native", names[0], 1, action, obs, (50, 120), ())
    b = Trace("corpus", "synthetic-corpus", names[0], 2, action, obs, (16, 24, 90), ())
    chosen = ((a, 50), (b, 16), (a, 120), (b, 24))
    with torch.no_grad():
        batch = pack(chosen, names, device)
        _, prediction, variance = forecast(model, batch)
        for i, (trace, anchor) in enumerate(chosen):
            start = 0 if trace.source == "native" else max(0, anchor - CORPUS_HISTORY)
            h = model.filter_history(batch.reference[i:i+1], torch.from_numpy(action[None, start:anchor]).to(device),
                                     torch.from_numpy(obs[None, start:anchor+1]).to(device),
                                     MASKS[anchor-start], batch.task[i:i+1])
            m, v = model.query_predictions(batch.reference[i:i+1], h, batch.future_action[i:i+1], batch.task[i:i+1],
                                           joint_start=True)
            torch.testing.assert_close(prediction[i], m[0], rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(variance[i], v[0], rtol=1e-4, atol=2e-5)
    pair = Probe("synthetic-probe", names[0], action[:16], obs[:17],
                 np.stack([action[:32], action[:32]]), np.stack([obs[:33], obs[:33]]))
    n, c = forecast_loss(model, batch)
    obj = n + .5*c + .25*probe_loss(model, [pair, pair], names, 8, device)
    obj.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
    require(np.isfinite(grad) and grad > 0, "Invalid backward pass")
    print(f"Causal variable-length warm-start, two branch query, and gradients verified on {device}; grad norm {grad:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    registration = stages.add_parser("register", help="Register data, checkpoints and validation settings")
    registration.add_argument("--output", type=Path, required=True, help="Directory for the manifest and fit outputs")
    registration.add_argument("--paper-source", type=Path, required=True, help="Root with native/ and corpus/ indexes")
    registration.add_argument("--original-run", type=Path, required=True,
                              help="Root with the eval manifest and pretrain/ and estimators/ checkpoints")
    registration.add_argument("--balanced-fit", type=Path, required=True,
                              help="Fit directory with per-seed balanced-checkpoint summaries and files")
    training = stages.add_parser("fit", help="Follow a registered fit and select a checkpoint on development data")
    training.add_argument("--output", type=Path, required=True, help="Directory with the registered manifest")
    training.add_argument("--seed", type=int, choices=SEEDS, required=True)
    training.add_argument("--device", default="cpu")
    fixture = stages.add_parser("smoke", help="Verify the training path with synthetic trajectories")
    fixture.add_argument("--device", default="cpu")
    for stage in (registration, fixture):
        stage.add_argument("--dynamics-process-noise-std", type=float, default=0.0,
                           help="Per-step normalized latent process std (default 0)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.stage == "register":
        manifest = register(args.output, args.paper_source, args.original_run, args.balanced_fit,
                            args.dynamics_process_noise_std)
        print("Registered", manifest["protocol"])
    elif args.stage == "smoke":
        smoke(torch.device(args.device), args.dynamics_process_noise_std)
    else:
        fit(args.output, args.seed, torch.device(args.device))


if __name__ == "__main__":
    main()
