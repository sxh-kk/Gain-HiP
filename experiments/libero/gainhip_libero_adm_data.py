"""Causal belief and native FastWAM expert windows for the LIBERO drawer pilot."""

import argparse
from bisect import bisect_right
from collections import OrderedDict
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset

from experiments.libero.gainhip_libero_adm import (
    DRAWER as DRAWER_TASK,
    PRIOR as RAW_PRIOR,
    belief_features as encode_belief,
    pack_belief as _dynamics_marginal,
)
from experiments.libero.gainhip_libero_collection_config import DEFAULT_ROOT, load_manifest
from experiments.libero.gainhip_libero_collect import CAMERA_KEYS, PROPRIO_KEYS, RECORD_SCHEMA
from experiments.libero.gainhip_libero_joint_train import restore_checkpoint
from experiments.libero.gainhip_libero_protocol import CONTROL_HZ, file_digest, json_write, npz_write


RUNS_ROOT = DEFAULT_ROOT.parent.parent / "runs"
FULL137_CHECKPOINT = RUNS_ROOT / "gainhip-joint-eight-4200-20261208-033024-PLkweJ/gpu0-baseline/best.pt"
FULL137_SHA256 = "a46132964d00bd7c1ba40cdb607f746356e521bbf372195b8f016c70ac52c577"
DRAWER_CACHE = RUNS_ROOT / "adm-drawer-pilot/cache"
SPLITS = ("train", "validation")
CACHE_VERSION = 1
ACTION_HORIZON = 32
VIDEO_OFFSETS = np.arange(0, ACTION_HORIZON + 1, 4)
CAMERA_SIDE = 224
RAW_BELIEF_FIELDS = ("mu0", "mu1", "P00", "P01", "P11")
BELIEF_FEATURES = ("mu0", "mu1", "log_P00", "log_P11", "atanh_correlation")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_source(dataset_root, checkpoint, device):
    dataset_root = Path(dataset_root).resolve(strict=True)
    checkpoint = Path(checkpoint).resolve(strict=True)
    if file_digest(checkpoint) != FULL137_SHA256:
        raise ValueError(f"Expected the pinned Full seed 137 checkpoint bytes in {checkpoint}")
    manifest = load_manifest(dataset_root / "manifest.json")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    splits = saved["splits"]
    task_names = [task["name"] for task in manifest["tasks"]]
    if (splits["task_names"] != task_names or saved["task_names"] != task_names
            or splits["manifest_sha256"] != manifest["manifest_sha256"]
            or saved["manifest_sha256"] != manifest["manifest_sha256"]):
        raise ValueError("The Full 137 checkpoint task order or manifest differs from the collection")
    drawer_index = task_names.index(DRAWER_TASK)
    model, _ = restore_checkpoint(saved, splits, device, filter_mode="full")
    return model.eval().requires_grad_(False), drawer_index, manifest["tasks"][drawer_index], splits


def load_drawer_filter(dataset_root=DEFAULT_ROOT, checkpoint=FULL137_CHECKPOINT, *, device="cpu"):
    """Load frozen Full 137 and return its original LIBERO-16 drawer index."""
    model, task_index, _, _ = _load_source(dataset_root, checkpoint, device)
    return model, task_index


class OnlineDrawerBelief:
    """Update the same full joint posterior as the cached episode recurrence."""

    def __init__(self, model, task_index):
        self.model = model
        self.device = model.observation_location.device
        self.task = torch.tensor([task_index], dtype=torch.long, device=self.device)
        self.mask = torch.tensor([False, True], dtype=torch.bool)
        self.reference = None

    @torch.inference_mode()
    def reset(self, observation):
        self.reference = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, 9).clone()
        self.previous = self.reference
        self.joint = None
        return self.reference.new_tensor(RAW_PRIOR)

    @torch.inference_mode()
    def update(self, issued_action, observation):
        if self.reference is None:
            raise RuntimeError("Reset the episode filter with its first observation before updating")
        current = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, 9)
        action = torch.as_tensor(issued_action, dtype=torch.float32, device=self.device).reshape(1, 1, 7)
        history = torch.stack((self.previous, current), dim=1)
        result = self.model.filter_history(self.reference, action, history, self.mask, self.task,
                                           mode="full", initial_joint=self.joint)
        self.joint = result.mean, result.covariance
        self.previous = current.clone()
        return _dynamics_marginal(*self.joint)[0]


def _native_proprio(proprio):
    # Match the xyzw quaternion conversion in FastWAMPolicy.predict.
    w = np.clip(proprio[:, 6].astype(np.float64), -1, 1)
    axis_angle = np.zeros((len(w), 3), dtype=np.float32)
    valid = np.abs(w) < 1
    axis_angle[valid] = proprio[valid, 3:6] * (2 * np.arccos(w[valid]) / np.sqrt(1 - w[valid] ** 2))[:, None]
    return np.concatenate((proprio[:, :3], axis_angle, proprio[:, 7:]), axis=1)


def _read_episodes(root, task, families, manifest_hash):
    base = root / "records" / task["suite"] / task["name"]
    for family in families:
        for path in sorted((base / family).glob("*/*/record.json")):
            case, source = path.parts[-3:-1]
            record = _read_json(path)
            expected = {"manifest_sha256": manifest_hash, "record_schema": RECORD_SCHEMA, "family": family,
                        "task": task["name"], "suite": task["suite"], "instruction": task["language"],
                        "source": source, "native_success": True, "control_hz": CONTROL_HZ,
                        "physics": next((setting for setting in task["physics_cases"] if setting["id"] == case), None),
                        "camera_order_left_to_right": list(CAMERA_KEYS), "proprio_keys": list(PROPRIO_KEYS)}
            if (source not in ("regular", "recovery") or expected["physics"] is None
                    or any(record.get(key) != value for key, value in expected.items())):
                raise ValueError(f"Unexpected drawer expert metadata in {path}")
            steps = record["steps"]
            archive_path = path.with_name("steps.npz")
            video_path = path.with_name("rgb.mp4")
            with np.load(archive_path, allow_pickle=False) as arrays:
                actions, observations, proprio = [arrays[key].astype(np.float32, copy=False) for key in
                                                 ("issued_action", "sim_observation", "proprio")]
                expert = arrays["action_is_expert"]
            if (record["observations"] != steps + 1 or actions.shape != (steps, 7)
                    or observations.shape != (steps + 1, 9) or proprio.shape != observations.shape
                    or expert.shape != (steps,) or expert.dtype != np.bool_ or not expert.any()
                    or not all(np.isfinite(values).all() for values in (actions, observations, proprio))
                    or not video_path.is_file()):
                raise ValueError(f"Invalid T/T+1 drawer expert record in {path.parent}")
            expert_start = int(expert.argmax())
            if not expert[expert_start:].all():
                raise ValueError(f"Expected the collection's contiguous expert suffix in {path.parent}")
            metadata = {"family": family, "case": case, "source": source, "instruction": record["instruction"],
                        "video": str(video_path.relative_to(root)), "steps": steps, "expert_start": expert_start,
                        "steps_sha256": file_digest(archive_path)}
            yield metadata, actions, observations, proprio


@torch.inference_mode()
def _episode_beliefs(model, task_index, episodes, batch_size):
    order = sorted(range(len(episodes)), key=lambda i: len(episodes[i][1]))
    beliefs = [None] * len(episodes)
    for start in range(0, len(episodes), batch_size):
        indices = order[start:start + batch_size]
        horizon = len(episodes[indices[-1]][1])
        actions = torch.zeros((len(indices), horizon, 7))
        observations = torch.zeros((len(indices), horizon + 1, 9))
        for i, index in enumerate(indices):
            _, issued, observed, _ = episodes[index]
            actions[i, :len(issued)] = torch.from_numpy(issued)
            observations[i, :len(observed)] = torch.from_numpy(observed)
            observations[i, len(observed):] = torch.from_numpy(observed[-1])
        mask = torch.ones(horizon + 1, dtype=torch.bool)
        mask[0] = False
        task = torch.full((len(indices),), task_index, dtype=torch.long)
        trace = model.filter_history(observations[:, 0], actions, observations, mask, task, mode="full",
                                     diagnostics=True).trace
        raw = _dynamics_marginal(trace.posterior_mean, trace.posterior_covariance).numpy()
        for i, index in enumerate(indices):
            steps = len(episodes[index][1])
            # The trace row j is the posterior after a_j and o_(j+1).
            beliefs[index] = np.vstack((np.asarray(RAW_PRIOR, dtype=np.float32), raw[i, :steps]))
    return beliefs


def _write_split(path, model, task_index, episodes, batch_size):
    if not episodes:
        raise ValueError(f"No drawer expert episodes found for {path.stem}")
    beliefs = _episode_beliefs(model, task_index, episodes, batch_size)
    records, actions, proprio, selected = [], [], [], []
    for (record, issued, _, archived_proprio), belief in zip(episodes, beliefs):
        records.append(record)
        action = issued.copy()
        # LIBERO's controller uses +1 for close. The release uses 0 close, 1 open.
        action[:, -1] = (1 - action[:, -1]) / 2
        actions.append(action)
        proprio.append(_native_proprio(archived_proprio))
        selected.append(belief[record["expert_start"]:record["steps"]])
    npz_write(path, action=np.concatenate(actions), proprio=np.concatenate(proprio), belief=np.concatenate(beliefs))
    return records, np.concatenate(selected)


def build_cache(output=DRAWER_CACHE, dataset_root=DEFAULT_ROOT, checkpoint=FULL137_CHECKPOINT, *, batch_size=24):
    """Compute causal Full 137 posteriors for the saved drawer train/validation split."""
    if batch_size < 1:
        raise ValueError("Filter batch size must be positive")
    output, root = Path(output).resolve(), Path(dataset_root).resolve(strict=True)
    model, task_index, task, splits = _load_source(root, checkpoint, "cpu")
    families = {split: splits["families"][split][DRAWER_TASK] for split in SPLITS}
    metadata = {
        "schema": CACHE_VERSION, "dataset_root": str(root), "gainhip_checkpoint": str(Path(checkpoint).resolve()),
        "gainhip_sha256": FULL137_SHA256, "manifest_sha256": splits["manifest_sha256"], "task": DRAWER_TASK,
        "task_index": task_index, "split_seed": splits["split_seed"], "families": families,
        "raw_belief_fields": RAW_BELIEF_FIELDS, "belief_features": BELIEF_FEATURES,
        "action_horizon": ACTION_HORIZON, "video_offsets": VIDEO_OFFSETS.tolist(),
    }
    if output.exists():
        previous = _read_json(output / "metadata.json")
        if any(previous.get(key) != value for key, value in json.loads(json.dumps(metadata)).items()):
            raise ValueError(f"Existing cache source or format differs in {output}")
        for split in SPLITS:
            if not (output / f"{split}.npz").is_file():
                raise ValueError(f"Missing {split} arrays in {output}")
        return previous
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".drawer-adm-", dir=output.parent) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        metadata["records"] = {}
        for split in SPLITS:
            episodes = list(_read_episodes(root, task, families[split], splits["manifest_sha256"]))
            records, selected = _write_split(staging / f"{split}.npz", model, task_index, episodes, batch_size)
            metadata["records"][split] = records
            if split == "train":
                encoded = encode_belief(torch.from_numpy(selected)).double()
                metadata["belief_center"] = encoded.mean(dim=0).tolist()
                metadata["belief_scale"] = encoded.std(dim=0, unbiased=False).clamp_min(1e-6).tolist()
        json_write(staging / "metadata.json", metadata)
        staging.rename(output)
    return metadata


class DrawerADMDataset(Dataset):
    """A window starts on an expert command and is conditioned on the current posterior.

    Actions use the release gripper convention before normalization. Proprio is
    unnormalized XYZ/axis-angle/fingers. RGB is in the native two-camera layout.
    """

    def __init__(self, cache_dir, split, *, decoded_episodes=3):
        if split not in SPLITS or decoded_episodes < 1:
            raise ValueError("Choose train or validation and retain at least one decoded video")
        cache_dir = Path(cache_dir)
        self.metadata = _read_json(cache_dir / "metadata.json")
        if self.metadata.get("schema") != CACHE_VERSION or self.metadata.get("gainhip_sha256") != FULL137_SHA256:
            raise ValueError(f"Unexpected drawer ADM cache format or checkpoint in {cache_dir}")
        self.root = Path(self.metadata["dataset_root"])
        self.records = self.metadata["records"][split]
        self.belief_center = torch.tensor(self.metadata["belief_center"], dtype=torch.float32)
        self.belief_scale = torch.tensor(self.metadata["belief_scale"], dtype=torch.float32)
        self.episode_bounds = (0, *accumulate(record["steps"] - record["expert_start"] for record in self.records))
        self._action_bounds = (0, *accumulate(record["steps"] for record in self.records))
        self._observation_bounds = (0, *accumulate(record["steps"] + 1 for record in self.records))
        with np.load(cache_dir / f"{split}.npz", allow_pickle=False) as arrays:
            self._actions, self._proprio, self._beliefs = [arrays[name] for name in ("action", "proprio", "belief")]
        expected = ((self._action_bounds[-1], 7), (self._observation_bounds[-1], 8), (self._observation_bounds[-1], 5))
        if tuple(array.shape for array in (self._actions, self._proprio, self._beliefs)) != expected:
            raise ValueError(f"Mismatched episode and array sizes for {split} in {cache_dir}")
        self._decoded_limit = decoded_episodes
        self._decoded = OrderedDict()

    def __len__(self):
        return self.episode_bounds[-1]

    def _frames(self, episode, record):
        if episode in self._decoded:
            self._decoded.move_to_end(episode)
            return self._decoded[episode]
        from imageio_ffmpeg import read_frames

        size = (2 * CAMERA_SIDE, CAMERA_SIDE)
        path = self.root / record["video"]
        reader = read_frames(str(path), pix_fmt="rgb24", input_params=["-threads", "1"],
                             output_params=["-threads", "1"])
        frames = np.empty((record["steps"] + 1, size[1], size[0], 3), dtype=np.uint8)
        try:
            if tuple(next(reader)["size"]) != size:
                raise ValueError(f"Unexpected drawer camera geometry in {path}")
            count = 0
            for count, payload in enumerate(reader, start=1):
                if count > len(frames):
                    raise ValueError(f"Too many frames in {path}")
                rgb = np.frombuffer(payload, dtype=np.uint8).reshape(size[1], size[0], 3)
                frames[count - 1, :, :CAMERA_SIDE] = rgb[::-1, CAMERA_SIDE - 1::-1]
                frames[count - 1, :, CAMERA_SIDE:] = rgb[::-1, size[0] - 1:CAMERA_SIDE - 1:-1]
            if count != len(frames):
                raise ValueError(f"Expected {len(frames)} frames in {path}, found {count}")
        finally:
            reader.close()
        self._decoded[episode] = frames
        if len(self._decoded) > self._decoded_limit:
            self._decoded.popitem(last=False)
        return frames

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.episode_bounds, index) - 1
        record = self.records[episode]
        t = record["expert_start"] + index - self.episode_bounds[episode]
        steps = record["steps"]
        act_idx = t + np.arange(ACTION_HORIZON)
        action_pad = act_idx >= steps
        action = self._actions[self._action_bounds[episode] + act_idx.clip(max=steps - 1)]
        action[action_pad, :6] = 0.0
        frame_idx = t + VIDEO_OFFSETS
        frames = self._frames(episode, record)[frame_idx.clip(max=steps)]
        video = torch.from_numpy(frames).permute(3, 0, 1, 2).float().mul_(2 / 255).sub_(1)
        row = self._observation_bounds[episode] + t
        return {
            "video": video,
            "action": torch.from_numpy(action),
            "proprio": torch.from_numpy(self._proprio[row:row + 1].copy()),
            "action_is_pad": torch.from_numpy(action_pad),
            "image_is_pad": torch.from_numpy(frame_idx > steps),
            "belief": torch.from_numpy(self._beliefs[row].copy()),
            "instruction": record["instruction"],
        }


def _verify(output, dataset_root, checkpoint):
    from imageio_ffmpeg import read_frames

    from experiments.libero.gainhip_libero_policy import FastWAMPolicy

    model, index = load_drawer_filter(dataset_root, checkpoint)
    live = OnlineDrawerBelief(model, index)
    report = {"gainhip_sha256": FULL137_SHA256, "task_index": index, "splits": {}}
    for split in SPLITS:
        dataset = DrawerADMDataset(output, split, decoded_episodes=1)
        episode = next(i for i, record in enumerate(dataset.records) if record["source"] == "recovery")
        record = dataset.records[episode]
        source = dataset.root / Path(record["video"]).with_name("steps.npz")
        with np.load(source, allow_pickle=False) as arrays:
            observations, actions, proprio = arrays["sim_observation"], arrays["issued_action"], arrays["proprio"]
        posterior = [live.reset(observations[0])]
        posterior.extend(live.update(action, obs) for action, obs in zip(actions, observations[1:]))
        lo, hi = dataset._observation_bounds[episode:episode + 2]
        expected = torch.from_numpy(dataset._beliefs[lo:hi])
        actual = torch.stack(posterior)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-5)
        first, last = dataset[dataset.episode_bounds[episode]], dataset[dataset.episode_bounds[episode + 1] - 1]
        assert first["video"].shape == (3, 9, 224, 448) and last["action"].shape == (32, 7)
        start = record["expert_start"]
        torch.testing.assert_close(first["belief"], expected[start])
        torch.testing.assert_close(first["action"][0, :6], torch.from_numpy(actions[start, :6]))
        torch.testing.assert_close(first["action"][0, -1], torch.tensor((1 - actions[start, -1]) / 2, dtype=torch.float32))
        torch.testing.assert_close(first["proprio"], torch.from_numpy(_native_proprio(proprio[start:start + 1])))
        # Compare the cached RGB tensor with the inference wrapper on the same decoded frame.
        reader = read_frames(str(dataset.root / record["video"]), pix_fmt="rgb24",
                             input_params=["-threads", "1"], output_params=["-threads", "1"])
        try:
            next(reader)
            for _ in range(start + 1):
                payload = next(reader)
        finally:
            reader.close()
        rgb = np.frombuffer(payload, dtype=np.uint8).reshape(CAMERA_SIDE, 2 * CAMERA_SIDE, 3)
        expected_rgb = np.concatenate([FastWAMPolicy._camera(view, (CAMERA_SIDE, CAMERA_SIDE))
                                       for view in np.split(rgb, 2, axis=1)], axis=1)
        expected_video = torch.from_numpy(expected_rgb).permute(2, 0, 1).float() * (2 / 255) - 1
        torch.testing.assert_close(first["video"][:, 0], expected_video)
        assert last["action_is_pad"].tolist() == [False] + [True] * 31
        assert last["image_is_pad"].tolist() == [False] + [True] * 8
        assert not last["action"][1:, :6].count_nonzero().item()
        for offset in range(2, len(VIDEO_OFFSETS)):
            torch.testing.assert_close(last["video"][:, 1], last["video"][:, offset])
        max_error = (actual - expected).abs().max().item()
        report["splits"][split] = {
            "families": len(dataset.metadata["families"][split]), "trajectories": len(dataset.records),
            "expert_starts": len(dataset), "checked_video": record["video"], "checked_actions": len(actions),
            "streaming_max_abs_error": max_error, "native_camera_match": True, "window_masks_match": True,
        }
        print(f"{split}: {len(dataset.records)} trajectories, {len(dataset)} expert starts, "
              f"offline/online max error {max_error:.3g}", flush=True)
    json_write(Path(output) / "verification.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=FULL137_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DRAWER_CACHE)
    parser.add_argument("--filter-batch", type=int, default=24)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.filter_batch < 1 or args.cpu_threads < 1:
        parser.error("Filter batch and CPU thread counts must be positive")
    torch.set_num_threads(args.cpu_threads)
    build_cache(args.output, args.dataset, args.checkpoint, batch_size=args.filter_batch)
    if args.verify:
        _verify(args.output, args.dataset, args.checkpoint)
    print(f"Drawer ADM cache ready at {args.output}", flush=True)


if __name__ == "__main__":
    main()
