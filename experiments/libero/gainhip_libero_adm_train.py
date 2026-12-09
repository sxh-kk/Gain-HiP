"""Short, drawer-only training with the release FastWAM action flow-matching loss."""

import argparse
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from experiments.libero.gainhip_libero_adm import AnchoredADM, DRAWER, PRIOR
from experiments.libero.gainhip_libero_adm_data import DRAWER_CACHE, DrawerADMDataset
from experiments.libero.gainhip_libero_policy import FastWAMPolicy
from experiments.libero.gainhip_libero_protocol import file_digest, json_write


RUNTIME = DRAWER_CACHE.parent.parent.parent / "runtime"
RELEASE = RUNTIME / "fastwam-release"
FASTWAM_SHA256 = "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579"
STATS_SHA256 = "30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638"
FASTWAM_PYTHON = Path("/gaozt-test1/projects/LocoManiLab/workspaces/fastwam_sonic/envs/fastwam/bin/python")


def add_fastwam_args(parser):
    parser.add_argument("--fastwam-root", type=Path, default=RUNTIME / "FastWAM-adm")
    parser.add_argument("--fastwam", type=Path, default=RELEASE / "libero_uncond_2cam224.pt")
    parser.add_argument("--stats", type=Path, default=RELEASE / "libero_uncond_2cam224_dataset_stats.json")
    parser.add_argument("--wan", type=Path, default=Path("/gaozt-test1/projects/Wan2.2-TI2V-5B"))


def native_batch(policy, dataset, indices):
    sample = default_collate([dataset[int(index)] for index in indices])
    normalized = policy.processor.normalizer.forward(policy.processor.action_state_transform({
        "action": {policy.action_key: sample["action"]},
        "state": {policy.state_key: sample["proprio"]},
    }))
    contexts = [policy.encode_instruction(instruction) for instruction in sample["instruction"]]
    context, mask = (torch.cat(values, dim=0) for values in zip(*contexts))
    sample.update(action=normalized["action"][policy.action_key], proprio=normalized["state"][policy.state_key],
                  context=context, context_mask=mask)
    return sample


def loss(model, adapter, sample):
    deltas = None if adapter is None else adapter(sample["belief"])
    return model.training_loss(sample, action_ffn_deltas=deltas)[0]


def grad_norm(module):
    return sum(param.grad.detach().float().square().sum().item()
               for param in module.parameters() if param.grad is not None) ** 0.5


@torch.no_grad()
def paired_noise_check(policy, adapter, sample):
    model = policy.model
    image = sample["video"][:, :, 0].to(model.device, dtype=model.torch_dtype)
    latents = model._encode_input_image_latents_tensor(input_image=image, tiled=False)
    context, mask = model._append_proprio_to_context(
        context=sample["context"], context_mask=sample["context_mask"],
        proprio=sample["proprio"][:, 0].to(model.device, dtype=model.torch_dtype),
    )
    generator = torch.Generator().manual_seed(1789)
    actions = torch.randn(sample["action"].shape, generator=generator).to(model.device, dtype=model.torch_dtype)
    timestep = actions.new_full((len(actions),), 500)
    fuse = bool(model.video_expert.fuse_vae_embedding_in_latents)
    video = model.video_expert.pre_dit(
        x=latents, timestep=torch.zeros_like(timestep), context=context, context_mask=mask,
        action=None, fuse_vae_embedding_in_latents=fuse,
    )
    video_len = video["tokens"].shape[1]
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_len, action_seq_len=actions.shape[1],
        video_tokens_per_frame=video["meta"]["tokens_per_frame"], device=actions.device,
    )
    cache = model.mot.prefill_video_cache(
        video_tokens=video["tokens"], video_freqs=video["freqs"], video_t_mod=video["t_mod"],
        video_context_payload={"context": video["context"], "mask": video["context_mask"]},
        video_attention_mask=attention_mask[:video_len, :video_len],
    )

    def cached(deltas=None):
        return model._predict_action_noise_with_cache(
            actions, timestep, context, mask, cache, attention_mask, video_len, action_ffn_deltas=deltas,
        ).float()

    base = cached()
    prior = cached(adapter(actions.new_tensor(PRIOR, dtype=torch.float32).expand(len(actions), -1)))
    torch.testing.assert_close(prior, base, atol=0.0, rtol=0.0)
    deltas = adapter(sample["belief"])
    posterior = cached(deltas)
    uncached = model._predict_action_noise(
        latents, actions, timestep, context, mask, fuse, action_ffn_deltas=deltas,
    ).float()
    torch.testing.assert_close(posterior, uncached, atol=0.03, rtol=0.03)
    change = (posterior - base).abs().max().item()
    if change <= 0.0:
        raise RuntimeError("A real trained posterior did not affect the native action denoiser")
    return {
        "prior_vs_base_max_abs": (prior - base).abs().max().item(),
        "cached_vs_uncached_max_abs": (posterior - uncached).abs().max().item(),
        "posterior_vs_base_max_abs": change,
        "posterior_vs_base_rmse": (posterior - base).square().mean().sqrt().item(),
    }


def sample_indices(dataset, rng, count):
    episode = int(rng.integers(len(dataset.records)))
    start, end = dataset.episode_bounds[episode:episode + 2]
    return rng.choice(np.arange(start, end), count, replace=count > end - start)


@torch.no_grad()
def dev_action_loss(policy, adapter, dataset, indices, seed):
    device = torch.device(policy.device)
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        values = [loss(policy.model, adapter, native_batch(policy, dataset, [i])).item() for i in indices]
    return {"mean": float(np.mean(values)), "per_window": values}


def save_adapter(path, adapter, provenance, updates):
    staging = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".adm-", delete=False) as handle:
            staging = Path(handle.name)
            torch.save({
                "format_version": 1, "task": DRAWER, "updates": updates, "provenance": provenance,
                "adapter": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
            }, handle)
        staging.replace(path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_fastwam_args(parser)
    parser.add_argument("--cache", type=Path, default=DRAWER_CACHE)
    parser.add_argument("--output", type=Path, default=DRAWER_CACHE.parent / "short-train")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dev-windows", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.steps - 1, args.batch_size, args.dev_windows) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use at least two optimizer updates, positive batch/dev counts and a positive finite LR")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "adm.pt").exists():
        parser.error("Output already has an ADM checkpoint. Select an unused output directory.")

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    train = DrawerADMDataset(args.cache, "train")
    dev = DrawerADMDataset(args.cache, "validation")
    provenance = {"fastwam_sha256": file_digest(args.fastwam), "stats_sha256": file_digest(args.stats),
                  "gainhip_sha256": train.metadata["gainhip_sha256"],
                  "manifest_sha256": train.metadata["manifest_sha256"],
                  "belief_cache": str(args.cache.resolve())}
    if provenance["fastwam_sha256"] != FASTWAM_SHA256 or provenance["stats_sha256"] != STATS_SHA256:
        raise ValueError("Use the verified official LIBERO FastWAM checkpoint and matching dataset statistics")
    print("Verified official FastWAM files. Loading frozen policy.", flush=True)
    policy = FastWAMPolicy(args.fastwam_root, args.fastwam, args.device, stats_path=args.stats,
                          model_base_path=args.wan.parent, wan_model_path=args.wan)
    model = policy.model
    model.loss_lambda_video, model.loss_lambda_action = 0.0, 1.0
    adapter = AnchoredADM(train.belief_center, train.belief_scale).to(args.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    dev_indices = np.random.default_rng(args.seed + 1).choice(len(dev), args.dev_windows, replace=False).tolist()
    dev_seed = args.seed + 314
    probe = native_batch(policy, dev, [dev_indices[0]])
    device = torch.device(args.device)
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(dev_seed)
        base_loss = loss(model, None, probe)
        torch.manual_seed(dev_seed)
        initial_loss = loss(model, adapter, probe)
        torch.testing.assert_close(initial_loss, base_loss, rtol=0.0, atol=0.0)
    before = dev_action_loss(policy, None, dev, dev_indices, dev_seed)
    print(f"Verified zero-head action loss parity. Frozen dev action FM {before['mean']:.6f}", flush=True)
    history = []
    start = perf_counter()
    for step in range(1, args.steps + 1):
        indices = sample_indices(train, rng, args.batch_size)
        sample = native_batch(policy, train, indices)
        optimizer.zero_grad(set_to_none=True)
        value = loss(model, adapter, sample)
        if not torch.isfinite(value):
            raise FloatingPointError(f"Non-finite action loss on update {step}")
        value.backward()
        if step <= 2:
            heads, encoder = grad_norm(adapter.heads), grad_norm(adapter.encoder)
            if (not math.isfinite(heads + encoder) or heads <= 0.0
                    or (step == 1 and encoder != 0.0) or (step == 2 and encoder <= 0.0)
                    or any(p.grad is not None or p.requires_grad for p in model.parameters())):
                raise RuntimeError(f"Unexpected draft ADM gradients at update {step}: heads={heads}, MLP={encoder}")
            print(f"update {step}: head gradient {heads:.6g}, MLP gradient {encoder:.6g}, base gradients absent",
                  flush=True)
        else:
            heads = encoder = None
        optimizer.step()
        history.append({"step": step, "action_fm": value.item(), "window_indices": indices.tolist(),
                        "head_gradient_norm": heads, "encoder_gradient_norm": encoder})
        if step <= 2 or step % 10 == 0 or step == args.steps:
            print(f"update {step}/{args.steps} loss {value.item():.6f}  {perf_counter() - start:.1f}s", flush=True)

    adapter.eval()
    save_adapter(args.output / "adm.pt", adapter, provenance, args.steps)
    after = dev_action_loss(policy, adapter, dev, dev_indices, dev_seed)
    parity = paired_noise_check(policy, adapter, probe)
    json_write(args.output / "training.json", {
        "provenance": provenance, "task": DRAWER, "steps": args.steps, "batch_size": args.batch_size,
        "seed": args.seed, "learning_rate": args.lr, "dev_window_indices": dev_indices, "dev_noise_seed": dev_seed,
        "train_windows": len(train), "dev_windows": len(dev), "initial_vs_base_loss_max_abs": 0.0,
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "dev_frozen_fastwam_action_fm": before, "dev_trained_adm_action_fm": after,
        "same_input_noise_check": parity, "learning": history, "wall_seconds_updates_and_dev": perf_counter() - start,
    })
    print(f"Saved drawer ADM to {args.output}. Fixed dev action FM {before['mean']:.6f} → {after['mean']:.6f}",
          flush=True)
    print(f"Same-input action-denoiser checks {parity}", flush=True)


if __name__ == "__main__":
    main()
