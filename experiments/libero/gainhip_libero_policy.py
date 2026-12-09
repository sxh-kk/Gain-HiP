"""Frozen WAM action generation with each release's LIBERO conventions."""

from inspect import signature
import os
from pathlib import Path
import sys

import numpy as np


class FastWAMPolicy:
    """Return the native LIBERO action chunk for a raw simulator observation."""

    def __init__(
        self,
        root,
        checkpoint,
        device="cuda",
        *,
        stats_path=None,
        model_base_path=None,
        wan_model_path=None,
        adm_checkpoint=None,
        num_inference_steps=None,
        sigma_shift=5.0,
        compile_action_infer=False,
    ):
        self.root = Path(root).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        if stats_path is None:
            stats_path = self.checkpoint.with_name(f"{self.checkpoint.stem}_dataset_stats.json")
        self.stats_path = Path(stats_path).expanduser().resolve(strict=True)
        source = (self.root / "src").resolve(strict=True)
        configs = (self.root / "configs").resolve(strict=True)
        self.device = str(device)
        self.compile_action_infer = bool(compile_action_infer)

        sys.path.insert(0, str(source))
        import fastwam
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        import torch

        if not Path(fastwam.__file__).resolve().is_relative_to(source):
            raise ImportError("The requested Fast-WAM checkout must be loaded in a fresh policy process")
        self.torch = torch
        self.prompt_template = DEFAULT_PROMPT
        self.prompt_cache = {}
        with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
            config = compose(config_name="sim_libero", overrides=["task=libero_uncond_2cam224_1e-4"])
        if num_inference_steps is None:
            num_inference_steps = config.EVALUATION.num_inference_steps
        if sigma_shift is None:
            sigma_shift = config.EVALUATION.sigma_shift
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = float(sigma_shift) if sigma_shift is not None else None
        valid_shift = self.sigma_shift is None or (np.isfinite(self.sigma_shift) and self.sigma_shift > 0)
        if self.num_inference_steps < 1 or not valid_shift:
            raise ValueError("Fast-WAM needs a positive inference step count and scheduler shift")
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[config.mixed_precision]
        data_config = config.data.train
        self.action_horizon = int(data_config.num_frames) - 1
        self.replan_steps = int(config.EVALUATION.replan_steps)
        self.wait_steps = int(config.EVALUATION.num_steps_wait)
        self.binarize_gripper = bool(config.EVALUATION.binarize_gripper)
        self.processor = instantiate(data_config.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(self.stats_path)))
        images = self.processor.shape_meta["images"]
        if len(images) != 2 or data_config.concat_multi_camera != "horizontal":
            raise ValueError("Expected the released two-camera LIBERO configuration")
        self.camera_sizes = [(int(image["shape"][2]), int(image["shape"][1])) for image in images]
        self.state_key = self.processor.shape_meta["state"][0]["key"]
        self.action_key = self.processor.shape_meta["action"][0]["key"]
        self.action_normalizer = self.processor.normalizer.normalizers["action"][self.action_key]

        if wan_model_path is not None:
            wan_path = str(Path(wan_model_path).resolve(strict=True))
            config.model.model_id = wan_path
            config.model.tokenizer_model_id = wan_path
            config.model.redirect_common_files = False

        if model_base_path is None:
            model_base_path = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", self.root / "checkpoints")
        self.model_base_path = Path(model_base_path).expanduser().resolve(strict=True)
        asset_settings = {
            "DIFFSYNTH_MODEL_BASE_PATH": str(self.model_base_path),
            "DIFFSYNTH_SKIP_DOWNLOAD": "true",
        }
        previous = {key: os.environ.get(key) for key in asset_settings}
        os.environ.update(asset_settings)
        try:
            self.model = instantiate(config.model, model_dtype=self.dtype, device=self.device)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        payload = self.model.load_checkpoint(str(self.checkpoint))
        missing = self.model.mot.state_dict().keys() - payload.get("mot", {}).keys()
        if missing or "proprio_encoder" not in payload:
            raise ValueError(f"Fast-WAM checkpoint is missing {len(missing)} action/video tensors or its proprio encoder")
        del payload
        self.model.eval().requires_grad_(False)
        self.inference_options = {}
        options = signature(self.model.infer_action).parameters
        if "compile_action_infer" in options:
            self.inference_options["compile_action_infer"] = self.compile_action_infer
        elif self.compile_action_infer:
            raise ValueError("This FastWAM checkout has no compiled action inference")
        self.adm = None
        if adm_checkpoint is not None:
            from experiments.libero.gainhip_libero_adm import load_adm
            from experiments.libero.gainhip_libero_protocol import file_digest

            if "action_ffn_deltas" not in options:
                raise ValueError("The installed FastWAM checkout does not support ADM")
            self.adm, provenance = load_adm(adm_checkpoint, self.device)
            if (file_digest(self.checkpoint) != provenance["fastwam_sha256"]
                    or file_digest(self.stats_path) != provenance["stats_sha256"]):
                raise ValueError("ADM requires the same FastWAM weights and stats used for training")

    @staticmethod
    def _camera(image, size):
        from PIL import Image

        # Both LIBERO views are rotated 180 degrees in the official evaluator.
        frame = Image.fromarray(np.ascontiguousarray(image[::-1, ::-1]))
        width, height = size
        scale = max(width / frame.width, height / frame.height)
        frame = frame.resize((round(frame.width * scale), round(frame.height * scale)), Image.Resampling.BILINEAR)
        left = (frame.width - width) // 2
        top = (frame.height - height) // 2
        return np.asarray(frame.crop((left, top, left + width, top + height)), dtype=np.uint8)

    def conditioning(self, obs, instruction):
        torch = self.torch
        agent_view = self._camera(obs["agentview_image"], self.camera_sizes[0])
        wrist_view = self._camera(obs["robot0_eye_in_hand_image"], self.camera_sizes[1])
        rgb = np.concatenate((agent_view, wrist_view), axis=1)
        image = torch.as_tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        image = image * (2.0 / 255.0) - 1.0

        quat = np.asarray(obs["robot0_eef_quat"])
        w = np.clip(float(quat[3]), -1.0, 1.0)
        axis_angle = np.zeros(3) if abs(w) == 1.0 else quat[:3] * (2.0 * np.arccos(w) / np.sqrt(1.0 - w * w))
        state = np.concatenate((obs["robot0_eef_pos"], axis_angle, obs["robot0_gripper_qpos"]))
        batch = {"state": {self.state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state = self.processor.normalizer.forward(self.processor.action_state_transform(batch))
        context, context_mask = self.encode_instruction(instruction)
        return image, state["state"][self.state_key], context, context_mask

    def encode_instruction(self, instruction):
        if instruction not in self.prompt_cache:
            self.prompt_cache[instruction] = self.model.encode_prompt(self.prompt_template.format(task=instruction))
        return self.prompt_cache[instruction]

    def predict(self, obs, instruction, *, seed, belief=None):
        """Return a seeded native action chunk with optional ADM conditioning."""
        torch = self.torch
        image, proprio, context, context_mask = self.conditioning(obs, instruction)
        with torch.no_grad():
            options = self.inference_options.copy()
            if belief is not None:
                belief = torch.as_tensor(belief, dtype=torch.float32)
                if self.adm is None or belief.shape != (5,) or not torch.isfinite(belief).all():
                    raise ValueError("Online belief requires a loaded ADM and five finite belief values")
                options["action_ffn_deltas"] = self.adm(belief.unsqueeze(0))
            result = self.model.infer_action(
                prompt=None,
                input_image=image,
                action_horizon=self.action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=self.num_inference_steps,
                sigma_shift=self.sigma_shift,
                seed=int(seed),
                rand_device="cpu",
                **options,
            )
        action = self.action_normalizer.backward(result["action"].to(device="cpu", dtype=torch.float32)).numpy()
        if action.shape != (self.action_horizon, 7) or not np.isfinite(action).all():
            raise ValueError(f"Fast-WAM returned an invalid LIBERO action chunk of shape {action.shape}")
        # Release training gripper labels use 0 for close, 1 for open.
        action[:, -1] = -(2.0 * action[:, -1] - 1.0)
        if self.binarize_gripper:
            action[:, -1] = np.sign(action[:, -1])
        return action


class OpenWAMPolicy:
    """Generate a complete seeded OpenWAM-α chunk directly through its engine."""

    action_horizon = 32
    replan_steps = 10
    wait_steps = 30

    def __init__(self, root, checkpoint, device="cuda"):
        self.root = Path(root).expanduser().resolve(strict=True)
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        if self.checkpoint.is_dir():
            self.checkpoint = (self.checkpoint / "checkpoint_step_10690.safetensors").resolve(strict=True)
        sys.path[:0] = [str(self.root / "third_party"), str(self.root)]
        import openwam
        from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
        from benchmarks.utils import libero_obs_to_eef10, resize_for_lshape_slot
        from omegaconf import OmegaConf
        from openwam.deploy.obs_preprocess import ObsPreprocessor
        from openwam.deploy.server import build_server_from_config

        if not Path(openwam.__file__).resolve().is_relative_to(self.root):
            raise ImportError("The requested OpenWAM checkout must be loaded in a fresh policy process")
        config = OmegaConf.load(self.root / "configs" / "deploy.yaml")
        config.optimization.compile.enabled = False
        server = build_server_from_config(
            config, str(self.checkpoint.parent), device=str(device), ckpt_name=self.checkpoint.name,
        )
        self.engine = server.engine
        if self.engine.architecture.repr_contract.get("representation") != "eef":
            raise ValueError("OpenWAM must use the official LIBERO end-effector checkpoint")
        frames = int(server.cfg.inference.num_frames)
        if frames - 1 != self.action_horizon:
            raise ValueError(f"Expected 32 OpenWAM actions, but the checkpoint uses {frames} state frames")
        self.preprocessor = ObsPreprocessor.from_cfg(server.cfg, self.engine)
        self.resize_camera = resize_for_lshape_slot
        self.get_proprio = libero_obs_to_eef10
        self.convert_action = native_eef10_to_libero7d

    def predict(self, obs, instruction, *, seed):
        from PIL import Image

        inputs = self.preprocessor.preprocess({
            "images": {
                slot: Image.fromarray(self.resize_camera(obs[key][::-1, ::-1], slot))
                for slot, key in (
                    ("head_camera", "agentview_image"),
                    ("left_wrist_camera", "robot0_eye_in_hand_image"),
                )
            },
            "prompt": instruction,
            "state": self.get_proprio(obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]),
        })
        # The direct engine accepts a request seed and has no buffered action executor.
        actions = self.engine.generate({
            "first_frame_image": [inputs["image"]], "prompt": inputs["prompt"],
            "proprio": inputs["state"], "seed": int(seed),
        })["actions"]
        if hasattr(actions, "detach"):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.action_horizon, 10) or not np.isfinite(actions).all():
            raise ValueError(f"OpenWAM returned an invalid LIBERO EEF10 chunk of shape {actions.shape}")
        for dim in self.engine.architecture.binary_command_dims:
            actions[:, dim] = np.where(actions[:, dim] > 0.5, 1.0, -1.0)
        return np.stack([self.convert_action(action) for action in actions])
