# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE

logger = logging.getLogger(__name__)


@PreTrainedConfig.register_subclass("vla_jepa")
@dataclass
class VLAJEPAConfig(PreTrainedConfig):
    n_obs_steps: int = 1
    chunk_size: int = 7
    n_action_steps: int = 7

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    qwen_model_name: str = "Qwen/Qwen3-VL-2B-Instruct"
    jepa_encoder_name: str = "facebook/vjepa2-vitl-fpc64-256"
    freeze_qwen: bool = False
    enable_world_model: bool = True
    # Enables cross-embodiment transfer: when fine-tuning a pretrained model on a robot with a
    # different action or state dimensionality, the input/output projection layers must be
    # re-initialised from scratch while the rest of the network keeps its pretrained weights.
    # List the key prefixes that are allowed to have shape mismatches; anything else raises an error.
    # e.g. ["model.action_model.action_encoder", "model.action_model.state_encoder"]
    reinit_modules: list[str] | None = None

    tokenizer_padding_side: str = "left"
    prompt_template: str = "Your task is {instruction}. Infer the temporal dynamics from frames {actions} and produce the corresponding policy actions {e_actions}."
    special_action_token: str = "<|action_{}|>"
    embodied_action_token: str = "<|embodied_action|>"

    action_dim: int = 7
    state_dim: int = 8

    # Relative actions: converts absolute actions to relative (action -= state) during
    # preprocessing, and reverses it at postprocessing. Requires `state_dim` (OBS_STATE).
    use_relative_actions: bool = False
    # Joint names to keep absolute (not converted to relative). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy (used to build the exclude mask).
    action_feature_names: list[str] | None = None

    num_action_tokens_per_timestep: int = 8
    num_embodied_action_tokens_per_instruction: int = 32
    num_inference_timesteps: int = 4

    action_hidden_size: int = 1024
    action_model_type: str = "DiT-B"
    action_num_layers: int = 16
    action_num_heads: int | None = None
    action_attention_head_dim: int | None = None
    action_dropout: float = 0.2
    action_num_timestep_buckets: int = 1000
    action_noise_beta_alpha: float = 1.5
    action_noise_beta_beta: float = 1.0
    action_noise_s: float = 0.999
    # Size of the action head's learned position-embedding table. Kept at 1024 to match the
    # published checkpoints; only raise it if `chunk_size` approaches that.
    action_max_seq_len: int = 1024
    # Unused. Retained because the published checkpoints serialize it and draccus rejects
    # config.json keys that the dataclass no longer declares.
    num_target_vision_tokens: int = 32

    # total video frames loaded per sample
    num_video_frames: int = 8
    predictor_depth: int = 12
    predictor_num_heads: int = 8
    predictor_mlp_ratio: float = 4.0
    predictor_dropout: float = 0.0
    world_model_loss_weight: float = 0.1
    # Temporal tubelet size of the JEPA encoder (e.g. 2 for vjepa2-vitl-fpc64-256). When the
    # world model is enabled the encoder's own `config.tubelet_size` is authoritative and this
    # is only used for the `num_video_frames` sanity check below.
    jepa_tubelet_size: int = 2
    # Camera views the world-model predictor is built for (extra views trimmed, missing ones padded
    # with the first). Baked into checkpoint shapes. `None` falls back to `jepa_tubelet_size`, which
    # is what the published checkpoints encode.
    world_model_num_views: int | None = None
    repeated_diffusion_steps: int = 8  # independent noise draws per batch item (CogACT-style)
    # If True, encode the world-model context causally instead of slicing it from the leaky shared pass (#4153).
    causal_world_model_context: bool = False

    # ---- Demo-video conditioning (replaces / complements the language instruction l in Eq. 2 and 6) ----
    # "language": original VLA-JEPA. "demo": the demonstration video replaces the instruction in the
    # prompt. "both": demo + instruction, with the instruction dropped with prob `language_dropout`.
    conditioning: str = "language"
    # "vjepa": demo -> frozen V-JEPA2 encoder -> DemoResampler -> <|demo|> token embeddings (option A).
    # "qwen_video": demo frames fed to Qwen3-VL as a native video input (option C, baseline).
    demo_encoder: str = "vjepa"
    # Folder with one sub-folder per task (<task_folder>/*.mp4), e.g. human_rgb_pick_place/video.
    demo_root: str | None = None
    # JSON {instruction: task_folder}; the instruction string of each sample selects which task's demo
    # to use (task_index is not usable: datasets with removed tasks renumber it).
    demo_task_map_path: str | None = None
    demo_num_frames: int = 16
    demo_image_size: int | None = None  # None -> 256 for vjepa, 224 for qwen_video
    # The last `demo_num_eval_per_task` videos of each task folder are reserved for evaluation.
    demo_num_eval_per_task: int = 8
    demo_cache_videos: bool = True
    demo_token: str = "<|demo|>"
    demo_num_tokens: int = 64
    demo_resampler_depth: int = 2
    demo_resampler_num_heads: int = 16
    demo_prompt_template: str = "The demonstration {demo} shows your task.{instruction} Infer the temporal dynamics from frames {actions} and produce the corresponding policy actions {e_actions}."
    demo_instruction_template: str = " In words, your task is {instruction}."
    language_dropout: float = 0.0
    # Demo-text contrastive loss (option A only): InfoNCE between the projected mean of the demo tokens
    # and frozen text anchors (base Qwen hidden states of each training task's instruction); the
    # negatives are the instructions of all the other training tasks. 0 disables it.
    demo_contrastive_weight: float = 0.0
    demo_contrastive_temperature: float = 0.07  # initial value, learned
    # Text anchor = concat of [mean hidden state over the instruction at `demo_anchor_mean_layer`,
    # last-token hidden state at `demo_anchor_last_layer`], each centred over the tasks and L2-normalised.
    # Mean pooling mostly encodes the object (colour), the last token mostly the target (bin); raw
    # anchors of these near-identical instructions have cosine >= 0.998 and would not discriminate.
    demo_anchor_mean_layer: int = 20
    demo_anchor_last_layer: int = 28
    # Filled at training time from the dataset's tasks (saved with the checkpoint for reference).
    demo_contrastive_task_names: list[str] | None = None
    # Optional factorization of the demo task id (folder task_XX) for the similarity metrics, most
    # significant factor first, e.g. {"color": 4, "bin": 4} -> color = id // 4, bin = id % 4.
    demo_task_factors: dict[str, int] | None = None

    # ---- "cosmos" demo encoder (PROVOLA end-to-end variant) ----
    # Frozen Cosmos-Reason2 hidden states of the demo caption tokens, pre-extracted by
    # analysis/cosmos_demo_features/extract_cosmos_features.py (one task_XX_trajNNN.npz per demo), are
    # mapped by CosmosDemoAdapter to `demo_num_tokens` <|demo|> embeddings that replace the instruction.
    demo_feature_dir: str | None = None
    demo_feature_key: str = "ans_24"  # caption-token states at Cosmos layer 24
    demo_feature_dim: int = 4096
    demo_feature_max_len: int = 32
    demo_adapter_dim: int = 1024
    # Distillation from a frozen language-conditioned VLA-JEPA (same images, ground-truth instruction):
    # normalised MSE between the student's and the teacher's <|embodied_action|> hidden states, i.e. the
    # demo tokens must make the policy condition the action head as the instruction would. The teacher
    # is loaded lazily, at the first training step, and is never saved with the checkpoint.
    demo_distill_weight: float = 0.0
    demo_distill_teacher_path: str | None = None
    # Stage 1: train only the demo adapter (everything else frozen). Stage 2: False (joint training).
    demo_train_adapter_only: bool = False

    resize_images_to: tuple[int, int] | None = None
    # Gripper post-processing from the starVLA LIBERO eval loop. Off by default: only correct for
    # LIBERO's action convention, and pins the gripper to a constant when its physical range is not
    # roughly [0, 1]. See the docs for why.
    binarize_gripper_action: bool = False
    pre_snap_gripper_action: bool = False
    clip_normalized_actions: bool = True
    # Index of the gripper in the action vector. Prefer leaving this at its default and
    # setting `gripper_joint_names`, which resolves the index from dataset metadata.
    gripper_dim: int = 6
    gripper_threshold: float = 0.5
    # Action-dimension names identifying the gripper. When these match `action_feature_names`,
    # the resolved index wins over `gripper_dim`.
    gripper_joint_names: list[str] = field(default_factory=lambda: ["gripper"])
    dtype: torch.dtype | None = torch.bfloat16

    # Deprecated and ignored: superseded by `dtype`. Declared only so configs written before the
    # rename still parse — draccus rejects config.json keys the dataclass no longer declares.
    torch_dtype: str | None = None

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    def __post_init__(self) -> None:
        if self.torch_dtype is not None:
            warnings.warn(
                "`torch_dtype` is deprecated; use `--policy.dtype` instead.",
                FutureWarning,
                stacklevel=3,
            )
            self.torch_dtype = None

        super().__post_init__()
        if self.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError(
                f"Unsupported dtype={self.dtype!r}. Expected torch.float32, torch.float16 or torch.bfloat16."
            )
        if self.freeze_qwen and self.enable_world_model:
            # freezing qwen backbone makes world model training irrelevant since no grad flows
            self.enable_world_model = False
        if self.freeze_qwen:
            logger.warning(
                "freeze_qwen=True: action-head conditioning is read from %s positions at the last "
                "decoder layer. These learned readouts stay fixed from the source checkpoint and "
                "cannot adapt to a new embodiment while the Qwen backbone is frozen, so conditioning "
                "quality may degrade under domain shift.",
                self.embodied_action_token,
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError("`n_action_steps` must be <= `chunk_size`.")
        if self.num_video_frames < 2 * self.jepa_tubelet_size:
            raise ValueError(
                f"`video_horizon` ({self.num_video_frames}) must be >= 2 * `jepa_tubelet_size` "
                f"({self.jepa_tubelet_size}) to have at least one context and one GT temporal position."
            )
        if self.conditioning not in ("language", "demo", "both"):
            raise ValueError(f"`conditioning` must be 'language', 'demo' or 'both', got {self.conditioning!r}.")
        if self.demo_encoder not in ("vjepa", "qwen_video", "cosmos"):
            raise ValueError(f"`demo_encoder` must be 'vjepa', 'qwen_video' or 'cosmos', got {self.demo_encoder!r}.")
        if self.use_demo and self.demo_encoder == "cosmos" and self.demo_feature_dir is None:
            raise ValueError("demo_encoder='cosmos' needs `demo_feature_dir`.")
        if self.demo_distill_weight > 0 and self.demo_distill_teacher_path is None:
            raise ValueError("`demo_distill_weight` > 0 needs `demo_distill_teacher_path`.")
        if self.demo_image_size is None:
            self.demo_image_size = 256 if self.demo_encoder == "vjepa" else 224

    @property
    def use_demo(self) -> bool:
        return self.conditioning in ("demo", "both")

    @property
    def num_world_model_views(self) -> int:
        """Camera views the world model predictor is built for (see `world_model_num_views`)."""
        return self.world_model_num_views or self.jepa_tubelet_size

    @property
    def resolved_gripper_dim(self) -> int:
        """Gripper index, resolved from `action_feature_names` when possible.

        Falls back to the raw `gripper_dim` when dataset metadata is unavailable (for example
        when a saved processor pipeline is rebuilt without a dataset attached).
        """
        if not self.action_feature_names or not self.gripper_joint_names:
            return self.gripper_dim
        wanted = [name.lower() for name in self.gripper_joint_names if name]
        for index, name in enumerate(self.action_feature_names):
            lowered = str(name).lower()
            if any(token == lowered or token in lowered for token in wanted):
                return index
        return self.gripper_dim

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("VLAJEPA requires at least one visual input feature.")
        if self.action_feature is None:
            raise ValueError("VLAJEPA requires an action output feature.")
        self.action_dim = self.action_feature.shape[0]
        if self.robot_state_feature is not None:
            self.state_dim = self.robot_state_feature.shape[0]
        # The gripper steps silently no-op when the index is out of range, which reads as
        # "binarization ran" while nothing happened. Fail loudly at construction instead.
        if self.pre_snap_gripper_action or self.binarize_gripper_action:
            gripper_dim = self.resolved_gripper_dim
            if gripper_dim >= self.action_dim:
                raise ValueError(
                    f"`gripper_dim` ({gripper_dim}) is out of range for a {self.action_dim}-dim "
                    f"action. Set `gripper_dim`/`gripper_joint_names` to the real gripper index, "
                    f"or disable `pre_snap_gripper_action`/`binarize_gripper_action`."
                )

    def set_dataset_feature_metadata(self, dataset_features: dict[str, Any]) -> None:
        """Derive action/state dims and dimension names from the dataset actually being used.

        `input_features` keeps the *pretrained* feature keys (rename_map needs them), so
        `validate_features` would otherwise read stale dims off a pretrained config. Called by
        `make_policy` before the model and processor pipeline are built. Also writes
        `observation.state` into `input_features` so it gets normalized.
        """
        if OBS_STATE in dataset_features:
            if self.input_features is None:
                raise ValueError("`input_features` must be resolved before `set_dataset_feature_metadata()`.")
            shape = tuple(dataset_features[OBS_STATE]["shape"])
            self.state_dim = shape[0]
            self.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=shape)
        if ACTION in dataset_features:
            self.action_dim = dataset_features[ACTION]["shape"][0]
            names = dataset_features[ACTION].get("names")
            if names:
                self.action_feature_names = list(names)

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list[int]:
        # Only the world model consumes frames past index 0, so without it asking for the full
        # window would decode `num_video_frames` frames per camera per sample and drop them.
        if not self.enable_world_model:
            return [0]
        # Matches the original repo's `range(video_horizon)` when the chunk fits in the video window.
        # For longer chunks, stride the frames across the chunk rather than clustering them at the
        # start, so the world model sees dynamics over the whole horizon.
        if self.num_video_frames >= self.chunk_size:
            return list(range(self.num_video_frames))
        stride = (self.chunk_size - 1) // (self.num_video_frames - 1)
        return [i * stride for i in range(self.num_video_frames)]

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
