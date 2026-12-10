"""Interleaved image-text prompts for pi0 (Interleaved-WAM paper; Interleave-VLA style).

The task sentence is replaced by an interleaved template in which each referent (object, target) is an image crop:
    "pick up the black bowl ... and place it on the plate"  ->  "pick up the <image> ... and place it on the <image>"
Each "<image>" placeholder is expanded to `num_image_tokens` (256) PaliGemma "<image>" tokens before tokenization
(`Pi0InterleaveExpandProcessor`), and inside `PI0Pytorch.embed_prefix` the language embeddings at those positions are
overwritten with the SigLIP embeddings of the crops (`insert_interleave_embeddings`), in reading order. The prefix is
then [camera images | interleaved text], fully bidirectional as in pi0.

Crops come from the crop bank rendered by interleaved-wam/interleave_libero/render_crops.py:
    <crops_dir>/<suite>/task<id>/init<kk>_slot<s>_*.png   (kk = LIBERO init state 0..49, 224x224 RGB, upright)
  * training: init kk = sha1(f"{seed}/{suite}/{episode_index}") % 50, fixed per episode -- the crop shows the referent
    in ANOTHER scene than the demo (same rule as the TFDS builder libero_interleave);
  * evaluation: init kk = (init_state_id + offset) % 50 (offset 25), never the scene being executed.

Configuration (environment variables, read by the training dataset wrapper and by lerobot_eval):
    LEROBOT_INTERLEAVE_SPECS   comma-separated task-spec json files (build_task_specs.py output)
    LEROBOT_INTERLEAVE_CROPS   crop bank directory
    LEROBOT_INTERLEAVE_SEED    crop choice seed for training (default 0)
    LEROBOT_INTERLEAVE_OFFSET  init offset for evaluation (default 25)
The policy side is switched on by PI0Config.interleave=True.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.processor import ComplementaryDataProcessorStep, ProcessorStepRegistry

INTERLEAVE_IMAGES = "observation.interleave_images"  # (B, K, 3, H, W) float in [0, 1]
INTERLEAVE_MASK = "observation.interleave_mask"  # (B, K) bool, True = real crop
PLACEHOLDER = "<image>"  # PaliGemma image token (id 257152)
N_INIT = 50
CROP_RES = 224


def _norm(s: str) -> str:
    return " ".join(s.lower().replace(".", " ").split())


@dataclass
class _Spec:
    suite: str
    task_id: int
    text: str  # template with PLACEHOLDER per referent
    slots: list[int]


class InterleaveBank:
    """Task specs + crop bank. Lookup by (suite, task_id) or by the (unique) instruction text."""

    def __init__(self, specs_files: str, crops_dir: str, max_images: int = 4):
        self.crops_dir = Path(crops_dir)
        self.max_images = max_images
        self.by_key: dict[tuple[str, int], _Spec] = {}
        by_instr: dict[str, list[_Spec]] = {}
        for f in [p for p in specs_files.split(",") if p]:
            for s in json.loads(Path(f).read_text()):
                template = s["interleaved_template"]
                slots = [int(m) for m in re.findall(r"<image_(\d+)>", template)]
                spec = _Spec(s["suite"], int(s["task_id"]), re.sub(r"<image_\d+>", PLACEHOLDER, template), slots)
                if len(slots) > max_images:
                    raise ValueError(f"{s['suite']}:{s['task_id']} has {len(slots)} referents > {max_images}")
                self.by_key[(spec.suite, spec.task_id)] = spec
                by_instr.setdefault(_norm(s["instruction"]), []).append(spec)
        # an instruction shared by several specs (LIBERO-PRO swap/object reuse the training ones) maps to the base-suite
        # spec if exactly one exists, otherwise it is ambiguous and excluded
        base = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        self.by_instr = {}
        for k, v in by_instr.items():
            cand = v if len(v) == 1 else [x for x in v if x.suite in base]
            if len(cand) == 1:
                self.by_instr[k] = cand[0]

    @classmethod
    def from_env(cls, max_images: int = 4) -> InterleaveBank | None:
        specs = os.environ.get("LEROBOT_INTERLEAVE_SPECS", "")
        if not specs:
            return None
        crops = os.environ.get("LEROBOT_INTERLEAVE_CROPS")
        if not crops:
            raise ValueError("LEROBOT_INTERLEAVE_SPECS is set but LEROBOT_INTERLEAVE_CROPS is not")
        return cls(specs, crops, max_images)

    def spec_for_instruction(self, instruction: str) -> _Spec:
        spec = self.by_instr.get(_norm(instruction))
        if spec is None:
            raise KeyError(f"no (unique) interleaved spec for instruction {instruction!r}")
        return spec

    @lru_cache(maxsize=8192)  # noqa: B019 - one bank per process, bounded cache of decoded crops
    def _crop(self, suite: str, task_id: int, init: int, slot: int) -> np.ndarray:
        tdir = self.crops_dir / suite / f"task{task_id}"
        hits = sorted(tdir.glob(f"init{init:02d}_slot{slot}_*.png"))
        for d in range(1, N_INIT):  # referent fully occluded in that scene (no crop saved): next init state that has one
            if hits:
                break
            hits = sorted(tdir.glob(f"init{(init + d) % N_INIT:02d}_slot{slot}_*.png"))
        if not hits:
            raise FileNotFoundError(f"missing crop {self.crops_dir}/{suite}/task{task_id}/init{init:02d}_slot{slot}_*.png")
        img = Image.open(hits[0]).convert("RGB")
        if img.size != (CROP_RES, CROP_RES):
            img = img.resize((CROP_RES, CROP_RES), Image.BICUBIC)
        return np.array(img, dtype=np.uint8)  # writable copy (torch.from_numpy)

    def build(self, spec: _Spec, init: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        """-> (template text, crops (K_max, 3, H, W) float [0,1], mask (K_max,) bool)."""
        crops = torch.zeros(self.max_images, 3, CROP_RES, CROP_RES, dtype=torch.float32)
        mask = torch.zeros(self.max_images, dtype=torch.bool)
        for k, slot in enumerate(spec.slots):
            arr = self._crop(spec.suite, spec.task_id, init % N_INIT, slot)
            crops[k] = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            mask[k] = True
        return spec.text, crops, mask


def train_init_for_episode(suite: str, episode_index: int, seed: int) -> int:
    return int(hashlib.sha1(f"{seed}/{suite}/{episode_index}".encode()).hexdigest(), 16) % N_INIT


class InterleaveDatasetWrapper(torch.utils.data.Dataset):
    """Wraps a LeRobotDataset: replaces item["task"] by the interleaved template and adds the crops.
    Every other attribute (meta, num_frames, episodes, ...) is delegated to the wrapped dataset."""

    def __init__(self, dataset, bank: InterleaveBank, seed: int = 0):
        self._dataset = dataset
        self._bank = bank
        self._seed = seed
        tasks = dataset.meta.tasks
        names = list(tasks.index) if hasattr(tasks, "index") else list(tasks)
        for name in names:  # fail early if a task has no spec
            bank.spec_for_instruction(name)

    def __len__(self):
        return len(self._dataset)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def __getitem__(self, idx):
        item = self._dataset[idx]
        spec = self._bank.spec_for_instruction(item["task"])
        ep = int(item["episode_index"])
        text, crops, mask = self._bank.build(spec, train_init_for_episode(spec.suite, ep, self._seed))
        item["task"] = text
        item[INTERLEAVE_IMAGES] = crops
        item[INTERLEAVE_MASK] = mask
        return item


def eval_interleave_inputs(bank: InterleaveBank, suites: list[str], task_ids: list[int], init_ids: list[int],
                           offset: int, instructions: list[str] | None = None) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Batched prompts + crops for the sub-envs of a vector env (init_ids = init state used by each sub-env).

    Lookup: (suite, task_id) first (base + LIBERO-PRO spec files, crops rendered in that suite's own scenes); else the
    env's instruction (e.g. the graded-position suites libero_object_temp_*, whose tasks and instructions are those of
    libero_object: their prompt and crops come from libero_object).
    """
    texts, crops, masks = [], [], []
    instructions = instructions if instructions is not None else [None] * len(suites)
    for suite, tid, init, instr in zip(suites, task_ids, init_ids, instructions, strict=True):
        spec = bank.by_key.get((suite, int(tid)))
        if spec is None and instr is not None:
            spec = bank.by_instr.get(_norm(instr))
        if spec is None:
            raise KeyError(f"no interleaved spec for {suite}:{tid} (instruction {instr!r})")
        t, c, m = bank.build(spec, int(init) + offset)
        texts.append(t)
        crops.append(c)
        masks.append(m)
    return texts, torch.stack(crops), torch.stack(masks)


@ProcessorStepRegistry.register(name="pi0_interleave_expand_processor")
@dataclass
class Pi0InterleaveExpandProcessor(ComplementaryDataProcessorStep):
    """Expands each "<image>" placeholder of the task text into `num_image_tokens` "<image>" tokens (one per SigLIP
    patch embedding of the crop), so the tokenized prompt has exactly the slots that embed_prefix fills."""

    num_image_tokens: int = 256

    def _expand(self, t: str) -> str:
        return t.replace(PLACEHOLDER, PLACEHOLDER * self.num_image_tokens)

    def complementary_data(self, complementary_data):
        task = complementary_data.get("task") if complementary_data else None
        if task is None:
            return complementary_data
        new = dict(complementary_data)
        new["task"] = self._expand(task) if isinstance(task, str) else [self._expand(t) for t in task]
        return new

    def get_config(self):
        return {"num_image_tokens": self.num_image_tokens}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def insert_interleave_embeddings(lang_emb: torch.Tensor, lang_tokens: torch.Tensor, crop_embs: torch.Tensor,
                                 crop_mask: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """lang_emb (B, L, D); crop_embs (n_valid, N, D) = embeddings of crops[crop_mask] in row-major (b, k) order;
    crop_mask (B, K). Writes them at the positions where lang_tokens == image_token_id, in (b, position) order."""
    slots = lang_tokens == image_token_id
    per_sample = slots.sum(1)
    expected = crop_mask.sum(1) * crop_embs.shape[1]
    if not torch.equal(per_sample, expected.to(per_sample.dtype)):
        raise ValueError(
            f"interleave: image-token slots per sample {per_sample.tolist()} != crops x {crop_embs.shape[1]} "
            f"{expected.tolist()} (prompt truncated? raise tokenizer_max_length)"
        )
    out = lang_emb.clone()
    out[slots] = crop_embs.reshape(-1, crop_embs.shape[-1]).to(out.dtype)
    return out


def ensure_interleave_preprocessor(preprocessor, config) -> bool:
    """Make a pi0 preprocessor interleave-ready: Pi0InterleaveExpandProcessor right before the tokenizer, tokenizer
    max_length = config.tokenizer_max_length and padding="longest". Needed because lerobot-train loads the
    preprocessor saved with `pretrained_path` (e.g. lerobot/pi0_base: no expand step, max_length 48) instead of building
    it from the config. Idempotent; returns True if the pipeline was changed."""
    if not getattr(config, "interleave", False):
        return False
    from lerobot.processor import TokenizerProcessorStep

    steps = preprocessor.steps
    tok_idx = next((i for i, s in enumerate(steps) if isinstance(s, TokenizerProcessorStep)), None)
    if tok_idx is None:
        raise ValueError("interleave=True but the preprocessor has no TokenizerProcessorStep")
    changed = False
    if not any(isinstance(s, Pi0InterleaveExpandProcessor) for s in steps[:tok_idx]):
        steps.insert(tok_idx, Pi0InterleaveExpandProcessor(num_image_tokens=config.interleave_num_image_tokens))
        tok_idx += 1
        changed = True
    tok = steps[tok_idx]
    if tok.max_length != config.tokenizer_max_length or tok.padding != "longest":
        tok.max_length, tok.padding = config.tokenizer_max_length, "longest"
        changed = True
    return changed
