"""No normalization: the Cosmos server normalizes proprio and unnormalizes actions with its own dataset stats."""

from typing import Any

import torch

from lerobot.processor import (
    PolicyAction,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    PolicyProcessorPipeline,
    make_policy_processor_pipelines,
)

from .configuration_cosmos_remote import CosmosRemoteConfig


def make_cosmos_remote_pre_post_processors(
    config: CosmosRemoteConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    return make_policy_processor_pipelines(
        input_steps=[AddBatchDimensionProcessorStep()], output_steps=[DeviceProcessorStep(device="cpu")]
    )
