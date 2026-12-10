"""
`cosmos_remote`: a weight-less lerobot policy that forwards LIBERO observations to the Cosmos Policy LIBERO server
(cosmos-policy/cosmos_policy/experiments/robot/libero/libero_policy_server.py, cosmos_policy_libero env) and
executes the returned action chunks. Lets the official nvidia/Cosmos-Policy-LIBERO-Predict2-2B checkpoint run through
lerobot-eval on LIBERO / LIBERO-PRO / LIBERO-Plus with exactly the env, overlays and outputs of the other models
(Interleaved-WAM paper, 2026-12-03).

Usage: lerobot-eval --policy.type=cosmos_remote --policy.server_url=http://127.0.0.1:8790 \
           --env.type=libero --env.observation_height=256 --env.observation_width=256 ...
(256x256 = the resolution of the official Cosmos LIBERO eval; run_libero_pro.sh MODEL=cosmos sets all of it).
"""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig


@PreTrainedConfig.register_subclass("cosmos_remote")
@dataclass
class CosmosRemoteConfig(PreTrainedConfig):
    server_url: str = "http://127.0.0.1:8790"
    chunk_size: int = 16  # Cosmos LIBERO chunk
    n_action_steps: int = 16  # official eval executes the whole chunk (num_open_loop_steps 16)
    primary_image_key: str = "observation.images.image"  # agentview
    wrist_image_key: str = "observation.images.image2"  # robot0_eye_in_hand
    request_timeout_s: float = 600.0  # first query of a new instruction may load T5-11B
    push_to_hub: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(f"n_action_steps {self.n_action_steps} must be in [1, chunk_size {self.chunk_size}]")

    def get_optimizer_preset(self):
        raise NotImplementedError("cosmos_remote is inference-only")

    def get_scheduler_preset(self):
        return None

    def validate_features(self) -> None:
        missing = [k for k in (self.primary_image_key, self.wrist_image_key) if k not in self.input_features]
        if self.input_features and missing:
            raise ValueError(f"cosmos_remote needs camera features {missing}; got {list(self.input_features)}")

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None
