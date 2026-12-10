"""
Client side of `cosmos_remote` (see configuration_cosmos_remote.py).

Observation mapping = cosmos-policy run_libero_eval.prepare_observation (official eval):
  * images: lerobot's LiberoProcessorStep rotates the raw render by 180 deg (flip H and W); Cosmos was trained on
    np.flipud(raw) (flip H only) -> flip W back. Sent as uint8 HWC at the env resolution (256 in our runs).
  * proprio (9,) = [gripper_qpos(2), eef_pos(3), eef_quat_xyzw(4)]. lerobot only keeps observation.state =
    [eef_pos(3), axis_angle(3), gripper_qpos(2)]; the quaternion is recovered exactly from robosuite's
    quat2axisangle (angle = 2 acos(w) in [0, 2 pi], axis = xyz / sin(angle / 2)).
Actions come back unnormalized in the LIBERO env convention (run_libero_eval sends them to env.step unchanged).
"""

import io
import urllib.parse
from collections import deque

import numpy as np
import requests
import torch
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

from .configuration_cosmos_remote import CosmosRemoteConfig


def axisangle2quat(aa: np.ndarray) -> np.ndarray:
    """Inverse of robosuite.utils.transform_utils.quat2axisangle (returns xyzw)."""
    angle = float(np.linalg.norm(aa))
    if angle < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = aa / angle
    return np.concatenate([axis * np.sin(angle / 2.0), [np.cos(angle / 2.0)]])


def _to_uint8_hwc_cosmos(img: Tensor) -> np.ndarray:
    """(3,H,W) float [0,1], rotated 180 deg by LiberoProcessorStep -> (H,W,3) uint8 = np.flipud(raw render)."""
    img = torch.flip(img, dims=[-1])  # undo the W flip: only the vertical flip of the official eval remains
    return (img.permute(1, 2, 0).float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()


class CosmosRemotePolicy(PreTrainedPolicy):
    config_class = CosmosRemoteConfig
    name = "cosmos_remote"

    def __init__(self, config: CosmosRemoteConfig, **kwargs):
        super().__init__(config)
        self.config = config
        self._dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # device/dtype probes
        self._session = requests.Session()
        self.reset()

    def get_optim_params(self):
        return []

    def reset(self):
        self._queue = deque(maxlen=self.config.n_action_steps)

    def forward(self, batch):
        raise NotImplementedError("cosmos_remote is inference-only")

    def _query(self, primary: np.ndarray, wrist: np.ndarray, proprio: np.ndarray, task: str) -> np.ndarray:
        buf = io.BytesIO()
        np.savez(buf, primary_image=primary, wrist_image=wrist, proprio=proprio.astype(np.float64))
        r = self._session.post(
            self.config.server_url.rstrip("/") + "/act",
            data=buf.getvalue(),
            headers={"X-Task": urllib.parse.quote(task), "Content-Type": "application/octet-stream"},
            timeout=self.config.request_timeout_s,
        )
        r.raise_for_status()
        return np.asarray(r.json()["actions"], dtype=np.float32)  # (chunk, 7)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        state = batch[OBS_STATE].detach().double().cpu().numpy()  # (B, 8)
        tasks = batch.get("task")
        if isinstance(tasks, str):
            tasks = [tasks]
        chunks = []
        for b in range(state.shape[0]):
            s = state[b]
            proprio = np.concatenate([s[6:8], s[0:3], axisangle2quat(s[3:6])])
            primary = _to_uint8_hwc_cosmos(batch[self.config.primary_image_key][b])
            wrist = _to_uint8_hwc_cosmos(batch[self.config.wrist_image_key][b])
            chunks.append(self._query(primary, wrist, proprio, str(tasks[b])))
        return torch.from_numpy(np.stack(chunks))  # (B, chunk, 7)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        if len(self._queue) == 0:
            chunk = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._queue.extend(chunk.transpose(0, 1))  # n_action_steps x (B, 7)
        return self._queue.popleft()
