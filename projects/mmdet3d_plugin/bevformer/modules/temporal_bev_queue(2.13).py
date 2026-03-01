# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------

from collections import deque

import numpy as np
import torch
from pyquaternion import Quaternion
from torch import nn
from torchvision.transforms.functional import rotate


class BEVTemporalQueue(nn.Module):
    """Maintain a FIFO queue of BEV features and align them to current ego pose.

    This helper is designed for the BEVFormer pipeline: store the latest BEV
    features, rotate the previous 3 time steps to the current coordinate
    frame using NuScenes ego-pose (yaw) from ``img_metas``, and evict the
    oldest element when the queue is full.
    """

    def __init__(self,
                 max_length=3,
                 rotate_center=None,
                 rotate_prev_bev=True,
                 embed_dims=None,
                 bev_h=None,
                 bev_w=None,
                 use_hybrid_pos_encoding=False,
                 temporal_mlp_hidden=128,
                 pose_mlp_hidden=128,
                 grid_mlp_hidden=128):
        super().__init__()
        self.max_length = max_length
        self.rotate_center = rotate_center
        self.rotate_prev_bev = rotate_prev_bev
        self.embed_dims = embed_dims
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.use_hybrid_pos_encoding = use_hybrid_pos_encoding
        if self.use_hybrid_pos_encoding:
            if self.embed_dims is None or self.bev_h is None or self.bev_w is None:
                raise ValueError('Hybrid positional encoding requires embed_dims, bev_h, and bev_w.')
            self.temporal_mlp = self._build_mlp(1, temporal_mlp_hidden, self.embed_dims)
            self.pose_mlp = self._build_mlp(16, pose_mlp_hidden, self.embed_dims)
        self.queue = deque()

    def reset(self):
        """Clear the queue."""
        self.queue.clear()

    def _extract_yaw(self, img_metas, device, dtype):
        yaw = [meta['can_bus'][-1] for meta in img_metas]
        return torch.as_tensor(yaw, device=device, dtype=dtype)

    def _extract_timestamps(self, img_metas, device, dtype):
        timestamps = [meta.get('timestamp', 0.0) for meta in img_metas]
        return torch.as_tensor(timestamps, device=device, dtype=dtype)

    def _extract_ego_pose(self, img_metas, device, dtype):
        poses = []
        for meta in img_metas:
            translation = np.array(meta.get('ego2global_translation', [0.0, 0.0, 0.0]), dtype=np.float32)
            rotation = meta.get('ego2global_rotation', [1.0, 0.0, 0.0, 0.0])
            rotation_matrix = Quaternion(rotation).rotation_matrix
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = rotation_matrix
            pose[:3, 3] = translation
            poses.append(pose)
        poses = torch.as_tensor(np.stack(poses, axis=0), device=device, dtype=dtype)
        return poses

    def _build_mlp(self, in_dim, hidden_dim, out_dim):
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def _normalize_bev(self, bev, bev_h, bev_w):
        if bev.shape[1] == bev_h * bev_w:
            return bev.permute(1, 0, 2)
        return bev

    def get_aligned_queue(self, img_metas, bev_h, bev_w, return_hybrid_pos=False):
        """Rotate queued BEV features into the current coordinate frame.

        Args:
            img_metas (list[dict]): Metadata for the current time step.
            bev_h (int): BEV height.
            bev_w (int): BEV width.

        Returns:
            list[Tensor] | tuple[list[Tensor], list[Tensor]]: Aligned BEV
            features in FIFO order. If ``return_hybrid_pos`` is True, also
            returns the hybrid positional encodings for each BEV.
        """
        if not self.queue:
            return ([], []) if return_hybrid_pos else []

        device = self.queue[0][0].device
        dtype = self.queue[0][0].dtype
        current_yaw = self._extract_yaw(img_metas, device, dtype)
        current_timestamp = self._extract_timestamps(img_metas, device, dtype)
        current_pose = self._extract_ego_pose(img_metas, device, dtype)

        aligned = []
        hybrid_positions = []
        for bev, past_yaw, past_timestamp, past_pose in self.queue:
            bev = self._normalize_bev(bev, bev_h, bev_w)
            if self.rotate_prev_bev:
                bs = bev.shape[1]
                for i in range(bs):
                    rotation_angle = (current_yaw[i] - past_yaw[i]).item()
                    tmp_prev_bev = bev[:, i].reshape(
                        bev_h, bev_w, -1).permute(2, 0, 1)
                    tmp_prev_bev = rotate(
                        tmp_prev_bev, rotation_angle, center=self.rotate_center)
                    tmp_prev_bev = tmp_prev_bev.permute(1, 2, 0).reshape(
                        bev_h * bev_w, 1, -1)
                    bev[:, i] = tmp_prev_bev[:, 0]
            if self.use_hybrid_pos_encoding:
                temporal_delta = (current_timestamp - past_timestamp).unsqueeze(-1)
                temporal_pos = self.temporal_mlp(temporal_delta).unsqueeze(0)
                relative_pose = torch.linalg.inv(current_pose) @ past_pose
                pose_flat = relative_pose.reshape(relative_pose.shape[0], -1)
                pose_pos = self.pose_mlp(pose_flat).unsqueeze(0)
                hybrid_pos = temporal_pos + pose_pos
                if return_hybrid_pos:
                    hybrid_positions.append(hybrid_pos)
            elif return_hybrid_pos:
                raise RuntimeError('Hybrid positional encoding is disabled on this queue.')
            aligned.append(bev)
        return (aligned, hybrid_positions) if return_hybrid_pos else aligned

    def update(self, bev, img_metas):
        """Insert the latest BEV feature and drop the oldest if needed.

        Args:
            bev (Tensor): Current BEV feature.
            img_metas (list[dict]): Metadata for the current time step.
        """
        yaw = self._extract_yaw(img_metas, bev.device, bev.dtype)
        timestamp = self._extract_timestamps(img_metas, bev.device, bev.dtype)
        ego_pose = self._extract_ego_pose(img_metas, bev.device, bev.dtype)
        self.queue.append((bev.detach(), yaw.detach(), timestamp.detach(), ego_pose.detach()))
        while len(self.queue) > self.max_length:
            self.queue.popleft()