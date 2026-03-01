# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------

from collections import deque

import torch
from torchvision.transforms.functional import rotate


class BEVTemporalQueue:
    """Maintain a FIFO queue of BEV features and align them to current ego pose.

    This helper is designed for the BEVFormer pipeline: store the latest BEV
    features, rotate the previous 3 time steps to the current coordinate
    frame using NuScenes ego-pose (yaw) from ``img_metas``, and evict the
    oldest element when the queue is full.
    """

    def __init__(self, max_length=3, rotate_center=None, rotate_prev_bev=True):
        self.max_length = max_length
        self.rotate_center = rotate_center
        self.rotate_prev_bev = rotate_prev_bev
        self.queue = deque()

    def reset(self):
        """Clear the queue."""
        self.queue.clear()

    def _extract_yaw(self, img_metas, device, dtype):
        yaw = [meta['can_bus'][-1] for meta in img_metas]
        return torch.as_tensor(yaw, device=device, dtype=dtype)

    def _normalize_bev(self, bev, bev_h, bev_w):
        if bev.shape[1] == bev_h * bev_w:
            return bev.permute(1, 0, 2)
        return bev

    def get_aligned_queue(self, img_metas, bev_h, bev_w):
        """Rotate queued BEV features into the current coordinate frame.

        Args:
            img_metas (list[dict]): Metadata for the current time step.
            bev_h (int): BEV height.
            bev_w (int): BEV width.

        Returns:
            list[Tensor]: Aligned BEV features in FIFO order.
        """
        if not self.queue:
            return []

        device = self.queue[0][0].device
        dtype = self.queue[0][0].dtype
        current_yaw = self._extract_yaw(img_metas, device, dtype)

        aligned = []
        for bev, past_yaw in self.queue:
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
            aligned.append(bev)
        return aligned

    def update(self, bev, img_metas):
        """Insert the latest BEV feature and drop the oldest if needed.

        Args:
            bev (Tensor): Current BEV feature.
            img_metas (list[dict]): Metadata for the current time step.
        """
        yaw = self._extract_yaw(img_metas, bev.device, bev.dtype)
        self.queue.append((bev.detach(), yaw.detach()))
        while len(self.queue) > self.max_length:
            self.queue.popleft()

