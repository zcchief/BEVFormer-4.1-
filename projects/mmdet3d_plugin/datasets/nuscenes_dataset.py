import copy
import random
from os import path as osp
from typing import List, Optional, Union

import numpy as np
import torch
from mmengine.fileio import load
from mmdet.registry import DATASETS
from mmdet3d.datasets import NuScenesDataset
from nuscenes.eval.common.utils import Quaternion, quaternion_yaw

from .nuscnes_eval import NuScenesEval_custom


@DATASETS.register_module()
class CustomNuScenesDataset(NuScenesDataset):
    """NuScenes Dataset (MMEngine-compatible).

    This dataset supports temporal queue loading and custom evaluation.
    """

    def __init__(self,
                 queue_length: int = 4,
                 bev_size: tuple = (200, 200),
                 overlap_test: bool = False,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.queue_length = queue_length
        self.bev_size = bev_size
        self.overlap_test = overlap_test

    def parse_data_info(self, info: dict) -> dict:
        """Parse raw info and enrich temporal/camera metadata."""
        input_dict = super().parse_data_info(info)

        input_dict['ego2global_translation'] = info['ego2global_translation']
        input_dict['ego2global_rotation'] = info['ego2global_rotation']
        input_dict['prev_idx'] = info.get('prev', None)
        input_dict['next_idx'] = info.get('next', None)
        input_dict['scene_token'] = info['scene_token']
        input_dict['can_bus'] = info.get('can_bus', None)
        input_dict['frame_idx'] = info.get('frame_idx', None)
        input_dict['timestamp'] = info['timestamp'] / 1e6

        if self.modality.get('use_camera', False):
            cam_intrinsics = []
            lidar2cam_rts = []

            for _, cam_info in info['cams'].items():
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t

                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic

                cam_intrinsics.append(viewpad)
                lidar2cam_rts.append(lidar2cam_rt.T)

            input_dict['cam_intrinsic'] = cam_intrinsics
            input_dict['lidar2cam'] = lidar2cam_rts

        if input_dict.get('can_bus') is not None:
            rotation = Quaternion(input_dict['ego2global_rotation'])
            translation = input_dict['ego2global_translation']
            can_bus = input_dict['can_bus']
            can_bus[:3] = translation
            can_bus[3:7] = rotation
            patch_angle = quaternion_yaw(rotation) / np.pi * 180
            if patch_angle < 0:
                patch_angle += 360
            can_bus[-2] = patch_angle / 180 * np.pi
            can_bus[-1] = patch_angle

        return input_dict

    def prepare_data(self, idx: int) -> Union[dict, None]:
        """Prepare data for training or testing."""
        if self.test_mode:
            return super().prepare_data(idx)

        queue = []
        index_list = list(range(idx - self.queue_length, idx))
        random.shuffle(index_list)
        index_list = sorted(index_list[1:])
        index_list.append(idx)

        prev_scene_token = None
        prev_pos = None
        prev_angle = None

        for i in index_list:
            i = max(0, i)
            data_info = self.get_data_info(i)
            if data_info is None:
                return None

            data = self.pipeline(data_info)
            if data is None:
                return None

            if self.filter_empty_gt:
                data_sample = data.get('data_samples', None)
                gt_instances_3d = getattr(data_sample, 'gt_instances_3d', None)
                labels_3d = getattr(gt_instances_3d, 'labels_3d', None)
                if labels_3d is not None and not (labels_3d != -1).any():
                    return None

            data_sample = data['data_samples']
            img_meta = data_sample.metainfo if hasattr(data_sample, 'metainfo') else data_sample
            scene_token = img_meta.get('scene_token', None)

            if scene_token != prev_scene_token:
                img_meta['prev_bev_exists'] = False
                prev_scene_token = scene_token
                prev_pos = copy.deepcopy(img_meta['can_bus'][:3])
                prev_angle = copy.deepcopy(img_meta['can_bus'][-1])
                img_meta['can_bus'][:3] = 0
                img_meta['can_bus'][-1] = 0
            else:
                img_meta['prev_bev_exists'] = True
                tmp_pos = copy.deepcopy(img_meta['can_bus'][:3])
                tmp_angle = copy.deepcopy(img_meta['can_bus'][-1])
                img_meta['can_bus'][:3] -= prev_pos
                img_meta['can_bus'][-1] -= prev_angle
                prev_pos = copy.deepcopy(tmp_pos)
                prev_angle = copy.deepcopy(tmp_angle)

            queue.append(data)

        return self._fuse_queue_data(queue)

    def _fuse_queue_data(self, queue: List[dict]) -> Optional[dict]:
        """Fuse queued frames into one temporal training sample."""
        if not queue:
            return None

        imgs_list = []
        for data in queue:
            inputs = data['inputs']
            imgs_list.append(inputs['img'] if isinstance(inputs, dict) else inputs)

        fused_data = queue[-1].copy()
        if isinstance(fused_data['inputs'], dict):
            fused_data['inputs'] = fused_data['inputs'].copy()
            fused_data['inputs']['img'] = torch.stack(imgs_list)
        else:
            fused_data['inputs'] = torch.stack(imgs_list)

        queue_metas = []
        for i, data in enumerate(queue):
            data_sample = data['data_samples']
            meta = copy.deepcopy(data_sample.metainfo if hasattr(data_sample, 'metainfo') else data_sample)
            meta['queue_idx'] = i
            queue_metas.append(meta)

        fused_data['data_samples'].set_metainfo({'queue_metas': queue_metas})
        return fused_data

    def __getitem__(self, idx: int) -> dict:
        """Get one sample; retry when filtered out in training mode."""
        if self.test_mode:
            return self.prepare_data(idx)

        while True:
            data = self.prepare_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def _evaluate_single(self,
                         result_path: str,
                         logger: Optional[object] = None,
                         metric: str = 'bbox',
                         result_name: str = 'pts_bbox') -> dict:
        """Evaluation for a single model in nuScenes protocol."""
        from nuscenes import NuScenes

        self.nusc = NuScenes(version=self.version, dataroot=self.data_root,
                             verbose=True)

        output_dir = osp.join(*osp.split(result_path)[:-1])

        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
        }

        self.nusc_eval = NuScenesEval_custom(
            self.nusc,
            config=self.eval_detection_configs,
            result_path=result_path,
            eval_set=eval_set_map[self.version],
            output_dir=output_dir,
            verbose=True,
            overlap_test=self.overlap_test,
            data_infos=self.data_infos)
        self.nusc_eval.main(plot_examples=0, render_curves=False)

        metrics = load(osp.join(output_dir, 'metrics_summary.json'))
        detail = dict()
        metric_prefix = f'{result_name}_NuScenes'
        for name in self.CLASSES:
            for k, v in metrics['label_aps'][name].items():
                detail[f'{metric_prefix}/{name}_AP_dist_{k}'] = float(f'{v:.4f}')
            for k, v in metrics['label_tp_errors'][name].items():
                detail[f'{metric_prefix}/{name}_{k}'] = float(f'{v:.4f}')
            for k, v in metrics['tp_errors'].items():
                detail[f'{metric_prefix}/{self.ErrNameMapping[k]}'] = float(f'{v:.4f}')
        detail[f'{metric_prefix}/NDS'] = metrics['nd_score']
        detail[f'{metric_prefix}/mAP'] = metrics['mean_ap']
        return detail
