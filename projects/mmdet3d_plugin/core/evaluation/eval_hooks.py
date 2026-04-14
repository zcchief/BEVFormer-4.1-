# Note: considering eval hook API differences across versions, this custom hook
# keeps BEVFormer multi-gpu evaluation behavior while adapting to MMEngine APIs.

import bisect
import os.path as osp

import torch.distributed as dist
from mmengine.hooks import DistEvalHook
from mmengine.utils import is_list_of
from torch.nn.modules.batchnorm import _BatchNorm


def _calc_dynamic_intervals(start_interval, dynamic_interval_list):
    assert is_list_of(dynamic_interval_list, tuple)

    dynamic_milestones = [0]
    dynamic_milestones.extend(
        [dynamic_interval[0] for dynamic_interval in dynamic_interval_list])
    dynamic_intervals = [start_interval]
    dynamic_intervals.extend(
        [dynamic_interval[1] for dynamic_interval in dynamic_interval_list])
    return dynamic_milestones, dynamic_intervals


class CustomDistEvalHook(DistEvalHook):

    def __init__(self, *args, dynamic_intervals=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_dynamic_intervals = dynamic_intervals is not None
        if self.use_dynamic_intervals:
            self.dynamic_milestones, self.dynamic_intervals = _calc_dynamic_intervals(
                self.interval, dynamic_intervals)

    def _decide_interval(self, runner):
        if self.use_dynamic_intervals:
            progress = runner.epoch if self.by_epoch else runner.iter
            step = bisect.bisect(self.dynamic_milestones, (progress + 1))
            # Dynamically modify the evaluation interval
            self.interval = self.dynamic_intervals[step - 1]

    def before_train_epoch(self, runner):
        self._decide_interval(runner)
        super().before_train_epoch(runner)

    def before_train_iter(self, runner, batch_idx: int = 0, data_batch=None):
        self._decide_interval(runner)
        super().before_train_iter(runner, batch_idx, data_batch)

    def _do_evaluate(self, runner):
        """Perform evaluation and save ckpt."""
        if self.broadcast_bn_buffer:
            model = runner.model
            for _, module in model.named_modules():
                if isinstance(module, _BatchNorm) and module.track_running_stats:
                    dist.broadcast(module.running_var, 0)
                    dist.broadcast(module.running_mean, 0)

        if not self._should_evaluate(runner):
            return

        tmpdir = self.tmpdir
        if tmpdir is None:
            tmpdir = osp.join(runner.work_dir, '.eval_hook')

        # solve circular import
        from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test

        results = custom_multi_gpu_test(
            runner.model,
            self.dataloader,
            tmpdir=tmpdir,
            gpu_collect=self.gpu_collect)

        if runner.rank == 0:
            print('\n')
            if hasattr(runner, 'log_buffer'):
                runner.log_buffer.output['eval_iter_num'] = len(self.dataloader)

            key_score = self.evaluate(runner, results)
            if self.save_best:
                self._save_ckpt(runner, key_score)
