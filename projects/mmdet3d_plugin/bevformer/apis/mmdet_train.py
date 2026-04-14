# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import copy

import torch
from mmengine.dist import get_dist_info
from mmengine.model import MMDataParallel, MMDistributedDataParallel
from mmengine.registry import HOOKS, build_from_cfg
from mmengine.runner import Runner

from mmdet.utils import get_root_logger
from projects.mmdet3d_plugin.core.evaluation.eval_hooks import CustomDistEvalHook
from projects.mmdet3d_plugin.datasets import custom_build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader


def _convert_lr_config_to_param_scheduler(lr_config, max_epochs):
    """Best-effort conversion from legacy lr_config to MMEngine scheduler."""
    if not lr_config:
        return None

    schedulers = []
    warmup = lr_config.get('warmup', None)
    if warmup == 'linear':
        schedulers.append(
            dict(
                type='LinearLR',
                start_factor=lr_config.get('warmup_ratio', 0.1),
                begin=0,
                end=lr_config.get('warmup_iters', 0),
                by_epoch=False))

    policy = lr_config.get('policy', None)
    if policy == 'CosineAnnealing':
        schedulers.append(
            dict(
                type='CosineAnnealingLR',
                T_max=max_epochs,
                eta_min=lr_config.get('min_lr', 0),
                begin=0,
                end=max_epochs,
                by_epoch=True))

    return schedulers if schedulers else None


def _to_runner_cfg(cfg, train_dataloader, val_dataloader=None, validate=False):
    """Convert legacy cfg fragments to MMEngine Runner style config."""
    runner_cfg = cfg.copy()

    # legacy -> modern loop cfg
    if 'train_cfg' not in runner_cfg:
        max_epochs = runner_cfg.get('total_epochs', runner_cfg.get('runner', {}).get('max_epochs', 1))
        runner_cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

    if validate and 'val_cfg' not in runner_cfg:
        runner_cfg.val_cfg = dict(type='ValLoop')

    if 'test_cfg' not in runner_cfg:
        runner_cfg.test_cfg = dict(type='TestLoop')

    # optimizer migration: legacy optimizer -> optim_wrapper
    if 'optim_wrapper' not in runner_cfg:
        if 'optimizer' not in runner_cfg:
            raise KeyError('Either cfg.optim_wrapper or cfg.optimizer must be provided for MMEngine runner.')
        runner_cfg.optim_wrapper = dict(type='OptimWrapper', optimizer=runner_cfg.optimizer)

    if 'param_scheduler' not in runner_cfg and 'lr_config' in runner_cfg:
        max_epochs = runner_cfg.train_cfg.get('max_epochs', runner_cfg.get('total_epochs', 1))
        schedulers = _convert_lr_config_to_param_scheduler(runner_cfg.lr_config, max_epochs)
        if schedulers is not None:
            runner_cfg.param_scheduler = schedulers

    # keep custom build_dataloader path to preserve BEVFormer sampler/collate behavior
    runner_cfg.train_dataloader = train_dataloader

    # val dataloader/evaluator
    if validate and val_dataloader is not None:
        runner_cfg.val_dataloader = val_dataloader

    # Explicitly pass checkpoint behavior via runner cfg
    if 'load_from' in cfg:
        runner_cfg.load_from = cfg.load_from
    if 'resume_from' in cfg:
        runner_cfg.resume = bool(cfg.resume_from)

    return runner_cfg


def custom_train_detector(model,
                          dataset,
                          cfg,
                          distributed=False,
                          validate=False,
                          timestamp=None,
                          eval_model=None,
                          meta=None):
    """MMEngine-runner based custom training entry for BEVFormer plugin."""
    logger = get_root_logger(cfg.log_level)

    datasets = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    train_dataset = datasets[0]
    if not hasattr(cfg, 'gpu_ids') or cfg.gpu_ids is None:
        if distributed:
            _, world_size = get_dist_info()
            cfg.gpu_ids = range(world_size)
        else:
            cfg.gpu_ids = range(max(torch.cuda.device_count(), 1))

    if 'imgs_per_gpu' in cfg.data:
        logger.warning('"imgs_per_gpu" is deprecated. Please use "samples_per_gpu".')
        cfg.data.samples_per_gpu = cfg.data.get('samples_per_gpu', cfg.data.imgs_per_gpu)

    train_dataloader = build_dataloader(
        train_dataset,
        cfg.data.samples_per_gpu,
        cfg.data.workers_per_gpu,
        len(cfg.gpu_ids),
        dist=distributed,
        seed=cfg.seed,
        shuffler_sampler=cfg.data.shuffler_sampler,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler)

    val_dataloader = None
    eval_cfg = None
    if validate:
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        val_dataset = custom_build_dataset(cfg.data.val, dict(test_mode=True))
        val_dataloader = build_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False,
            shuffler_sampler=cfg.data.shuffler_sampler,
            nonshuffler_sampler=cfg.data.nonshuffler_sampler)
        eval_cfg = cfg.get('evaluation', {}).copy()
        eval_cfg['by_epoch'] = cfg.get('runner', {}).get('type', 'EpochBasedRunner') != 'IterBasedRunner'

    if eval_model is None and cfg.get('runner', {}).get('type', None) == 'EpochBasedRunner_video':
        # Keep BEVFormer temporal training flow: a frozen eval branch is used
        # to extract prev_bev from previous frames.
        eval_model = copy.deepcopy(model)

    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
        if eval_model is not None:
            eval_model = MMDistributedDataParallel(
                eval_model.cuda(),
                device_ids=[torch.cuda.current_device()],
                broadcast_buffers=False,
                find_unused_parameters=find_unused_parameters)
    else:
        model = MMDataParallel(model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)
        if eval_model is not None:
            eval_model = MMDataParallel(eval_model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    runner_cfg = _to_runner_cfg(cfg, train_dataloader, val_dataloader, validate)
    runner_cfg.model = model
    runner_cfg.work_dir = cfg.work_dir
    runner_cfg.logger = logger

    if meta is not None:
        runner_cfg.setdefault('experiment_name', meta.get('exp_name', None))

    runner = Runner.from_cfg(runner_cfg)

    # keep backward compatibility for custom temporal runner hooks
    runner.eval_model = eval_model

    if timestamp is not None:
        runner.timestamp = timestamp

    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in custom_hooks:
            assert isinstance(hook_cfg, dict), f'Each custom_hook should be a dict, got {type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            hook = build_from_cfg(hook_cfg, HOOKS)
            runner.register_hook(hook, priority=priority)

    if validate and val_dataloader is not None and eval_cfg is not None:
        eval_hook = CustomDistEvalHook(val_dataloader, **eval_cfg)
        runner.register_hook(eval_hook)

    runner.train()
