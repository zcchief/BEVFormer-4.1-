# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

import torch
from mmengine.registry import RUNNERS
from mmengine.runner import EpochBasedRunner


@RUNNERS.register_module()
class EpochBasedRunner_video(EpochBasedRunner):
    
    ''' 
    # basic logic
    
    input_sequence = [a, b, c] # given a sequence of samples
    
    prev_bev = None
    for each in input_sequcene[:-1]
        prev_bev = eval_model(each, prev_bev)) # inference only.
    
    model(input_sequcene[-1], prev_bev) # train the last sample.
    '''
    
    def __init__(self,
                 model,
                 eval_model=None,
                 batch_processor=None,
                 optimizer=None,
                 work_dir=None,
                 logger=None,
                 meta=None,
                 keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'],
                 max_iters=None,
                 max_epochs=None):
        super().__init__(model,
                 batch_processor,
                 optimizer,
                 work_dir,
                 logger,
                 meta,
                 max_iters,
                 max_epochs)
        keys.append('img_metas')
        self.keys = keys
        self.eval_model = eval_model
        self.eval_model.eval()
    
    def run_iter(self, data_batch, train_mode, **kwargs):
        def _unwrap(item):
            if hasattr(item, 'data'):
                data = item.data
                return data[0] if isinstance(data, list) else data
            if isinstance(item, list) and len(item) == 1:
                return item[0]
            return item

        if self.batch_processor is not None:
            assert False
            # outputs = self.batch_processor(
            #     self.model, data_batch, train_mode=train_mode, **kwargs)
        elif train_mode:
            queue_metas = None
            if 'img' in data_batch and 'img_metas' in data_batch:
                imgs = _unwrap(data_batch['img'])
                img_metas = _unwrap(data_batch['img_metas'])
            else:
                inputs = data_batch.get('inputs', {})
                imgs = _unwrap(inputs['img'] if isinstance(inputs, dict) else inputs)
                data_samples = data_batch.get('data_samples', None)
                if isinstance(data_samples, list):
                    img_metas = [ds.metainfo if hasattr(ds, 'metainfo') else ds for ds in data_samples]
                    if len(data_samples) == 1 and hasattr(data_samples[0], 'metainfo'):
                        queue_metas = data_samples[0].metainfo.get('queue_metas', None)
                elif data_samples is not None and hasattr(data_samples, 'metainfo'):
                    img_metas = data_samples.metainfo
                    queue_metas = data_samples.metainfo.get('queue_metas', None)
                else:
                    img_metas = data_samples
            if queue_metas is not None:
                num_samples = len(queue_metas)
            elif isinstance(img_metas, dict):
                num_samples = len(img_metas)
            else:
                num_samples = imgs.size(1)
            data_list = []
            prev_bev = None
            for i in range(num_samples):
                data = {}
                for key in self.keys:
                    if key not in ['img_metas', 'img', 'points']:
                        if key in data_batch:
                            data[key] = data_batch[key]
                    else:
                        if key == 'img':
                            if imgs.ndim >= 5 and imgs.size(0) == num_samples:
                                data['img'] = imgs[i]
                            else:
                                data['img'] = imgs[:, i]
                        elif key == 'img_metas':
                            if queue_metas is not None:
                                data['img_metas'] = [queue_metas[i]]
                            elif isinstance(img_metas, dict):
                                data['img_metas'] = [img_metas[i]]
                            else:
                                data['img_metas'] = [each[i] for each in img_metas]
                        else:
                            assert False
                data_list.append(data)
            with torch.no_grad():
                for i in range(num_samples-1):
                    if data_list[i]['img_metas'][0]['prev_bev_exists']:
                        data_list[i]['prev_bev'] = prev_bev
                    prev_bev = self.eval_model.val_step(data_list[i], self.optimizer, **kwargs)
            if data_list[-1]['img_metas'][0]['prev_bev_exists']:
                data_list[-1]['prev_bev'] = prev_bev
            outputs = self.model.train_step(data_list[-1], self.optimizer, **kwargs)
        else:
            assert False
            # outputs = self.model.val_step(data_batch, self.optimizer, **kwargs)

        if not isinstance(outputs, dict):
            raise TypeError('"batch_processor()" or "model.train_step()"'
                            'and "model.val_step()" must return a dict')
        if 'log_vars' in outputs:
            self.log_buffer.update(outputs['log_vars'], outputs['num_samples'])
        self.outputs = outputs
