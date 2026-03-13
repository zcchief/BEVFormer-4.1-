from collections import deque
from einops import rearrange
import numpy as np
import torch
from pyquaternion import Quaternion
from torch import nn
from torchvision.transforms.functional import rotate
from mmcv.cnn.bricks.drop import build_dropout
from mamba_ssm import Mamba
from torch import Tensor
from typing import Optional
from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
from functools import partial
#from .ssm2d import Block2D,Mamba2D,SplitHead2D
Block2D = Mamba2D = SplitHead2D = nn.Identity
from einops import rearrange
from mmengine.logging import MMLogger
from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
from mmcv.cnn.bricks.transformer import FFN, PatchEmbed
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import trunc_normal_
from mmcv.cnn import build_norm_layer
from mmengine.utils import to_2tuple
from typing import Tuple


class Temporal_bev_queue(nn.Module):
    """Maintain a FIFO queue of BEV features and align them to current ego pose.

    This helper is designed for the BEVFormer pipeline: store the latest BEV
    features, rotate the previous 3 time steps to the current coordinate
    frame using NuScenes ego-pose (yaw) from ``img_metas``, and evict the
    oldest element when the queue is full.
    """

    def __init__(self,mixer_cls,
                 max_length=3,
                 rotate_center=None,
                 rotate_prev_bev=True,
                 embed_dims=None,
                 bev_h=None,
                 bev_w=None,
                 use_hybrid_pos_encoding=False,
                 temporal_mlp_hidden=128,
                 pose_mlp_hidden=128,
                 norm_cls=nn.LayerNorm, fused_add_norm=False,
                 residual_in_fp32=False,reverse=False,
                 transpose=False,split_head=False,
                drop_path_rate=0.0,drop_rate=0.0,use_mlp=False,):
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
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(embed_dims)
        self.norm = norm_cls(embed_dims)
        self.split_head = split_head
        self.reverse = reverse
        self.transpose = transpose
        self.drop_path = build_dropout(
            dict(type='DropPath', drop_prob=drop_path_rate)
        )
        self.dropout = build_dropout(
            dict(type='Dropout', drop_prob=drop_rate)
        )
        if use_mlp:
            self.ffn = SwiGLUFFNFused(
                    embed_dims=embed_dims,
                    feedforward_channels=int(embed_dims*4),
                    layer_scale_init_value=0.0)
            self.ln2 = build_norm_layer(dict(type='LN'), embed_dims)
        else:
            self.ffn = None
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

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

    def aligned_process(self, aligned, bev_h, bev_w, order='t h w', hybrid_positions=None,residual= None, inference_params=None):
        """Stack/reorder aligned BEV list into a 5D temporal tensor.

        Args:
            aligned (list[Tensor]): Each tensor has shape ``[bev_h * bev_w, bs, c]``.
            bev_h (int): BEV height.
            bev_w (int): BEV width.
            order (str): Temporal-spatial order for the last 3 dims. Supported:
                ``'t h w'`` -> ``[bs, c, t, h, w]``;
                ``'t w h'`` -> ``[bs, c, t, w, h]``;
                ``'w h t'`` -> ``[bs, c, w, h, t]``.
            hybrid_positions (list[Tensor] | None): Optional list where each
                item is ``[1, bs, c]``. When provided, it is added to merged
                channel features before spatial reshape.

        Returns:
            Tensor: Reordered tensor in the target ``order``.
        """
        tgt_order = f'bs c ({order}) '
        if len(aligned) == 0:
            raise ValueError('aligned must contain at least one tensor.')

        orders = ('t h w', 't w h', 'w h t')
        if order not in orders:
            raise ValueError(f'Unsupported order: {order}. Supported orders: {orders}.')

        merged = torch.stack([bev.permute(1, 2, 0).contiguous() for bev in aligned], dim=0)
        t, bs, c, hw = merged.shape
        if hybrid_positions is not None:
            if len(hybrid_positions) != t:
                raise ValueError(f'hybrid_positions length ({len(hybrid_positions)}) must match t ({t}).')
            hybrid_merged = torch.stack([pos.squeeze(0) for pos in hybrid_positions], dim=0)
            if hybrid_merged.shape != (t, bs, c):
                raise ValueError(
                    f'hybrid_positions stacked shape must be {(t, bs, c)}, but got {tuple(hybrid_merged.shape)}.')
            merged = merged + hybrid_merged.unsqueeze(-1)
        return merged

    def forward(self, bev, img_metas, bev_h=None, bev_w=None, order='t h w',
                return_stacked=True, update_queue=True):
        """Run temporal queue read-align-fuse as a single callable entry.

        Workflow:
            1) Read queued historical BEV and align them to current frame.
            2) Optionally stack/reorder aligned history to a 5D tensor.
            3) When hybrid positional encoding is enabled, add ``hybrid_pos``
               to the channel dimension on merged stacked features.
            4) Optionally update queue with current BEV for next time step.

        Args:
            bev (Tensor): Current BEV feature used as reference frame and to
                update queue. Expected shape ``[bev_h * bev_w, bs, c]`` or
                ``[bs, bev_h * bev_w, c]``.
            img_metas (list[dict]): Metadata of current frame.
            bev_h (int, optional): BEV height. Falls back to ``self.bev_h``.
            bev_w (int, optional): BEV width. Falls back to ``self.bev_w``.
            order (str): Output order used by ``stack_aligned``.
            return_stacked (bool): If True, return stacked 5D tensor when
                aligned history is not empty.
            update_queue (bool): If True, push current ``bev`` to queue.

        Returns:
            dict: {
                'aligned': list[Tensor],
                'stacked': Tensor | None,
                'hybrid_positions': list[Tensor] | None
            }
        """
        bev_h = self.bev_h if bev_h is None else bev_h
        bev_w = self.bev_w if bev_w is None else bev_w
        if bev_h is None or bev_w is None:
            raise ValueError('bev_h and bev_w must be provided either in args or constructor.')

        if self.use_hybrid_pos_encoding:
            aligned, hybrid_positions = self.get_aligned_queue(
                img_metas, bev_h, bev_w, return_hybrid_pos=True)
        else:
            aligned = self.get_aligned_queue(img_metas, bev_h, bev_w, return_hybrid_pos=False)
            hybrid_positions = None

        stacked = None
        if return_stacked and len(aligned) > 0:
            stacked = self.aligned_process(
                aligned, bev_h=bev_h, bev_w=bev_w, order=order, hybrid_positions=hybrid_positions)

        if update_queue:
            self.update(bev, img_metas)

        return {'aligned': aligned, 'stacked': stacked, 'hybrid_positions': hybrid_positions}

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


class Block(nn.Module):
    def __init__(self,dim, mixer_cls,bev_w,bev_h,norm_cls=nn.LayerNorm,fused_add_norm=False, residual_in_fp32=False,reverse=False,
        transpose=False,split_head=False,
        drop_path_rate=0.0,drop_rate=0.0,use_mlp=False,
    ):

        super().__init__()
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.split_head = split_head
        self.reverse = reverse
        self.transpose = transpose
        self.drop_path = build_dropout(
            dict(type='DropPath', drop_prob=drop_path_rate)
        )
        self.dropout = build_dropout(
            dict(type='Dropout', drop_prob=drop_rate)
        )
        if use_mlp:
            self.ffn = SwiGLUFFNFused(
                embed_dims=dim,
                feedforward_channels=int(dim * 4),
                layer_scale_init_value=0.0)
            self.ln2 = build_norm_layer(dict(type='LN'), dim)
        else:
            self.ffn = None
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(self, x,residual=None,order='t h w',inference_params=None):
        t, bs, c, hw = x.shape
        bev_h = self.bev_h
        bev_w = self.bev_w
        tgt_order = f'bs c ({order}) '
        if hw != bev_h * bev_w:
            raise ValueError(f'Expected bev_h*bev_w={bev_h * bev_w}, but got {hw}.')

        x = x.reshape(t, bs, c, bev_h, bev_w)
        base = x.permute(1, 2, 3, 4, 0).contiguous()  # [bs, c, h, w, t]
        base=rearrange(base,'bs c h w t -> bs c (h w t)')
        ssm_queue = rearrange(base, f'bs c (h w t)-> {tgt_order}', t=t, h=bev_h, w=bev_w)

        if self.reverse:
            hidden_states = ssm_queue.flip(2)
            if residual is not None:
                residual = residual.flip(2)

        fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
        hidden_states, residual = fused_add_norm_fn(
            hidden_states,
            self.norm.weight,
            self.norm.bias,
            residual=residual,
            prenorm=True,
            residual_in_fp32=self.residual_in_fp32,
            eps=self.norm.eps,
        )

        hidden_states = self.drop_path(self.mixer(hidden_states, inference_params=inference_params))
        if self.ffn is not None:
            hidden_states = self.ffn(self.ln2(hidden_states), identity=hidden_states)
        if self.reverse:
            hidden_states = hidden_states.flip(2)
            if residual is not None:
                residual = residual.flip(2)
        hidden_states = rearrange(hidden_states, f'bs,c,(h w t)->{tgt_order} ', t=t, h=bev_h, w=bev_w)
        # if self.transpose:
        #     hidden_states = rearrange(hidden_states,'n (w h) c -> n (h w) c',h=h,w=w)
        #     if residual is not None:
        #         residual = rearrange(residual,'n (w h) c -> n (h w) c',h=h,w=w)

        return hidden_states

def segm_init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)

def create_block(
            d_model,
            ssm_cfg=None,
            norm_epsilon=1e-5,
            rms_norm=False,
            residual_in_fp32=False,
            fused_add_norm=False,
            layer_idx=None,
            device=None,
            dtype=None,
            reverse=None,
            drop_rate=0.1,
            drop_path_rate=0.1,
            use_mlp=False,
            transpose=False,
    ):
        if ssm_cfg is None:
            ssm_cfg = {}
        factory_kwargs = {"device": device, "dtype": dtype}
        mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
        norm_cls = partial(
            nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
        )

        block = Block(
                d_model,
                mixer_cls,
                norm_cls=norm_cls,
                fused_add_norm=fused_add_norm,
                residual_in_fp32=residual_in_fp32,
                reverse=reverse,
                transpose=transpose,
                drop_rate=drop_rate,
                use_mlp=use_mlp,
                drop_path_rate=drop_path_rate,
            )
        block.layer_idx = layer_idx
        return block

class Mamba3DModel(BaseModule):
    """Vision Transformer.

    A PyTorch implement of : `An Image is Worth 16x16 Words: Transformers
    for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>`_

    Args:
        arch (str | dict): Vision Transformer architecture. If use string,
            choose from 'small', 'base', 'large', 'deit-tiny', 'deit-small'
            and 'deit-base'. If use dict, it should have below keys:

            - **embed_dims** (int): The dimensions of embedding.
            - **num_layers** (int): The number of transformer encoder layers.
            - **num_heads** (int): The number of heads in attention modules.
            - **feedforward_channels** (int): The hidden dimensions in
              feedforward modules.

            Defaults to 'base'.
        img_size (int | tuple): The expected input image shape. Because we
            support dynamic input shape, just set the argument to the most
            common input image shape. Defaults to 224.
        patch_size (int | tuple): The patch size in patch embedding.
            Defaults to 16.
        in_channels (int): The num of input channels. Defaults to 3.
        out_indices (Sequence | int): Output from which stages.
            Defaults to -1, means the last stage.
        drop_rate (float): Probability of an element to be zeroed.
            Defaults to 0.
        drop_path_rate (float): stochastic depth rate. Defaults to 0.
        qkv_bias (bool): Whether to add bias for qkv in attention modules.
            Defaults to True.
        norm_cfg (dict): Config dict for normalization layer.
            Defaults to ``dict(type='LN')``.
        final_norm (bool): Whether to add a additional layer to normalize
            final feature map. Defaults to True.
        out_type (str): The type of output features. Please choose from

            - ``"cls_token"``: The class token tensor with shape (B, C).
            - ``"featmap"``: The feature map tensor from the patch tokens
              with shape (B, C, H, W).
            - ``"avg_featmap"``: The global averaged feature map tensor
              with shape (B, C).
            - ``"raw"``: The raw feature tensor includes patch tokens and
              class tokens with shape (B, L, C).

            Defaults to ``"cls_token"``.
        with_cls_token (bool): Whether concatenating class token into image
            tokens as transformer input. Defaults to True.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters. Defaults to -1.
        interpolate_mode (str): Select the interpolate mode for position
            embeding vector resize. Defaults to "bicubic".
        layer_scale_init_value (float or torch.Tensor): Init value of layer
            scale. Defaults to 0.
        patch_cfg (dict): Configs of patch embeding. Defaults to an empty dict.
        layer_cfgs (Sequence | dict): Configs of each transformer layer in
            encoder. Defaults to an empty dict.
        init_cfg (dict, optional): Initialization config dict.
            Defaults to None.
    """
    arch_zoo = {
        **dict.fromkeys(
            ['small'], {
                'embed_dims': 384,
                'num_layers': 12,
                'num_heads': 6,
                'feedforward_channels': 384 * 4
            }),
    }
    num_extra_tokens = 1  # class token
    OUT_TYPES = {'raw', 'cls_token', 'featmap', 'avg_featmap'}

    def __init__(self,
                 arch='base',
                 out_indices=-1,
                 drop_rate=0.,
                 drop_path_rate=0.,
                 qkv_bias=True,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 norm_cfg_2=dict(type='LN', eps=1e-6),
                 final_norm=True,

                 frozen_stages=-1,

                 layer_scale_init_value=0.,

                 layer_cfgs=dict(),
                 pre_norm=False,
                 init_cfg=None,

                 inflate_len=True,

                 has_transpose=True,
                 fused_add_norm=True,
                 use_mlp=False,
                 split_head=False,
                 pretrained=None,

                 dt_scale=0.0,
                 dt_scale_tmp=0.0,

                 update_interval=None,
                 copy_weight=False,
                 factorization=None,
                
                 n_dim_pos=4,
                 d_state=16,
                 num_classes=400,

                 **kwargs):
        super(Mamba3DModel, self).__init__(init_cfg)
        self.pretrained = pretrained
        self.n_dim_pos = n_dim_pos
        self.factorization = factorization
        self.inflate_len = inflate_len
        self.update_interval = update_interval
        self.copy_weight = copy_weight
        if pretrained:
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        if isinstance(arch, str):
            arch = arch.lower()
            assert arch in set(self.arch_zoo), \
                f'Arch {arch} is not in default archs {set(self.arch_zoo)}'
            self.arch_settings = self.arch_zoo[arch]
        else:
            essential_keys = {
                'embed_dims', 'num_layers', 'num_heads', 'feedforward_channels'
            }
            assert isinstance(arch, dict) and essential_keys <= set(arch), \
                f'Custom arch needs a dict with keys {essential_keys}'
            self.arch_settings = arch

        self.embed_dims = self.arch_settings['embed_dims']
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dims),
            nn.Linear(self.embed_dims, num_classes) if num_classes > 0 else nn.Identity()
        )
        if self.inflate_len == 4:
            self.num_layers = self.arch_settings['num_layers'] * 4
        elif self.inflate_len:
            self.num_layers = self.arch_settings['num_layers'] * 3

        else:
            self.num_layers = self.arch_settings['num_layers'] * (2 if not use_mlp else 1)


        self.drop_after_pos = nn.Dropout(p=drop_rate)

        if isinstance(out_indices, int):
            out_indices = [out_indices]
        assert isinstance(out_indices, Sequence), \
            f'"out_indices" must by a sequence or int, ' \
            f'get {type(out_indices)} instead.'
        for i, index in enumerate(out_indices):
            if index < 0:
                out_indices[i] = self.num_layers + index
            assert 0 <= out_indices[i] <= self.num_layers, \
                f'Invalid out_indices {index}'
        self.out_indices = out_indices

        # stochastic depth decay rule
        dpr = np.linspace(0, drop_path_rate, self.num_layers)

        self.layers = ModuleList()
        if isinstance(layer_cfgs, dict):
            layer_cfgs = [layer_cfgs] * self.num_layers
        ssm_cfg = {"d_state": d_state}

        if dt_scale > 0:
            ssm_cfg['dt_scale'] = dt_scale
        if dt_scale_tmp > 0 and (i // 2) % 3 == 2:
            ssm_cfg['dt_scale'] = dt_scale
        for i in range(self.num_layers):
            _layer_cfg = dict(
                embed_dims=self.embed_dims,
                num_heads=self.arch_settings['num_heads'],
                feedforward_channels=self.
                arch_settings['feedforward_channels'],
                layer_scale_init_value=layer_scale_init_value,
                drop_rate=drop_rate,
                drop_path_rate=dpr[i],
                qkv_bias=qkv_bias,
                norm_cfg=norm_cfg)
            _layer_cfg.update(layer_cfgs[i])
            # self.layers.append(TransformerEncoderLayer(**_layer_cfg))
            self.layers.append(
                create_block(
                    d_model=self.embed_dims,
                    ssm_cfg=ssm_cfg,
                    fused_add_norm=fused_add_norm,
                    residual_in_fp32=True,
                    drop_rate=drop_rate,
                    drop_path_rate=dpr[i],
                    reverse=(not split_head) and (i % 2) > 0,
                    transpose=(not split_head) and has_transpose and (i % 4) >= 2,
                    use_mlp=use_mlp,
                    rms_norm=False,
                )
            )
        self.frozen_stages = frozen_stages
        if pre_norm:
            self.pre_norm = build_norm_layer(norm_cfg, self.embed_dims)
        else:
            self.pre_norm = nn.Identity()

        self.final_norm = final_norm
        if self.out_type == 'avg_featmap':
            self.ln1 = nn.Identity()
            self.ln2 = build_norm_layer(norm_cfg_2, self.embed_dims)
        elif final_norm:
            self.ln1 = build_norm_layer(norm_cfg, self.embed_dims)
        # if self.out_type == 'avg_featmap':
        #     self.ln2 = build_norm_layer(norm_cfg_2, self.embed_dims)

        # freeze stages only when self.frozen_stages > 0
        if self.frozen_stages > 0:
            self._freeze_stages()

    @property
    def norm1(self):
        return self.ln1

    @property
    def norm2(self):
        return self.ln2

    def init_weights(self):

        if not (isinstance(self.init_cfg, dict)
                and self.init_cfg['type'] == 'Pretrained'):
            for layer in self.head:
                segm_init_weights(layer)
        else:
            if self.pretrained:
                self.init_cfg = dict(
                    type='Pretrained', checkpoint=self.pretrained)
            super().init_weights()


    def _freeze_stages(self):
        # freeze position embedding
        self.drop_after_pos.eval()
        # freeze patch embedding
        self.patch_embed.eval()
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        # freeze pre-norm
        for param in self.pre_norm.parameters():
            param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = self.layers[i - 1]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False
        # freeze the last layer norm
        if self.frozen_stages == len(self.layers):
            if self.final_norm:
                self.ln1.eval()
                for param in self.ln1.parameters():
                    param.requires_grad = False

            if self.out_type == 'avg_featmap':
                self.ln2.eval()
                for param in self.ln2.parameters():
                    param.requires_grad = False

    def forward(self, x):


        x = self.drop_after_pos(x)

        x = self.pre_norm(x)
        outs = []
        residual = None
        orders = (
            't l h w',
            't l w h',
            'w h t l'
        )
        if self.is_1d:
            orders = (
                't l h w',
                't l h w',
                't l h w',
            )
        if self.force_2d:
            orders = (
                't l h w',
                't l w h',
                't l h w',
            )

        n_dim_pos = [self.n_dim_pos] * 3

        if self.update_interval:
            raw_x = x
            for i, blk in enumerate(self.layers):
                z = i // 2
                d = z % len(orders)
                x = x + blk(raw_x, order=orders[d], skip=False,)
                if (i + 1) % self.update_interval == 0 or i == len(self.layers) - 1:
                    raw_x = x
                # x = raw_x
                if i == len(self.layers) - 1:
                    x = (x + residual) if residual is not None else x
                if i == len(self.layers) - 1 and self.final_norm:
                    x = self.ln1(x)

        else:
            for i, blk in enumerate(self.layers):
                z = i // 2
                d = z % len(orders)

                x = blk(x, order=orders[d])

                # for i, layer in enumerate(self.layers):
                #     x,residual = layer(x,residual)

                if i == len(self.layers) - 1:
                    x = (x + residual) if residual is not None else x
                if i == len(self.layers) - 1 and self.final_norm:
                    x = self.ln1(x)


        x = x.mean((2, 3, 4))
        x = self.head(x)
        return x

    def count_parameters(self, model=None):
        if model is None:
            model = self
        table = PrettyTable(["Modules", "Parameters"])
        total_params = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            params = parameter.numel()
            table.add_row([name, params])
            total_params += params
        self.total_parms = total_params
        print(table)
        print(f"Total Trainable Params: {total_params}")
        return total_params

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "temporal_pos_embedding"}

    def get_num_layers(self):
        return len(self.layers)

    def inflate_weights(self, logger: MMLogger) -> None:
        """Inflate the swin2d parameters to swin3d.

        The differences between swin3d and swin2d mainly lie in an extra
        axis. To utilize the pretrained parameters in 2d model, the weight
        of swin2d models should be inflated to fit in the shapes of the
        3d counterpart.

        Args:
            logger (MMLogger): The logger used to print debugging information.
        """
        print("INFLATE WEIGHTS:")
        if not self.pretrained:
            return
        checkpoint = _load_checkpoint(self.pretrained, map_location='cpu')
        state_dict = checkpoint['state_dict']
        state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
        curr_state_dict = self.state_dict()
        if self.inflate_len:
            new_weights = {}
            for k, v in state_dict.items():
                if 'layer' in k:
                    i_layer = int(re.compile('layers.([0-9]+).').findall(k)[0])
                    # 0 1 2 3 x x 4 5 6 7 x x
                    n_blk = i_layer // 4
                    n_idx = i_layer % 4
                    new_idx = n_blk * 6 + n_idx
                    k1 = k.replace(f'layers.{i_layer}', f'layers.{new_idx}')
                    assert k1 not in new_weights
                    new_weights[k1] = v
                    if self.copy_weight:
                        if n_idx in [2, 3]:
                            k2 = k.replace(f'layers.{i_layer}', f'layers.{new_idx + 2}')
                            new_weights[k2] = v
                else:
                    new_weights[k] = v
            state_dict = new_weights
        for k in curr_state_dict:
            if k in state_dict:
                if (shape_1 := curr_state_dict[k].shape) != (shape_2 := state_dict[k].shape):
                    if 'patch_embed' in k:
                        state_dict[k] = state_dict[k].unsqueeze(-3).repeat(1, 1, shape_1[2], 1, 1) / shape_1[2]
                        assert state_dict[k].shape == shape_1
                    elif 'pos_embed' in k:
                        old_len = state_dict[k].shape[1]
                        state_dict[k] = state_dict[k].repeat(1, self.patch_resolution[0],
                                                             1)  # / self.patch_resolution[0]
                        idxes = torch.arange(self.patch_resolution[0]).view(1, -1, 1).repeat(1, 1, old_len).view(1, -1,
                                                                                                                 1).float()
                        if self.inlfate_policy == 'cosine':
                            state_dict[k] = state_dict[k] * torch.cos(idxes / self.patch_resolution[0] * np.pi)
                        elif self.inlfate_policy == 'single':
                            state_dict[k] = state_dict[k] * (idxes == (self.patch_resolution[0] // 2))
                        try:
                            assert state_dict[k].shape == shape_1, (state_dict[k].shape, shape_1)
                        except:
                            state_dict[k] = curr_state_dict[k]
                    else:
                        print(k, shape_1, shape_2)
            else:
                print(k)
                # re.compile('')
        # delete relative_position_index since we always re-init it

        # bicubic interpolate relative_position_bias_table if not match
        # relative_position_bias_table_keys = [
        #     k for k in state_dict.keys() if 'relative_position_bias_table' in k
        # ]
        # for k in relative_position_bias_table_keys:
        #     relative_position_bias_table_pretrained = state_dict[k]
        #     relative_position_bias_table_current = self.state_dict()[k]
        #     L1, nH1 = relative_position_bias_table_pretrained.size()
        #     L2, nH2 = relative_position_bias_table_current.size()
        #     L2 = (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        #     wd = self.window_size[0]
        #     if nH1 != nH2:
        #         logger.warning(f'Error in loading {k}, passing')
        #     else:
        #         if L1 != L2:
        #             S1 = int(L1**0.5)
        #             relative_position_bias_table_pretrained_resized = \
        #                 torch.nn.functional.interpolate(
        #                     relative_position_bias_table_pretrained.permute(
        #                         1, 0).view(1, nH1, S1, S1),
        #                     size=(2 * self.window_size[1] - 1,
        #                           2 * self.window_size[2] - 1),
        #                     mode='bicubic')
        #             relative_position_bias_table_pretrained = \
        #                 relative_position_bias_table_pretrained_resized. \
        #                 view(nH2, L2).permute(1, 0)
        #     state_dict[k] = relative_position_bias_table_pretrained.repeat(
        #         2 * wd - 1, 1)

        # In the original swin2d checkpoint, the last layer of the
        # backbone is the norm layer, and the original attribute
        # name is `norm`. We changed it to `norm3` which means it
        # is the last norm layer of stage 4.
        # if hasattr(self, 'norm3'):
        #     state_dict['norm3.weight'] = state_dict['norm.weight']
        #     state_dict['norm3.bias'] = state_dict['norm.bias']
        #     del state_dict['norm.weight']
        #     del state_dict['norm.bias']

        msg = self.load_state_dict(state_dict, strict=False)
        logger.info(msg)

    def _format_output(self, x, hw):
        if self.out_type == 'raw':
            return x
        if self.out_type == 'cls_token':
            return x[:, -1]
        if not self.is_2d:
            patch_token = x[:, self.num_extra_tokens:]
        else:
            patch_token = x
        if self.out_type == 'featmap':
            B = x.size(0)
            # (B, N, C) -> (B, H, W, C) -> (B, C, H, W)
            if self.is_2d:
                return patch_token
            else:
                return patch_token.reshape(B, *hw, -1).permute(0, 4, 1, 2, 3)
        if self.out_type == 'avg_featmap':
            if self.is_2d:
                return self.ln2(patch_token.mean(dim=1))
            else:
                return self.ln2(patch_token.mean(dim=1))

    def get_layer_depth(self, param_name: str, prefix: str = ''):
        """Get the layer-wise depth of a parameter.

        Args:
            param_name (str): The name of the parameter.
            prefix (str): The prefix for the parameter.
                Defaults to an empty string.

        Returns:
            Tuple[int, int]: The layer-wise depth and the num of layers.

        Note:
            The first depth is the stem module (``layer_depth=0``), and the
            last depth is the subsequent module (``layer_depth=num_layers-1``)
        """
        num_layers = self.num_layers + 2

        if not param_name.startswith(prefix):
            # For subsequent module like head
            return num_layers - 1, num_layers

        param_name = param_name[len(prefix):]

        if param_name in ('cls_token', 'pos_embed'):
            layer_depth = 0
        elif param_name.startswith('patch_embed'):
            layer_depth = 0
        elif param_name.startswith('layers'):
            layer_id = int(param_name.split('.')[1])
            layer_depth = layer_id + 1
        else:
            layer_depth = num_layers - 1

        return layer_depth, num_layers
