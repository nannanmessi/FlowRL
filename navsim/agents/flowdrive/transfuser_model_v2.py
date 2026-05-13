from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import copy
from navsim.agents.flowdrive.transfuser_config import TransfuserConfig
from navsim.agents.flowdrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.flowdrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor
from navsim.agents.flowdrive.modules.conditional_unet1d import ConditionalUnet1D, SinusoidalPosEmb, TimestepEmbedder
import torch.nn.functional as F
from navsim.agents.flowdrive.modules.blocks import linear_relu_ln,bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.flowdrive.modules.multimodal_loss import LossComputer, RefineAnchorLossComputer
from torch.nn import TransformerDecoder,TransformerDecoderLayer
from typing import Any, List, Dict, Optional, Union, Tuple
import math
import matplotlib.pyplot as plt
import os
import matplotlib.cm as cm
import numpy as np
from omegaconf import OmegaConf
from hydra.utils import instantiate
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.evaluate.pdm_score import pdm_score, pdm_score_para
import itertools, os
import lzma
import pickle
import concurrent.futures as cf, cloudpickle, os
import threading
import multiprocessing as mp
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    WeightedMetricIndex as WIdx,
)
import matplotlib as mpl
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex

def _pairwise_subscores(scorer):
    """
    从已调用过 score_proposals 的 PDMScorer 中
    拆出 7 个子指标和最终分数，全部 shape=(G,)，顺序与 proposal id 对齐
    返回 dict[str, np.ndarray]
    """
    mm   = scorer._multi_metrics                # (3, N)
    wm   = scorer._weighted_metrics.copy()      # <<< 一定要 copy !
    prod = mm.prod(axis=0)                      # (N,)

    wcoef  = scorer._config.weighted_metrics_array
    thresh = scorer._config.progress_distance_threshold
    prog_raw = scorer._progress_raw             # (N,)

    # ---------- progress 归一化（与 _pairwise_scores 完全一致） ----------
    raw_prog    = prog_raw * prod
    raw_prog_gt = raw_prog[0]
    max_pair    = np.maximum(raw_prog_gt, raw_prog[1:])
    norm_prog   = np.where(
        max_pair > thresh,
        raw_prog[1:] / (max_pair + 1e-6),
        np.where(prod[1:] == 0.0, 0.0, 1.0),
    ).astype(np.float64)
    wm[WeightedMetricIndex.PROGRESS, 1:] = norm_prog

    # ---------- 加权指标 ----------
    wscore = (wm * wcoef[:, None]).sum(axis=0) / wcoef.sum()

    return {
        "no_collision"  : mm[MultiMetricIndex.NO_COLLISION,        1:].copy(),
        "drivable_area" : mm[MultiMetricIndex.DRIVABLE_AREA,       1:].copy(), # 乘法版
        "progress"      : wm[WeightedMetricIndex.PROGRESS,         1:].copy(),
        "ttc"           : wm[WeightedMetricIndex.TTC,              1:].copy(),
        "comfort"       : wm[WeightedMetricIndex.COMFORTABLE,      1:].copy(),
        "dir_weighted"  : wm[WeightedMetricIndex.DRIVING_DIRECTION,1:].copy(),
        "final"         : prod[1:] * wscore[1:],                               # 总分
    }

def _pairwise_scores(scorer) -> np.ndarray:
    """
    使用 scorer 在 batch 模式下缓存的中间结果，
    重新计算“GT (索引0) vs 每条候选”的得分。
    返回 shape = (N-1,)  float32。
    """
    # --- 取中间量 ---------------------------------------------------
    mm   = scorer._multi_metrics            # (M_mul, N)
    wm   = scorer._weighted_metrics.copy()  # (M_wgt, N)  (复制以便我们改进程)
    prog_raw = scorer._progress_raw         # (N,)
    weight_coef = scorer._config.weighted_metrics_array  # (M_wgt,)

    N = mm.shape[1]                         # proposals = 1(GT) + G
    assert N >= 2, "Need at least GT + 1 proposal"

    # --- 计算乘法指标乘积 ------------------------------------------
    multi_prod = mm.prod(axis=0)            # (N,)

    # --- 重新归一化 progress，每条候选只与 GT 对标 ------------------
    raw_prog    = prog_raw * multi_prod     # (N,)
    raw_prog_gt = raw_prog[0]

    max_pair    = np.maximum(raw_prog_gt, raw_prog[1:])           # (G,)
    thresh      = scorer._config.progress_distance_threshold

    # 若 max_pair > thresh → 按比例归一；否则看 collision 情况
    norm_prog   = np.where(
        max_pair > thresh,
        raw_prog[1:] / (max_pair + 1e-6),
        np.where(multi_prod[1:] == 0.0, 0.0, 1.0),
    ).astype(np.float64)                                         # (G,)

    # 把 progress 行（WeightedMetricIndex.PROGRESS）替换成新的
    wm[WIdx.PROGRESS, 1:] = norm_prog

    # --- 计算 weighted_metric_scores（与 _aggregate_scores 同式） ----
    weighted_scores = (wm[:, 1:] * weight_coef[:, None]).sum(axis=0)
    weighted_scores /= weight_coef.sum()                         # (G,)

    # --- 最终得分 = 乘法指标 × 加权指标 -----------------------------
    final_scores = multi_prod[1:] * weighted_scores              # (G,)

    return final_scores.astype(np.float32)                       # (G,)

def _pdm_worker(args):
    cache, traj_np = args
    # if isinstance(cache, str):
    with lzma.open(cache, "rb") as f:
        metric_cache = pickle.load(f)
    # else:
    #     metric_cache = cache
    results = pdm_score_para(
        metric_cache=metric_cache,
        model_trajectory=traj_np,                # (G, T, C)
        future_sampling=SIMULATOR.proposal_sampling,
        simulator=SIMULATOR,                    # 全局对象，见 initializer
        scorer=SCORER,
    )
    scores = _pairwise_scores(SCORER)
    subscores  = _pairwise_subscores(SCORER)
    return scores.astype(np.float32), metric_cache, subscores  # (G,)

def _init_pool(sim_cfg, scorer_cfg):
    global SIMULATOR, SCORER
    SIMULATOR = instantiate(sim_cfg)
    SCORER    = instantiate(scorer_cfg)


class V2TransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: TransfuserConfig):
        """
        Initializes TransFuser torch module.
        :param config: global config dataclass of TransFuser.
        """

        super().__init__()

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        self._backbone = TransfuserBackbone(config)

        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 feature grid + trajectory
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        # usually, the BEV features are variable in size.
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                mode="bilinear",
                align_corners=False,
            ),
        )

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)
        self._agent_head = AgentHead(
            num_agents=config.num_bounding_boxes,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        self._trajectory_head = TrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            plan_anchor_path=config.plan_anchor_path,
            eps=config.eps,
            config=config,
        )
        self.bev_proj = nn.Sequential(
            *linear_relu_ln(256, 1, 1,320),
        )


    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None, eta=0.5, metric_cache=None, cal_pdm=True, token=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]

        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        cross_bev_feature = bev_feature_upscale
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]
        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1)
        bev_feature = bev_feature.permute(0, 2, 1)
        status_encoding = self._status_encoding(status_feature)

        keyval = torch.concatenate([bev_feature, status_encoding[:, None]], dim=1)
        keyval += self._keyval_embedding.weight[None, ...]

        concat_cross_bev = keyval[:,:-1].permute(0,2,1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        # upsample to the same shape as bev_feature_upscale

        concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
        # concat concat_cross_bev and cross_bev_feature
        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

        cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2,-1).permute(0,2,1))
        cross_bev_feature = cross_bev_feature.permute(0,2,1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])
        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        with torch.no_grad():
            old_pred = self._trajectory_head(trajectory_query,agents_query,cross_bev_feature,bev_spatial_shape,status_encoding[:, None],status_feature, camera_feature,targets=targets,global_img=None,eta=eta,old_pred=None,metric_cache=metric_cache,cal_pdm=cal_pdm,token=token)
        pred = self._trajectory_head(trajectory_query,agents_query,cross_bev_feature,bev_spatial_shape,status_encoding[:, None],status_feature,camera_feature,targets=targets,global_img=None,eta=eta,old_pred=old_pred,metric_cache=metric_cache,cal_pdm=cal_pdm)
        if 'reward' not in pred:
            pred['reward'] = old_pred['reward']
        if 'sub_rewards' not in pred:
            pred['sub_rewards'] = old_pred['sub_rewards']
        output.update(pred)

        # trajectory = self._trajectory_head(trajectory_query,agents_query,cross_bev_feature,bev_spatial_shape,status_encoding[:, None],status_feature, camera_feature,targets=targets,global_img=None,eta=eta,old_pred=None,metric_cache=metric_cache,cal_pdm=cal_pdm,token=token)
        # output.update(trajectory)

        agents = self._agent_head(agents_query)
        output.update(agents)

        return output

class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

class DiffMotionPlanningRefinementModule(nn.Module):
    def __init__(
        self,
        embed_dims=256,
        ego_fut_ts=8,
        ego_fut_mode=80,
        if_zeroinit_reg=True,
    ):
        super(DiffMotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.plan_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            nn.Linear(embed_dims, 1),
        )
        self.plan_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 3),
        )
        self.if_zeroinit_reg = False

        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_reg:
            nn.init.constant_(self.plan_reg_branch[-1].weight, 0)
            nn.init.constant_(self.plan_reg_branch[-1].bias, 0)

        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)
    def forward(
        self,
        traj_feature,
    ):
        bs, ego_fut_mode, _ = traj_feature.shape
        # 6. get final prediction
        traj_feature = traj_feature.view(bs, ego_fut_mode,-1)
        plan_cls = self.plan_cls_branch(traj_feature).squeeze(-1)
        traj_delta = self.plan_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs,ego_fut_mode, self.ego_fut_ts, 3)

        return plan_reg, plan_cls
class ModulationLayer(nn.Module):

    def __init__(self, embed_dims: int, condition_dims: int):
        super(ModulationLayer, self).__init__()
        self.if_zeroinit_scale=False
        self.embed_dims = embed_dims
        self.scale_shift_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(condition_dims, embed_dims*2),
        )
        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_scale:
            nn.init.constant_(self.scale_shift_mlp[-1].weight, 0)
            nn.init.constant_(self.scale_shift_mlp[-1].bias, 0)

    def forward(
        self,
        traj_feature,
        time_embed,
        global_cond=None,
        global_img=None,
    ):
        if global_cond is not None:
            global_feature = torch.cat([
                    global_cond, time_embed
                ], axis=-1)
        else:
            global_feature = time_embed
        if global_img is not None:
            global_img = global_img.flatten(2,3).permute(0,2,1).contiguous()
            global_feature = torch.cat([
                    global_img, global_feature
                ], axis=-1)
        
        scale_shift = self.scale_shift_mlp(global_feature)
        scale,shift = scale_shift.chunk(2,dim=-1)
        traj_feature = traj_feature * (1 + scale) + shift
        return traj_feature

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, 
                 num_poses,
                 d_model,
                 d_ffn,
                 config,
                 ):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.cross_bev_attention = GridSampleCrossBEVAttention(
            config.tf_d_model,
            config.tf_num_head,
            num_points=num_poses,
            config=config,
            in_bev_dims=256,
        )
        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.cross_ego_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)
        self.norm3 = nn.LayerNorm(config.tf_d_model)
        self.time_modulation = ModulationLayer(config.tf_d_model,256)
        self.task_decoder = DiffMotionPlanningRefinementModule(
            embed_dims=config.tf_d_model,
            ego_fut_ts=num_poses,
            ego_fut_mode=80,
        )

    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img=None):
        traj_feature = self.cross_bev_attention(traj_feature,noisy_traj_points,bev_feature,bev_spatial_shape)
        traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query,agents_query)[0])
        traj_feature = self.norm1(traj_feature)
        
        # traj_feature = traj_feature + self.dropout(self.self_attn(traj_feature, traj_feature, traj_feature)[0])

        # 4.5 cross attention with  ego query
        traj_feature = traj_feature + self.dropout1(self.cross_ego_attention(traj_feature, ego_query,ego_query)[0])
        traj_feature = self.norm2(traj_feature)
        
        # 4.6 feedforward network
        traj_feature = self.norm3(self.ffn(traj_feature))
        # 4.8 modulate with time steps
        traj_feature = self.time_modulation(traj_feature, time_embed,global_cond=None,global_img=global_img)
        
        bs, ego_fur_mode, _ = traj_feature.shape
        # 4.9 predict the offset & heading
        poses_reg, poses_cls = self.task_decoder(traj_feature)
        poses_reg[...,:2] = poses_reg[...,:2] + noisy_traj_points
        poses_reg[..., StateSE2Index.HEADING] = poses_reg[..., StateSE2Index.HEADING].tanh() * np.pi

        return poses_reg, poses_cls
def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class CustomTransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        norm=None,
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
    
    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img=None):
        poses_reg_list = []
        poses_cls_list = []
        traj_points = noisy_traj_points
        for mod in self.layers:
            poses_reg, poses_cls = mod(traj_feature, traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
            poses_reg_list.append(poses_reg)
            poses_cls_list.append(poses_cls)
            traj_points = poses_reg[...,:2].clone().detach()
        return poses_reg_list, poses_cls_list

# zhangshengnan777-start
class MotionPlanningRefinementModule(nn.Module):
    def __init__(
        self,
        embed_dims=256,
        ego_fut_ts=8,
        ego_fut_mode=20,
        if_zeroinit_reg=True,
    ):
        super(MotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.refine_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 2),
        )
        self.if_zeroinit_reg = False

        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_reg:
            nn.init.constant_(self.refine_reg_branch[-1].weight, 0)
            nn.init.constant_(self.refine_reg_branch[-1].bias, 0)

    def forward(
        self,
        traj_feature,
    ):
        bs, ego_fut_mode, _ = traj_feature.shape

        traj_feature = traj_feature.view(bs, ego_fut_mode,-1)
        traj_delta = self.refine_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs,ego_fut_mode, self.ego_fut_ts, 2)

        return plan_reg
# zhangshengnan777-end

# zhangshengnan777-start
class RefineAnchorDecoderLayer(nn.Module):
    def __init__(self, 
                 num_poses,
                 d_model,
                 d_ffn,
                 config,
                 ):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.cross_bev_attention = GridSampleCrossBEVAttention(
            config.tf_d_model,
            config.tf_num_head,
            num_points=num_poses,
            config=config,
            in_bev_dims=256,
        )
        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.cross_ego_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)

        self.anchor_decoder = MotionPlanningRefinementModule(
            embed_dims=config.tf_d_model,
            ego_fut_ts=num_poses,
            ego_fut_mode=20,
        )

    def forward(self, 
                traj_feature, 
                traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img=None):
        traj_feature = self.cross_bev_attention(traj_feature,traj_points,bev_feature,bev_spatial_shape)
        traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query,agents_query)[0])

        traj_feature = self.norm1(traj_feature)
        traj_feature = traj_feature + self.dropout1(self.cross_ego_attention(traj_feature, ego_query,ego_query)[0])

        traj_feature = self.norm2(traj_feature)
        traj_feature = traj_feature + self.dropout2(self.ffn(traj_feature))

        poses_reg = self.anchor_decoder(traj_feature)
        poses_reg = poses_reg + traj_points

        return poses_reg
# zhangshengnan777-end

# zhangshengnan777-start
class RefineAnchorDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        norm=None,
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
    
    def forward(self, 
                traj_feature, 
                traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                status_encoding,
                global_img=None):
        init_traj_points = traj_points
        for mod in self.layers:
            poses_reg = mod(traj_feature, init_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, status_encoding,global_img)
        return poses_reg
# zhangshengnan777-end

class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int, plan_anchor_path: str, eps: float, config: TransfuserConfig):
        """
        Initializes trajectory head.
        :param num_poses: number of (x,y,θ) poses to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(TrajectoryHead, self).__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn
        self.diff_loss_weight = 2.0
        self.ego_fut_mode = 20
        self.eps = eps
        self.num_groups = config.num_groups

        plan_anchor = np.load(plan_anchor_path)
        self.plan_anchor = nn.Parameter(
            torch.tensor(plan_anchor, dtype=torch.float32),
            requires_grad=False,
        ) # 20,8,2
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(d_model, 1, 1,512),
            nn.Linear(d_model, d_model),
        )
        self.time_mlp = nn.Sequential(
            TimestepEmbedder(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.Mish(),
            nn.Linear(d_model * 4, d_model),
        )
        self.sigmoid = nn.Sigmoid()

        # zhangshengnan777-start
        self.refine_anchor_encoder = nn.Sequential(
            *linear_relu_ln(d_model, 1, 1,512),
            nn.Linear(d_model, d_model),
        )
        refine_anchor_decoder_layer = RefineAnchorDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
        )
        self.refine_anchor_decoder = RefineAnchorDecoder(refine_anchor_decoder_layer, 1)
        # zhangshengnan777-end

        diff_decoder_layer = CustomTransformerDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
        )
        self.diff_decoder = CustomTransformerDecoder(diff_decoder_layer, 2)

        self.loss_computer = LossComputer(config)
        self.refine_anchor_loss_computer = RefineAnchorLossComputer(config)

        # pdm score
        pdm_cfg = OmegaConf.load('navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml')
        self.simulator_cfg = pdm_cfg.simulator
        self.scorer_cfg = pdm_cfg.scorer

        self._pdm_pool = cf.ProcessPoolExecutor(
            max_workers=16,
            mp_context=mp.get_context("spawn"),
            initializer=_init_pool,
            initargs=(self.simulator_cfg, self.scorer_cfg),
        )
        self.metric_caches = {}
        self.simulator: PDMSimulator = instantiate(self.simulator_cfg)
        self.scorer: PDMScorer = instantiate(self.scorer_cfg)

    def norm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = odo_info_fut_x/50
        odo_info_fut_y = odo_info_fut_y/20
        odo_info_fut_head = odo_info_fut_head/1.57
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    def denorm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = odo_info_fut_x * 50
        odo_info_fut_y = odo_info_fut_y * 20
        odo_info_fut_head = odo_info_fut_head * 1.57
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)

    # zhangshengnan777-start
    def grid_constructor(self, t, step_size):
        start_time = t[0] # 0.x
        end_time = t[-1] # 1.0

        niters = torch.ceil((end_time - start_time) / step_size + 1).item()
        t_infer = torch.arange(0, niters, dtype=t.dtype, device=t.device) * step_size + start_time
        t_infer[-1] = t[-1]

        return t_infer
    # zhangshengnan777-end

    # zhangshengnan777-start
    def target_to_velocity(self, x_1, x_t, t):
        alpha_t = t
        sigma_t = 1 - alpha_t   
        d_alpha_t = torch.ones_like(t,device=x_t.device)
        d_sigma_t = -torch.ones_like(t,device=x_t.device)
        a_t = d_sigma_t / sigma_t
        b_t = (d_alpha_t * sigma_t - d_sigma_t * alpha_t) / sigma_t
        return a_t * x_t + b_t * x_1
    # zhangshengnan777-end

    # zhangshengnan777-start
    def generate_func(self, t0, dt, t1, x1, xt):
        half_dt = 0.5 * dt
        f0 = self.target_to_velocity(x1, xt, t0)
        x_mid = xt + f0 * half_dt
        v = self.target_to_velocity(x1, x_mid, t0 + half_dt)
        return dt * v, v
    # zhangshengnan777-end

    # zhangshengnan777-start
    def flow_sde_step_with_logprob(
        self,
        model_output: torch.FloatTensor,  # 速度场 (B, M, P, 2)
        t: Union[float, torch.FloatTensor],
        dt: torch.FloatTensor,
        sample: torch.FloatTensor,
        noise_level: float = 0.0, # TODO：多做实验看看设置多少效果比较好
        generator: Optional[torch.Generator] = None,
        return_sqrt_dt: Optional[bool] = False,
        sde_type: Optional[str] = 'cps',
    ):
        model_output = model_output.float()
        sample = sample.float()
        
        if torch.is_tensor(t) and t.dim() == 0:
            t = t.expand(sample.shape[0])
        t = t.view(-1, 1, 1, 1).expand(sample.shape[0], sample.shape[1], sample.shape[2], 1)
        sigma = 1 - t  # sigma ∈ (0.2, 0.8)

        if sde_type == 'sde':
            std_dev_t = torch.sqrt(sigma / (1 - sigma)) * noise_level
            prev_sample_mean = sample * (1 + std_dev_t**2/(2*sigma)*(dt)) + model_output * (1 + std_dev_t**2*(1-sigma)/(2*sigma))*(dt)
            if noise_level > 1e-6:
                variance_noise = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
                prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(dt) * variance_noise
                log_prob = (
                    -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t * torch.sqrt(dt))**2)
                    - torch.log(std_dev_t * torch.sqrt(dt))
                    - torch.log(torch.sqrt(2 * torch.tensor(math.pi, device=sample.device)))
                )
                log_prob = log_prob.sum(dim=(-2, -1))
            else:
                prev_sample = prev_sample_mean
                log_prob = torch.zeros(
                    sample.shape[0], sample.shape[1],
                    device=sample.device, dtype=sample.dtype
                )

        elif sde_type == 'cps':
            sigma_prev = sigma - dt
            std_dev_t = sigma_prev  * math.sin(noise_level * math.pi / 2)
            pred_original_sample = sample + sigma * model_output
            noise_estimate = sample - model_output * (1 - sigma)
            prev_sample_mean = pred_original_sample * (1 - sigma_prev) + noise_estimate * torch.sqrt(sigma_prev**2 - std_dev_t**2)
            if noise_level > 1e-6:
                variance_noise = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
                prev_sample = prev_sample_mean + std_dev_t * variance_noise
                log_prob = -((prev_sample.detach() - prev_sample_mean) ** 2)
                log_prob = log_prob.sum(dim=(-2, -1))
            else:
                prev_sample = prev_sample_mean
                log_prob = torch.zeros(
                    sample.shape[0], sample.shape[1],
                    device=sample.device, dtype=sample.dtype
                )

        
        return prev_sample, log_prob, prev_sample_mean, std_dev_t
    # zhangshengnan777-end

    def forward(self, ego_query, agents_query, bev_feature,bev_spatial_shape,status_encoding,status_feature,camera_feature, targets=None,global_img=None,eta=0.0, old_pred=None,metric_cache=None, cal_pdm=True,token=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""
        if self.training:
            if old_pred is not None:
                return self.get_rlloss(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img, eta, old_pred)
            else:
                return self.forward_train_rl(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img,eta, metric_cache, cal_pdm=cal_pdm, token=token)
        else:
            return self.forward_test_rl(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img, metric_cache, eta=0.0)

    def get_pdm_score_para(self, trajectory, metric_cache_path):
        B, G = trajectory.shape[:2]
        traj_np = trajectory.detach().cpu().numpy()
        futures = [
            self._pdm_pool.submit(
                _pdm_worker,
                (metric_cache_path[b], traj_np[b]),
            )
            for b in range(B)
        ]
        scores_np = np.vstack([f.result()[0] for f in futures])    # (B,G)
        metric_cache = [f.result()[1] for f in futures]
        sub_scores  = [f.result()[2] for f in futures]
        return torch.from_numpy(scores_np).to(trajectory.device), metric_cache, sub_scores

    def forward_train_rl(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img, eta, metric_cache, cal_pdm, token) -> Dict[str, torch.Tensor]:
        bs = ego_query.shape[0]
        device = ego_query.device

        # zhangshengnan777-start
        # 1. Refine the plan anchor
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        traj_anchor_pos_embed = gen_sineembed_for_position(plan_anchor,hidden_dim=64) # 64,20,8,64
        traj_anchor_pos_embed = traj_anchor_pos_embed.flatten(-2) # 64,20,512
        traj_anchor_feature = self.refine_anchor_encoder(traj_anchor_pos_embed) # 64,20,256
        traj_anchor_feature = traj_anchor_feature.view(bs,self.ego_fut_mode,-1) # 64,20,256
        refine_plan_anchor = self.refine_anchor_decoder(traj_anchor_feature, plan_anchor, bev_feature, bev_spatial_shape, agents_query, ego_query, status_encoding,global_img) # 64,20,8,2
        num_groups = self.num_groups
        # zhangshengnan777-end

        # zhangshengnan777-start
        # 2. add noise to the refine plan anchor
        refine_plan_anchor_repeat = refine_plan_anchor.unsqueeze(1).repeat(1, num_groups, 1, 1, 1) # 64,4,20,8,2
        refine_plan_anchor_repeat = refine_plan_anchor_repeat.view(bs, num_groups * self.ego_fut_mode, *refine_plan_anchor_repeat.shape[3:]) # 64,80,8,2
        B, M, P, D = refine_plan_anchor_repeat.shape # 64,20,8,2
        diffusion_output = self.norm_odo(refine_plan_anchor_repeat) # 64,80,8,2
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 0.2
        t = trunc_timesteps.view(-1,1,1,1).expand(B, M, P, D)
        alpha_t = t
        sigma_t = 1 - alpha_t
        noise = torch.randn_like(diffusion_output, device=device)
        diffusion_output = alpha_t * diffusion_output + sigma_t * noise # 64,80,8,2
        # zhangshengnan777-end

        # zhangshengnan777-start
        step_size = 0.05
        step_num = 4
        time_grid = torch.tensor([0.8, 1.0], device=device)
        time_grid = self.grid_constructor(time_grid, step_size)
        # zhangshengnan777-end

        ego_fut_mode = diffusion_output.shape[1]

        all_log_probs = []
        all_diffusion_output= [diffusion_output]

        for t0, t1 in zip(time_grid[:-1], time_grid[1:]):
            x_boxes = torch.clamp(diffusion_output, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)

            # 2. proj noisy_traj_points to the query
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=64)
            traj_pos_embed = traj_pos_embed.flatten(-2)
            traj_feature = self.plan_anchor_encoder(traj_pos_embed)
            traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            dt = t1 - t0
            timesteps = t0
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                timesteps = torch.tensor([timesteps], dtype=torch.float32, device=diffusion_output.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(diffusion_output.device)
            
            # 3. embed the timesteps
            timesteps = timesteps.expand(diffusion_output.shape[0])
            time_embed = self.time_mlp(timesteps)
            time_embed = time_embed.view(bs,1,-1)

            # 4. begin the stacked decoder
            poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
            poses_reg = poses_reg_list[-1]
            poses_cls = poses_cls_list[-1]
            x_start = poses_reg[...,:2]
            x_start = self.norm_odo(x_start)
            d_x, v = self.generate_func(t0, dt, t1, x_start, diffusion_output)
            prev_sample, log_prob, _, _ = self.flow_sde_step_with_logprob(
                model_output=v,
                t=t0,
                dt=dt,
                sample=diffusion_output,
                noise_level=eta,
            )
            diffusion_output = prev_sample
            all_diffusion_output.append(diffusion_output)
            all_log_probs.append(log_prob)

        all_log_probs = torch.stack(all_log_probs, dim=-1)  # B G*M step_num
        # BG N step_num
        all_log_probs = all_log_probs.view(bs, num_groups, self.ego_fut_mode, all_log_probs.shape[-1])  # B G N step_num
        all_diffusion_output = torch.stack(all_diffusion_output, dim=-1)  # BG N step_num

        diffusion_output = self.denorm_odo(diffusion_output)  # B G*N 8 2
        diffusion_output = self.bezier_xyyaw(diffusion_output)

        target_traj = targets['trajectory'].unsqueeze(1)
        diffusion_output_with_gt = torch.cat((diffusion_output, target_traj), dim=1)
        if cal_pdm:
            reward_group, metric_cache, sub_rewards_group = self.get_pdm_score_para(diffusion_output_with_gt, metric_cache)  # (B,G)
            reward_gt = reward_group[:, -1:] # 64,1
            reward_gt = reward_gt.unsqueeze(-1) # 64,1,1
            reward_group = reward_group[:, :-1]  # remove the last group which is GT

            # sub score
            keys = sub_rewards_group[0].keys()
            batched_sub = {
                k: torch.as_tensor(
                    np.vstack([d[k] for d in sub_rewards_group]),
                    device=reward_group.device, dtype=reward_group.dtype
                )
                for k in keys
            }

            # Compute GRPO advantages
            reward_group = reward_group.view(bs, num_groups, self.ego_fut_mode) # 64,4,20
            mean_grouped_rewards = reward_group.mean(dim=1) # 64,20
            std_grouped_rewards = reward_group.std(dim=1) # 64,20
            advantages = (reward_group - mean_grouped_rewards.unsqueeze(1)) / (std_grouped_rewards.unsqueeze(1) + 1e-4) # 64,4,20

            # better than GT
            mask_positive = (reward_group > (reward_gt - 1e-6))  # 64,4,20
            advantages = advantages.clamp(min=0) * mask_positive.float() # 64,4,20

            # no_collision and drivable area filter
            for k, v_full in batched_sub.items():
                v = v_full[:, :-1]  # 64,80
                v = v.view(bs, num_groups, self.ego_fut_mode) # 64,4,20

                if k == 'no_collision' or k == 'drivable_area':
                    zero_mask = (v != 1)
                    advantages = torch.where(zero_mask, torch.full_like(advantages, -1.0), advantages)
                else:  # 'ttc', 'comfort', 'final', 'dir_weighted', 'progress'
                    continue

            pos_cnt = mask_positive.sum(dim=(1, 2), keepdim=True)  # 64,1,1
            pos_sum = (reward_group * mask_positive.float()).sum(dim=(1, 2), keepdim=True) # 64,1,1

            mean_pos = pos_sum / pos_cnt.clamp(min=1)
            mean_all = reward_group.mean(dim=(1, 2), keepdim=True)

            batch_reward = torch.where(pos_cnt > 0, mean_pos, mean_all)  # 64,1,1
            reward = batch_reward.squeeze(-1).mean()

            sub_rewards_mean = {}
            for k, v_full in batched_sub.items():
                v = v_full[:, :-1]
                gt_k = v_full[:, -1:]
                v = v.view(bs, num_groups, self.ego_fut_mode)
                mean_all_k = v.mean(dim=1, keepdim=True) # 64,1,20
                sub_rewards_mean[k] = mean_all_k.mean().item()
            advantages = advantages.view(bs, num_groups * self.ego_fut_mode)
            advantages = advantages.detach().unsqueeze(-1).repeat(1, 1, step_num)
            discount = torch.tensor(
                [
                    0.8 ** (step_num - i - 1)
                    for i in range(step_num)
                ]
            ).to(advantages.device)
            advantages = advantages * discount

        else:
            advantages = None
            reward = None
            sub_rewards_mean = None

        return {"all_diffusion_output": all_diffusion_output, "advantages": advantages, 'reward': reward, 'sub_rewards': sub_rewards_mean}

    def get_rlloss(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img, eta, old_pred):

        old_diffusion_output = old_pred['all_diffusion_output'] # 64,80,8,2,5
        advantages = old_pred['advantages'] # 64,80,4

        chains = old_diffusion_output[..., :-1]
        chains_prev = old_diffusion_output[..., 1:]

        bs = chains.shape[0]
        device = chains.device

        # zhangshengnan777-start
        # 1. Refine the plan anchor
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        traj_anchor_pos_embed = gen_sineembed_for_position(plan_anchor,hidden_dim=64) # 64,20,8,64
        traj_anchor_pos_embed = traj_anchor_pos_embed.flatten(-2) # 64,20,512
        traj_anchor_feature = self.refine_anchor_encoder(traj_anchor_pos_embed) # 64,20,256
        traj_anchor_feature = traj_anchor_feature.view(bs,self.ego_fut_mode,-1) # 64,20,256
        refine_plan_anchor = self.refine_anchor_decoder(traj_anchor_feature, plan_anchor, bev_feature, bev_spatial_shape, agents_query, ego_query, status_encoding,global_img) # 64,20,8,2
        # zhangshengnan777-end

        # zhangshengnan777-start
        step_size = 0.05
        step_num = 4
        time_grid = torch.tensor([0.8, 1.0], device=device)
        time_grid = self.grid_constructor(time_grid, step_size)
        # zhangshengnan777-end

        all_log_probs = []
        poses_reg_steps_list = []
        poses_cls_steps_list = []

        for i in range(step_num):
            t0 = time_grid[i]
            t1 = time_grid[i+1]
            diffusion_output = chains[..., i]
            ego_fut_mode = diffusion_output.shape[1]
            x_boxes = torch.clamp(diffusion_output, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)

            # 2. proj noisy_traj_points to the query
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=64)
            traj_pos_embed = traj_pos_embed.flatten(-2)
            traj_feature = self.plan_anchor_encoder(traj_pos_embed)
            traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            dt = t1 - t0
            timesteps = t0
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                timesteps = torch.tensor([timesteps], dtype=torch.float32, device=diffusion_output.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(diffusion_output.device)
            
            # 3. embed the timesteps
            timesteps = timesteps.expand(diffusion_output.shape[0])
            time_embed = self.time_mlp(timesteps)
            time_embed = time_embed.view(bs,1,-1)

            # 4. begin the stacked decoder
            poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
            poses_reg_steps_list.append(poses_reg_list)
            poses_cls_steps_list.append(poses_cls_list)
            poses_reg = poses_reg_list[-1]
            poses_cls = poses_cls_list[-1]
            x_start = poses_reg[...,:2]
            x_start = self.norm_odo(x_start)
            d_x, v = self.generate_func(t0, dt, t1, x_start, diffusion_output)
            _, log_prob, _, _ = self.flow_sde_step_with_logprob(
                model_output=v,
                t=t0,
                dt=dt,
                sample=diffusion_output,
                noise_level=eta,
            )
            all_log_probs.append(log_prob)

        all_log_probs = torch.stack(all_log_probs, dim=-1)
        per_token_logps = all_log_probs.view(bs, self.num_groups * self.ego_fut_mode, -1)  # 64,80,4

        per_token_loss = -torch.exp(per_token_logps - per_token_logps.detach()) * advantages

        # ---------- (1) RL Loss ----------
        mask_nz = per_token_loss != 0
        RL_loss_b = (per_token_loss * mask_nz).sum(dim=1) \
                    / mask_nz.sum(dim=1).clamp_min(1)
        RL_loss_b = RL_loss_b.mean(dim=-1)
        # ---------- (2) IL Loss ----------
        refine_anchor_loss = self.refine_anchor_loss_computer(refine_plan_anchor, targets, plan_anchor)
        IL_loss_b = torch.zeros_like(RL_loss_b)
        target_traj = targets['trajectory'].unsqueeze(1).repeat(1, self.num_groups * self.ego_fut_mode, 1, 1)

        for poses_reg_list, poses_cls_list in zip(poses_reg_steps_list, poses_cls_steps_list):
            for poses_reg, poses_cls in zip(poses_reg_list, poses_cls_list): 
                trajectory_loss = self.loss_computer(poses_reg, poses_cls, targets, plan_anchor)
                IL_loss_b += trajectory_loss.mean()

        IL_loss_b /= (len(poses_reg_steps_list) * len(poses_reg_steps_list[0]))
        has_positive = (advantages > 0).any(dim=2).any(dim=1)

        il_weight = torch.where(has_positive == 0,
                                torch.tensor(1.0, device=RL_loss_b.device),
                                torch.tensor(0.5, device=RL_loss_b.device))
        loss_b = RL_loss_b + il_weight * (IL_loss_b + refine_anchor_loss)
        loss = loss_b.mean()
        return {"loss": loss}


    def forward_test_rl(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, status_feature, camera_feature, targets, global_img, metric_cache, eta=0.0) -> Dict[str, torch.Tensor]:
        bs = ego_query.shape[0]
        device = ego_query.device

        # zhangshengnan777-start
        # 1. Refine the plan anchor
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        traj_anchor_pos_embed = gen_sineembed_for_position(plan_anchor,hidden_dim=64) # 64,20,8,64
        traj_anchor_pos_embed = traj_anchor_pos_embed.flatten(-2) # 64,20,512
        traj_anchor_feature = self.refine_anchor_encoder(traj_anchor_pos_embed) # 64,20,256
        traj_anchor_feature = traj_anchor_feature.view(bs,self.ego_fut_mode,-1) # 64,20,256
        refine_plan_anchor = self.refine_anchor_decoder(traj_anchor_feature, plan_anchor, bev_feature, bev_spatial_shape, agents_query, ego_query, status_encoding,global_img) # 64,20,8,2
        num_groups = self.num_groups
        # zhangshengnan777-end

        # zhangshengnan777-start
        # 2. add noise to the refine plan anchor
        refine_plan_anchor_repeat = refine_plan_anchor.unsqueeze(1).repeat(1, num_groups, 1, 1, 1) # 64,4,20,8,2
        refine_plan_anchor_repeat = refine_plan_anchor_repeat.view(bs, num_groups * self.ego_fut_mode, *refine_plan_anchor_repeat.shape[3:]) # 64,80,8,2
        B, M, P, D = refine_plan_anchor_repeat.shape # 64,80,8,2
        diffusion_output = self.norm_odo(refine_plan_anchor_repeat) # 64,80,8,2
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 0.8
        t = trunc_timesteps.view(-1,1,1,1).expand(B, M, P, D)
        alpha_t = t
        sigma_t = 1 - alpha_t
        noise = torch.randn_like(diffusion_output, device=device)
        diffusion_output = alpha_t * diffusion_output + sigma_t * noise # 64,80,8,2
        # zhangshengnan777-end

        # zhangshengnan777-start
        step_size = 0.05
        step_num = 4
        time_grid = torch.tensor([0.8, 1.0], device=device)
        time_grid = self.grid_constructor(time_grid, step_size)
        # zhangshengnan777-end

        all_diffusion_output = [diffusion_output]
        all_log_probs = []
        ego_fut_mode = diffusion_output.shape[1]

        for t0, t1 in zip(time_grid[:-1], time_grid[1:]):
            x_boxes = torch.clamp(diffusion_output, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)

            # 2. proj noisy_traj_points to the query
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=64)
            traj_pos_embed = traj_pos_embed.flatten(-2)
            traj_feature = self.plan_anchor_encoder(traj_pos_embed)
            traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            dt = t1 - t0
            timesteps = t0
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                timesteps = torch.tensor([timesteps], dtype=torch.float32, device=diffusion_output.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(diffusion_output.device)
            
            # 3. embed the timesteps
            timesteps = timesteps.expand(diffusion_output.shape[0])
            time_embed = self.time_mlp(timesteps)
            time_embed = time_embed.view(bs,1,-1)

            # 4. begin the stacked decoder
            poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
            poses_reg = poses_reg_list[-1]
            poses_cls = poses_cls_list[-1]
            x_start = poses_reg[...,:2]
            x_start = self.norm_odo(x_start)
            d_x, v = self.generate_func(t0, dt, t1, x_start, diffusion_output)
            prev_sample, log_prob, _, _ = self.flow_sde_step_with_logprob(
                model_output=v,
                t=t0,
                dt=dt,
                sample=diffusion_output,
                noise_level=0.0,
            )
            diffusion_output = prev_sample
            all_diffusion_output.append(diffusion_output)
            all_log_probs.append(log_prob)

        denorm_poses_reg = self.denorm_odo(diffusion_output) # bs,80,8,2
        denorm_poses_reg_head = self.bezier_xyyaw(denorm_poses_reg)

        mode_idx = poses_cls.argmax(dim=-1)
        mode_idx = mode_idx[...,None,None,None].repeat(1,1,self._num_poses,3)
        best_reg = torch.gather(denorm_poses_reg_head, 1, mode_idx).squeeze(1)

        all_diffusion_output = torch.stack(all_diffusion_output, dim=-1) # BG N step_num
        all_log_probs = torch.stack(all_log_probs, dim=-1) # BG N step_num
        reward_group, metric_cache, sub_rewards_group = self.get_pdm_score_para(denorm_poses_reg_head, metric_cache)
        reward_group = reward_group.max(dim=-1)[0]
        trajectory_loss = self.loss_computer(poses_reg, poses_cls, targets, plan_anchor)
        keys = sub_rewards_group[0].keys()
        sub_rewards_group = {
            k: np.vstack([d[k] for d in sub_rewards_group])    # 形状 (B, 1)
            for k in keys
        }
        sub_scores_mean = {
            k: v.mean().item()    # .item() 把 0-D ndarray 转成 Python float
            for k, v in sub_rewards_group.items()
        }

        return {"trajectory": best_reg, "loss": trajectory_loss, "reward": reward_group.mean(),'sub_rewards':sub_scores_mean,"all_diffusion_output":all_diffusion_output,"log_probs":all_log_probs}
        # return {"trajectory": best_reg}


    def bezier_xyyaw(self, xy8: torch.Tensor) -> torch.Tensor:
        assert xy8.shape[-2:] == (8, 2), "Input must be (B,G,8,2)"
        B, G, _, _ = xy8.shape
        device, dtype = xy8.device, xy8.dtype

        origin = torch.zeros_like(xy8[..., :1, :]) 
        ctrl   = torch.cat([origin, xy8], dim=-2) 
        n      = ctrl.shape[-2] - 1 

        delta = ctrl[..., 1:, :] - ctrl[..., :-1, :]
        binom = torch.tensor(
            [math.comb(n - 1, i) for i in range(n)],
            device=device, dtype=dtype
        )

        t = torch.arange(1, n + 1, device=device, dtype=dtype) / n
        t_pow   = t.view(-1, 1) ** torch.arange(0, n,     device=device, dtype=dtype)
        one_pow = (1 - t).view(-1, 1) ** torch.arange(n-1, -1, -1, device=device, dtype=dtype)
        basis   = binom * t_pow * one_pow

        delta_exp = delta.unsqueeze(2)
        basis_exp = basis.view(1, 1, 8, 8, 1)

        deriv = n * (delta_exp * basis_exp).sum(dim=3)

        dx, dy = deriv[..., 0], deriv[..., 1]
        yaw = torch.atan2(dy, dx).unsqueeze(-1)

        return torch.cat([xy8, yaw], dim=-1)