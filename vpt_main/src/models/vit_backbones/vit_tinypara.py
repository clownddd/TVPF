
import copy
import logging
import math

from os.path import join as pjoin
from turtle import forward
from functools import reduce
from operator import mul
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from torch.nn import Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage

from torch import einsum # new
from einops import rearrange # new

from ...configs import vit_configs as configs
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


logger = logging.getLogger(__name__)

CONFIGS = {
    # "sup_vitb8": configs.get_b16_config(),
    "sup_vitb16_224": configs.get_b16_config(),
    "sup_vitb16": configs.get_b16_config(),
    "sup_vitl16_224": configs.get_l16_config(),
    "sup_vitl16": configs.get_l16_config(),
    "sup_vitb16_imagenet21k": configs.get_b16_config(),
    "sup_vitl16_imagenet21k": configs.get_l16_config(),
    "sup_vitl32_imagenet21k": configs.get_l32_config(),
    'sup_vitb32_imagenet21k': configs.get_b32_config(),
    'sup_vitb8_imagenet21k': configs.get_b8_config(),
    'sup_vith14_imagenet21k': configs.get_h14_config(),
    # 'R50-ViT-B_16': configs.get_r50_b16_config(),
}


ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"


def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


class CrossAttention(nn.Module):
    def __init__(self, dim = 768, heads = 12, dim_head = 64, dropout = 0.1): # vit base - dim=768
        super(CrossAttention, self).__init__()
        inner_dim = dim_head * heads

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_out = nn.Linear(inner_dim, dim)
        self.to_drop = nn.Dropout(dropout)

    def forward(self, x_qkv, y_q):
        b, n, _, h = *x_qkv.shape, self.heads
        
        k = self.to_k(x_qkv)
        k = rearrange(k, 'b n (h d) -> b h n d', h = h)

        v = self.to_v(x_qkv)
        v = rearrange(v, 'b n (h d) -> b h n d', h = h)

        q = self.to_q(y_q) # x_qkv[:, 0].unsqueeze(1)
        q = rearrange(q, 'b n (h d) -> b h n d', h = h)

        # 3x3 size
        
        q_list = list()
        kv_list = list()
        top_edge = [i for i in range(2, 14)]
        down_edge = [i for i in range(184, 196)]
        left_edge = [i for i in range(15, 170, 14)]
        right_edge = [i for i in range(28, 183, 14)]

        for i in range(1, 197):
            q_list.append(i)
            # corner
            if i == 1:
                kv_list.append([1, 2, 15, 16])
            elif i == 14:
                kv_list.append([13, 14, 27, 28])
            elif i == 183:
                kv_list.append([169, 170, 183, 184])
            elif i == 196:
                kv_list.append([181, 182, 195, 196])
            elif i in top_edge:
                kv_list.append([i - 1, i, i + 1, i + 13, i + 14, i + 15])
            elif i in left_edge:
                kv_list.append([i - 14, i - 13, i, i + 1, i + 14, i + 15])
            elif i in right_edge:
                kv_list.append([i - 15, i - 14, i - 1, i, i + 13, i + 14])
            elif i in down_edge:
                kv_list.append([i - 15, i - 14, i - 13, i - 1, i, i + 1])
            else:
                kv_list.append([i - 15, i - 14, i - 13, i - 1, i, i + 1, i + 13, i + 14, i + 15])

        dots = einsum('b h i d, b h j d -> b h i j', q[:, :, [0], :], k) * self.scale
        attn = dots.softmax(dim=-1)
        new_out = einsum('b h i j, b h j d -> b h i d', attn, v)
        new_out = rearrange(new_out, 'b h n d -> b n (h d)')

        for patch in q_list:
            dots = einsum('b h i d, b h j d -> b h i j', q[:, :, [patch], :], k[:, :, kv_list[patch-1], :]) * self.scale
            attn = dots.softmax(dim=-1)
            out = einsum('b h i j, b h j d -> b h i d', attn, v[:, :, kv_list[patch-1], :])
            out = rearrange(out, 'b h n d -> b n (h d)')
            new_out = torch.cat([new_out, out], dim=1)
        
        new_out = self.to_out(new_out)
        return self.to_drop(new_out)

class DeformableSpatialAlignment(nn.Module):
    def __init__(self, dim=768, heads=12, dim_head=64, dropout=0.1):
        super(DeformableSpatialAlignment, self).__init__()
        inner_dim = dim_head * heads
        
        self.heads = heads
        self.scale = dim_head ** -0.5
        
        # 注意力计算组件
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        # 偏移量预测MLP
        self.offset_predictor = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 2 * 9)  # 预测9个点的x,y偏移量
        )
        
        # 图像尺寸设置 (假设14x14的特征图)
        self.grid_size = 14
        self.K = 9  # 每个查询使用9个可变形点
        
    def bilinear_interpolate(self, image_tokens, points):

        batch_size, _, dim = image_tokens.shape
        num_points = points.size(1)
        
        # 提取点的x,y坐标
        x, y = points[:, :, 0], points[:, :, 1]  # [batch_size, num_points]
        
        # 计算相邻的四个整数坐标
        x0 = torch.floor(x).long()
        y0 = torch.floor(y).long()
        x1 = x0 + 1
        y1 = y0 + 1
        
        # 确保在范围内
        x0 = torch.clamp(x0, 0, self.grid_size-1)
        y0 = torch.clamp(y0, 0, self.grid_size-1)
        x1 = torch.clamp(x1, 0, self.grid_size-1)
        y1 = torch.clamp(y1, 0, self.grid_size-1)
        
        # 计算双线性插值权重，根据论文中的g(a,b) = max(0, 1-|a-b|)
        Wij = torch.zeros(batch_size, num_points, 4, device=points.device)
        
        # 左上角(x0,y0)
        Wij[:, :, 0] = torch.clamp(1 - torch.abs(x - x0.float()), min=0) * \
                       torch.clamp(1 - torch.abs(y - y0.float()), min=0)
        
        # 左下角(x0,y1)
        Wij[:, :, 1] = torch.clamp(1 - torch.abs(x - x0.float()), min=0) * \
                       torch.clamp(1 - torch.abs(y - y1.float()), min=0)
        
        # 右上角(x1,y0)
        Wij[:, :, 2] = torch.clamp(1 - torch.abs(x - x1.float()), min=0) * \
                       torch.clamp(1 - torch.abs(y - y0.float()), min=0)
        
        # 右下角(x1,y1)
        Wij[:, :, 3] = torch.clamp(1 - torch.abs(x - x1.float()), min=0) * \
                       torch.clamp(1 - torch.abs(y - y1.float()), min=0)
        
        # 将坐标转换为token索引 (从二维到一维)
        # 注意：我们假设第一个token是[CLS]，所以图像tokens从索引1开始
        idx00 = y0 * self.grid_size + x0 + 1
        idx01 = y1 * self.grid_size + x0 + 1
        idx10 = y0 * self.grid_size + x1 + 1
        idx11 = y1 * self.grid_size + x1 + 1
        
        # 收集所有位置的特征
        image_tokens_flat = image_tokens.reshape(batch_size * image_tokens.size(1), dim)
        
        # 为每个点收集4个相邻位置的特征
        features = []
        
        # 为每个批次收集特征
        for b in range(batch_size):
            # 当前批次所有点周围的四个位置
            pos00 = idx00[b]  # [num_points]
            pos01 = idx01[b]  # [num_points]
            pos10 = idx10[b]  # [num_points]
            pos11 = idx11[b]  # [num_points]
            
            # 提取特征并加权
            f00 = image_tokens[b, pos00]  # [num_points, dim]
            f01 = image_tokens[b, pos01]  # [num_points, dim]
            f10 = image_tokens[b, pos10]  # [num_points, dim]
            f11 = image_tokens[b, pos11]  # [num_points, dim]
            
            # 应用权重
            w = Wij[b]  # [num_points, 4]
            weighted_feat = (w[:, 0:1] * f00 + w[:, 1:2] * f01 + 
                             w[:, 2:3] * f10 + w[:, 3:4] * f11)
            
            features.append(weighted_feat)
        
        # 将所有批次的特征堆叠在一起
        features = torch.stack(features)  # [batch_size, num_points, dim]
        
        return features
    
    def forward(self, image_tokens, prompt_tokens):
        b, n, c = image_tokens.shape
        p_n = prompt_tokens.shape[1]
        h = self.heads
        
        # 生成查询、键和值
        q = self.to_q(prompt_tokens)  # [b, p_n, inner_dim]
        q = rearrange(q, 'b n (h d) -> b h n d', h=h)
        
        v = self.to_v(image_tokens)  # [b, n, inner_dim]
        v = rearrange(v, 'b n (h d) -> b h n d', h=h)
        
        # 计算偏移量和可变形点位置
        all_deform_points = []
        
        for i in range(p_n):
            # 预测当前提示token的偏移量
            offsets = self.offset_predictor(prompt_tokens[:, i])  # [b, 18]
            offsets = offsets.view(b, self.K, 2)  # [b, 9, 2] - 9个点，每个点(x,y)偏移
            
            # 计算基准位置 - 假设每个提示token对应图像网格中的一个位置
            base_y = torch.tensor([(i // self.grid_size)], device=offsets.device).expand(b, 1)
            base_x = torch.tensor([(i % self.grid_size)], device=offsets.device).expand(b, 1)
            base_pos = torch.cat([base_x, base_y], dim=1).unsqueeze(1)  # [b, 1, 2]
            
            # 计算可变形点
            deform_points = base_pos + offsets  # [b, 9, 2]
            all_deform_points.append(deform_points)
        
        # 处理所有提示
        outputs = []
        
        for i in range(p_n):
            # 当前提示的查询和可变形点
            prompt_q = q[:, :, i:i+1, :]  # [b, h, 1, d]
            deform_points = all_deform_points[i]  # [b, 9, 2]
            
            # 使用双线性插值获取可变形点的特征
            deform_feats = self.bilinear_interpolate(image_tokens, deform_points)  # [b, 9, c]
            deform_k = self.to_k(deform_feats)  # [b, 9, inner_dim]
            deform_k = rearrange(deform_k, 'b n (h d) -> b h n d', h=h)
            
            # 计算注意力
            dots = einsum('b h i d, b h j d -> b h i j', prompt_q, deform_k) * self.scale
            attn = dots.softmax(dim=-1)
            attn = self.dropout(attn)
            
            # 获取可变形点的值特征
            deform_v = self.to_v(deform_feats)  # [b, 9, inner_dim]
            deform_v = rearrange(deform_v, 'b n (h d) -> b h n d', h=h)
            
            # 应用注意力
            out = einsum('b h i j, b h j d -> b h i d', attn, deform_v)
            out = rearrange(out, 'b h n d -> b n (h d)')  # [b, 1, inner_dim]
            
            # 根据公式添加原始提示特征 P'(x,y) = softmax(qk^T/sqrt(d_k))·V + P(x,y)
            out = out + prompt_tokens[:, i:i+1]
            
            outputs.append(out)
        
        # 合并所有提示的结果
        outputs = torch.cat(outputs, dim=1)  # [b, p_n, c]
        outputs = self.to_out(outputs)
        outputs = self.dropout(outputs)
        
        return outputs


class Cross_Block(nn.Module):
    def __init__(self, config, vis):
        super(Cross_Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = CrossAttention()
        self.ffn = Mlp_small(config)

    def forward(self, kv, q):
        h = q
        q = self.attention_norm(q)
        kv = self.attention_norm(kv)
        x = self.attn(kv, q)
        x = x + h
        
        #h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        #x = x + h
        return x
        
    def load_from(self, weights, n_block):
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            self.attn.to_q.weight.copy_(query_weight)
            self.attn.to_k.weight.copy_(key_weight)
            self.attn.to_v.weight.copy_(value_weight)
            self.attn.to_out.weight.copy_(out_weight)
            self.attn.to_q.bias.copy_(query_bias)
            self.attn.to_k.bias.copy_(key_bias)
            self.attn.to_v.bias.copy_(value_bias)
            self.attn.to_out.bias.copy_(out_bias)
            # for attn
            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            print("load cross attn weight finished !!!")

class DSA_Block(nn.Module):
    def __init__(self, config, vis):
        super(DSA_Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = DeformableSpatialAlignment()
        self.ffn = Mlp_small(config)

    def forward(self, kv, q):
        h = q
        q = self.attention_norm(q)
        kv = self.attention_norm(kv)
        x = self.attn(kv, q)
        x = x + h
        
        x = self.ffn_norm(x)
        x = self.ffn(x)
        return x


class Attention(nn.Module):
    def __init__(self, config, vis):
        super(Attention, self).__init__()
        self.vis = vis
        self.num_attention_heads = config.transformer["num_heads"]
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)

        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states) # B, num_patches, head_size*num_head
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer) # B, num_head, num_patches, head_size
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer) # B, num_head, num_patches, head_size

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) # B, num_head, num_patches, num_patches
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores) # B, num_head, num_patches(query), num_patches(key)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer) # B, num_head, num_patches, head_size
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights

class InheritanceModule(nn.Module):

    def __init__(self, dim=768):
        super().__init__()
        self.mlp1 = nn.Linear(dim, dim // 2)
        self.mlp2 = nn.Linear(dim // 2, dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        
    def forward(self, x):
        # 实现 F(·) = LN(MLP(GELU(MLP(·))))
        x = self.mlp1(x)
        x = torch.nn.functional.gelu(x)
        x = self.mlp2(x)
        x = self.norm(x)
        return x


class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# to down prompt dim if need
class Mlp_small(nn.Module):
    def __init__(self, config):
        super(Mlp_small, self).__init__()
        self.fc1 = Linear(768, 8) # can be 8,32
        self.fc2 = Linear(8, 768) # can be 8,32
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Embeddings(nn.Module):

    def __init__(self, config, img_size, in_channels=3):
        super(Embeddings, self).__init__()
        self.hybrid = None
        img_size = _pair(img_size)

        if config.patches.get("grid") is not None:
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers,
                                         width_factor=config.resnet.width_factor)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches+1, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])
        
        # val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + config.hidden_size))  # noqa
        self.inner_dim = 8 # can be 8,32
        self.ppt = nn.Parameter(torch.zeros(1, n_patches+1, self.inner_dim))  # deep form 6-layers config.hidden_size
        trunc_normal_(self.ppt, std=0.02)
        self.ppt_proj = nn.Linear(self.inner_dim,768)
        nn.init.xavier_uniform_(self.ppt_proj.weight)
        nn.init.normal_(self.ppt_proj.bias, std=1e-6)
        # nn.init.uniform_(self.ppt, -val, val)

    def forward(self, x):
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)

        if self.hybrid:
            x = self.hybrid_model(x)
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        x = torch.cat((cls_tokens, x), dim=1)
        # p = torch.cat((cls_tokens, self.ppt.expand(B, -1, -1)), dim=1)

        embeddings = x + self.position_embeddings
        p = self.ppt_proj(self.ppt).expand(B, -1, -1) + self.position_embeddings # init prompt 0
        embeddings = self.dropout(embeddings)
        p = self.dropout(p)
        return embeddings, p


class Block(nn.Module):
    def __init__(self, config, vis):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config, vis)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h
        
        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights

    def load_from(self, weights, n_block):
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))

class Encoder(nn.Module):
    def __init__(self, config, vis):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ic_module = InternalCorrelation(config.hidden_size)
        
        # 确保初始化self.layer
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis)
            self.layer.append(copy.deepcopy(layer))

        self.add_scale = 0.1 # para that adapt to branch, vision usually 0.1 is good.
        self.inter_dim = 8 # can tune to best

        # 全局提示词参数
        self.num_global_prompts = 8  # 全局提示词数量M
        self.global_prompts = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.num_global_prompts, config.hidden_size))
            for _ in range(config.transformer["num_layers"])
        ])
        
        # 继承机制模块
        self.inheritance_modules = nn.ModuleList([
            InheritanceModule(config.hidden_size)
            for _ in range(config.transformer["num_layers"] - 1)  # 第一层没有前一层
        ])
        
        # 平衡权重参数
        self.lambda_weight = nn.Parameter(torch.ones(1) * 0.5)  # λ参数
        self.alpha_weight = nn.Parameter(torch.ones(1) * 0.5)   # α参数

        # 初始化全局提示词
        for i in range(config.transformer["num_layers"]):
            trunc_normal_(self.global_prompts[i], std=0.02)
        
        
        self.dsa_blocks = nn.ModuleList()  # 浅层使用DSA (0-7层)
        for _ in range(8):
            layer = DSA_Block(config, vis)
            self.dsa_blocks.append(copy.deepcopy(layer))

        self.rsa_blocks = nn.ModuleList()  # 深层将使用RSA (8-11层)
        for _ in range(4):
            layer = Cross_Block(config, vis)  # 暂时用原来的Cross_Block
            self.rsa_blocks.append(copy.deepcopy(layer))
        
        # for deep prompt add scale to new prompt  2
        self.cross_conv = nn.Parameter(torch.zeros([2, 768]))
        nn.init.normal_(self.cross_conv, std=.02)
        
        # add deep prompt 2
        self.deep_ppt = nn.Parameter(torch.zeros(2, 1, 197, self.inter_dim)) # car is 1 other is 2
        self.deep_proj = nn.ModuleList()
        for _ in range(2):
            layer = nn.Linear(self.inter_dim,768)
            self.deep_proj.append(copy.deepcopy(layer))
            
        # init new prompt
        trunc_normal_(self.deep_ppt, std=0.02)
        for i in range(2):
            nn.init.xavier_uniform_(self.deep_proj[i].weight)
            nn.init.normal_(self.deep_proj[i].bias, std=1e-6)



    def forward(self, hidden_states, prompt_states):
        attn_weights = []
        
        prompt_list = [4, 8]
        b2p_list = [0, 4, 8]
        p2b_list = [1, 2, 3, 5, 6, 7, 9, 10, 11]
        
        # 存储每层的全局提示词
        global_prompt_states = []
        prev_global_prompt = None
        
        for i in range(12):
            # 处理全局提示词
            batch_size = hidden_states.shape[0]
            current_global_prompt = self.global_prompts[i].expand(batch_size, -1, -1)
            
            if i > 0:
                # 应用继承机制
                inheritance_module = self.inheritance_modules[i-1]
                prev_processed = inheritance_module(prev_global_prompt)
                
                # P_trans可以是从局部提示词转换而来的
                p_trans = prompt_states.mean(dim=1, keepdim=True).expand(-1, self.num_global_prompts, -1)
                
                # 应用公式(11)
                lambda_val = torch.sigmoid(self.lambda_weight)
                alpha_val = torch.sigmoid(self.alpha_weight)
                current_global_prompt = (lambda_val * prev_processed + 
                                        alpha_val * p_trans + 
                                        (1 - lambda_val - alpha_val) * current_global_prompt)
            
            # 记录局部提示词和全局提示词的原始大小
            local_prompt_size = prompt_states.size(1)
            global_prompt_size = current_global_prompt.size(1)
            
            # 将全局提示词与局部提示词合并，一起输入Transformer进行交互
            combined_prompt = torch.cat([prompt_states, current_global_prompt], dim=1)
            combined_prompt, _ = self.layer[i](combined_prompt)
            
            # 交互后分离
            prompt_states = combined_prompt[:, :local_prompt_size, :]
            current_global_prompt = combined_prompt[:, local_prompt_size:local_prompt_size+global_prompt_size, :]
            
            # 存储当前层的全局提示词，用于下一层
            prev_global_prompt = current_global_prompt
            global_prompt_states.append(current_global_prompt)
            
            # 处理局部提示词和图像特征
            if i < 8:
                if i in p2b_list:
                    fusion_states = self.dsa_blocks[i](prompt_states, hidden_states)
                    hidden_states, weights = self.layer[i](hidden_states)
                    hidden_states = hidden_states + fusion_states * self.add_scale
                else:
                    fusion_states = self.dsa_blocks[i](hidden_states, prompt_states)
                    if i in prompt_list:
                        bs = prompt_states.shape[0]
                        inner_states, _ = self.layer[i](self.deep_proj[i//4-1](self.deep_ppt[i//4-1]).expand(bs, -1, -1))
                        prompt_states = prompt_states + inner_states * self.cross_conv[i//4-1]
                    
                    hidden_states, weights = self.layer[i](hidden_states)
                    prompt_states = prompt_states + fusion_states * self.add_scale
                
                # 应用IC模块
                prompt_states = self.ic_module(prompt_states)
                
                if self.vis:
                    attn_weights.append(weights)
            else:
                idx = i - 8
                if i in p2b_list:
                    fusion_states = self.rsa_blocks[idx](prompt_states, hidden_states)
                    hidden_states, weights = self.layer[i](hidden_states)
                    hidden_states = hidden_states + fusion_states * self.add_scale
                else:
                    fusion_states = self.rsa_blocks[idx](hidden_states, prompt_states)
                    if i in prompt_list:
                        bs = prompt_states.shape[0]
                        inner_states, _ = self.layer[idx](self.deep_proj[idx//4-1](self.deep_ppt[idx//4-1]).expand(bs, -1, -1))
                        prompt_states = prompt_states + inner_states * self.cross_conv[idx//4-1]
                    
                    hidden_states, weights = self.layer[i](hidden_states)
                    prompt_states = prompt_states + fusion_states * self.add_scale
                
                # 应用IC模块
                prompt_states = self.ic_module(prompt_states)
                
                if self.vis:
                    attn_weights.append(weights)
        
        # 最终层归一化
        encoded = self.encoder_norm(hidden_states)
        encoded_2 = self.encoder_norm(prompt_states)
        final_global_prompt = global_prompt_states[-1].mean(dim=1)  # [B, D]
        
        return encoded, attn_weights, encoded_2, final_global_prompt


    def forward_cls_layerwise(self, hidden_states):
        # hidden_states: B, 1+n_patches, dim
        print("do encoder forward cls --------------------")
        if hidden_states.size(0) != 1:
            raise ValueError('not support batch-wise cls forward yet')
        
        cls_embeds = []
        cls_embeds.append(hidden_states[0][0])
        for i,layer_block in enumerate(self.layer):
            hidden_states, _ = layer_block(hidden_states)
            if i < len(self.layer)-1:
                cls_embeds.append(hidden_states[0][0])
        encoded = self.encoder_norm(hidden_states)
        cls_embeds.append(hidden_states[0][0])

        cls_embeds = torch.stack(cls_embeds) # 12, dim
        return cls_embeds


class Transformer(nn.Module):
    def __init__(self, config, img_size, vis):
        super(Transformer, self).__init__()
        self.embeddings = Embeddings(config, img_size=img_size)
        self.encoder = Encoder(config, vis)

    def forward(self, input_ids):
        embedding_output, p = self.embeddings(input_ids)
        encoded, attn_weights, encoded_2, global_prompt = self.encoder(embedding_output, p)
        return encoded, attn_weights, encoded_2, global_prompt
    
    def forward_cls_layerwise(self, input_ids):
        print("do this transformer part -----------------------")
        embedding_output = self.embeddings(input_ids)

        cls_embeds = self.encoder.forward_cls_layerwise(embedding_output)
        return cls_embeds


class VisionTransformer(nn.Module):
    def __init__(
        self, model_type,
        img_size=224, num_classes=21843, vis=False
    ):
        super(VisionTransformer, self).__init__()
        config = CONFIGS[model_type]
        self.num_classes = num_classes
        self.classifier = config.classifier

        self.transformer = Transformer(config, img_size, vis)
        self.head = Linear(config.hidden_size, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x, vis=False):
        x, attn_weights, ppt, global_ppt = self.transformer(x)
        logits = self.head(x[:, 0])
        # logits = self.head(x[:, 1:].mean(dim=1))

        if not vis:
            return logits, ppt[:, 0], global_ppt
            # return logits, ppt[:, 1:].mean(dim=1), global_ppt.mean(dim=1)
            
        print("return logits and attention --------------------")
        return logits, attn_weights # attn_weights: num_layers, B, num_head, num_patches, num_patches

    
    def forward_cls_layerwise(self, x):
        print("do this vit part -----------------------")
        cls_embeds = self.transformer.forward_cls_layerwise(x)
        return cls_embeds

    def load_from(self, weights):
        with torch.no_grad():
            self.transformer.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))
            self.transformer.embeddings.cls_token.copy_(np2th(weights["cls"]))
            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.transformer.embeddings.position_embeddings
            if posemb.size() == posemb_new.size():
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                logger.info("load_pretrained: resized variant: %s to %s" % (posemb.size(), posemb_new.size()))
                ntok_new = posemb_new.size(1)

                if self.classifier == "token":
                    posemb_tok, posemb_grid = posemb[:, :1], posemb[0, 1:]
                    ntok_new -= 1
                else:
                    posemb_tok, posemb_grid = posemb[:, :0], posemb[0]

                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print('load_pretrained: grid-size from %s to %s' % (gs_old, gs_new))
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)

                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = np.concatenate([posemb_tok, posemb_grid], axis=1)
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            # for bname, block in self.transformer.encoder.named_children():
            #     if bname == 'cross_conv' or bname == 'encoder_norm_2' or bname == 'deep_ppt' or bname == 'deep_proj':
            #         pass
            #     else:
            #         for uname, unit in block.named_children():
            #             # print(uname, unit)
            #             unit.load_from(weights, n_block=uname)

            for bname, block in self.transformer.encoder.named_children():
                # 跳过新添加的TVPF组件
                if bname in ['cross_conv', 'encoder_norm_2', 'deep_ppt', 'deep_proj', 'global_prompts', 
                            'inheritance_modules', 'lambda_weight', 'alpha_weight', 'ic_module']:
                    continue
                for uname, unit in block.named_children():
                    # 检查组件是否有load_from方法
                    if hasattr(unit, 'load_from'):
                        unit.load_from(weights, n_block=uname)

            if self.transformer.embeddings.hybrid:
                self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(np2th(weights["conv_root/kernel"], conv=True))
                gn_weight = np2th(weights["gn_root/scale"]).view(-1)
                gn_bias = np2th(weights["gn_root/bias"]).view(-1)
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)

                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(weights, n_block=bname, n_unit=uname)


def np2th(weights, conv=False):

    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class StdConv2d(nn.Conv2d):

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)


def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


class PreActBottleneck(nn.Module):

    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout//4

        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)  # Original code has it on conv1!!
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)

        if (stride != 1 or cin != cout):
            # Projection also with pre-activation according to paper.
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):

        # Residual branch
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)

        # Unit's branch
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))

        y = self.relu(residual + y)
        return y

    def load_from(self, weights, n_block, n_unit):
        conv1_weight = np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True)
        conv2_weight = np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True)
        conv3_weight = np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True)

        gn1_weight = np2th(weights[pjoin(n_block, n_unit, "gn1/scale")])
        gn1_bias = np2th(weights[pjoin(n_block, n_unit, "gn1/bias")])

        gn2_weight = np2th(weights[pjoin(n_block, n_unit, "gn2/scale")])
        gn2_bias = np2th(weights[pjoin(n_block, n_unit, "gn2/bias")])

        gn3_weight = np2th(weights[pjoin(n_block, n_unit, "gn3/scale")])
        gn3_bias = np2th(weights[pjoin(n_block, n_unit, "gn3/bias")])

        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)

        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))

        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))

        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))

        if hasattr(self, 'downsample'):
            proj_conv_weight = np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True)
            proj_gn_weight = np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")])
            proj_gn_bias = np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")])

            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))


class ResNetV2(nn.Module):


    def __init__(self, block_units, width_factor):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width

        # The following will be unreadable if we split lines.
        # pylint: disable=line-too-long
        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))

        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width*4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*4, cout=width*4, cmid=width)) for i in range(2, block_units[0] + 1)],
                ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*4, cout=width*8, cmid=width*2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*8, cout=width*8, cmid=width*2)) for i in range(2, block_units[1] + 1)],
                ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*8, cout=width*16, cmid=width*4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*16, cout=width*16, cmid=width*4)) for i in range(2, block_units[2] + 1)],
                ))),
        ]))

    def forward(self, x):
        x = self.root(x)
        x = self.body(x)
        return x

class InternalCorrelation(nn.Module):

    def __init__(self, dim=768, prompt_size=14):
        super().__init__()
        self.norm = LayerNorm(dim, eps=1e-6)
        self.prompt_size = prompt_size  # 假设提示词是一个prompt_size x prompt_size的网格
        
    def forward(self, prompt_map):

        B, N, D = prompt_map.shape
        
        # 检查输入形状是否符合预期
        if N != self.prompt_size * self.prompt_size:
            # 如果不符合预期，直接返回输入
            return prompt_map
        
        # 如果形状符合预期，进行原始的处理
        H = W = self.prompt_size
        
        # 应用层归一化
        x = self.norm(prompt_map)
        
        # 将提示词重塑为二维网格
        x_grid = x.view(B, H, W, D)
        
        # 准备相似度矩阵
        similarity_matrix = torch.zeros(B, N, 9).to(x.device)  # 每个token与自己和8个邻居的相似度
        
        # 归一化特征向量以计算余弦相似度
        x_norm = F.normalize(x, p=2, dim=-1)
        
        # 为了处理边界情况，我们对特征图进行填充
        x_grid_padded = F.pad(x_grid, (0, 0, 1, 1, 1, 1), mode='constant')
        x_norm_grid = F.normalize(x_grid_padded, p=2, dim=-1)
        
        # 计算每个token与其邻居的相似度
        idx = 0
        for i in range(H):
            for j in range(W):
                # 当前token在填充后的网格中的位置
                i_pad = i + 1
                j_pad = j + 1
                
                # 中心token的特征
                center = x_norm_grid[:, i_pad, j_pad, :].unsqueeze(1)  # [B, 1, D]
                
                # 收集中心token和其8个邻居
                neighbors = []
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        neighbors.append(x_norm_grid[:, i_pad+di, j_pad+dj, :].unsqueeze(1))  # [B, 1, D]
                
                # 将邻居连接起来
                neighbors = torch.cat(neighbors, dim=1)  # [B, 9, D]
                
                # 计算余弦相似度
                sim = torch.bmm(center, neighbors.transpose(1, 2)).squeeze(1)  # [B, 9]
                
                # 存储相似度
                similarity_matrix[:, idx, :] = sim
                idx += 1
        
        # 应用Softmax得到权重矩阵
        weights = F.softmax(similarity_matrix, dim=-1)  # [B, N, 9]
        
        # 准备更新后的提示词
        updated_prompt = torch.zeros_like(prompt_map)
        
        # 使用权重更新提示词
        idx = 0
        for i in range(H):
            for j in range(W):
                i_pad = i + 1
                j_pad = j + 1
                
                # 收集中心token和其8个邻居的特征
                neighbor_features = []
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        neighbor_features.append(x_grid_padded[:, i_pad+di, j_pad+dj, :].unsqueeze(1))  # [B, 1, D]
                
                # 将邻居特征连接起来
                neighbor_features = torch.cat(neighbor_features, dim=1)  # [B, 9, D]
                
                # 使用权重更新当前token
                w = weights[:, idx, :].unsqueeze(1)  # [B, 1, 9]
                updated_prompt[:, idx, :] = torch.bmm(w, neighbor_features).squeeze(1)  # [B, D]
                idx += 1
        
        return updated_prompt
