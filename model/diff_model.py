import torch
import torch.nn as nn
import numpy as np
import math
import einops
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
import sys
import torch.nn.functional as F
from preprocess.utils import pca_with_torch


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):

        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLUFFN(nn.Module):

    def __init__(self, dim: int, hidden_dim: int, drop=0.0, bias=True):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class SinusoidalPosEmb(nn.Module):

    def __init__(self, dim, scale=1.0):
        super().__init__()
        self.dim = dim
        self.scale = scale
    
    def forward(self, coords):

        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size, n_spots, coord_dim = coords.shape
        half_dim = self.dim // 2
        emb = coords.new_zeros(batch_size, n_spots, self.dim)
        

        freq = torch.exp(
            -math.log(self.scale * math.pi) * torch.arange(half_dim, device=coords.device, dtype=coords.dtype)
            / half_dim
        )

        for i in range(coord_dim):
            args = coords[:, :, i:i+1] * freq[None, None, :]  # (batch, n_spots, half_dim)
            emb[:, :, half_dim*i:half_dim*(i+1)] = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        if squeeze_output:
            emb = emb.squeeze(0)
        return emb


class GaussianKernelPosEncoder(nn.Module):

    def __init__(self, coord_dim=2, hidden_size=512, num_kernels=32):
        super().__init__()
        self.num_kernels = num_kernels
        self.centers = nn.Parameter(torch.empty(num_kernels, coord_dim))
        nn.init.uniform_(self.centers, -0.5, 0.5)
        self.log_scales = nn.Parameter(torch.zeros(num_kernels))
        self.kernel_proj = nn.Sequential(
            nn.Linear(num_kernels * coord_dim, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, hidden_size)
        )
        self.shift_layer = nn.Linear(hidden_size, hidden_size)

    def forward(self, coords):

        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        center_expanded = self.centers.unsqueeze(0).unsqueeze(0)
        scale_expanded = self.log_scales.exp().unsqueeze(0).unsqueeze(0)

        coords_expanded = coords.unsqueeze(2)
        diff = coords_expanded - center_expanded
        dist_sq = diff.pow(2).sum(dim=-1)
        kernel = torch.exp(-dist_sq / (2 * scale_expanded.pow(2)))

        kernel_expanded = kernel.unsqueeze(-1).expand(-1, -1, -1, 2).reshape(*kernel.shape[:2], -1)
        emb = self.kernel_proj(kernel_expanded)

        if squeeze_output:
            emb = emb.squeeze(0)
        return emb

    def get_shift(self, coords):

        emb = self.forward(coords)
        return self.shift_layer(emb.mean(dim=1))


class SpatialPosEncoder(nn.Module):

    def __init__(self, coord_dim=2, hidden_size=512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(coord_dim, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, hidden_size)
        )
    
    def forward(self, coords):

        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        emb = self.proj(coords)
        
        if squeeze_output:
            emb = emb.squeeze(0)
        return emb


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class SelfAttention2(nn.Module):
    def __init__(self, feature_dim, hidden_size):
        super(SelfAttention2, self).__init__()
        self.key = nn.Linear(feature_dim, feature_dim)
        self.query = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.out = nn.Linear(feature_dim, hidden_size)

    def forward(self, x):
        K = self.key(x)  # [batch_size, n_samples, features]
        Q = self.query(x)  # [batch_size, n_samples, features]
        V = self.value(x)  # [batch_size, n_samples, features]

        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(K.size(-1), dtype=torch.float32))
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)  # [batch_size, n_samples, features]
        output = attention_output.mean(dim=1)  # [batch_size, features]

        return self.out(output)
class Attention2(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):


        B, D = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, D // self.num_heads)
        qkv = qkv.permute(1, 0, 2, 3)  # (3, batch, num_heads, head_dim)
        q, k, v = qkv.unbind(0)  # 每个都是 (batch, num_heads, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (batch, num_heads, head_dim, head_dim)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, D)  # (batch, dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, k, v):

        B, D = x.shape
        q = self.q_proj(x).reshape(B, self.num_heads, D // self.num_heads)
        k = self.k_proj(k).reshape(B, self.num_heads, D // self.num_heads)
        v = self.v_proj(v).reshape(B, self.num_heads, D // self.num_heads)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, D)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def modulate(x, shift, scale):

    if x.dim() == 1:
        x = x.unsqueeze(0)
    res = x * (1 + scale) + shift
    return res


class TimestepEmbedder(nn.Module):


    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):

        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)

        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):

        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class CrossDiTblock(nn.Module):

    def __init__(self,
                 feature_dim=2000,
                 mlp_ratio=4.0,
                 num_heads=10,
                 **kwargs) -> None:
        super().__init__()

        # RMSNorm
        self.norm1 = RMSNorm(feature_dim, eps=1e-6)
        self.norm2 = RMSNorm(feature_dim, eps=1e-6)
        self.norm3 = RMSNorm(feature_dim, eps=1e-6)
        

        self.attn = Attention2(feature_dim, num_heads=num_heads, qkv_bias=True, **kwargs)
        self.cross_attn = CrossAttention(feature_dim, num_heads=num_heads, qkv_bias=True, **kwargs)

        # SwiGLUFFN
        mlp_hidden_dim = int(feature_dim * mlp_ratio)
        self.mlp = SwiGLUFFN(feature_dim, mlp_hidden_dim)


        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(feature_dim, 6 * feature_dim, bias=True)
        )

    def forward(self, x, c, y_cross=None):

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        

        if y_cross is not None:
            x = x + self.cross_attn(modulate(self.norm2(x), shift_msa, scale_msa), y_cross, y_cross)
        

        x = x + gate_mlp * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x


class DiTblock(nn.Module):

    def __init__(self,
                 feature_dim=2000,
                 mlp_ratio=4.0,
                 num_heads=10,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 **kwargs) -> None:
        super().__init__()


        self.norm1 = RMSNorm(feature_dim, eps=1e-6)
        self.norm2 = RMSNorm(feature_dim, eps=1e-6)

        self.attn = Attention2(feature_dim, num_heads=num_heads, qkv_bias=True, **kwargs)

        mlp_hidden_dim = int(feature_dim * mlp_ratio)
        self.mlp = SwiGLUFFN(feature_dim, mlp_hidden_dim, drop=proj_drop)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(feature_dim, 6 * feature_dim, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):

    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_size, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x




BaseBlock = {'dit': DiTblock,
             'cross_dit': CrossDiTblock}

class UNet(nn.Module):
    def __init__(self, in_features, out_features):
        super(UNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True)
        )
        self.middle = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_features)
        )

    def forward(self, x):
        x1 = self.encoder(x)
        x2 = self.middle(x1)
        x3 = self.decoder(x2)
        return x3



class DiT_diff(nn.Module):
    def __init__(self,
                 st_input_size,
                 condi_input_size,
                 hidden_size,
                 depth,
                 dit_type,
                 num_heads,
                 classes,
                 pca_dim,
                 gene_num,
                 mlp_ratio=4.0,
                 pos_encoder_type='mlp',
                 pos_num_kernels=32,
                 **kwargs) -> None:
        super().__init__()

        self.st_input_size = st_input_size
        self.condi_input_size = condi_input_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.classes = classes
        self.mlp_ratio = mlp_ratio
        self.dit_type = dit_type
        self.pca_dim = pca_dim
        self.gene_num = gene_num
        self.pos_encoder_type = pos_encoder_type
        self.in_layer = nn.Sequential(
            nn.Linear(st_input_size, hidden_size),
            # nn.Dropout(p=0.5)
        )
        self.x_in_layer = nn.Sequential(
            nn.Linear(condi_input_size, hidden_size)
        )
        self.cond_layer = nn.Sequential(
            nn.Linear(self.condi_input_size, hidden_size),
            # nn.Dropout(p=0.5)
        )

        self.cond_layer_atten= SelfAttention2(self.condi_input_size, self.hidden_size)
        self.cond_layer_mlp = SimpleMLP(self.gene_num, self.hidden_size, self.hidden_size*2)
        # celltype emb
        self.condi_emb = nn.Embedding(classes, hidden_size)
        self.unet = UNet(in_features=hidden_size * 2, out_features=self.st_input_size)
        # time emb
        self.time_emb = TimestepEmbedder(hidden_size=self.hidden_size *2)

        if pos_encoder_type == 'gaussian_kernel':
            self.pos_encoder = GaussianKernelPosEncoder(
                coord_dim=2, hidden_size=self.hidden_size, num_kernels=pos_num_kernels)
        elif pos_encoder_type == 'sinusoidal':
            self.pos_encoder = SinusoidalPosEmb(dim=self.hidden_size)
        else:
            self.pos_encoder = SpatialPosEncoder(coord_dim=2, hidden_size=self.hidden_size)

        self.pos_to_cond = nn.Linear(self.hidden_size, self.hidden_size * 2)

        self.blks = nn.ModuleList([
            BaseBlock[dit_type](self.hidden_size * 2, mlp_ratio=self.mlp_ratio, num_heads=self.num_heads) for _ in
            range(self.depth)
        ])

        self.cond_encoder = nn.Linear(self.gene_num, self.hidden_size * 2)

        self.out_layer = FinalLayer(self.hidden_size*2, self.st_input_size)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        nn.init.normal_(self.condi_emb.weight, std=0.02)

        nn.init.normal_(self.time_emb.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_emb.mlp[2].weight, std=0.02)

        if self.dit_type in ['dit', 'cross_dit']:
            for block in self.blks:
                nn.init.xavier_uniform_(block.adaLN_modulation[-1].weight)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.xavier_uniform_(self.out_layer.adaLN_modulation[-1].weight)
        nn.init.constant_(self.out_layer.adaLN_modulation[-1].bias, 0)
        nn.init.xavier_uniform_(self.out_layer.linear.weight)
        nn.init.zeros_(self.out_layer.linear.bias)

    def load_state_dict_compat(self, state_dict):

        old_proj_keys = [k for k in state_dict if k.startswith('pos_encoder.proj.')]
        new_proj_keys = [k for k in state_dict if k.startswith('pos_encoder.kernel_proj.')]

        if old_proj_keys and not new_proj_keys and self.pos_encoder_type == 'gaussian_kernel':
            proj_remap = {}
            for k in old_proj_keys:
                new_k = k.replace('pos_encoder.proj.', 'pos_encoder.kernel_proj.')
                if new_k in state_dict:
                    continue
                proj_remap[k] = new_k
            for old_k, new_k in proj_remap.items():
                state_dict[new_k] = state_dict.pop(old_k)

        if not old_proj_keys and not new_proj_keys and self.pos_encoder_type == 'gaussian_kernel':
            pass

        self.load_state_dict(state_dict, strict=False)

    def forward(self, x, x_hat, t, y, coords=None, **kwargs):

        x = x.float()
        x_hat = x_hat.float()
        batch_size = x.shape[0]
        
        # x_hat: (batch, cell_num) -> (batch, hidden_size)
        x_hat = self.x_in_layer(x_hat)
        
        # t: (batch,) -> (batch, hidden_size*2)
        t = self.time_emb(t)
        

        y_mean = y.mean(dim=0)
        y_expanded = y_mean.unsqueeze(0).expand(batch_size, -1)  # (batch, gene_num)
        x_cond = self.cond_layer_mlp(y_expanded)  # (batch, gene_num) -> (batch, hidden_size*2)

        y_cross = self.cond_encoder(y_expanded)  # (batch, hidden_size*2)

        pos_emb_for_cond = None
        if coords is not None:
            coords_expanded = coords.unsqueeze(0).expand(batch_size, -1, -1)  # (batch, spot_num, 2)
            if self.pos_encoder_type == 'gaussian_kernel':
                pos_flat = self.pos_encoder.get_shift(coords_expanded)       # (batch, hidden_size)
            else:
                pos_emb = self.pos_encoder(coords_expanded)                   # (batch, spot_num, hidden_size)
                pos_flat = pos_emb.mean(dim=1)                               # (batch, hidden_size)
            pos_emb_for_cond = self.pos_to_cond(pos_flat)                   # (batch, hidden_size*2)

        c = t + x_cond
        if pos_emb_for_cond is not None:
            c = c + pos_emb_for_cond

        # x: (batch, spot_num) -> (batch, hidden_size)
        x = self.in_layer(x)

        # concat: (batch, hidden_size*2)
        x = torch.cat([x, x_hat], dim=1)

        for blk in self.blks:
            if self.dit_type == 'cross_dit':
                x = blk(x, c, y_cross)  # CrossDiTblock: (x, adaLN_context, cross_attention_kv)
            else:
                x = blk(x, c)
        x = self.out_layer(x, c)
        return x
