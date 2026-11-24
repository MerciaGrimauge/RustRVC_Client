"""HuBERT Base in plain PyTorch, using the same parameter names as fairseq's hubert_base.pt.

Returns the output of transformer layer 12 (768 dims), which is what RVC v2 uses as content features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, s, group_norm):
        super().__init__()
        mods = [nn.Conv1d(cin, cout, k, s, bias=False), nn.Identity()]
        if group_norm:
            mods.append(nn.GroupNorm(cout, cout, affine=True))
        self.mods = nn.ModuleList(mods)
        self.group_norm = group_norm

    def forward(self, x):
        x = self.mods[0](x)
        if self.group_norm:
            x = self.mods[2](x)
        return F.gelu(x)


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        spec = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2
        layers, cin = [], 1
        for i, (c, k, s) in enumerate(spec):
            layers.append(ConvLayer(cin, c, k, s, group_norm=(i == 0)))
            cin = c
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, x):  # x: (B, T)
        x = x.unsqueeze(1)
        for layer in self.conv_layers:
            x = layer(x)
        return x  # (B, 512, T')


class PosConv(nn.Module):
    """Conv1d with weight_norm(dim=2); the weight is computed from g and v."""

    def __init__(self, dim=768, k=128, groups=16):
        super().__init__()
        self.weight_g = nn.Parameter(torch.ones(1, 1, k))
        self.weight_v = nn.Parameter(torch.zeros(dim, dim // groups, k))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.k, self.groups = k, groups

    def weight(self):
        v = self.weight_v
        norm = v.pow(2).sum(dim=(0, 1), keepdim=True).sqrt()
        return self.weight_g * v / norm

    def forward(self, x):  # (B, C, T)
        x = F.conv1d(x, self.weight(), self.bias, padding=self.k // 2, groups=self.groups)
        x = x[:, :, :-1]  # drop the extra frame produced by the even kernel size (SamePad)
        return F.gelu(x)


class SelfAttention(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):  # (B, T, C)
        b, t, c = x.shape
        h = self.heads
        q = self.q_proj(x).view(b, t, h, c // h).transpose(1, 2)
        k = self.k_proj(x).view(b, t, h, c // h).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, c // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, c))


class EncoderLayer(nn.Module):
    def __init__(self, dim=768, ffn=3072, heads=12):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x):  # post-LN
        x = self.self_attn_layer_norm(x + self.self_attn(x))
        x = self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))
        return x


class Encoder(nn.Module):
    def __init__(self, layers=12):
        super().__init__()
        self.pos_conv = nn.ModuleList([PosConv()])
        self.layer_norm = nn.LayerNorm(768)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(layers)])

    def forward(self, x, output_layer=12):
        x = x + self.pos_conv[0](x.transpose(1, 2)).transpose(1, 2)
        x = self.layer_norm(x)  # layer_norm_first=False: one LayerNorm before the layers
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 == output_layer:
                break
        return x


class HubertBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = FeatureExtractor()
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 768)
        self.encoder = Encoder()

    def forward(self, wav16k, output_layer: int = 12):  # (B, T) -> (B, T/320, 768)
        x = self.feature_extractor(wav16k).transpose(1, 2)
        x = self.post_extract_proj(self.layer_norm(x))
        return self.encoder(x, output_layer)


def load_from_fairseq_state(sd):
    """Build the model from a fairseq state_dict.

    The training-only tensors (mask_emb, label_embs_concat, final_proj) are not used.
    """
    model = HubertBase()
    mapped = {}
    for k, v in sd.items():
        if k in ("mask_emb", "label_embs_concat") or k.startswith("final_proj."):
            continue
        parts = k.split(".")
        if parts[0] == "feature_extractor":
            # feature_extractor.conv_layers.N.0 / N.2 -> feature_extractor.conv_layers.N.mods.0 / mods.2
            parts.insert(3, "mods")
        mapped[".".join(parts)] = v.float()
    model.load_state_dict(mapped, strict=True)
    return model
