"""Pure-PyTorch inference port of the public LeWM checkpoint (quentinll/lewm-*).

Sources this mirrors, so the official state dict loads with strict=True:
- encoder: HF transformers ViTModel as built by stable_pretraining.backbone.utils.vit_hf
  ("tiny": 12 layers, 3 heads, mlp 4x, LayerNorm eps 1e-12, exact GELU, qkv bias, no pooler);
- predictor/action encoder/MLPs: stable_worldmodel/wm/lewm/module.py == lucas-maes/le-wm module.py;
- encode/predict: LeWM.encode (CLS token -> projector) and LeWM.predict (predictor -> pred_proj).
Dropout layers are omitted: the model is inference-only and upstream runs them in eval mode.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
VIT_SIZES = {"tiny": (192, 12, 3)}


class ViTLayer(nn.Module):
    def __init__(self, dim, heads, eps):
        super().__init__()
        self.heads = heads
        self.layernorm_before = nn.LayerNorm(dim, eps=eps)
        self.attention = nn.Module()
        self.attention.attention = nn.Module()
        for name in ("query", "key", "value"):
            setattr(self.attention.attention, name, nn.Linear(dim, dim))
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(dim, dim)
        self.layernorm_after = nn.LayerNorm(dim, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(dim, 4 * dim)
        self.output = nn.Module()
        self.output.dense = nn.Linear(4 * dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        h = self.layernorm_before(x)
        a = self.attention.attention
        q, k, v = (getattr(a, n)(h).view(B, N, self.heads, D // self.heads).transpose(1, 2)
                   for n in ("query", "key", "value"))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.attention.output.dense(o)
        h = self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(x))))
        return x + h


class ViTEncoder(nn.Module):
    def __init__(self, size, patch_size, image_size, eps=1e-12):
        super().__init__()
        dim, depth, heads = VIT_SIZES[size]
        n = (image_size // patch_size) ** 2
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.embeddings.patch_embeddings = nn.Module()
        self.embeddings.patch_embeddings.projection = nn.Conv2d(3, dim, patch_size, patch_size)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(ViTLayer(dim, heads, eps) for _ in range(depth))
        self.layernorm = nn.LayerNorm(dim, eps=eps)

    def forward(self, pixels):
        e = self.embeddings
        x = e.patch_embeddings.projection(pixels).flatten(2).transpose(1, 2)
        # No positional interpolation: only the native resolution is accepted.
        assert x.size(1) + 1 == e.position_embeddings.size(1), "expected 224x224 input"
        x = torch.cat([e.cls_token.expand(x.size(0), -1, -1), x], 1) + e.position_embeddings
        for layer in self.encoder.layer:
            x = layer(x)
        return self.layernorm(x)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
                                 nn.GELU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        return self.net(x)


class Embedder(nn.Module):
    def __init__(self, input_dim, emb_dim, smoothed_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1)
        self.embed = nn.Sequential(nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(),
                                   nn.Linear(mlp_scale * emb_dim, emb_dim))

    def forward(self, x):
        return self.embed(self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1))


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.to_out(o.transpose(1, 2).reshape(B, T, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        # Indices 2 and 5 held Dropout upstream; keep indices so state-dict keys match.
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Identity(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class ConditionalBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head)
        self.mlp = FeedForward(dim, mlp_dim)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.adaLN_modulation(c).chunk(6, -1)
        x = x + a1 * self.attn(self.norm1(x) * (1 + g1) + s1)
        return x + a2 * self.mlp(self.norm2(x) * (1 + g2) + s2)


class Predictor(nn.Module):
    def __init__(self, num_frames, input_dim, hidden_dim, output_dim, depth, heads, mlp_dim,
                 dim_head, **_):
        super().__init__()
        assert input_dim == hidden_dim == output_dim, "projections are Identity in this checkpoint"
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_frames, input_dim))
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            ConditionalBlock(hidden_dim, heads, dim_head, mlp_dim) for _ in range(depth))
        self.transformer.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, c):
        assert x.size(1) <= self.pos_embedding.size(1), "history longer than num_frames"
        x = x + self.pos_embedding[:, :x.size(1)]
        for block in self.transformer.layers:
            x = block(x, c)
        return self.transformer.norm(x)


class LeWM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg["encoder"]
        self.encoder = ViTEncoder(e["size"], e["patch_size"], e["image_size"])
        self.predictor = Predictor(**cfg["predictor"])
        self.action_encoder = Embedder(cfg["action_encoder"]["input_dim"],
                                       cfg["action_encoder"]["emb_dim"])
        mlp = lambda k: MLP(cfg[k]["input_dim"], cfg[k]["hidden_dim"], cfg[k]["output_dim"])
        self.projector, self.pred_proj = mlp("projector"), mlp("pred_proj")

    @torch.no_grad()
    def encode(self, pixels):
        """pixels [N,3,224,224], ImageNet-normalized -> projected CLS embedding [N,192]."""
        return self.projector(self.encoder(pixels.float())[:, 0])

    @torch.no_grad()
    def predict(self, z, actions):
        """z [B,T,192], actions [B,T,10] z-scored -> [B,T,192]; output t predicts frame t+1."""
        B, T, _ = z.shape
        h = self.predictor(z, self.action_encoder(actions.float()))
        return self.pred_proj(h.reshape(B * T, -1)).reshape(B, T, -1)


def load(directory=HERE, device="cpu"):
    directory = Path(directory)
    model = LeWM(json.loads((directory / "config.json").read_text()))
    state = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
