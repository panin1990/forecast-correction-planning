"""Pure-PyTorch inference port of the SADL-released LeWM checkpoint
(HF DavidSunok/SADL, checkpoints/lewm/single_task/seed3072/tworoom).

Same API as model.py. It mirrors zju3dv/SADL@dc19e236: src/model/shared_model.py (SharedJEPA; the
predictor is SharedPredictor over SharedCore, copied to upstream/sadl_shared_model.py) and
src/model/jepa.py (encode: CLS -> projector; predict: predictor -> pred_proj, predict_residual false).
The encoder is the transformers-5 ViTModel layout (q_proj/o_proj/fc1/fc2) with the weights of the
model.py ViT port. The intent actor is not loaded: LeWM is evaluated with CEM, which does not use it.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import model as base

HERE = Path(__file__).resolve().parent / "sadl_lewm_tworoom_s3072"


class CoreBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.ModuleList([nn.LayerNorm(dim)])
        self.qkv = nn.ModuleList([nn.Linear(dim, 3 * dim)])
        self.out = nn.ModuleList([nn.Linear(dim, dim)])
        self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(),
                                               nn.Linear(4 * dim, dim))])

    def forward(self, state, action):
        # Tokens [s_0..s_T-1, a_0..a_T-1]; both modalities at time t see both modalities at <= t.
        B, T, D = state.shape
        x = torch.cat((state, action), 1)
        q, k, v = (p.reshape(B, 2 * T, self.heads, -1).transpose(1, 2)
                   for p in self.qkv[0](self.norm[0](x)).chunk(3, -1))
        t = torch.arange(T, device=x.device).repeat(2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=t[None, :] <= t[:, None])
        x = x + self.out[0](o.transpose(1, 2).reshape(B, 2 * T, D))
        x = x + self.ff[0](x)
        return x[:, :T], x[:, T:]


class SharedCore(nn.Module):
    def __init__(self, dim, depth, heads):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, 8, dim))
        self.modality = nn.Parameter(torch.zeros(2, 1, dim))
        self.blocks = nn.ModuleList(CoreBlock(dim, heads) for _ in range(depth))
        self.norm = nn.ModuleList([nn.LayerNorm(dim)])

    def forward(self, state, action):
        state = state + self.position[:, :state.shape[1]] + self.modality[0]
        action = action + self.position[:, :action.shape[1]] + self.modality[1]
        for block in self.blocks:
            state, action = block(state, action)
        return self.norm[0](state)


class SADLLeWM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg["downstream"] == "transformer_mlp" and not cfg["predict_residual"]
        e, dim = cfg["encoder"], cfg["predictor"]["input_dim"]
        self.encoder = base.ViTEncoder(e["size"], e["patch_size"], e["image_size"])
        a = cfg["action_encoder"]
        self.action_encoder = base.Embedder(a["input_dim"], a["emb_dim"], smoothed_dim=a["input_dim"])
        mlp = lambda k: base.MLP(cfg[k]["input_dim"], cfg[k]["hidden_dim"], cfg[k]["output_dim"])
        self.projector, self.pred_proj = mlp("projector"), mlp("pred_proj")
        self.shared_core = SharedCore(dim, cfg["core_depth"], cfg["core_heads"])
        self.predictor_output = nn.Linear(dim, dim)
        self.history = cfg["predictor"]["num_frames"]

    encode = base.LeWM.encode

    @torch.no_grad()
    def predict(self, z, actions):
        """z [B,T,192], actions [B,T,10] z-scored -> [B,T,192]; output t predicts frame t+1."""
        assert z.size(1) <= self.history, "trained with history 3"
        B, T, _ = z.shape
        h = self.predictor_output(self.shared_core(z, self.action_encoder(actions.float())))
        return self.pred_proj(h.reshape(B * T, -1)).reshape(B, T, -1)


VIT_RENAMES = (("encoder.layers.", "encoder.encoder.layer."),
               (".attention.q_proj.", ".attention.attention.query."),
               (".attention.k_proj.", ".attention.attention.key."),
               (".attention.v_proj.", ".attention.attention.value."),
               (".attention.o_proj.", ".attention.output.dense."),
               (".mlp.fc1.", ".intermediate.dense."),
               (".mlp.fc2.", ".output.dense."),
               ("action_encoder.base.", "action_encoder."),
               ("predictor.output.", "predictor_output."))


def read_config(path):
    """config.yaml holds only nested scalar mappings; PyYAML is not in .pilot-env."""
    root = {}
    stack = [(-1, root)]
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, value = line.strip().partition(":")
        while stack[-1][0] >= indent:
            stack.pop()
        value = value.strip()
        if not value:
            stack[-1][1][key] = child = {}
            stack.append((indent, child))
            continue
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        else:
            value = {"true": True, "false": False}.get(value, value)
        stack[-1][1][key] = value
    return root


def convert(state):
    out = {}
    for key, value in state.items():
        if key.startswith("intent_actor."):
            continue
        for old, new in VIT_RENAMES:
            key = key.replace(old, new)
        out[key] = value
    return out


def load(directory=HERE, device="cpu"):
    directory = Path(directory)
    model = SADLLeWM(read_config(directory / "config.yaml"))
    state = torch.load(directory / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(convert(state), strict=True)
    return model.to(device).eval()


def action_stats(directory=HERE):
    """Per env-action-dim mean/std (ddof 1); tile x5 over the frameskip block for the 10-dim input."""
    import json
    s = json.loads((Path(directory) / "action_stats.json").read_text())
    return torch.tensor(s["mean"]), torch.tensor(s["std"])
