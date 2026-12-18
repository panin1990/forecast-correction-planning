"""Independent check of the ViT encoder port (model.ViTEncoder, used by sadl_model) against
transformers.ViTModel on real TwoRoom frames. CPU, 1 thread, no downloads. Run from gap/public:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 ../../../.pilot-env/bin/python night/models/encoder_check.py

The reference is built here from ViTConfig, the way stable_pretraining.backbone.utils.vit_hf("tiny",
patch_size=14, image_size=224, pretrained=False) builds it. stable_pretraining is not installed, so the
config fields are spelled out; HF defaults cover the rest (gelu, eps 1e-12, qkv bias). The SADL key
renaming is written here again rather than imported, so a wrong mapping in sadl_model.convert would
show up as a strict-load failure or a mismatch.
"""
import numpy as np, torch, transformers
from transformers import ViTConfig, ViTModel
import model, sadl_model
from env_tworoom import TwoRoomEnv

torch.set_num_threads(1)
SEEDS = (3, 17, 130000)  # env reset seeds: three random agent/target layouts

# transformers 5 ViT names (SADL checkpoints) -> transformers 4 ViTModel names
RENAME = {'q_proj': 'attention.query', 'k_proj': 'attention.key', 'v_proj': 'attention.value',
          'o_proj': 'output.dense'}


def hf_state(raw):
    out = {}
    for k, v in raw.items():
        if not k.startswith('encoder.'):
            continue
        k = k[len('encoder.'):]
        if k.startswith('layers.'):
            _, i, *rest = k.split('.')
            name = '.'.join(rest)
            if name.startswith('attention.'):
                proj, p = name.split('.')[1:]
                name = 'attention.' + RENAME[proj] + '.' + p
            name = name.replace('mlp.fc1.', 'intermediate.dense.').replace('mlp.fc2.', 'output.dense.')
            k = f'encoder.layer.{i}.{name}'
        out[k] = v  # LeWM weights.pt already uses transformers 4 names
    return out


def reference(raw, attn):
    cfg = ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                    patch_size=14, image_size=224, attn_implementation=attn)
    m = ViTModel(cfg, add_pooling_layer=False, use_mask_token=False).eval()
    m.load_state_dict(hf_state(raw), strict=True)
    return m


def frames():
    imgs = []
    for s in SEEDS:
        e = TwoRoomEnv(); e.reset(seed=s); imgs.append(e.render())
    t = torch.tensor(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255
    mean, std = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
    return (t - mean[:, None, None]) / std[:, None, None]


@torch.inference_mode()
def main():
    x = frames()
    print('transformers', transformers.__version__, 'torch', torch.__version__, 'threads', torch.get_num_threads(),
          'frames', tuple(x.shape))
    cases = [('lewm weights.pt', 'weights.pt', model.load)] + [
        (f'sadl {s}', d + '/weights_epoch_1.pt', sadl_model.load)
        for s, d in [('3072', 'sadl_lewm_tworoom_s3072'), ('3073', 'night/models/raw/3073'),
                     ('3074', 'night/models/raw/3074')]]
    for name, path, load in cases:
        raw = torch.load(path, map_location='cpu', weights_only=True)
        port = load(path.rsplit('/', 1)[0] if '/' in path else '.')
        mine = port.encoder(x)
        z = port.encode(x)
        for attn in ('eager', 'sdpa'):
            ref = reference(raw, attn)(pixel_values=x).last_hidden_state
            zr = port.projector(ref[:, 0])
            d = (mine - ref).abs().max().item(); dc = (mine[:, 0] - ref[:, 0]).abs().max().item()
            dz = (z - zr).abs().max().item()
            print(f'{name:16s} {attn:5s} max|diff| tokens {d:.2e}  CLS {dc:.2e}  embedding {dz:.2e}  '
                  f'|CLS| {ref[:, 0].abs().max().item():.2f}  |z| {zr.abs().max().item():.2f}')
            assert dc < 1e-4 and dz < 1e-4, name
    # Negative controls on the last case: the comparison must notice a small break in the reference.
    cls = mine[:, 0]
    print(f'CLS spread across the scenes {(cls[0] - cls[1:]).abs().max().item():.2f}')
    ref = reference(raw, 'sdpa')
    ref.encoder.layer[0].intermediate.intermediate_act_fn = transformers.activations.ACT2FN['gelu_new']
    d_gelu = (cls - ref(pixel_values=x).last_hidden_state[:, 0]).abs().max().item()
    ref = reference(raw, 'sdpa'); a = ref.encoder.layer[5].attention.attention
    q = a.query.weight.clone(); a.query.weight.copy_(a.key.weight); a.key.weight.copy_(q)
    d_qk = (cls - ref(pixel_values=x).last_hidden_state[:, 0]).abs().max().item()
    print(f'control: tanh GELU in layer 0 -> CLS {d_gelu:.2e}; query<->key in layer 5 -> CLS {d_qk:.2e}')
    assert d_gelu > 1e-4 and d_qk > 1e-4


if __name__ == '__main__':
    main()
