# ViT encoder port vs transformers.ViTModel (19 Dec 2026)

**Result: the port matches.** [model.py](<../../model.py>) `ViTEncoder` is used by both `model.load` and `sadl_model.load`. On real TwoRoom frames it gives the same CLS token and the same projected embedding as HF `transformers.ViTModel` loaded with the same weights. This holds for the LeWM `weights.pt` and for SADL seeds 3072, 3073 and 3074. This lifts the "not compared to HF" caveat in [ACCESS.md](<../../ACCESS.md>) and [inventory.md](<inventory.md>), with the limits below.

## Command

From `gap/public`: CPU, 1 thread, offline, no installs and no downloads. It takes about 10 s.
```
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  ../../../.pilot-env/bin/python night/models/encoder_check.py
```
Script: [encoder_check.py](<encoder_check.py>), sha256 `60c671fe88b57240b8f4cadca14396acf72095617ed7794810ac4f16b5e2eb35`.
Code under test: `model.py` `65f01435…9b4a`, `sadl_model.py` `f86baf09…9964`.
Environment: `.pilot-env`, transformers 4.52.4, torch 2.7.1, `torch.set_num_threads(1)`.

## What is compared

- **Inputs:** three `TwoRoomEnv` frames (reset seeds 3, 17, 130000), each 224×224, through /255 and ImageNet normalize. The three CLS tokens differ by up to 4.44, so the inputs are not degenerate.
- **Reference:** `ViTModel(ViTConfig(hidden_size 192, 12 layers, 3 heads, intermediate 768, patch 14, image 224), add_pooling_layer=False, use_mask_token=False)`. HF defaults cover the rest: exact GELU, LayerNorm eps 1e-12, qkv bias. These are the fields `stable_pretraining.backbone.utils.vit_hf("tiny", …)` sets. That package is not installed, so the config is spelled out, not imported.
- **Weights:** `encoder.*` from each checkpoint, loaded into `ViTModel` with `strict=True`. The SADL files use transformers-5 names (`layers.N.attention.q_proj`, `mlp.fc1`, …). The script renames them to 4.x names with its own mapping and does not reuse `sadl_model.convert`. So a wrong mapping in the port would fail the strict load or show up as a mismatch.
- **Outputs:** all 197 tokens, the CLS token, and the embedding `projector(CLS)`. Both HF attention paths are checked, `eager` and `sdpa`. The pass threshold is 1e-4 on CLS and on the embedding.

## Output (as printed)

```
transformers 4.52.4 torch 2.7.1 threads 1 frames (3, 3, 224, 224)
lewm weights.pt  eager max|diff| tokens 1.04e-05  CLS 1.43e-06  embedding 6.38e-06  |CLS| 2.56  |z| 3.34
lewm weights.pt  sdpa  max|diff| tokens 0.00e+00  CLS 0.00e+00  embedding 0.00e+00  |CLS| 2.56  |z| 3.34
sadl 3072        eager max|diff| tokens 2.38e-06  CLS 9.54e-07  embedding 1.67e-06  |CLS| 3.05  |z| 2.42
sadl 3072        sdpa  max|diff| tokens 0.00e+00  CLS 0.00e+00  embedding 0.00e+00  |CLS| 3.05  |z| 2.42
sadl 3073        eager max|diff| tokens 4.05e-06  CLS 1.07e-06  embedding 1.67e-06  |CLS| 4.21  |z| 3.59
sadl 3073        sdpa  max|diff| tokens 0.00e+00  CLS 0.00e+00  embedding 0.00e+00  |CLS| 4.21  |z| 3.59
sadl 3074        eager max|diff| tokens 2.74e-06  CLS 1.07e-06  embedding 2.15e-06  |CLS| 2.82  |z| 3.09
sadl 3074        sdpa  max|diff| tokens 0.00e+00  CLS 0.00e+00  embedding 0.00e+00  |CLS| 2.82  |z| 3.09
CLS spread across the scenes 4.44
control: tanh GELU in layer 0 -> CLS 6.46e-04; query<->key in layer 5 -> CLS 3.69e-02
```

- **SDPA:** the match is bit-exact. HF 4.52 `sdpa` calls the same `F.scaled_dot_product_attention` with the same op order as the port.
- **Eager:** differences are 1e-6 to 1e-5, the size of float32 rounding. Eager computes softmax(QKᵀ/√d)V by hand.
- **Negative controls:** the comparison catches small breaks. Tanh-GELU in a single layer gives 6.5e-4, above the threshold. Swapped query and key in one layer gives 3.7e-2. Off the record (an interactive check, not in the script): a 3073 reference against the 3072 port differs by 4.6 on CLS.

## Limits

- The reference is transformers 4.52.4. The SADL training ran on transformers 5 (by its key names). The ViT math is the same in both, but no transformers-5 run was made: it is not installed, and installing it was off-limits.
- `stable_pretraining.vit_hf` itself was not run (not installed). If it sets an extra field that changes the forward pass (for example `layer_norm_eps`), this check would not see it. The upstream config lists only size, patch, image size, pretrained=false and use_mask_token=false.
- Only the encoder and projector were checked. The predictor was checked earlier against upstream code (see [ACCESS.md](<../../ACCESS.md>)).
- Three frames, CPU fp32 only. MPS was not checked here, by instruction.
- Upstream SADL trains in bf16 with `encoder_sdpa: all_flash` on GPU. Evaluation is FP32 according to the SADL README. These numbers say nothing about bf16 or flash-attention drift.
