# Model inventory (19 Dec 2026)

All checks were made without login. Hugging Face (HF) reports `gated: false`, `private: false`. Nothing was run except loading the weights on CPU.

## SADL LeWM TwoRoom: all official checkpoints

Source: [DavidSunok/SADL](https://huggingface.co/DavidSunok/SADL), pinned revision `d44b6a05eeebe8e6c3440f038cb549b058c8c156` (last commit 21 Nov 2026), MIT.
Code: [zju3dv/SADL](https://github.com/zju3dv/SADL), HEAD `193a50621ddfc47a5a5f07c5a93c700b2b22fefc` (18 Dec 2026).
The HF README says: "seeds are 3072, 3073 and 3074". The repo has no other seeds. Neither GitHub releases nor any other HF repo of the same author has more.
**Two new seeds exist. 8 cannot be reached.**

| Seed | Local folder | `weights_epoch_1.pt` sha256 | Size, B |
|---|---|---|---|
| 3072 | [../../sadl_lewm_tworoom_s3072/](<../../sadl_lewm_tworoom_s3072/>) (old download) | `4c0f59471badf660358e0e2c180f7313f424eb5f03bd4183a1b8f95e0cdcf210` | 35,973,811 |
| 3073 | [raw/3073/](<raw/3073/>) | `484fa8673362b3941816e9689a1cbbfe43d93bd46fc9cc6eb6f1668cced4d1f2` | 35,973,811 |
| 3074 | [raw/3074/](<raw/3074/>) | `8a6b070737b285b7a70b9e175154d2a35323a3b73140cafaa161dc7b8caed725` | 35,973,811 |

HF path: `checkpoints/lewm/single_task/seed<N>/tworoom/{weights_epoch_1.pt, config.yaml, action_stats.json, training_config.json}`.
URL: `https://huggingface.co/DavidSunok/SADL/resolve/d44b6a05…/checkpoints/lewm/single_task/seed<N>/tworoom/<file>`.

Checks:
- The local sha256 of the weights equals the HF LFS oid and the line in the publisher's `CHECKPOINTS_SHA256.txt`. For the small files, the git blob sha equals the HF tree oid. All local sha256: [raw/SHA256SUMS](<raw/SHA256SUMS>) (`shasum -a 256 -c raw/SHA256SUMS` from `night/models`).
- `config.yaml` (`fd75f4d0…7a527`) and `action_stats.json` (`e4bda2ac…2da46`) are byte-identical in all three seeds. `training_config.json` differs only in `seed` and `id` (`LEWM_TWOROOM_S307x`). Shared settings: `objective lewm`, `sadl_weight 0.01`, `sigreg_weight 0.015`, 1 epoch, bf16, 4 GPUs, `deterministic false`.
- [sadl_model.py](<../../sadl_model.py>) `load(dir)` loads 3073 and 3074 with `strict=True` and the same 8,172,206 parameters as 3072. The weights are different: of the 252 tensors loaded, only 2 equal their 3072 counterparts. These are BatchNorm counters, not parameters: `projector.net.1.num_batches_tracked` and `pred_proj.net.1.num_batches_tracked`, both 1867 (the same number of training steps).
- Publisher's TwoRoom LeWM single-task results ([RESULTS.md](https://github.com/zju3dv/SADL/blob/193a50621ddfc47a5a5f07c5a93c700b2b22fefc/RESULTS.md)): CEM 300×30, 300 episodes per seed. Per-seed success 93 / 90.3 / 90.7 % for 3072 / 3073 / 3074, on an RTX 4090.

## Other TwoRoom weights in the same repo: not downloaded, not interchangeable

| Variant | Seeds | Weights sha256 (3072 / 3073 / 3074) | Compatibility with the 3072 pipeline |
|---|---|---|---|
| `lewm/four_task/…/tworoom` | 3072–3074 | `21d9be7b…88f53` / `53b3eff5…1b70a` / `b9c50fe8…95723` | **No, as is.** One model for four tasks: `action_encoder.input_dim 25` and `intent_actor.action_dim 25`, against 10 in single-task. Upstream `PaddedActionEncoder` zero-pads the 10-d TwoRoom action to 25; [sadl_model.py](<../../sadl_model.py>) has no padding. The `action_stats.json` is the same file. It is a different training regime (four tasks), so it is not a seed replicate. README results: TwoRoom 94.4 ± 1.0. |
| `intact/single_task/…/tworoom` | 3072–3074 | `83a7525c…e0b48` / `33d7615f…4eca9` / `6e0522c4…aa88` | Same `config.yaml` as LeWM single-task (blob `6f5bf7f0`), so the port should load it (not checked). But `objective: intact`: the actor is trained and is meant to plan (Direct / Guarded A). This is a different model, not a LeWM seed. |
| `intact/four_task/…/tworoom` | 3072–3074 | `f380f549…3f2d8` / `348868b4…23673` / `1c054149…fca5` | Both of the issues above. |
| `JEPA-Training/{A,E,J,P}/multitask_bundle_epoch_1.pt` | — | — | INTACT-Lite, four tasks, a different format. Not a candidate. |

In four-task models, every task folder holds the same weights file (one sha). Only the action dimension and the scaling differ.

## Ordinary LeWM (quentinll), the `weights.pt` + `config.json` + `model.py` in this folder

| Repo | Revision | `weights.pt` sha256 | Size, B |
|---|---|---|---|
| [quentinll/lewm-tworooms](https://huggingface.co/quentinll/lewm-tworooms) | `77adaae0bc31deab21c93740d1f8bb947cd0bdec` | `566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd` (= local [weights.pt](<../../weights.pt>)) | 72,290,849 |
| [quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) | `22b330c28c27ead4bfd1888615af1340e3fe9052` | `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` | 72,290,721 |
| `quentinll/lewm-cube`, `quentinll/lewm-reacher` | — | not examined beyond the listing | — |

- **One checkpoint per environment, no seeds.** The [le-wm README](https://github.com/lucas-maes/le-wm) lists only these four HF repos. A Google Drive folder holds baselines (PLDM, DINO-WM, …), not extra LeWM seeds. So the ordinary LeWM cannot be replicated across seeds from official weights.
- `config.json` is byte-identical for TwoRoom and PushT (`2564086e…16e09`): the same architecture, `action_encoder.input_dim 10`. [model.py](<../../model.py>) should load the PushT `weights.pt` as well (not checked: not downloaded).
- **No normalization is shipped.** The action z-score comes from a `StandardScaler` (ddof 0) fitted on the dataset `action` column of the matching `quentinll/lewm-*` dataset. TwoRoom 3.4 GB, PushT 13.1 GB (zstd). Pixels: /255 → ImageNet mean/std → 224.
- It is a different architecture from SADL: a 6-layer AR predictor here, against SADL's 2-block `SharedCore`. Results from one cannot be pooled with the other as seeds.

## PushT and other environments (information only, nothing downloaded)

| Env | SADL LeWM single-task, seed 3072 | `action_stats.json` (ddof 1) | Runtime needed |
|---|---|---|---|
| PushT | `73f4a55e…4f1158`, same `config.yaml` as TwoRoom | mean [−0.00781, 0.00686], std [0.2082, 0.2065] | pygame + pymunk; data 46.3 GB (SADL h5) or 13.1 GB (LeWM zstd) |
| Reacher | `def87425…fdfcc5`, same `config.yaml` | mean [3.6e−5, −5.1e−4], std [0.577, 0.577] | MuJoCo |
| Cube | `16aa09b9…c92c6`, own `config.yaml` (5-d action → 25) | 5 dims | MuJoCo |

Seeds 3073 and 3074 exist for every task. PushT single-task is architecturally the same as TwoRoom, so the port would load it. Only the action stats change, and they are 4× smaller in std. Its CEM results per seed are 84.3 / 81.3 / 83.7 %. Environment and data are the cost, not the model.

## Normalization: what the replication queue must hold fixed

- Actions: z-score per env dim with that seed folder's `action_stats.json` (identical in 3072–3074), tiled ×5 for the 10-d block. The official eval refits `StandardScaler` (ddof 0) on the dataset (`eval/protocol.py` `_action_scaler`). The std differs by a factor of (n/(n−1))^½ ≈ 1.
- Pixels: identical for all SADL and LeWM checkpoints: uint8 → /255 → ImageNet Normalize → 224.
- BatchNorm: the weights carry running stats. Use the model in `eval()`.

## Limits

- Only 2 new official seeds (3073, 3074); the 8 asked for do not exist. The third-party TwoRoom LeWM uploads ([cgpadwick2020/lewm-tworoom](https://huggingface.co/cgpadwick2020/lewm-tworoom), [MinghaoFu/lewm-official-ckpts](https://huggingface.co/MinghaoFu/lewm-official-ckpts) despite its name, `fracapuano/lewm-tworoom-c25`, and others) are not from the paper authors. Their training settings are unknown, so they are not used.
- The encoder port is still not compared against HF `transformers.ViTModel`, the same caveat as in [ACCESS.md](<../../ACCESS.md>).
- All three SADL seeds share the training data, the config and `deterministic: false`. Only the training seed varies.
- The seeds were trained on 4 GPUs in bf16. The Mac runs fp32. The publisher evaluates in FP32 too.
