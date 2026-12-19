# Third-party code and data

This repository contains copies or ports of code from the projects below. All are distributed under the MIT License; each
copyright line is reproduced here and the licence text follows once at the end.

| Files here | Source | Copyright |
|---|---|---|
| `env_tworoom.py`, `env_spaces.py`, `upstream/swm_lewm_module.py` | [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) at `21446f1e` (copied; imports changed) | Copyright (c) 2026 GalilAI-group |
| `model.py` (inference port) | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) and stable-worldmodel | Copyright (c) 2026 Lucas Maes; Copyright (c) 2026 GalilAI-group |
| `upstream/sadl_shared_model.py` (copied), `sadl_model.py` (inference port), `sadl_lewm_tworoom_s3072/*`, `night/models/raw/*/{config.yaml,action_stats.json,training_config.json}` | [zju3dv/SADL](https://github.com/zju3dv/SADL) and [DavidSunok/SADL](https://huggingface.co/DavidSunok/SADL) | Copyright (c) 2026 Junhan Sun, Hao Zhao, and Guofeng Zhang |
| `final/upstream_sfa/` (copied; its own `LICENSE` and `LICENSE_NOTICES.md` are included) | [rzh-98/planning-from-imitation](https://github.com/rzh-98/planning-from-imitation) at `3d3dfd66` | Copyright (c) 2026 Zihao Ren, Shuyuan Zhu, Feiyu Chen, Yajun Qiu, Jinyu Qiu, Jiamu Hu, Zihao Wang, Wanmin Wu |

`config.json` is the configuration file distributed with the original LeWorldModel checkpoint
([quentinll/lewm-tworooms](https://huggingface.co/quentinll/lewm-tworooms), MIT). Model weights are not redistributed here.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
