# Related work: verified bibliography and notes

Checked 2026-12-19. Every arXiv row comes from its `arxiv.org/abs/<id>` page; all 20 pages loaded on the first try. The journal rows come from Crossref DOI records. Dates are the v1 submission dates shown on arXiv. "Latest" is the newest version listed on arXiv that day.

## Verification table

| id | verified title | first author et al. | v1 date | latest / primary | label matches? |
|---|---|---|---|---|---|
| 2603.19312 | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels | Maes et al. (5 authors) | 13 Mar 2026 | v3 / cs.LG | yes |
| 2611.21596 | SADL: On the Demand-Supply Geometry of Representation Collapse | Sun et al. (10) | 16 Nov 2026 | v2 / cs.RO | yes. The paper trains LeWM with SADL, TwoRoom included; we did not check that our checkpoints come from it |
| 2612.22322 | Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models | Ren et al. (8) | 14 Dec 2026 | v1 / cs.LG | yes |
| 2611.40497 | Slow-Feature Goal Scoring for Planning and Steering Manipulation Policies with World Models | Bui, Pippos, Dayoub | 30 Nov 2026 | v1 / cs.RO | yes |
| 2611.41101 | GOALPOST: Where Does the Planning Gain from Test-Time Adaptation Come From? | Zou et al. (7) | 30 Nov 2026 | v1 / cs.CV | yes |
| 2610.26979 | Latent Projection for Latent Planning | Jang & Ryoo | 19 Oct 2026 | v2 / cs.LG | yes |
| 2610.05550 | When Low Prediction Error Misleads Planning: Diagnosing Representation, Dynamics, and Decision Failures in Latent World Models | Min et al. (4) | 4 Oct 2026 | v1 / cs.LG | yes. The arXiv page lists the last author as "Jing Du"; the PDF prints "Eric Jing Du" |
| 2610.19375 | One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models | Cheung & He | 14 Oct 2026 | v1 / cs.LG | yes |
| 2608.16287 | Representation Geometry Matters for Planning with JEPA World Models | Hu et al. (12) | 17 Aug 2026 | v3 / cs.LG | yes (SCALE). The arXiv page spells the title "Reperesentation"; the PDF title page has the correct spelling, which refs.bib uses |
| 2609.37441 | Anisotropic Representations Improve Planning in JEPA World Models | Kang et al. (4) | 29 Sep 2026 | v1 / cs.RO | yes (method name: AnisoWM / ΛReg) |
| 2609.36333 | ATLAS: Aligned Transport of Latent Structure for Reliable World Model Planning | Fang, Yao, Cheng | 28 Sep 2026 | v2 / cs.RO | yes |
| 2611.29453 | What Test-Time Training Corrects in Latent World Models? A Slow-Fast Approach | Niu et al. (7) | 22 Nov 2026 | v1 / cs.RO | yes. The abstract says "The offset effectively shifts the planner's goal" |
| 2609.32322 | Not All Errors Matter: Decision-Relevant Prediction Error Predicts Planning Quality | Wang, Fan, Huang | 26 Sep 2026 | v2 / cs.LG | yes. Note: its setting is a factored gridworld, not a JEPA/LeWM model |
| 2605.22164 | World Model Control by Trajectory Reachability Models: From Latent Distance to Task Progress | Li et al. (8) | 21 May 2026 | v3 / cs.LG | yes (TRM; TwoRoom; world model and planner kept fixed) |
| 2612.01869 | Beyond Single Goal Images: Learning Goal Metrics for LeWorldModel Planning | Höftmann, Robine, Harmeling | 1 Dec 2026 | v1 / cs.AI | partly. Encoder and dynamics are frozen and a goal projector is learned. The paper calls the cost a PSD Mahalanobis distance only for its *linear* projector (p. 3); the headline results use a *nonlinear* projector |
| 2609.05461 | Do Latent World Models Really Select the Right Actions? | Zhang & Li | 12 Aug 2026 (the arXiv page gives this date even though the id starts with 2609) | v2 / cs.AI | yes. Note: it studies JEPA-WM and DINO-WM, not LeWM |
| 2002.04523 | Objective Mismatch in Model-based Reinforcement Learning | Lambert et al. (4) | 11 Feb 2020 | v3 / cs.LG | yes (published in L4DC 2020, PMLR 120:761–770) |
| 1710.08005 | Smart "Predict, then Optimize" | Elmachtoub & Grigas | 22 Oct 2017 | v5 / math.OC | yes |
| 2411.04983 | DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning | Zhou et al. (4) | 7 Nov 2024 | v2 / cs.RO | yes |
| 2301.08243 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | Assran et al. (8) | 19 Jan 2023 | v3 / cs.CV | yes (I-JEPA; ICCV 2023 per arXiv comment) |
| DOI 10.1162/089976602317318938 | Slow Feature Analysis: Unsupervised Learning of Invariances | Wiskott & Sejnowski | Neural Computation 14(4):715–770, 2002 | — | yes |
| DOI 10.1175/1520-0450(1972)011<1203:TUOMOS>2.0.CO;2 | The Use of Model Output Statistics (MOS) in Objective Weather Forecasting | Glahn & Lowry | J. Applied Meteorology 11(8):1203–1211, 1972 | — | yes |
| DOI 10.1080/00401706.1970.10488634 | Ridge Regression: Biased Estimation for Nonorthogonal Problems | Hoerl & Kennard | Technometrics 12(1):55–67, 1970 | — | yes |
| OpenReview BZ5a1r-kVsf | LeCun, "A Path Towards Autonomous Machine Intelligence" | — | — | — | **UNVERIFIED.** OpenReview (web and API) asks for a Cloudflare browser check; Semantic Scholar returned 429, DBLP returned a bot check, OpenAlex had no matching record, and the Wayback Machine returned 429. Left out of refs.bib |

## Task B notes

In the notes below, "(a)" means correcting predictor outputs post hoc, "(b)" means changing the geometry of the planning cost, and "(c)" means crossing (a) and (b).

### 2612.22322 — Planning from Imitation (Ren et al.); full text: `final/sfa-paper.txt`
(1) LeWM on PushT, Cube, Reacher and TwoRoom, plus DINO-WM. CEM starts from an imitation prior, scores plans with a closed-form slow-feature (SFA) cost, and fine-tunes the predictor on-policy. (2) Far TwoRoom goals: L2 1.7% vs SFA 77.8% (Sec. 5.1, p. 7). PushT: 84.6% official, 59.4% cross-trajectory (Table 1, p. 6). (3a) No; the predictor is retrained. (3b) Yes: L2 vs SFA, official predictor (Table 1). (3c) Partly: Table 11 (p. 18) crosses official vs retrained predictor with the TD-JEPA head vs SFA, but has no post-hoc correction and no L2. (4) "Ren et al. cross a retrained predictor with learned and slow-feature costs; we freeze the predictor, correct its forecast post hoc, and cross that with L2 and SFA."

### 2610.26979 — Latent Projection for Latent Planning (Jang & Ryoo); full text: `night/novelty/papers/2610.26979.c.txt`
(1) Fits a constrained linear transition A on frozen LeWM latents and restricts the l2 cost to the k least-uncertain eigendirections. Six tasks: TwoRoom, PushT, OGBench-Cube, Reacher and two PointMazes. (2) Harder setting: "+36.7 on TwoRoom, +54.7 on PointMaze-UMaze and +15.3 on PointMaze-Medium" (Sec. 5.3, p. 8); TwoRoom goes from 60.0 to 96.7 (Table 2, p. 9). (3a) No: "Our method repairs only the cost" (Sec. 5.2, p. 7). (3b) Yes. (3c) No. (4) "Jang and Ryoo reweight the terminal cost of a frozen LeWM post hoc and leave the predicted latent untouched; we correct the predicted latent and measure how that interacts with the cost geometry."

### 2610.05550 — When Low Prediction Error Misleads Planning (Min et al.); full text: `night/novelty/papers/2610.05550.c.txt`
(1) Splits endpoint error into a candidate-pool center and action-relative responses. Five model families (LeWM, PLDM, PreJEPA, DreamerV3, DINO-WM) on PushT, TwoRoom, Reacher and Cube. (2) "center error dominates MSE in 14/16 model–task cells"; in six of them, response-only oracle repair ranks better (Sec. 7.1, Table 1, p. 6). For LeWM Reacher, encoded endpoints raise Spearman from 0.464 to 0.975 (abstract). (3a) Only as oracles that use realized outcomes, which the paper calls "non-deployable diagnostics" (p. 6); nothing is fitted. (3b) No: it uses the native squared cost. (3c) No. (4) "Min et al. diagnose ranking errors with oracle repairs under the native cost; we fit a deployable correction from 512 pairs and vary the cost geometry."

### 2610.19375 — One-Step Prediction Fidelity Is a Poor Proxy (Cheung & He); full text: `night/novelty/papers/2610.19375.c.txt`
(1) Fine-tunes LeWM (continued training or state grounding) to change one-step fidelity, measured through a frozen decoder. Planning is CEM on PushT, TwoRoom and OGBench-Cube. (2) Across the fifteen PushT checkpoints after epoch 1, r = −0.010 (Sec. 6, p. 5). On TwoRoom, −93.1% fidelity gives −0.67 pp of planning (Table 2, p. 6). (3a) No; the predictor is retrained. (3b) No: the cost is unchanged. The authors only speculate that "the planning cost may be insensitive" (Sec. 9, p. 7). (3c) No. (4) "Cheung and He find that retraining for fidelity barely moves planning under a fixed cost; we test a post-hoc forecast correction and whether its effect depends on the cost geometry."

### 2608.16287 — Representation Geometry Matters / SCALE (Hu et al.); full text: `night/novelty/papers/2608.16287.c.txt`
(1) SCALE adds a training loss that correlates pairwise latent distances with distances in privileged task state. LeWM's architecture and Euclidean planner are kept. Tasks: Push-T, Reacher, Cube, Two-Room and PointMaze, with CEM and iCEM. (2) iCEM gains over LeWM: "4.4, 2.6, 6.5, 10.2, and 2.5 percentage points" on these five tasks (Sec. 6.2, p. 6; Table 2, p. 7). (3a) No. (3b) Only indirectly: the representation is retrained and the cost stays Euclidean. (3c) No. (4) "SCALE retrains the encoder with privileged state so that the Euclidean cost becomes informative; we retrain nothing, use no state, and vary the cost and the forecast correction post hoc."

### 2609.37441 — Anisotropic Representations (Kang et al.); full text: arXiv PDF v1 (via pdftotext)
(1) AnisoWM replaces SIGReg's isotropic target with a learned diagonal covariance (ΛReg, κ = 2). Predictor and Euclidean planner are unchanged; LeWM protocol on TwoRoom, Reacher, PushT and Cube. (2) "93% against 87% in TwoRoom, 89% against 86% in Reacher, 97% against 96% in PushT, and 79% against 74% in Cube" (Sec. 5.2, p. 8). Table 1 (p. 8) reports cost-ordering accuracy for encoded outcomes (Jenc) and for predicted ones (Jpred). (3a) No. (3b) Only by retraining the regularizer target. (3c) No. (4) "Kang et al. reshape the latent geometry by retraining; we keep the representation fixed and change the cost geometry and the forecast correction at planning time."

### 2609.36333 — ATLAS (Fang, Yao, Cheng); full text: arXiv PDF v2 (via pdftotext)
(1) ATLAS is a LeWM training objective with two parts: relational-structure transfer ("OOD-recovery") and Wasserstein marginal calibration (WEMReg). Tasks: PushT, TwoRoom and OGBench-Cube, each split by novelty. (2) TwoRoom: "from 74.8% to 87.0% on ID episodes and from 41.2% to 61.0% on OOD episodes" (Sec. 4.1, p. 6; Table 3, p. 12). In the 2×2 regularizer ablation, TwoRoom is 58.00 for LeWM and 74.00 for ATLAS (Table 1, p. 7). (3a) No. (3b) Only by retraining; the planner is unchanged. (3c) No: its 2×2 crosses two training regularizers. (4) "ATLAS's factorial ablation crosses two training-time regularizers; ours crosses a post-hoc forecast correction with the planning-cost geometry on frozen checkpoints."
