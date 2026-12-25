# Practice audit: does causal work on time series drop the level?

Date: 2026-12-25. Rules: `PROTOCOL.md` (frozen before searching; eight deviations logged). Data: `audit.csv` (56 projects, each with commit, file, line and quoted code).

## Answer

**It happens, but it is not common, and most projects do something else.** Of 56 projects, 38 scale with pooled statistics, 10 show no input scaling, 6 normalise each window or series by its own statistics without giving those statistics to the model, and 2 could not be decided. None normalises locally and passes the statistics on.

**Only one of the six clearly has a treatment that depends on level.** In a second it is plausible. In the other four it does not apply: a random split, one city-wide start date, and two designs that learn effects inside a single series.

So the audit supports "this occurs in published code, including recent code". It does not support "this is standard practice in causal inference".

## Counts

| Set | n | Global | None | Local, not passed on | Local, passed on | Unclear | Share local, not passed on (Wilson 95%) |
|---|---|---|---|---|---|---|---|
| Pre-registered search (S1+S2), primary | 29 | 22 | 4 | 2 | 0 | 1 | 7% (2 to 22%) |
| Citation extension (S4) | 27 | 16 | 6 | 4 | 0 | 1 | 15% (6 to 32%) |
| All | 56 | 38 | 10 | 6 | 0 | 2 | 11% (5 to 21%) |
| All, without the shared Causal Transformer / CRN code family | 43 | 25 | 10 | 6 | 0 | 2 | 14% (7 to 27%) |

- 13 of the 38 global projects share data code from the Causal Transformer / CRN family, so they are not independent choices.
- Two of the six local projects (DoTime, CausalTimePrior) are by the same author. Counted by author group, that is five.
- The intervals treat the projects as a random sample. They are not one, so read the intervals as a rough guide.
- All six local cases are linked to papers with arXiv numbers from November 2025 onward. This fits the idea that the practice enters with forecasting-style and foundation-model code, but six cases cannot establish a trend.

## The six local cases

| Project | What is normalised | Reaches the model? | Does treatment depend on level? |
|---|---|---|---|
| DoFlow | each patient's tumour volume, by its own context mean and SD | no; used to invert the output | yes, tumour benchmark |
| TSWM | each window, inside 7 forecasting backbones | not in the backbone; restored on output | plausible |
| DoTime | each variable of each series, pre-intervention mean and SD | no; used to invert the output | no, within-series design |
| CausalTimePrior | whole series, one mean and SD | no; errors are reported in normalised units | no, within-series design |
| NYC congestion pricing | each series, inside Chronos-Bolt | no; restored on output | no, one start date |
| CEPAE | each store window, by its mean only | no | no, random split |

Restoring the statistics on the output is not the same as giving them to the model. By the paper's own argument it is harmless when the outcome simply shifts and scales with the history. It does not help when the size of the effect, or the treatment choice, depends on level.

## Three clearest cases

### 1. DoFlow (arXiv 2511.02137), the closest match
Repo [StatFusion/DoFlow_Causal_Time_Series](https://github.com/StatFusion/DoFlow_Causal_Time_Series), commit `7685f304b6581d09c321dc5444feeb06e6259163`, [main_treatment.py lines 164-167](https://github.com/StatFusion/DoFlow_Causal_Time_Series/blob/7685f304b6581d09c321dc5444feeb06e6259163/main_treatment.py#L164-L167):
```python
loc   = N_ctx.mean()
scale = N_ctx.std().clamp(min=1e-5)
N_ctx_n = (N_ctx - loc) / scale
```
The network condition is `cond = torch.cat([hy, ha, lag.squeeze(-1)], dim=1)` (line 266), without `loc` or `scale`. `test_cancer.py` line 74 uses them to return predictions to volume units. The README names the Bica et al. (2020) tumour benchmark, in which treatment probability depends on tumour size.

Fair reading: level is not passed to the model in a setting where it matters for treatment. Tumour growth is also non-linear in volume, so output rescaling need not recover it. The past treatments are an input and may carry some information about level. We did not run the code, the repo does not state the confounding strength of the downloaded file, and we make no claim about the published numbers.

### 2. TSWM (arXiv 2610.01842), the most plausible real-data case
Repo [HaochenZhang717/TSWM-Official-Repo](https://github.com/HaochenZhang717/TSWM-Official-Repo), commit `2e5e48540ff0da48e8192163969a6c58df1d5a3e`, [timexer_model.py line 184](https://github.com/HaochenZhang717/TSWM-Official-Repo/blob/2e5e48540ff0da48e8192163969a6c58df1d5a3e/rq2_latent_vs_ob/common/ts_benchmark/baselines/timexer/model/timexer_model.py#L184):
```python
x_history = self.sample_norm(x_history, x_history_means, x_history_stdev)
```
Action-conditioned forecasts on clinical and other data, where dosing plausibly follows level.

Fair reading: these are the observation-space comparison models, not the latent model. In TimeXer and TiDE the action plan enters where level is absent. In the other five the plan is fused with the de-normalised forecast, so level arrives indirectly. The paper studies response to actions and is a borderline fit to the inclusion rule.

### 3. DoTime (arXiv 2607.27263), the clearest code but not the clearest risk
Repo [thummd/dotime](https://github.com/thummd/dotime), commit `68bc765776dba1dcc173e2df0a3818313a57532a`, [normalization.py line 77](https://github.com/thummd/dotime/blob/68bc765776dba1dcc173e2df0a3818313a57532a/src/dotime/normalization.py#L77):
```python
X_norm = (X_obs - means.unsqueeze(1)) / stds.unsqueeze(1)
```
On by default (`normalize: bool = True`, `src/dotime/data.py` line 95). `_norm_means` and `_norm_stds` are only read to map predictions back.

Fair reading: the model learns an effect from changes inside one series, so level across units is not the confounder. It shows how a pretrained causal model can drop level by default. It would matter if such a model were used to compare units.

### Also relevant
- **NYC congestion pricing** (arXiv 2606.17530) uses frozen Chronos-Bolt as its main counterfactual model. Chronos-Bolt standardises every series internally (`scaled_x = (x - loc) / scale` in `chronos_bolt.py`, read at package commit `21338bbc48a944d85c7b36bb2a106775d4001716`; the study pins release 2.3.1, which was not compared). It shows that a pretrained forecaster brings the step along unseen, but the policy date is the same for the whole city, so the paper's bias does not follow.
- **CLEF** (arXiv 2502.03569) offers the MOMENT encoder, which applies RevIN, as a non-default option. It is counted as "none".

## Method in brief

1. **S1**: 8 arXiv queries, 2022 onward: 163 hits, 154 papers, full text searched for code links (1 unreadable). **S2**: 8 GitHub searches, 97 repos, few of them eligible. **S4**: 419 works citing Causal Transformer, CRN or TE-CDE, adding 206 further arXiv papers (2 unreadable). S4 was added after seeing titles, before opening project code.
2. Included: public code with a paper, estimating effects, counterfactuals or policies from a numeric history. Excluded: discovery only, cross-sectional data, plain forecasting, README-only or missing repos.
3. Each repo was cloned at a fixed commit and its data path read. Nothing was run. Line numbers in the CSV were looked up by script from the quoted text.
4. **S3**, a separate code search for RevIN in causal projects, found no further confirmed case. One hit (123890anish/causaltwin2) was not inspected. GitHub's code index is partial.

### Left out after a look
These are judgement calls, so they are listed. None is in the counts.
- **Could not be read**: chrisfngr/AFCP (published code is garbled), congca0/causal-digital-twins (clone failed), and five links that did not resolve (liuq-lab/HiSTOR, danjst/CNPR, yutong-xia/ActionST, oliviajullian/CausalFlowT_final, wangxin/ACTIN).
- **Not opened far enough to classify**: niklas-heusch/mmm-materials (looks like a dataset paper).
- **README only**: rajesh-lab/competing-event-models, NoraSchneider/SigCTO.
- **Judged outside the rules**: hferdous/Composable_Causality (its effect estimators take each row as a separate sample), Jayaos/propensity_score_dl and nannullna/ts4uplift (event codes, not numeric histories), Shahriarnz14/causal-meta-learner-survival, StatFusion/PO-Flow and matthewvowels1/Causal_Transformer (cross-sectional), kflijia/LITT (event timing), Jathurshan0330/SyncTwin_project (class work), and several control, forecasting, imputation or game projects.
- **No commit hash**: code hosted only on anonymous.4open.science.

## Limits

- One AI reader classified everything. There was no second reader and no agreement score. A person should check at least the six local cases before any of this is cited.
- "None" means no scaling was found on the data path that was read. For B-Twin, FOCUS, DynamicLATE and CausalTreeDTR this rests on partial reading or text search, so it is weaker than the other classes. A wrong "none" could hide a local case.
- Projects without public code, and industry work, are not covered. The papers most likely to use forecasting backbones may be missed by these queries.
- Published code can differ from the code behind a paper's results.
- "Treatment depends on level" is a judgement for observational data, not a measurement.

## Use in the paper

Safe sentence: "In an audit of 56 public projects that estimate effects from time series, 38 used pooled scaling; six normalised each window or series by its own statistics without giving these to the model, and none passed them on. In one of the six, treatment is known to depend on level."

Not supported: "common practice", "most", or any statement that a named paper's results are wrong.

**Would it lift the paper?** Modestly. It answers "does anybody do this?" with evidence, but the honest answer is "a few, recently", which makes the paper a warning about an entering practice rather than a correction of a widespread one. The larger gain would be a demonstration on DoFlow's public benchmark: same model with and without (mean, log SD), across confounding strengths. If the error falls, the claim rests on a published method. If it does not, that is a limit the paper needs to state.

## All projects

"S1+S2" in the Stratum column means found by both searches. Links go to the exact line at the recorded commit.

| Project | Paper | Stratum | Class | Treatment depends on level | Evidence |
|---|---|---|---|---|---|
| [Valentyn1997/CausalTransformer](https://github.com/Valentyn1997/CausalTransformer) | 2204.07258 | S1+S2 | global | yes (tumour simulator) | [load_data.py:146](https://github.com/Valentyn1997/CausalTransformer/blob/c49a24faa57af966501e241f57a26b528f874a53/src/data/mimic_iii/load_data.py#L146) `c49a24f` |
| [seedatnabeel/TE-CDE](https://github.com/seedatnabeel/TE-CDE) | 2206.08311 | S1 | global | yes (tumour simulator) | [cancer_simulation.py:955](https://github.com/seedatnabeel/TE-CDE/blob/d852c9a64d12e12471044ccc1925aef4bf2ffee4/src/utils/cancer_simulation.py#L955) `d852c9a` |
| [Jun-Kai-Zhang/CAG-ODE](https://github.com/Jun-Kai-Zhang/CAG-ODE) | 2403.00178 | S1 | global | plausible | [load_data_covid.py:41](https://github.com/Jun-Kai-Zhang/CAG-ODE/blob/4c94f3d64aa1e6df85d3841401006cc2ba87c0db/lib/load_data_covid.py#L41) `4c94f3d` |
| [Mahaspace/B-Twin](https://github.com/Mahaspace/B-Twin) | 2606.18969 | S1 | none | plausible | [data_preperation.py:99](https://github.com/Mahaspace/B-Twin/blob/2040742a72891a990dc32c0edfb5062f019db750/methods/proposed_model/src/data_preperation.py#L99) `2040742` |
| [wiremind/causal-forecasting](https://github.com/wiremind/causal-forecasting) | 2411.00126 | S1 | global | plausible | [load_data.py:148](https://github.com/wiremind/causal-forecasting/blob/b738add2f5c715e13d750e720ff05b47c01739a3/src/data/mimic_iii/load_data.py#L148) `b738add` |
| [iharp-institute/causality-for-arctic-amplification](https://github.com/iharp-institute/causality-for-arctic-amplification) | 2303.07122 | S1 | global | unclear | [STCINet_Spatial_Attention.ipynb:446](https://github.com/iharp-institute/causality-for-arctic-amplification/blob/25c06f6aa2a1877d1782b2ecaac0563360623689/stcinet/models/STCINet_Spatial_Attention.ipynb#L446) `25c06f6` |
| [qkrcks0218/SPSC](https://github.com/qkrcks0218/SPSC) | 2307.16353 | S1 | none | no | [SPSC.R:7](https://github.com/qkrcks0218/SPSC/blob/054f1fbb7536352b498270c57016b667689f9e69/R/SPSC.R#L7) `054f1fb` |
| [samholt/ODE-Discovery-for-Longitudinal-Heterogeneous-Treatment-Effects-Inference](https://github.com/samholt/ODE-Discovery-for-Longitudinal-Heterogeneous-Treatment-Effects-Inference) | 2403.10766 | S1+S2 | global | yes (tumour simulator) | [dataset_collection.py:34](https://github.com/samholt/ODE-Discovery-for-Longitudinal-Heterogeneous-Treatment-Effects-Inference/blob/8975ffa2a362357d0d938e7243fa0b47b623a926/libs_m/ct/src/data/dataset_collection.py#L34) `8975ffa` |
| [C-Naoki/dynamic-adjustment](https://github.com/C-Naoki/dynamic-adjustment) | 2605.31443 | S1 | global | no | [preprocessor.py:114](https://github.com/C-Naoki/dynamic-adjustment/blob/109462a427d97ce96a67de67ae65240fba7c0016/src/utils/preprocessor.py#L114) `109462a` |
| [ericstrobl/DEBIAS](https://github.com/ericstrobl/DEBIAS) | 2506.16629 | S1 | global | plausible | [DEBIAS_internal.R:216](https://github.com/ericstrobl/DEBIAS/blob/9798aa8cf43d4772ad760ff6d06a45190587dc63/R/DEBIAS_internal.R#L216) `9798aa8` |
| [tgarriga/SurvivalTimeDR](https://github.com/tgarriga/SurvivalTimeDR) | 2610.26710 | S1 | global | plausible | [dataset.py:73](https://github.com/tgarriga/SurvivalTimeDR/blob/0a0b386ba84af904b31f30b91daf937e69cbcb43/src/data/survival_sim/dataset.py#L73) `0a0b386` |
| [Wenxin-Elmon-Chen/D3N](https://github.com/Wenxin-Elmon-Chen/D3N) | 2602.12379 | S1 | unclear | plausible | [train_igc.py:225](https://github.com/Wenxin-Elmon-Chen/D3N/blob/5b871577b1eb2391a99f1f90757b332481cbab6e/pipelines/train_igc.py#L225) `5b87157` |
| [moad-lihoconf/cdvae](https://github.com/moad-lihoconf/cdvae) | 2310.10559 | S1 | global | plausible | [load_data.py:153](https://github.com/moad-lihoconf/cdvae/blob/03c53bbc50eace25a5bc21e01b56d7cab9399c32/src/data/mimic_iii/load_data.py#L153) `03c53bb` |
| [moad-lihoconf/causal-cpc](https://github.com/moad-lihoconf/causal-cpc) | 2406.00535 | S1 | global | yes (tumour simulator) | [load_data.py:146](https://github.com/moad-lihoconf/causal-cpc/blob/6c3f5bba09fbe3e5149a5dbd3046b1dc90924da5/src/data/mimic_iii/load_data.py#L146) `6c3f5bb` |
| [moprescu/GSTUNet](https://github.com/moprescu/GSTUNet) | 2502.05295 | S1 | global | plausible | [utils.py:44](https://github.com/moprescu/GSTUNet/blob/1d930d6661e2317414b731434755d820c6326a06/data/utils.py#L44) `1d930d6` |
| [konstantinhess/SCIP-Net](https://github.com/konstantinhess/SCIP-Net) | 2410.03514 | S1 | global | yes (tumour simulator) | [load_data.py:146](https://github.com/konstantinhess/SCIP-Net/blob/68f0296e22d6187e9119a601c698eea66211a4ac/src/data/mimic_iii/load_data.py#L146) `68f0296` |
| [konstantinhess/IGC_net](https://github.com/konstantinhess/IGC_net) | 2405.21012 | S1 | global | yes (tumour simulator) | [load_data.py:146](https://github.com/konstantinhess/IGC_net/blob/f6b25d35845b5e00573ad616a57797195d74bfff/src/data/mimic_iii/load_data.py#L146) `f6b25d3` |
| [mHaoruikk/DeepBlip](https://github.com/mHaoruikk/DeepBlip) | 2511.14545 | S1 | global | yes (tumour simulator) | [tumor_dataset_pipeline.py:95](https://github.com/mHaoruikk/DeepBlip/blob/8e87b0e3538d4294125e4d60a5d8728c39faf60b/src/data/cancer_sim/tumor_dataset_pipeline.py#L95) `8e87b0e` |
| [Amirhossein-Zare/causal-long-pfn](https://github.com/Amirhossein-Zare/causal-long-pfn) | 2606.05797 | S1+S2 | global | yes (tumour simulator) | [tscm_episode_generator.py:1199](https://github.com/Amirhossein-Zare/causal-long-pfn/blob/c995343f53a47fbe9688ad71928ad20e34314d5c/src/clpfn/data/priors/tscm_episode_generator.py#L1199) `c995343` |
| [jopersson/CausalTreeDTR](https://github.com/jopersson/CausalTreeDTR) | 2204.07124 | S1 | none | plausible | [mimic_preparation.R:17](https://github.com/jopersson/CausalTreeDTR/blob/365fab419b51af78e11bc8c8cd0a595ccc3d30d8/Data/mimic_preparation.R#L17) `365fab4` |
| [akilasampath5/KGCM-VAE](https://github.com/akilasampath5/KGCM-VAE) | 2601.17647 | S1 | global | unclear | [models.py:313](https://github.com/akilasampath5/KGCM-VAE/blob/7bc96795ff1cfd500a585dc3b798b9d8c8c97c2e/models.py#L313) `7bc9679` |
| [tgarriga/OrthoGen](https://github.com/tgarriga/OrthoGen) | 2610.10210 | S1 | global | plausible | [mimic_h5.py:486](https://github.com/tgarriga/OrthoGen/blob/77b93f16d6ee3669b27aaaeb69cc89d9658f66f5/src/orthogen/data/mimic_h5.py#L486) `77b93f1` |
| [keisuke198619/TGV-CRN](https://github.com/keisuke198619/TGV-CRN) | 2206.01900 | S1 | global | unclear | [data_loader_boid.py:59](https://github.com/keisuke198619/TGV-CRN/blob/9eac7166b8f07f89d47d141ff0a4a761f4f017a3/data_loader_boid.py#L59) `9eac716` |
| [DennisFrauen/DeepACE](https://github.com/DennisFrauen/DeepACE) | 2203.01228 | S1 | global | plausible | [helpers.py:22](https://github.com/DennisFrauen/DeepACE/blob/9b17072a27c2d398cd0e1f9cf1419a18e362633e/models/helpers.py#L22) `9b17072` |
| [thummd/dotime](https://github.com/thummd/dotime) | 2607.27263 | S1+S2 | local-without | no (within-series design) | [normalization.py:77](https://github.com/thummd/dotime/blob/68bc765776dba1dcc173e2df0a3818313a57532a/src/dotime/normalization.py#L77) `68bc765` |
| [yilingmialiu/Time-Series-Counterfactual-Outcome-Estimation-SGA-RTM](https://github.com/yilingmialiu/Time-Series-Counterfactual-Outcome-Estimation-SGA-RTM) | (repo) | S2 | global | yes (tumour simulator) | [dataset.py:115](https://github.com/yilingmialiu/Time-Series-Counterfactual-Outcome-Estimation-SGA-RTM/blob/3ca92297bb0d21cacef8959ea339066247761a1d/src/data/cancer_sim/dataset.py#L115) `3ca9229` |
| [MrDonghang/nyc_congestion_pricing](https://github.com/MrDonghang/nyc_congestion_pricing) | 2606.17530 | S1 | local-without | no (one city-wide start date) | [chronos.py:88](https://github.com/MrDonghang/nyc_congestion_pricing/blob/7d847e3f0a4683918daf3519c6bed727b92ac359/nyc_cp/models/chronos.py#L88) `7d847e3` |
| [alessandro-casini/DynamicLATE_ts](https://github.com/alessandro-casini/DynamicLATE_ts) | 2509.12985 | S1 | none | no | [Dynamic_LATE_Analysis.m:1](https://github.com/alessandro-casini/DynamicLATE_ts/blob/1b88302d222aa22cb1296109c8d6cd777dbcf508/Dynamic_LATE_Analysis.m#L1) `1b88302` |
| [vanderschaarlab/clairvoyance](https://github.com/vanderschaarlab/clairvoyance) | 2310.18688 | S1 | global | unclear | [encoding.py:101](https://github.com/vanderschaarlab/clairvoyance/blob/db0c1502bef5e938f789120ef0d3e05db907ea06/preprocessing/encoding.py#L101) `db0c150` |
| [HaochenZhang717/TSWM-Official-Repo](https://github.com/HaochenZhang717/TSWM-Official-Repo) | 2610.01842 | S4 | local-without | plausible (clinical and plant actions) | [timexer_model.py:184](https://github.com/HaochenZhang717/TSWM-Official-Repo/blob/2e5e48540ff0da48e8192163969a6c58df1d5a3e/rq2_latent_vs_ob/common/ts_benchmark/baselines/timexer/model/timexer_model.py#L184) `2e5e485` |
| [jvpoulos/multi-ltmle](https://github.com/jvpoulos/multi-ltmle) | 2611.08077 | S4 | none | plausible | [simulation.R:40](https://github.com/jvpoulos/multi-ltmle/blob/dc664a05788f53844ba99441455a017fa3c2f166/simulation.R#L40) `dc664a0` |
| [Wenxin-Elmon-Chen/PEQ](https://github.com/Wenxin-Elmon-Chen/PEQ) | 2605.14284 | S4 | global | plausible | [simulation.py:15](https://github.com/Wenxin-Elmon-Chen/PEQ/blob/75199b719e514809e9cfc8de9f8054857da757bd/src/data/mimic_extract/simulation.py#L15) `75199b7` |
| [JenniferJaschob/ObsNODE](https://github.com/JenniferJaschob/ObsNODE) | 2604.26070 | S4 | global | yes (tumour simulator) | [data_utils.py:69](https://github.com/JenniferJaschob/ObsNODE/blob/62dd3e0b2117e3a4bd41e49fa61637c909a8ebbf/Code/Data/Cancer/src/utils/data_utils.py#L69) `62dd3e0` |
| [thummd/CausalTimePrior](https://github.com/thummd/CausalTimePrior) | 2603.11090 | S4 | local-without | no (within-series design) | [train_v2.py:51](https://github.com/thummd/CausalTimePrior/blob/f864ba89a877a77cb39bf4bbfb54dbea437d4078/causal_time_prior/train_v2.py#L51) `f864ba8` |
| [Yuxin217/targeted_synthetic_control](https://github.com/Yuxin217/targeted_synthetic_control) | 2602.04611 | S4 | global | plausible | [nuisance.py:96](https://github.com/Yuxin217/targeted_synthetic_control/blob/56296e5c9f618e8957f82efda63f1fe2a4940907/tsc/nuisance.py#L96) `56296e5` |
| [CAMELLIAxt/ST-HCMs](https://github.com/CAMELLIAxt/ST-HCMs) | 2511.20558 | S4 | global | plausible | [run_final_analysis.py:92](https://github.com/CAMELLIAxt/ST-HCMs/blob/19c985d27e33869039b70aedb956b957c4f90dcd/codes/real_world/run_final_analysis.py#L92) `19c985d` |
| [konstantinhess/wo_learner_timeseries](https://github.com/konstantinhess/wo_learner_timeseries) | 2510.19643 | S4 | global | plausible | [dataset.py:77](https://github.com/konstantinhess/wo_learner_timeseries/blob/4f18aa892699359713a7a2da2d2ef912c6069b6f/data/dataset.py#L77) `4f18aa8` |
| [complex-ai-lab/ODE-Diff](https://github.com/complex-ai-lab/ODE-Diff) | 2508.13355 | S4 | global | plausible | [dataloader.py:262](https://github.com/complex-ai-lab/ODE-Diff/blob/eb2cb82875ac962cc0b7bc36549c49e800e19eb9/dex/dataloader.py#L262) `eb2cb82` |
| [lihe-maxsize/DeppSTCI_Release_Version-master](https://github.com/lihe-maxsize/DeppSTCI_Release_Version-master) | 2506.21154 | S4 | none | unclear | [data_utils.py:72](https://github.com/lihe-maxsize/DeppSTCI_Release_Version-master/blob/66922e9deb0dd626ff63b08ab54ab1108d3637e9/DeppSTCI_Release_Version-master/Reality_data/data_utils.py#L72) `66922e9` |
| [yishanssss/SAFER](https://github.com/yishanssss/SAFER) | 2506.06649 | S4 | unclear | plausible | [dataloader.py:14](https://github.com/yishanssss/SAFER/blob/350a505c77e284a0162003ec12688b28e80d9576/method/dataloader.py#L14) `350a505` |
| [mims-harvard/CLEF](https://github.com/mims-harvard/CLEF) | 2502.03569 | S4 | none | plausible | [model_utils.py:331](https://github.com/mims-harvard/CLEF/blob/5fd73f9e77d07f27446b024185c40c5dbefe093a/model/model_utils.py#L331) `5fd73f9` |
| [ymoghadd/DIGEST](https://github.com/ymoghadd/DIGEST) | 2612.19525 | S4 | global | unclear | [v5_doflow.py:102](https://github.com/ymoghadd/DIGEST/blob/d3c76367e0f98258079d24288cfc85f5f06fa9f4/src/digest/synthetic/v5_doflow.py#L102) `d3c7636` |
| [mfriendly/counterfactual-chance-selection](https://github.com/mfriendly/counterfactual-chance-selection) | 2608.13209 | S4 | global | plausible | [mimic.py:355](https://github.com/mfriendly/counterfactual-chance-selection/blob/f5cfd63f9bff38b1d53b44172304f919e2b700c5/ccselect/envs/mimic.py#L355) `f5cfd63` |
| [complex-ai-lab/epi-cf-benchmark](https://github.com/complex-ai-lab/epi-cf-benchmark) | 2606.05692 | S4 | global | plausible | [preprocessing.py:62](https://github.com/complex-ai-lab/epi-cf-benchmark/blob/8f7df27507dc8b01422bb373417c8d0d3efffae2/src/epicf_benchmark/preprocessing.py#L62) `8f7df27` |
| [StatFusion/DoFlow_Causal_Time_Series](https://github.com/StatFusion/DoFlow_Causal_Time_Series) | 2511.02137 | S4 | local-without | yes (CRN tumour benchmark) | [main_treatment.py:166](https://github.com/StatFusion/DoFlow_Causal_Time_Series/blob/7685f304b6581d09c321dc5444feeb06e6259163/main_treatment.py#L166) `7685f30` |
| [tgarriga/CEPAE](https://github.com/tgarriga/CEPAE) | 2602.15546 | S4 | local-without | no (random split) | [semisynthetic_dataset.py:61](https://github.com/tgarriga/CEPAE/blob/e3232ede31e3ca687ef55012a533af2b92ac7ed6/src/data/semisynthetic_dataset.py#L61) `e3232ed` |
| [yinchangchang/DAC](https://github.com/yinchangchang/DAC) | 2205.09852 | S4 | global | plausible | [data_loader.py:85](https://github.com/yinchangchang/DAC/blob/a36cef7b94464d07eca4f317e3c235aca7fcdd81/code/data_loader.py#L85) `a36cef7` |
| [caglar-hizli/modeling-policy-interventions](https://github.com/caglar-hizli/modeling-policy-interventions) | 2209.04142 | S4 | none | plausible | [glucose_dataset.py:114](https://github.com/caglar-hizli/modeling-policy-interventions/blob/58e14046cef680f00fb81debce57882a11669fd9/experiment/real_world/dataset/glucose_dataset.py#L114) `58e1404` |
| [konstantinhess/Bayesian-Neural-CDE](https://github.com/konstantinhess/Bayesian-Neural-CDE) | 2310.17463 | S4 | global | yes (tumour simulator) | [cancer_simulation.py:598](https://github.com/konstantinhess/Bayesian-Neural-CDE/blob/2f926a0794154f968e4b470f2049d5b0b4c990be/src/cancer_sim/cancer_simulation.py#L598) `2f926a0` |
| [toonvds/TESAR-CDE](https://github.com/toonvds/TESAR-CDE) | 2306.04255 | S4 | global | yes (tumour simulator) | [cancer_simulation.py:594](https://github.com/toonvds/TESAR-CDE/blob/a57a940310ee877cb9305b588af759d572e2be2e/src/utils/cancer_simulation.py#L594) `a57a940` |
| [shirakawatoru/dltmle-icml-2024](https://github.com/shirakawatoru/dltmle-icml-2024) | 2404.04399 | S4 | none | yes (simulator uses past covariates) | [complex.py:20](https://github.com/shirakawatoru/dltmle-icml-2024/blob/b8fa3f9b011dcb63e38ba28d5882a90e6d1bd345/src/data/LAY/complex.py#L20) `b8fa3f9` |
| [nolanrbrady/ALPACA-RL](https://github.com/nolanrbrady/ALPACA-RL) | 2610.40664 | S4 | global | plausible | [state_scaling.py:39](https://github.com/nolanrbrady/ALPACA-RL/blob/331b8a1a85b8d4f3116bc3e66306b84c161977d7/ALPACA_DT_Sim/state_scaling.py#L39) `331b8a1` |
| [microsoft/cf-ode](https://github.com/microsoft/cf-ode) | 2202.11987 | S4 | global | unclear | [cv_data_utils.py:180](https://github.com/microsoft/cf-ode/blob/6e22b47804736c75be4d2180c4da3a6214e23f24/causalode/cv_data_utils.py#L180) `6e22b47` |
| [navonildeb/FOCUS](https://github.com/navonildeb/FOCUS) | 2511.06189 | S4 | none | plausible | [model_utils.py:70](https://github.com/navonildeb/FOCUS/blob/609d36f2f13129a8121b7e4b82b17a39c3994311/python/model_utils.py#L70) `609d36f` |
| [DanielSun94/CFPA](https://github.com/DanielSun94/CFPA) | 2308.09735 | S4 | global | unclear | [simulated_data_generate.py:308](https://github.com/DanielSun94/CFPA/blob/1143689cda7028981e86a85f3beba60182fadb40/data_preprocess/simulated_data_generate.py#L308) `1143689` |
| [vanderschaarlab/temporai](https://github.com/vanderschaarlab/temporai) | 2301.12260 | S4 | global | unclear | [plugin_ts_minmax_scaler.py:73](https://github.com/vanderschaarlab/temporai/blob/7efd3e2330918337a819bcb810235699dfb45528/src/tempor/methods/preprocessing/scaling/temporal/plugin_ts_minmax_scaler.py#L73) `7efd3e2` |
