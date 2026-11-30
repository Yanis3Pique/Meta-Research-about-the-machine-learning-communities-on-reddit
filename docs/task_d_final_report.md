# Task D — Community Convergence: final results

## Scope and reproducibility

This closeout summarizes the actual exported `Task_D_Robustness_Results.zip` and the successful local execution of `42_convergence_robustness.py` (9/9 tests). All eight CSVs were inspected; their logical keys are unique, all confusion-matrix totals match three times the sampled per-community count, and sample size is identical across conditions within each quarter. There are 16 quarters, 520–758 sampled posts per historical community per quarter, 576 pairwise distance records, 208 classifier records, 192 LocalLLaMA-reference records and 61 trend tests. No canonical output or trained model was overwritten.

The matched conditions are NMF-assigned posts, excluding potential cross-posts, excluding binary-classifier LLM/GenAI posts, and both exclusions. Exact title matching uses Unicode normalization, case folding, whitespace normalization and a +/-7-day window across distinct communities. This is a proxy, not verified cross-post metadata. It flags 22,981/224,300 posts (10.25%): MachineLearning 8,637/109,323 (7.90%), learnmachinelearning 8,282/50,180 (16.50%), deeplearning 4,963/17,322 (28.65%), LocalLLaMA 1,099/47,475 (2.31%).

Distance is observed centroid divergence minus shuffled-label baseline, using 200 bootstraps for NMF JSD and 100 for each embedding model. Distinctiveness uses stratified five-fold CV, balanced samples and macro-F1. TF-IDF has a focused LLM vocabulary mask as an additional specification. The 2021–22 vs 2023–24 comparisons use calendar quarters; 2022Q4 contains December 2022 and is not a pure pre-ChatGPT period. Trend tests span 16 quarters. BH adjustment is within each outcome family and statistic. OLS with HAC(1) trend and post indicator is exploratory. The original embedding arrays have no independently verified historical row fingerprint; current export and training row IDs, vector dimensions and numerical validity were checked in the successful run.

## H7 — General convergence among historical subreddits

ML–DL excess-distance Kendall tau:

| Condition | Qwen 0.6B | Qwen 4B |
|---|---:|---:|
| All eligible | -0.5333 | -0.4500 |
| No cross-posts | -0.3333 | -0.2500 |
| Non-LLM | -0.3833 | -0.3167 |
| Both exclusions | -0.3500 | -0.2000 |

No pairwise trend survives BH across the 36 distance tests (minimum q=0.120275). NMF JSD does not show ML–DL convergence (all eligible tau=+0.2333; both exclusions +0.2500). Evidence is thus descriptive and measure-dependent, not a robust general convergence result.

All-eligible classification mean macro-F1 by calendar period:

| Model | 2021–22 | 2023–24 |
|---|---:|---:|
| TF-IDF | 0.410963 | 0.416255 |
| TF-IDF focused mask | 0.409119 | 0.416401 |
| Qwen 0.6B | 0.489214 | 0.483300 |
| Qwen 4B | 0.504249 | 0.494267 |

The balanced chance baseline is approximately 1/3. None of the 13 macro-F1 Kendall trends survives BH (minimum q=0.082619). Exploratory OLS trend tests show negative adjusted-significant slopes in TF-IDF all and non-LLM conditions (q=0.031779 each), and 4B both exclusions (q=0.014166); these are model-dependent and not causal. H7 is not supported as a general three-way convergence hypothesis; suggestive pairwise semantic convergence remains, particularly ML–DL.

## H8 — Similarity toward fixed LocalLLaMA 2023 topic profile

The fixed reference is the mean of 20 normalized NMF topic weights over 12,303 assigned, non-cross-post-matched LocalLLaMA 2023 posts. It is the same across all four conditions, including non-LLM sensitivity. This is topic-profile similarity, not direct evidence of influence or a separate embedding-space result.

| Community | Mean JSD 2021–22 | Mean JSD 2023–24 |
|---|---:|---:|
| ML | 0.177866 | 0.119913 |
| learnML | 0.201371 | 0.156925 |
| DL | 0.188835 | 0.129781 |

| Condition | ML tau (q) | learnML tau (q) | DL tau (q) |
|---|---:|---:|---:|
| All | -0.5833 (.001959) | -0.6333 (.000807) | -0.8500 (.0000012) |
| No cross-posts | -0.5667 (.002489) | -0.6167 (.001030) | -0.8167 (.0000033) |
| Non-LLM | -0.3833 (.049514) | -0.4667 (.015307) | -0.6667 (.000405) |
| Both | -0.3667 (.056375) | -0.3333 (.078821) | -0.7167 (.000115) |

H8 supported in primary and cross-post exclusion analyses across all three historical communities. Only DL remains significant under both exclusions. The result is consistent with increasing similarity toward the future reference, not a causal claim about LocalLLaMA. Some change is explained by LLM content or shared titles; the sensitivity analysis alone cannot decompose causal mechanisms.

## Distinctive vocabulary

Fightin' Words ranks terms by informative-prior log odds (prior mass 1000 pooled tokens) after removing potential cross-posts, among assigned posts. Top five:

| Community | 2021–22 | 2023–24 |
|---|---|---|
| ML | research, ai, paper, discussion, open | llm, open, ai, discussion, research |
| learnML | python, course, beginner, tutorial, regression | course, beginner, coursera, start, resume |
| DL | image, gan, pytorch, gpu, arabic | podcast, weaviate, canva, gpu, pytorch |

These are descriptive rankings, not hypothesis tests. Repetition within a community, promotion, differing post volumes, titles-only representation and classification error can affect them.

## Status

Task D computational analysis complete under the current design. Remaining limitations include approximate cross-post matching, dependence among sensitivity specifications, small number of quarters, imperfect LLM classification, unverified historical embedding provenance, and noncausal retrospective comparison. Reproducibility and paper-writing remain project-level work. Keep `d_robustness_*.csv` alongside original D outputs and report both rather than silently replacing them.
