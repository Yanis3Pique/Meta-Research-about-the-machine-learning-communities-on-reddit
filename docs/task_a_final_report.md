# Task A — Topic evolution: computational closeout

## Scope and primary measures

The project studies Reddit machine-learning communities in 2021–2024. The three historical communities are r/MachineLearning, r/deeplearning and r/learnmachinelearning; December 2022 is the first post-intervention month. LocalLLaMA is not part of the pre/post ITS comparison. NMF (20 topics) and BERTopic describe topic structure; the binary logistic-regression classifier on Qwen3-Embedding-4B title embeddings is the primary individual-post LLM/GenAI measure. The classifier was trained on Qwen-generated reference labels. Its 240-title supervised holdout F1 is 0.8571 (27 reference positives; TP 24, FP 5, FN 3, TN 208). The frozen reference annotations were independently reviewed according to the team’s account; disagreements were AI-assisted. The team must accurately document actual annotation provenance and the adjudication process, rather than imply independently verified human gold labels. See the separate validation report for the audit and limitations.

## Topic review and sensitivity

The two reviewer files cover all 20 NMF topics. Topic-family agreement is 19/20 (95%, Cohen's kappa 0.9403); coherence agreement is 13/20 (65%, kappa 0.2821). The reviewed mapping moves topic 00 from generic to llm_genai and topic 02 in the opposite direction. Original mapping and outputs are preserved. The frozen holdout and classifier were not changed or tuned. NMF and BERTopic are not independent replications because the BERTopic family mapping is derived from NMF overlap.

| Measure | Original mapping F1 | Reviewed mapping F1 |
|---|---:|---:|
| Binary classifier | 0.8571 | 0.8571 |
| NMF dominant | 0.3333 | 0.2963 |
| NMF weight >= 0.3 | 0.3729 | 0.3793 |
| NMF weight >= 0.5 | 0.3556 | 0.2500 |
| BERTopic | 0.5172 | 0.4286 |

NMF coverage was 235/240; classifier and BERTopic 240/240. Do not select topic labels or thresholds by optimizing these holdout scores. Semantic topic labels and post-level classification serve different goals.

## Robustness run

Inputs: exported `Task_A_Robustness_Results.zip`, `Task_A_Refresh_Results.zip`, and the previously validated results. `65_topic_robustness.py` generated five aggregate CSVs: monthly (8,352 rows), ITS (174), placebo (522), support (174), and body coverage (144). All ITS specifications have 48 eligible months and status `ok`; there are no duplicate sample/subreddit/family keys. Ten specifications were evaluated (weighted/dominant NMF and BERTopic, submitted/visible; classifier submitted/visible; paired title/title+body NMF). The FDR correction scope follows each analysis script's grouping and may differ between the three-measure comparison and robustness outputs; use the corresponding q-values rather than merging them across runs. Placebo criterion compares the magnitude of the immediate coefficient with the maximum absolute placebo coefficient; it is not itself a formal causal identification test.

The body comparison includes 69,695 of 70,680 eligible historical posts (98.61%). Both representations use the same paired posts and the same fitted title model and vectorizer. This is projection sensitivity, not a separately trained body model. Execution uses scikit-learn 1.9.1 (matching saved estimator metadata), spaCy 3.8.18 and en_core_web_sm. The original preprocessing spaCy/model versions have not been independently established. The run did not overwrite canonical estimates or models.

## H1: immediate shift, not sustained growth

All ten LLM/GenAI specifications give positive immediate coefficients in each community. Positive coefficient + FDR q < .05 + passing all placebo magnitudes: ML 10/10; learnML 10/10; DL 3/10. These are correlated sensitivity specifications, not independent replications. The binary classifier meets all three conditions for every community in both submitted and visible samples. The reviewed topic models provide weaker evidence in DL.

| Community | Submitted immediate log-odds | Visible immediate log-odds | Submitted Dec 2024 gap (pp) | Visible Dec 2024 gap (pp) |
|---|---:|---:|---:|---:|
| ML | 0.8853 | 0.6696 | -2.9177 | -17.4452 |
| DL | 0.5779 | 0.6135 | 2.9917 | 3.2320 |
| learnML | 0.7016 | 0.6914 | 3.4196 | 3.0525 |

The gaps are fitted prevalence minus extrapolated counterfactual, not raw pre/post differences. The negative ML gap is compatible with a positive immediate shift and subsequent deceleration. The large visible/submitted divergence cautions against claims of sustained growth or attributing changes to moderation alone. Archive removal metadata may be imperfect; visible selection is a survival-conditioned sensitivity sample. ITS evidence describes temporal association; contemporaneous events and prior trends preclude causal attribution to ChatGPT alone.

## H2: between-community ranking

The submitted classifier ranks ML first, learnML second, DL third in immediate log-odds shifts. The visible classifier ranks learnML first, ML second, DL third. The original prediction of ML largest and learnML smallest is not robust. No formal between-community coefficient-difference test was performed; rankings are descriptive.

## H3: relative decline in classical DL/CV

All eight applicable topic-model specifications estimate negative December 2024 gaps in each community. ML gaps range from -17.14 to -2.91 pp (8/8 negative significant immediate shifts passing placebo); DL from -16.50 to -8.20 pp (6/8); learnML from -9.46 to -5.72 pp (0/8). This supports a broad relative-share decline, with weaker intervention-specific evidence for learnML. It does not imply falling absolute counts.

| Community | Paired title LLM immediate log-odds | Paired title+body |
|---|---:|---:|
| ML | 0.2799 | 0.2135 |
| DL | 0.1085 | 0.1595 |
| learnML | 0.1888 | 0.1273 |

## Final interpretation and remaining integration

- H1 supported by the primary classifier; topic model agreement partial, especially in DL.
- H2 mixed and specification dependent, not a confirmed ordering.
- H3 supported with qualifications (relative topic share).
- Do not infer demand or user preference from supply-side topic prevalence. Task B has an unresolved capture comparability limitation. Research-to-applied shifts are addressed jointly with Task F.
- Keep original and reviewed mappings and the frozen validation results; avoid replacing the holdout or refitting after observing its performance.
- Task A computational analyses are complete based on the successful local executions and exported aggregates. Final repository integration, environment provenance, full end-to-end rerun, and final paper reporting remain. The report does not independently verify every post-level artifact, annotation provenance, or historical embedding generation order.
