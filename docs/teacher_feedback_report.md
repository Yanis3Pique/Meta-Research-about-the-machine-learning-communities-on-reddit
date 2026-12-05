# Teacher-feedback extension — December 2026

The original four-community modelling corpus and its cached analyses remain frozen. This extension adds two comparison communities, independent manual annotation, and contributor-level exploratory analysis. It does not claim that ChatGPT caused observed changes.

## Data and execution

- Original corpus: 224,300 submissions (unchanged).
- Comparison archives: statistics and datascience, 2021–2024. Of 127,350 raw submissions, 124,085 remain eligible; 150 posts are sampled per subreddit-month, yielding 14,400 classified titles. The two comparison groups are themselves exposed to GenAI.
- Original Qwen3-Embedding-4B classifier reconstructed from frozen training labels and embeddings: 6,053 checked historical predictions, 100% binary agreement, MAE 5.62e-9, maximum probability error 2.98e-8, threshold 0.60 (local execution log). Historical embedding environment revisions were not independently recovered.
- All private data stay under `processed/teacher_feedback/`. Do not publish raw archives, usernames or hashes, reviewer sheets, private keys, individual predictions, model weights, or the author salt. Annotation CSVs and their backups stay private. The observed author-hash mapping was subsequently audited against the original raw archives; see below.
- Original seed 42, feedback extension seed 20261205. Do not overwrite samples or rerun original preprocessing/training in the validated working copy.

## New outputs

| Analysis | Script | Aggregate results under `results/teacher_feedback/` |
|---|---|---|
| Controls and event sensitivity | `teacher_feedback_controls.py` | `g_control_sampling_counts.csv`, `g_monthly_prevalence.csv`, `g_controlled_its.csv`, `g_control_placebo.csv` |
| Historical manual audit | `teacher_feedback_start.py` | `h_manual_agreement.csv` |
| Control classifier validation | `teacher_feedback_controls.py` | `g_control_human_validation.csv` |
| Author overlap and transitions | `teacher_feedback_start.py` | `ij_author_coverage.csv`, `i_author_overlap.csv`, `i_author_transitions.csv` |
| Contributor composition | `teacher_feedback_start.py` | `j_author_cohorts.csv`, `j_author_decomposition.csv` |
| Threshold sensitivity, monthly transitions, missing authors | `teacher_feedback_verify.py sensitivity` | `g_threshold_sensitivity.csv`, `i_threshold_sensitivity.csv`, `j_threshold_sensitivity.csv`, `i_cumulative_transitions.csv`, `ij_author_missingness.csv` |
| Raw author-hash consistency | `teacher_feedback_verify.py hash-audit` | `ij_hash_audit_coverage.csv`, `ij_hash_audit_consistency.csv` |
| Independent historical classifier validation | `teacher_feedback_verify.py evaluate-holdout` | `h_independent_classifier_validation.csv` |
| Explicit-mention sensitivity | `teacher_feedback_closeout.py lexical` | `g_lexical_monthly.csv`, `g_lexical_cits.csv`, `i_lexical_transitions.csv`, `j_lexical_decomposition.csv`, `h_lexical_validation.csv` |
| Cached-input replay | `teacher_feedback_closeout.py replay --include-hash` | `verification_replay.csv` |

## Execution order (local Windows PowerShell)

The following documents the completed run. Do not execute preparation again over existing review files. GPU inference is performed separately with the portable control sample and reconstructed weights, using the original Qwen3-Embedding-4B configuration as closely as possible. Never upload private artifacts publicly.

```powershell
$py = '.\.venv-nlp\Scripts\python.exe'
& $py teacher_feedback_start.py prepare-manual
& $py teacher_feedback_start.py authors
& $py teacher_feedback_controls.py prepare --per-month 150
& $py teacher_feedback_controls.py fit
& $py teacher_feedback_controls.py review-sheets
# In separate CUDA embedding environment:
# python teacher_feedback_controls.py infer --work <private-work-directory> --batch 32
# Return control_predictions.csv to processed/teacher_feedback/controls/.
& $py teacher_feedback_controls.py analyze
# After independent human annotation and adjudication of disagreements:
& $py teacher_feedback_start.py evaluate-manual
& $py teacher_feedback_controls.py review-results
& $py teacher_feedback_verify.py sensitivity
& $py teacher_feedback_verify.py hash-audit
& $py teacher_feedback_verify.py prepare-holdout --per-cell 10
# Both reviewers independently annotate the new holdout; resolve disagreements blind.
& $py teacher_feedback_verify.py evaluate-holdout
& $py teacher_feedback_closeout.py lexical
& $py -m unittest discover -s . -p 'test_*.py' -v
& $py teacher_feedback_closeout.py replay --include-hash
```

If opening reviewer CSVs in Excel, import all title fields as text; Excel may evaluate leading hyphens as formulas. One control title (C0026) was corrupted in both reviewer files; the original title was restored and reannotation requested before evaluation.

## Findings and caveats

- CITS uses equally weighted monthly community means and OLS on their percentage-point difference, linear differential trend, December 2022 step, post-break slope, academic-term and June 2023 blackout controls, HAC lag 3. Sensitivity adds September 2022 Stable Diffusion and April 2023 LLaMA/GPT-4-period level steps. Combined submitted primary shift +10.19 pp (95% CI 6.21–14.17), event-adjusted +6.90 pp (4.39–9.42). The 12 levels are positive and exceed their corresponding primary-model placebo magnitudes; pre-trends differ and visible monthly support is limited (60/96 control cells below 50 posts). These estimates are classifier-dependent and observational, not causal.
- Historical manual audit: 192 training-sample titles (16 per historical subreddit-year), two independent human annotations, two disagreements adjudicated. Human-human kappa 0.923; Qwen-consensus 0.580, F1 0.625 (TN 159, FP 18, FN 0, TP 15). Qwen labels 33 positives versus 15 in consensus; do not imply human-ground-truth classifier accuracy. The original 240-title model-assisted holdout remains separate.
- Controls: 80 reviewed titles (10 per subreddit-year), human-human kappa 1.000, classifier-consensus kappa 0.661, F1 0.667, TN 78, FP 0, FN 1, TP 1. Only two positives, so recall is poorly determined; statistics has no positives and kappa is undefined. Differential measurement error remains possible.
- Author overlap, among known hashes: 2,450 ML, 1,093 learnML and 480 DL post-period contributors also submit to LocalLLaMA. Baseline December 2021–November 2022 and follow-up March 2023–February 2024: prior predicted GenAI contributors more frequently appear in LocalLLaMA (rates 4.79% vs 1.72%, 4.32% vs 2.03%, 6.29% vs 2.28%). Stratified odds ratios (prior activity 1, 2–3, 4–9, 10+ posts) are 2.46, 1.83, 2.96, exploratory unadjusted intervals. Of 66 previously GenAI-oriented ML contributors observed in LocalLLaMA, 40 also post in ML. This is observed submission activity, not membership migration, competition, mutualism, or abandonment.
- Exact descriptive known-author prevalence decomposition (pp): ML +15.38 = within +19.55, activity +0.65, turnover −4.82; learnML +9.70 = +14.60, −1.51, −3.39; DL +9.28 = +13.40, −3.99, −0.13 (rounding). Within-author change is largest positive component; turnover is a residual relative to the continuing cohort. Missing author coverage differs pre/post. Cohort labels refer to observed contributions, not account registration. Predicted labels and unequal observation windows limit interpretation.

Related work: Nathan TeBlunthuis and Benjamin Mako Hill (2022), *Identifying Competition and Mutualism between Online Groups*, ICWSM 16, 993–1004, https://doi.org/10.1609/icwsm.v16i1.19352.

## Final validation and robustness (5 December 2026)

- Independent historical holdout: 120 fresh titles, stratified 10 per historical subreddit-year and excluding earlier training/reference samples. Human-human agreement 119/120, kappa 0.8846. The consensus contains four positives; classifier TN 101, FP 15, FN 0, TP 4, precision 0.2105, recall 1.0, F1 0.3478 and kappa 0.3098. The original model-assisted holdout is not a human-gold evaluation. The new human-reference results substantially limit confidence in semantic prevalence, including cross-community comparisons; a small positive count also limits recall estimation. Human audit of the Qwen training annotations, the historical classifier holdout and control validation are distinct samples and comparisons. Across these three studies, 392 titles received 784 initial human labels, excluding joint adjudication and repair of a corrupted title. Annotation provenance is based on the team’s account; independence cannot be established by agreement statistics alone.
- Decision thresholds 0.40, 0.50, 0.60, 0.70, 0.80: combined-control primary level shift ranges +9.25 to +11.02 pp, additional-event specification +6.62 to +7.69 pp. All 30 threshold/specification/comparison level confidence intervals exclude zero. The within-author component remains the largest positive component for all 15 community/threshold combinations; DL turnover becomes slightly positive at 0.70 and 0.80. Migration adjusted odds ratios remain positive in direction (greater than one); intervals exclude one at all thresholds for ML and DL, but not at 0.40 and 0.50 for learnML. Threshold checks do not correct systematic classification error and were not used for tuning.
- Missing authors: classifier-estimated pre/post changes for known-author vs all posts are similar (ML +15.38 vs +15.59 pp; learnML +9.70 vs +9.66; DL +9.28 vs +9.19). This cannot establish that unobserved author-level behaviour is similar. Raw archive audit matched all 205,406 known-author corpus posts, with 78,162 distinct raw authors and 78,162 distinct frozen hashes, no observed inconsistent mappings or collisions. Only aggregate counts were exported. The audit verifies the mapping for observed identities rather than recovering the original salt or establishing actual membership.
- Explicit-mention sensitivity: a fixed conservative regex in `teacher_feedback_closeout.py` measures explicit mentions, not general semantic GenAI relevance. Combined primary controlled level shift +5.9400 pp (95% CI 4.3392–7.5409); additional events +4.4346 (3.3190–5.5503). All six lexical immediate effects are positive with intervals excluding zero. Activity-stratified lexical migration ORs: ML 3.5998 (2.3306–5.5602), learnML 2.3923 (1.0518–5.4414), DL 3.3979 (1.3427–8.5988). Lexical within-author components: +12.795, +9.024, +9.596 pp, respectively. Directions agree with classifier-based analyses, not magnitudes or semantic ground truth. On the historical human holdout, lexical sensitivity misses all four positives (F1 0); on the controls it detects one of two positives (F1 0.667). Explicit mentions can be affected by changing terminology, especially around releases. Do not equate this proxy with semantic relevance or independent confirmation of classifier accuracy.
- Local regression suite: all 50 tests passed (including six feedback-extension synthetic tests). Deprecation warnings were present, but no failures. The cached replay matched all 24 expected aggregate CSVs with `rtol=1e-7`, `atol=1e-9` and dtype checking disabled, including the raw author-hash audit. `verification_replay.csv` is the replay report, not a 25th regenerated analysis artifact. This validates reproducibility from frozen local inputs, not fresh preprocessing, embeddings, annotation, training or GPU inference. The replay uses temporary copies of review folders and read-only-by-convention hard links for cached inputs; do not edit linked files. 

## Release boundary

The teacher-feedback experiments and local verification are complete for the agreed scope. Preserve all frozen inputs and annotations; publish only reviewed scripts, documentation, aggregate tables and figures. The original archive of 19 aggregate CSVs predates the five lexical outputs and the replay report; the final closeout export should contain all 24 analysis CSVs, `verification_replay.csv`, and the two control figures. The supplied terminal log reports successful replay of the five new lexical tables, but the latest shared ZIP was the older 19-table export; the final closeout ZIP still needs to be inspected before external release. 

All conclusions remain observational and exploratory where appropriate. No automatic claim of causation, membership migration, or reliable semantic ground truth follows from the robustness checks. This report does not modify the paper. Link to it from the main README and review the final diff before publishing the branch.

