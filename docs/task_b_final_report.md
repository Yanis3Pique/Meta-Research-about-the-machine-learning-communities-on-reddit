# Task B — Engagement Analysis: Final Computational Report

**Date:** 30 November 2026

**Status:** Computational work complete under the research-design validity-gate fallback. H6 remains inconclusive; classifier labels still require human validation. Based on real-data outputs in `Task_B_results.zip`, `Task_B_capture_results.zip` and `Task_B_within_period_results.zip`.

## Findings and decision

The primary regression of comment percentile ranks (75,560 visible, non-stickied posts, three historical communities, June–October 2023 excluded) produced the following estimated changes in the adjusted LLM/non-LLM gap. The unit is percentage points of within-subreddit-month engagement percentile rank, not percentage change in comment counts.

| Subreddit | Original change (pp) | Original FDR q | Recorded age ≥24h change (pp) | ≥24h unadjusted p | Recorded age 7–90 days, early-post comparison (pp) |
|---|---:|---:|---:|---:|---:|
| MachineLearning | +2.93 | .1191 | +10.86 | .000092 | +11.49 |
| learnmachinelearning | −3.11 | .0198 | +1.97 | .1160 | +2.95 |
| deeplearning | −2.98 | .0707 | +0.74 | .6771 | +1.10 |

The 7–90-day analysis has only 5–6 post-intervention months and reports exploratory point estimates only. The ≥24h analysis retains 44,601 posts, and the 7–90-day restriction retains 26,253. Ranks are recomputed within each selected sample; filtering changes both the composition and the reference population. These are sensitivity analyses, not validated replacements for the primary test. The age is the larger of valid recorded retrieval and update lags, not necessarily the age at which engagement was measured.

| Regime | Visible non-stickied posts | Recorded age ≥24h | Recorded age 7–90 days |
|---|---:|---:|---:|
| Pre (Jan 2021–Nov 2022) | 34,758 | 34,682 | 17,984 |
| Early post (Dec 2022–May 2023) | 9,024 | 8,329 | 8,269 |
| Excluded (Jun–Oct 2023) | 9,959 | 2,408 | 1,301 |
| Late post (Nov 2023–Dec 2024) | 31,778 | 1,590 | 0 |

The sign of the original negative estimates reverses in both learnmachinelearning and deeplearning when restricting recorded ages. No late-post observations have recorded age 7–90 days. The ≥24h window strongly selects later observations (retains about 5% of late-post visible posts). Within-month normalization cannot eliminate potentially differential observation times or selection bias. Removal flags also have limitations; results condition on recorded visibility. LLM classifier labels still require human validation.

**H6 verdict: inconclusive; the full-period change is not reliably identifiable from the available engagement metadata.** Do not interpret the original significant negative estimate or the sensitivity positive estimate as the definitive effect. The short early-post pattern is exploratory. The archive's recorded timestamps do not prove the observation ages of final engagement values. If independently verified comparable snapshots become available, revisit the original H6 question.

## Within-regime analysis (completed)

The fallback excludes June–October 2023 and fits separate models for pre (23 months), early post (6 months) and late post (14 months). The three sample scopes are all recorded-visible non-stickied posts, recorded capture age ≥24 hours, and recorded capture age 7–90 days. The outcome ranks are recomputed within each selected subreddit-month. Models adjust for the original controls and month fixed effects. At least 200 posts per LLM/non-LLM group and four overlapping months are required. No pre/post interaction is tested in this fallback. Early/late results are point estimates only; pre-period inference is exploratory, unadjusted, and clustered by month.

### Adjusted comment-rank differences (LLM minus non-LLM)

| Scope | Subreddit | Pre (pp) | Early post (pp) | Late post (pp) |
|---|---|---:|---:|---:|
| all_visible | MachineLearning | -1.48 | +10.99 | -1.24 |
| all_visible | learnmachinelearning | -3.51 | -0.32 | -7.41 |
| all_visible | deeplearning | -0.37 | +2.53 | -5.03 |
| at_least_24h | MachineLearning | -1.51 | +11.04 | Insufficient support |
| at_least_24h | learnmachinelearning | -3.50 | -0.32 | Insufficient support |
| at_least_24h | deeplearning | -0.29 | +2.53 | Insufficient support |
| 7_to_90_days | MachineLearning | +0.51 | +10.30 | Insufficient support |
| 7_to_90_days | learnmachinelearning | -3.94 | -0.37 | Insufficient support |
| 7_to_90_days | deeplearning | +0.32 | +2.49 | Insufficient support |

In r/MachineLearning, the early-post adjusted difference remains positive across all three scopes (approximately +10 to +11 percentile points). In the unfiltered early-post sample, 1,215 LLM-related posts had median seven comments, compared with four for 1,653 non-LLM posts; their no-comment rates were 9.96% and 15.85%, respectively. This is an exploratory within-period association, not evidence that the advantage increased relative to the pre-period. In r/learnmachinelearning, the pre-period adjusted comment association is negative across all three scopes (−3.51, −3.50, −3.94 pp; unadjusted p-values below .001). The late-period results are not interpretable as mature engagement: all three communities lack sufficient support for the ≥24h models and have no observations with a recorded age of 7–90 days.

### Verification and reproducibility

The project team's actual local run reported 17/17 unit tests passing and successful execution of the three scripts. The uploaded fallback CSVs contain 48 descriptive summaries and 81 model records, with no duplicate subreddit/scope/regime/outcome keys. Status counts: 27 exploratory pre-period associations, 36 exploratory point estimates, and 18 insufficient-support records. The all-visible fallback sample contains 75,560 posts. This verification checks the supplied aggregate results and logs; it is not an independent rerun on the full post-level data.

Run from the repository root with the existing corpus, classifier predictions and link features:

```powershell
python -m unittest -v test_engagement test_engagement_capture test_engagement_within_period
python 30_engagement.py
python 31_engagement_capture.py
python 32_engagement_within_period.py
```

Code: `30_engagement.py`, `31_engagement_capture.py`, `32_engagement_within_period.py` and their three test modules. Outputs: `results/b_validity.csv`, `results/b_descriptive.csv`, `results/b_models.csv`, `results/figures/fig_b_engagement_h6.png`, `results/b_capture_*.csv`, `results/b_within_period_models.csv` and `results/b_within_period_descriptive.csv`. The original forest plot must be labeled as the exploratory, capture-sensitive full-period analysis, not a definitive H6 test.

The planned negative-binomial, additional logistic and family-level before/after models were not implemented because they cannot repair the capture-comparability failure. They are not required for this fallback closeout; any later within-period exploration must be labeled as such. Before freezing paper results, validate the LLM labels against human annotations and reassess the estimates if classifier predictions change materially. No causal inference is warranted.
