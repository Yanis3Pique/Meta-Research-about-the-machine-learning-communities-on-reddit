# Task F — Final coverage sensitivity and closeout

## Scope

This supplement to the original Task F report documents the final sensitivity analysis exported by `22_link_sensitivity.py`. It uses the existing link taxonomy and extraction pipeline. The seven aggregate CSVs in `Task_F_Sensitivity_Results.zip` were inspected; the underlying local corpus was not independently rerun. The results concern the three historical subreddits unless pooled coverage is explicitly reported. Pre/post boundary: December 2022. Domain and category presence can overlap within a post.

## Coverage reproduction

| Measure | Mapped | Total | Coverage |
|---|---:|---:|---:|
| individual_links | 120,854 | 125,734 | 96.12% |
| primary_links | 36,309 | 37,343 | 97.23% |
| post_domains | 92,458 | 96,591 | 95.72% |
| fully_mapped_posts | 69,545 | 73,111 | 95.12% |

The pooled fully mapped post target of 95% is met. It is not met separately in MachineLearning or learnmachinelearning. LocalLLaMA has no pre-intervention observations.

| Community | Pre fully mapped | Post fully mapped |
|---|---:|---:|
| MachineLearning | 90.98% | 96.29% |
| deeplearning | 96.47% | 95.41% |
| learnmachinelearning | 94.41% | 93.67% |

## H5: named domains

Percentage-point changes in domain presence among link-bearing posts, with and without restricting to fully mapped posts. Adjusted p-values are from the exported pre/post tests; those tests do not account for temporal dependence or establish an intervention effect.

| Community | Domain | All delta (pp) | Fully mapped delta (pp) | All q | Fully mapped q |
|---|---|---:|---:|---:|---:|
| MachineLearning | arxiv.org | -1.750 | -2.108 | 3.413e-05 | 1.913e-06 |
| MachineLearning | github.com | +2.156 | +2.208 | 2.099e-06 | 2.059e-06 |
| MachineLearning | huggingface.co | +2.156 | +2.156 | 5.798e-35 | 7.044e-32 |
| deeplearning | arxiv.org | -5.628 | -5.800 | 2.068e-24 | 2.472e-24 |
| deeplearning | github.com | +0.106 | +0.183 | 0.8783 | 0.7961 |
| deeplearning | huggingface.co | +0.928 | +0.950 | 2.099e-06 | 1.913e-06 |
| learnmachinelearning | arxiv.org | -0.387 | -0.443 | 0.07628 | 0.05105 |
| learnmachinelearning | github.com | +2.494 | +2.589 | 6.96e-09 | 5.402e-09 |
| learnmachinelearning | huggingface.co | +1.122 | +1.056 | 4.764e-14 | 6.459e-12 |

All nine signs agree across samples. Seven of nine comparisons have q < 0.05 in each condition; GitHub in deeplearning and arXiv in learnmachinelearning do not. H5 is descriptively supported, not causally established.

## Category sensitivity

All 33 observed category changes preserve their sign in the complete-case sample. The worst-case bounds conservatively treat every incompletely mapped post as potentially containing or not containing the category. Only the following three contrasts exclude zero:

| Community | Category | Lower (pp) | Upper (pp) |
|---|---|---:|---:|
| deeplearning | blog/tutorial | -8.383 | -0.256 |
| deeplearning | reddit-media | +3.269 | +11.396 |
| learnmachinelearning | reddit-media | +0.049 | +11.977 |

The bounds are category-by-category, not simultaneous confidence intervals; they address uncertainty due to incomplete mapping rather than sampling uncertainty or erroneous domain extraction/classification. They do not imply that the adverse allocations are likely.

## Category distribution tests

| Community | All classified primary-category posts: Cramer V | Fully mapped: Cramer V |
|---|---:|---:|
| MachineLearning | 0.1187 | 0.1181 |
| learnmachinelearning | 0.1205 | 0.1202 |
| deeplearning | 0.1621 | 0.1626 |

All six adjusted p-values are below 0.05. Effect sizes are small to modest. The tests omit unclassified primary categories and do not establish an intervention-specific effect.

## ITS and placebo tests

All 54 exported ITS rows have status ok and 48 months. The `all_available` and matched-month `all` results are identical because no months were lost; therefore there are 36 distinct fits across the two distinct sample conditions. No fit passes the immediate-level placebo criterion. The code category and GitHub in learnmachinelearning have FDR-significant positive immediate coefficients in both conditions but fail the placebo criterion. Significant slope changes alone do not rescue a failed immediate-level placebo criterion.

## H4: research and implementation

Among research-tagged, fully mapped link-bearing MachineLearning posts (1,766 pre; 1,965 post):

| Domain | Pre (%) | Post (%) |
|---|---:|---:|
| arxiv.org | 60.362 | 58.321 |
| github.com | 19.932 | 26.056 |
| huggingface.co | 0.793 | 4.682 |

Research-tagged posts retain substantial arXiv presence while GitHub and Hugging Face presence increases. Project-tagged posts also show rising Hugging Face presence, but GitHub presence decreases. These are descriptive conditional shares among tagged link-bearing posts, not estimates of research prevalence across all posts. H4 remains mixed: the evidence suggests increasing integration of research and implementation, rather than a universal substitution of research by applied work.

## Final interpretation

- H4: mixed evidence.
- H5: descriptively supported; named-domain signs stable under complete-case filtering, but no immediate ITS effect passes the placebo criterion.
- The coverage target is pooled and the conservative bounds reveal residual sensitivity to nonrandom missingness.
- Named-domain presence is separate from broad category classification; the category bounds are not domain-specific bounds.
- Source extraction, taxonomy quality, archive completeness and temporal dependence remain limitations.
- The computational sensitivity stage is complete; preserve the original results and commit aggregate outputs only.

## Reproduction

Run `python -m unittest -v test_link_sensitivity` followed by `python 22_link_sensitivity.py` in the project environment. Archive `results/f_sensitivity_*.csv`. The report summarizes the supplied execution outputs rather than claiming an independent end-to-end rerun.
