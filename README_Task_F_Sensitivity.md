# Task F — final coverage sensitivity

Run in the NLP2 project root with the dedicated virtual environment.

```powershell
$py = ".\.venv-nlp\Scripts\python.exe"
& $py -m pip install tldextract
& $py -m unittest -v test_link_sensitivity
& $py 22_link_sensitivity.py
Compress-Archive -Path results/f_sensitivity_*.csv -DestinationPath Task_F_Sensitivity_Results.zip -Force
```

Inputs: modeling corpus, current `20_links.py`, current taxonomy, saved `link_features.parquet`, `f_coverage.csv`, corrected `13_topics_time.py`. Requires the same extraction behavior as the run producing the stored features; tldextract uses its packaged suffix snapshot offline. If the check fails, investigate version/extraction changes instead of bypassing it. Only aggregate outputs are written. No canonical files, mappings, or training artifacts are changed.

## Outputs
- `f_sensitivity_coverage.csv`: reproduced four coverage metrics.
- `f_sensitivity_category_bounds.csv`: pooled equal-category-weight pre/post shares for all link-bearing posts, complete cases, and conservative marginal bounds for every known category. A fully mapped post contributes its observed weight; an incompletely mapped post is allowed any weight between zero and one. A positive lower bound or negative upper bound establishes direction under these assumptions. Bounds are not simultaneous across categories; they are not confidence intervals and assume mapped posts are correctly classified and eligible URLs were correctly extracted.
- `f_sensitivity_domain_prepost.csv`: observed canonical arxiv.org, github.com, huggingface.co presence in any eligible link; all posts versus fully mapped posts, chi-square and BH within each condition (nine tests). Domain identity is distinct from taxonomy class.
- `f_sensitivity_monthly.csv`: monthly share and support for the three target categories and domains.
- `f_sensitivity_its.csv`: corrected ITS with all available months (>=100 link-bearing posts), plus a matched-month comparison of all and fully mapped posts (>=100 fully mapped posts/month). Requires at least 12 months before and after the intervention, variable outcomes and full-rank design. Three pre-period placebo breaks from existing project configuration; BH separately by measure kind and condition. Exploratory, not causal.
- `f_sensitivity_chi2.csv`: original representative-link chi-square and complete-case variant, using existing project implementation.
- `f_sensitivity_h4_tags.csv`: refreshed domain/category presence within visible, non-stickied ML tags, both conditions.

Complete cases can be selectively missing; agreement of results does not prove unbiased measurement. Host-level misclassification and extraction artifacts remain limitations. The bounds quantify only incomplete taxonomy mappings, not these additional errors. No new URL extraction heuristics or taxonomy edits are introduced.

Six synthetic unit tests passed. The full pipeline must be validated on the actual local corpus.
