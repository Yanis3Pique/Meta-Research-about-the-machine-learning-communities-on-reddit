# Task D — Convergence robustness

Copy the Python script and test into the project root. With the dedicated NLP environment:

```powershell
$py = ".\.venv-nlp\Scripts\python.exe"
& $py -m unittest -v test_convergence_robustness
& $py 42_convergence_robustness.py
Compress-Archive -Path results/d_robustness_*.csv -DestinationPath Task_D_Robustness_Results.zip -Force
```

This is a new sensitivity analysis, not a replacement of canonical results. It requires the two existing embedding arrays, title export, training sample, lemmas, NMF weights and frozen classifier predictions. No topic model, embedding model or LLM classifier is refit. Subreddit classifiers are fitted in five-fold CV, with pooled out-of-fold macro-F1 and confusion counts. The same sample size is used across four conditions per quarter (minimum available count capped at 1,000 per community for tractability). Restriction to NMF-assigned posts makes samples comparable across methods. Exact cross-post matches are Unicode/case/whitespace normalized titles across communities within inclusive ±7 days (all four subreddits); both sides are removed in the exclusion conditions. This does not detect paraphrases. Binary LLM predictions replace NMF-family proxies for exclusions. The focused lexical mask deliberately avoids general terms such as code, model and build; it is a narrower sensitivity, not the original top-100 masking rule. Existing title lemmatization may have lost formatting distinctions; leakage cleanup removes recognizable subreddit names and tags, not every possible community cue.

NMF JSD has 200 bootstraps and embedding cosine distances 100; excess over shuffled baseline and percentile ranges are reported. The reference profile is fixed to assigned non-cross-post LocalLLaMA 2023 titles, so even the non-LLM sensitivity uses that same reference; own 2021 H1 baseline likewise excludes cross-posts. Reference JSD is computed in the NMF topic space, not TF-IDF. Temporal trends use Kendall tau and exploratory OLS trend + first full post-quarter level indicator with HAC lag 1; FDR is applied within output measure families. Quarterly 2022Q4 is classified as pre for this descriptive comparison, although it includes December 2022. Fightin' Words ranks distinctive vocabulary in 2021–22 and 2023–24 with pooled informative prior mass 1000, minimum token support; rankings are descriptive. No raw titles are exported. Subreddit classifier sensitivity uses matched sample sizes but different random subsets across conditions; not independent replications.

The script verifies ID alignment and the recorded training row positions, and checks embedding length and validity. Embeddings are stored without per-row IDs; this checks current export alignment, not historical array provenance. Nine synthetic unit tests passed; the complete run on the real corpus remains untested. The `--cap` and `--embedding-boots` arguments control computational cost; use defaults for comparability. No existing results are overwritten (only `d_robustness_*.csv` outputs are updated on rerun).
