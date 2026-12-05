# Meta-Research about the Machine Learning Communities on Reddit

**NLP 2 — AI Master's research project**

We study how four machine-learning communities on Reddit evolved from 2021 to 2024, with December 2022 as the monthly intervention boundary following ChatGPT's release on 30 November 2022. Our analyses are observational, not causal.

## Data

| Stage | Posts |
|---|---:|
| Raw submissions | 230,298 |
| Initially cleaned | 230,159 |
| Final modeling corpus | 224,300 |

MachineLearning, learnmachinelearning and deeplearning cover 2021–2024. LocalLLaMA covers 2023–2024 only and serves as a post-period reference, not a fourth before/after community. Monthly analyses use December 2022 as the breakpoint; quarterly analyses use calendar quarters. Titles are the primary text representation. Eligible post bodies are used in a paired sensitivity analysis.

Raw archives, processed data, per-post predictions, example titles, annotation sheets and fitted model files are private local inputs and are not distributed in Git. Obtain the same archive snapshot and frozen processed artifacts from the project team under appropriate access conditions.

## Research tasks and conclusions

| Task | Methods | Main findings |
|---|---|---|
| A — Topic evolution | TF-IDF, 20-topic NMF, BERTopic, frozen embedding classifier, interrupted time series (ITS), placebo tests | Immediate LLM/GenAI increases are robust for the classifier; topic mapping and visibility affect long-run estimates. |
| B — Engagement | Within-month ranks, adjusted regressions, capture-age sensitivity, within-regime comparisons | H6 is inconclusive because engagement capture ages change sharply. |
| D — Community convergence | Balanced quarterly samples, excess JSD/cosine distance, subreddit prediction, distinctive vocabulary | No robust general convergence; movement toward the fixed 2023 LocalLLaMA profile is supported with qualifications. |
| F — Link sources | Reviewed domain taxonomy, category/domain presence, coverage checks, complete-case and missingness bounds | Named-domain changes survive complete-case filtering but do not establish an intervention-specific effect. |

The binary classifier uses logistic regression on Qwen3-Embedding-4B title embeddings, trained on 1,992 Qwen-labeled titles. It reaches positive-class F1 = 0.8571 on a separate 240-title supervised holdout against an adjudicated reference. The reference evaluation uses 440 titles overall (200 annotator-audit and 240 holdout); 27 holdout titles are positive. Report the actual annotation provenance and AI-assisted adjudication accurately; the original evaluation scripts and outputs use model-reference terminology. Do not equate reference agreement with independently verified human ground truth.

The reviewed NMF family mapping is in `config/topic_labels.csv`; the original mapping is preserved in `config/topic_labels_original.csv`. NMF and BERTopic describe topic structure; the binary classifier is the primary individual-post LLM/GenAI measure. The holdout was not used for threshold tuning or refitting after review.

## Setup (Windows PowerShell, cached CPU analysis)

```powershell
python -m venv .venv-nlp
$py = ".\.venv-nlp\Scripts\python.exe"
& $py -m pip install -r requirements-lock.txt
& $py -m pip check
& $py -c "import sklearn, spacy; print(sklearn.__version__); spacy.load('en_core_web_sm')"
& $py -m unittest discover -s . -p "test_*.py" -v
```

`requirements-lock.txt` records the tested Windows CPU environment including scikit-learn 1.9.1, spaCy 3.8.18 and the spaCy English model. If the lock cannot be installed on a different platform, use `requirements.txt` and install the English model with `python -m spacy download en_core_web_sm`; document all version differences. Load only trusted serialized model files. GPU training and embedding environments were separate and their exact historical package/model revisions have not been independently recovered.

## Data preparation (raw archives)

Place the original submission archives under `reddit/subreddits24/`:

- `MachineLearning_submissions.zst`
- `learnmachinelearning_submissions.zst`
- `deeplearning_submissions.zst`
- `LocalLLaMA_submissions.zst`

In a separate working copy, run `clean_data.py`, `build_corpus.py` and `00_data_checks.py` in order. The optional inspection scripts diagnose data quality. The same archive snapshot is needed to reproduce counts; use the original `REDDIT_AUTHOR_SALT` if stable author hashes are required, and never publish the salt.

Do not rerun raw-data preparation or retraining in the validated working copy: doing so may change the frozen inputs and invalidate reference fingerprints.

## Reproducing final analyses from frozen artifacts

The final CPU analysis consumes existing `processed/modeling_corpus.csv`, `titles_lemma.parquet`, `titles_for_embedding.parquet`, `doc_topics.parquet`, `bertopic_doc_topics.parquet`, `nmf_model.pkl`, `llm_sample.parquet`, `llm_labels.jsonl`, `llm_pred.parquet`, `hand_labels.csv`, `link_features.parquet`, both Qwen embedding arrays and the private `processed/human_validation/` review files and original backup. Keep the final reviewed taxonomy and both topic mappings. The original annotation/validation baseline must be retained byte-for-byte, including the original BERTopic mapping and result tables in `baseline_before_topic_review`.

Use the isolated cached-data verification script:

```powershell
& $py 67_verify_reproduction.py
```

It checks prerequisites, copies the scripts, config and needed cached inputs into a new local directory under `processed/reproduction_check/`, reruns the final analyses, and compares regenerated CSVs with the currently published aggregate results using numeric tolerances. The large embedding arrays are hard-linked on the same volume and read only; do not edit them. No original results are replaced. Logs and aggregate comparison results remain in the verification directory. A failed comparison requires investigation, not automatic replacement of published values.

The verification is a cached-artifact replay, **not** a fresh raw-data-to-model reproduction. The latter requires the original training environment, archive snapshot, embedding/model revisions, reference data and manual decisions.

### Script order and authoritative outputs

| Stage | Script(s) | Main outputs |
|---|---|---|
| Topic prevalence and mapping | `13_topics_time.py`, `14_topics_compare.py` | `a_prevalence_monthly.csv`, `a_bertopic_family_map.csv`, `a_its_by_model.csv` |
| Mapping and reference refresh | `64_refresh_topic_results.py` | `a_reviewed_*.csv`, `a_its_three_measures.csv` |
| Topic sensitivity | `65_topic_robustness.py` | `a_robustness_*.csv` |
| Engagement | `30_engagement.py`, `31_engagement_capture.py`, `32_engagement_within_period.py`, `33_engagement_figures.py` | `b_*.csv`, engagement closeout figure |
| Convergence | `42_convergence_robustness.py` | `d_robustness_*.csv` |
| Link coverage | `22_link_sensitivity.py` | `f_sensitivity_*.csv` |
| Final integration | `66_finalize_outputs.py` | `processed/integration_review/f_h4_*.csv` and refreshed figures |

`66_finalize_outputs.py` is the current H4 entry point; it verifies saved link features against the final extractor in `20_links.py`. It reuses aggregation functions from `21_links_h4.py`, but **do not run `21_links_h4.py` directly**, because its historical loader expects obsolete link-event artifacts. The integration results are promoted to `results/` only after review. H4 uses external-link posts (57,296); the general Task F link-bearing denominator (73,111) includes eligible Reddit links as well.

Earlier `nmf_analysis.py`, `40_convergence.py`, `41_convergence_embeddings.py` and historical aggregate outputs are retained as development baselines, not the primary final analysis. Earlier Task F manifests may describe older taxonomies; use final coverage/sensitivity and integration reports for the final counts.

### Model creation (historical, separate environment)

`10_topics_select.py` evaluates the NMF grid; `11_topics_fit.py 20` fits the selected model (use the original recorded seed for exact reproduction). `50_embed.py export` creates title exports; `50_embed.py embed Qwen/Qwen3-Embedding-0.6B` and `50_embed.py embed Qwen/Qwen3-Embedding-4B` generate embeddings using PyTorch and sentence-transformers. `12_topics_bertopic.py` consumes embeddings with BERTopic, UMAP and HDBSCAN. `60_llm_annotate.py` uses a local llama.cpp server; `61_llm_classifier.py` fits the classifier. These are historical generation steps; do not run them over the frozen analysis inputs. Model creation may require a GPU and separately compatible versions of torch, sentence-transformers, bertopic, umap-learn and hdbscan. No claim is made that the CPU lock reproduces the original GPU training environment.

## Final hypothesis status

- H1: supported by primary classifier, partial agreement from topic models.
- H2: mixed, specification-dependent.
- H3: supported with qualifications (relative topic shares).
- H4: mixed; research and implementation coexist.
- H5: descriptively supported; not an established intervention effect.
- H6: inconclusive due to capture-age comparability.
- H7: general convergence not supported; pairwise descriptive evidence.
- H8: supported with qualifications, strongest for deeplearning.

See `docs/research_design.md` for the design and `docs/task_a_final_report.md`, `docs/task_b_final_report.md`, `docs/task_d_final_report.md`, `docs/task_f_final_report.md` and `docs/task_f_sensitivity_report.md` for results and limitations. The closeout reports and final aggregate sensitivity outputs supersede preliminary findings in the earlier design notes.

## Limitations and responsible interpretation

Reddit archive coverage and removal metadata change over time. Recorded retrieval/update ages are proxies, not verified engagement observation times. Titles omit context, topic models mix concepts, and reference annotations are imperfect. Link coverage is 95.12% at the fully mapped post level; worst-case category bounds are often inconclusive. The convergence checks identify potential shared titles, not verified Reddit cross-post metadata. ITS and placebo checks cannot isolate ChatGPT causally. GPU training provenance and raw archive reproducibility require separate verification.

Commit only explicitly reviewed source code, aggregate CSVs, figures, configurations and documentation. Never use blanket staging to publish individual posts, annotation sheets, private artifacts, credentials or local environments.

## Teacher-feedback extension

See [Final experimental report](docs/teacher_feedback_report.md)
for comparison communities, manual human validation,
user migration, contributor composition, robustness
analyses and reproducibility verification.