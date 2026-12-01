# Human validation — Task A (62)

## Why two different samples?

- **Annotator audit:** reuse the original 200 titles from `processed/hand_labels.csv`, a subset of the 1,992 titles annotated by Qwen. Compare Qwen's binary and post-type labels with human consensus. Do not evaluate the final trained classifier on these titles.
- **Classifier holdout:** 240 other titles, 20 per historical subreddit × calendar year (12 cells). Exclude every training ID and every exact title match after Unicode, case and whitespace normalization. Deduplicate the holdout itself. Fixed seed 62026, no selection based on predictions. This is a holdout for supervised classifier training, not for the pretrained encoder or unsupervised topic models; near-duplicates may remain. Equal-cell sampling is not a corpus-proportional accuracy estimate. LocalLLaMA is outside the classifier's original training/validation scope.
- **NMF topic review:** review all 20 existing topics with 12 representative titles each (where available), after the independent title review. No NMF retraining or changes to the taxonomy until reviewed.

## Run (PowerShell, repository root)

```powershell
python -m unittest -v test_human_validation
python 62_human_validation.py prepare
```

Prerequisites in `processed/`: `modeling_corpus.csv`, `titles_for_embedding.parquet`, `llm_sample.parquet`, `llm_labels.jsonl`, `llm_pred.parquet`, `hand_labels.csv`, `doc_topics.parquet`, `bertopic_doc_topics.parquet`. Also `config/topic_labels.csv`, `results/a_bertopic_family_map.csv`, `results/a_llm_classifier_cv.csv` and (for topic review) `results/a_topics.csv`. If the existing hand sheet is missing, recover the original from the teammate or GPU server first; do not rerun training or overwrite labels just to make the script pass. Requires pandas, numpy, scikit-learn and pyarrow (existing project dependencies).

The script checks training IDs/row indices against the existing embedding title export, compares the corpus title export and freezes input files via SHA-256. It cannot establish that the previously generated embedding array actually corresponded to the titles beyond these checks. If any input is missing or inconsistent, stop and inspect the error. A repeat `prepare` preserves the original review. **Do not edit or recreate predictions, model thresholds, topic mappings, or training data before this validation is finalized.**

### Independent annotation (each reviewer completes all 440 rows)

- `processed/human_validation/reviewer_A.csv` — reviewer A
- `processed/human_validation/reviewer_B.csv` — reviewer B

Share each reviewer only their own sheet and these guidelines, not private sample metadata, model outputs, or the other person's labels. Randomized order, titles only (same text as model), no source/year fields or model predictions. Do not research posts or use AI to produce labels. If you have already seen the original predictions or hand-labeled titles, document this as possible reviewer exposure.

Edit only `llm_genai`, `post_type` and optional `note`. Preserve row IDs and text. Import the CSV into a spreadsheet as UTF-8 with all columns as text (do not execute formula-like titles); alternatively edit in a CSV editor. Save UTF-8 comma-separated CSV. Do not save an XLSX in place of the CSV.

#### Binary label — same definition as Qwen prompt v1

`yes`: the main subject is LLMs OR generative AI, including chatbots, prompting, RAG, LLM agents, fine-tuning/running LLMs, text/image/audio/video generation, diffusion, GANs for generation, news/opinions on those models. `no`: classic DL/CV, classification, RL, general ML, career, generic AI without evidence of generative models, or incidental LLM mentions. Use the title only; for unclear titles choose the best supported label and note uncertainty, without inventing context. No `maybe` labels.

Illustrative examples (not sampled posts):

| Title | llm_genai | post_type |
|---|---|---|
| How can I fine-tune LLaMA on a 12GB GPU? | yes | question |
| I built a RAG chatbot for my PDFs | yes | project |
| Stable Diffusion 3 has been released | yes | news |
| Comparing GANs and diffusion for image generation | yes | discussion |
| How to improve YOLO object detection accuracy? | no | question |
| A survey paper on convolutional neural networks | no | research |
| Best resources for starting a career in AI? | no | career |
| Is AI overhyped? | no | discussion |

`post_type`: choose one of `question` (asks for help/explanation/recommendation), `project` (author's own work), `news` (release/news/event), `discussion` (opinion/debate), `resource` (shares tutorial/course/article/dataset/tool by others), `career` (jobs/study/career/degree), `research` (presents or summarizes a research paper), `other` (none/unclear). When overlapping, choose the main communicative purpose; e.g., a career question is `career`, a question seeking help debugging a paper implementation is `question`. Record ambiguous decisions in `note`.

### Agreement and consensus

When both sheets are complete:

```powershell
python 62_human_validation.py agreement
```

This produces `results/a_human_interannotator.csv` with raw agreement and Cohen's kappa separately for both samples and both label types. Undefined kappa is left missing. It also creates `processed/human_validation/adjudication.csv` with disagreements only, still without model predictions. Discuss those rows together. Fill `final_llm_genai`, `final_post_type`, optional `adjudication_note`; previously agreed fields are prefilled and must remain unchanged. Preserve both independent sheets. If there are no disagreements, the empty (header-only) adjudication file is sufficient.

```powershell
python 62_human_validation.py evaluate
```

Outputs: `results/a_human_validation.csv` (accuracy, precision, recall, binary/macro F1, kappa, confusion matrix, sample size, model coverage for Qwen/held-out classifier/NMF/BERTopic), `results/a_human_post_type.csv` (Qwen post-type evaluation), and private consensus/prediction details in processed/. NMF unassigned and BERTopic unmapped/outliers are treated as abstentions; their evaluation is conditional on coverage, not directly comparable to a full-coverage classifier without that qualification. The script does not use this sample to tune any threshold. If results motivate tuning, create a fresh final test set. Subreddit-specific metrics have small sample sizes; report support and avoid overinterpreting them. No statistical confidence intervals are implemented in this first package.

### Topic review (after title evaluation)

```powershell
python 62_human_validation.py topics
```

Review your own `topics_reviewer_A.csv` or `topics_reviewer_B.csv` in the same folder. Fill `label` (brief descriptive name), `family` (one of the existing family IDs printed by the script), `coherent` (`yes`, `partly`, `no`) and optional `note`. Use terms and examples, not current draft topic names. Examples are random among titles with topic weight >=0.5 where possible; otherwise highest positive weights. They are illustrative of strong topic membership, not a random sample of all assigned posts. `yes`: consistent theme, `partly`: recognizable theme but mixed/noisy examples, `no`: no reliable theme. Review independently.

```powershell
python 62_human_validation.py topic-agreement
```

Produces `results/a_human_topic_agreement.csv` and `processed/human_validation/topics_adjudication.csv`. Agree on final labels, family and coherence for all 20 topics. Do not update `config/topic_labels.csv` automatically; first inspect decisions and plan dependent reruns if family assignments change.

## Tests and scope

Eight synthetic tests include a mocked-Parquet end-to-end run. Actual local Parquet files are needed for real validation. The human annotations must come from the two project reviewers, not an LLM. No GPU or new model training is required. Do not commit `processed/` or individual post texts. Share only aggregate metrics unless needed for a local private review.
