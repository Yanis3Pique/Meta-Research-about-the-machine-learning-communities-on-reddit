# Cross-model annotation reference — 30 November 2026

This is **not human validation**. Reviewer A is Grok, reviewer B is Claude (exact model versions not provided). ChatGPT adjudicated disagreements after seeing both labels. The final reference is model-derived, not verified human ground truth. Agreement does not demonstrate accuracy.

440 titles; exact ID, title and order match across reviewers.
- LLM/GenAI: 429/440 agreements (97.50%), Cohen's kappa 0.8865979381.
- Post type: 344/440 agreements (78.18%), kappa 0.7151969146.
- 106 rows with at least one disagreement; 11 binary disagreements and 96 post-type disagreements.
- After model adjudication: 52 positive, 388 negative titles. Agreed fields preserved.
- Title-only ambiguity handled conservatively; the third model was not blinded. No Qwen/classifier predictions were inspected during adjudication.
- Some disagreements may still be wrong. If you inspect a genuinely human subset, keep its provenance and results separate. Do not call this human annotation.

## Run (Windows PowerShell, project root)

Extract this ZIP into the project root. The existing frozen sample and manifest must still exist in `processed/human_validation/`. Do not re-run prepare or change any source predictions. If already evaluated, stop rather than deleting the lock.

```powershell
Copy-Item reviewer_A.csv processed/human_validation/reviewer_A.csv -Force
Copy-Item reviewer_B.csv processed/human_validation/reviewer_B.csv -Force
python 62_model_validation.py agreement
python 63_apply_model_adjudication.py
python 62_model_validation.py evaluate
```

The renamed copy of the original evaluator uses the same inputs and computation, with model-specific aggregate filenames. It does not retrain the classifier. The helper validates the immutable disagreement evidence and refuses to overwrite a locked reference. The original annotation audit and classifier holdout remain separate; NMF and BERTopic are evaluated on the holdout against the model-derived reference.

Expected aggregate files:
- `results/a_model_interannotator.csv`
- `results/a_model_reference_validation.csv`
- `results/a_model_reference_post_type.csv`

Export these files after evaluation. Do not commit raw reviewer sheets, model_adjudication.csv, or anything under processed/; these include individual titles. The scripts and aggregate results can be committed after review. Remove or move the unpacked post-level CSVs from the project root before staging. Topic-label human review remains outstanding; do not use the inherited topic-review commands as a substitute for human validation.

The helper was checked against the actual supplied disagreement sheets and the original adjudication function, including the lock guard. Full evaluator execution requires the local private model inputs and frozen manifest.
