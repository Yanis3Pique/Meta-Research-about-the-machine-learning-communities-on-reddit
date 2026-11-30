"""Isolated cached-artifact reproduction check; no retraining or canonical writes."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT / "processed"
WORK = P / "reproduction_check"
INPUTS = [
    "modeling_corpus.csv", "titles_lemma.parquet", "titles_for_embedding.parquet",
    "doc_topics.parquet", "bertopic_doc_topics.parquet", "nmf_model.pkl",
    "llm_sample.parquet", "llm_labels.jsonl", "llm_pred.parquet", "hand_labels.csv",
    "link_features.parquet", "embeddings_qwen3-embedding-0-6b.npy",
    "embeddings_qwen3-embedding-4b.npy",
]
STAGES = [
    ("13_topics_time.py", ["a_prevalence_monthly.csv", "a_its.csv", "a_placebo.csv"]),
    ("14_topics_compare.py", ["a_bertopic_family_map.csv", "a_bertopic_prevalence_monthly.csv", "a_its_by_model.csv"]),
    ("64_refresh_topic_results.py", ["a_reviewed_holdout_comparison.csv", "a_reviewed_its_comparison.csv", "a_reviewed_placebo_comparison.csv", "a_its_three_measures.csv"]),
    ("65_topic_robustness.py", ["a_robustness_" + x + ".csv" for x in ["body_coverage", "its", "monthly", "placebo", "support"]]),
    ("30_engagement.py", ["b_validity.csv", "b_descriptive.csv", "b_models.csv"]),
    ("31_engagement_capture.py", ["b_capture_" + x + ".csv" for x in ["audit", "counts", "descriptive", "models"]]),
    ("32_engagement_within_period.py", ["b_within_period_descriptive.csv", "b_within_period_models.csv"]),
    ("33_engagement_figures.py", []),
    ("42_convergence_robustness.py", ["d_robustness_" + x + ".csv" for x in ["classifier", "confusion", "crossposts", "distance", "fightin_words", "reference", "support", "trends"]]),
    ("22_link_sensitivity.py", ["f_sensitivity_" + x + ".csv" for x in ["category_bounds", "chi2", "coverage", "domain_prepost", "h4_tags", "its", "monthly"]]),
    ("66_finalize_outputs.py", ["f_h4_" + x + ".csv" for x in ["coverage_sensitivity", "its", "llm_link_cross", "monthly", "prepost", "tag_links", "topic_link_cross"]]),
]

def compare(a, b):
    """Require same ordered columns and rows; numeric tolerance only."""
    a, b = pd.read_csv(a), pd.read_csv(b)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "shape_or_schema_mismatch", ""
    bad = []
    for c in a:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.to_numpy(dtype=float), y.to_numpy(dtype=float),
                               atol=5e-5, rtol=1e-5, equal_nan=True):
                bad.append(c)
        else:
            if not x.astype("string").fillna("<MISSING>").eq(y.astype("string").fillna("<MISSING>")).all():
                bad.append(c)
    return ("difference" if bad else "match"), ";".join(bad)

def main():
    if WORK.exists():
        raise SystemExit(f"Verification directory already exists: {WORK}. Rename it before starting a new run.")
    needed = [P / x for x in INPUTS] + [P / "human_validation" / x for x in
              ["manifest.json", "private_sample.csv", "reviewer_A.csv", "reviewer_B.csv", "reviewer_lock.json",
               "adjudication.csv", "gold_lock.txt", "baseline_before_topic_review/topic_labels.csv",
               "baseline_before_topic_review/results/a_bertopic_family_map.csv",
               "baseline_before_topic_review/results/a_model_reference_validation.csv",
               "baseline_before_topic_review/results/a_prevalence_monthly.csv",
               "baseline_before_topic_review/results/a_bertopic_prevalence_monthly.csv",
               "baseline_before_topic_review/results/a_llm_classifier_monthly.csv"]]
    needed += [ROOT / s for s, _ in STAGES]
    needed += [ROOT / "results" / n for _, names in STAGES for n in names]
    missing = [str(x.relative_to(ROOT)) for x in needed if not x.is_file()]
    if missing:
        raise SystemExit("Missing frozen inputs/expected results:\n" + "\n".join(missing))
    WORK.mkdir()
    dest = WORK / "processed"
    dest.mkdir()
    (WORK / "logs").mkdir()
    for x in ROOT.glob("*.py"):
        shutil.copy2(x, WORK / x.name)
    shutil.copytree(ROOT / "config", WORK / "config")
    shutil.copytree(ROOT / "results", WORK / "results")
    # Only the large embedding arrays are hard-linked; 42 opens them mmap_mode='r'.
    for x in INPUTS:
        if x.endswith(".npy"):
            try:
                os.link(P / x, dest / x)
            except OSError as exc:
                raise SystemExit(f"Cannot hard-link read-only embedding {x}: {exc}")
        else:
            shutil.copy2(P / x, dest / x)
    shutil.copytree(P / "human_validation", dest / "human_validation")
    records = []
    report = WORK / "comparison.csv"
    for script, names in STAGES:
        target = dest / "integration_review" if script == "66_finalize_outputs.py" else WORK / "results"
        # Delete only the copied expected outputs so stale copies cannot pass.
        for n in names:
            (target / n).unlink(missing_ok=True)
        print(f"Running {script}", flush=True)
        with (WORK / "logs" / (script + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", script], cwd=WORK, stdout=log,
                                    stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"})
        if result.returncode:
            records.append(dict(script=script, file="", status="execution_failed", different_columns=""))
            pd.DataFrame(records).to_csv(report, index=False)
            raise SystemExit(f"{script} failed. Read {WORK / 'logs' / (script + '.log')}")
        for n in names:
            actual = target / n
            status, cols = compare(ROOT / "results" / n, actual) if actual.is_file() else ("missing", "")
            records.append(dict(script=script, file=n, status=status, different_columns=cols))
        pd.DataFrame(records).to_csv(report, index=False)
        print(f"Finished {script}", flush=True)
    summary = pd.DataFrame(records)
    print(summary.status.value_counts().to_string())
    print(f"Aggregate comparison: {report}")
    if not summary.status.eq("match").all():
        raise SystemExit("Some outputs differ. Investigate logs/comparison.csv; original results remain unchanged.")
    print("Cached CSV replay matched at specified tolerances. No raw-data/model-training reproducibility claimed.")

if __name__ == "__main__":
    main()
