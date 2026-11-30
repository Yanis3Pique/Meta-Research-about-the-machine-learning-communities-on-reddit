"""Import ChatGPT-adjudicated disagreements into the frozen model-reference workflow."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
V = ROOT / "processed" / "human_validation"
def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def main():
    target = V / "adjudication.csv"
    local = read(target)
    provided = read(ROOT / "model_adjudication.csv")
    if (V / "gold_lock.txt").exists():
        raise ValueError("Reference already evaluated. Do not overwrite the locked adjudication.")
    fixed = ["review_id", "text", "llm_genai_A", "post_type_A", "llm_genai_B", "post_type_B"]
    if not local.review_id.is_unique or not provided.review_id.is_unique:
        raise ValueError("Duplicate review IDs.")
    if set(local.review_id) != set(provided.review_id):
        raise ValueError("Different disagreement IDs: verify the original reviewer files.")
    provided = provided.set_index("review_id").loc[local.review_id].reset_index()
    if not local[fixed].reset_index(drop=True).equals(provided[fixed]):
        raise ValueError("Titles or original reviewer labels differ. Refusing import.")
    for field in ("final_llm_genai", "final_post_type", "adjudication_note"):
        local[field] = provided[field]
    local.to_csv(target, index=False, encoding="utf-8-sig")
    print(f"Imported {len(local)} model-adjudicated disagreements. No human labels are claimed.")
if __name__ == "__main__":
    main()
