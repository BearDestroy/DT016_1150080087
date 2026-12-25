import csv
import json
import os
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
OUT_DIR = os.path.join(ROOT, "outputs")


def main():
    with open(os.path.join(OUT_DIR, "dataset_hygiene_audit.json"), "r", encoding="utf-8") as f:
        audit_data = json.load(f)
    assert audit_data["feature_count"] == 73, f"Expected 73 clean features, got {audit_data['feature_count']}"
    assert audit_data["audit"]["max_cross_split_hash_overlap"] == 0, "Cross-split hash overlap must be 0!"

    with open(os.path.join(OUT_DIR, "baseline_4models_comparison.csv"), "r", encoding="utf-8") as f:
        b_rows = list(csv.DictReader(f))
    models_seen = {r["model"] for r in b_rows}
    assert models_seen == {"Random Forest", "Decision Tree", "Naive Bayes", "Logistic Regression"}, (
        f"Unexpected baseline models: {models_seen}"
    )

    with open(os.path.join(OUT_DIR, "cross_dataset_metrics.csv"), "r", encoding="utf-8") as f:
        cls_rows = list(csv.DictReader(f))
    for ds in ("CSE-CIC-IDS2018", "CIC-DDoS2019"):
        w1 = next(r for r in cls_rows if r["dataset"] == ds and r["stage"] == "Wave 1 Zero-shot")
        w2_no = next(r for r in cls_rows if r["dataset"] == ds and r["stage"] == "Wave 2 No Adapt")
        w2_ad = next(r for r in cls_rows if r["dataset"] == ds and r["stage"] == "Wave 2 After Adapt")
        assert float(w2_ad["f1_mean"]) > float(w1["f1_mean"]), f"{ds}: Wave 2 After Adapt F1 <= Wave 1!"
        assert float(w2_ad["f1_mean"]) > float(w2_no["f1_mean"]), f"{ds}: Wave 2 After Adapt F1 <= Wave 2 No Adapt!"
        assert float(w2_ad["fpr_mean"]) <= 0.05, f"{ds}: Wave 2 FPR exceeds 5%: {w2_ad['fpr_mean']}"

    print("ALL_STAGE2_MODEL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
