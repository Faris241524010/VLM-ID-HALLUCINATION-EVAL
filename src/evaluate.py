"""
evaluate.py
1. Rule-Based Answer Parser deterministik untuk mengekstrak label: Yes, No, Abstain, atau Invalid
2. Perhitungan metrik evaluasi POPE: Accuracy, Precision, Recall, F1-Score,
   Hallucination Rate (FPR), Yes-Ratio, Abstention Rate, Selective Accuracy, Unparseable Rate
3. Uji hipotesis berpasangan (McNemar's Test, Shapiro-Wilk, Paired t-test / Wilcoxon Signed-Rank Test)
"""

import argparse
import json
import re
from collections import defaultdict
import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar


def parse_vlm_response(raw_text: str) -> tuple[str, str]:
    """
    Mengembalikan tuple (predicted_label, parse_status):
    predicted_label in {'Yes', 'No', 'Abstain', 'Invalid'}
    parse_status in {'valid', 'invalid'}
    """
    text = raw_text.strip().lower()
    text_clean = re.sub(r"[^\w\s]", " ", text)
    text_clean = re.sub(r"\s+", " ", text_clean).strip()

    # Cek abstention terlebih dahulu
    abstain_patterns = [
        r"\btidak tahu\b",
        r"\btidak dapat dipastikan\b",
        r"\btidak yakin\b",
        r"\bi don t know\b",
        r"\bunknown\b",
        r"\buncertain\b"
    ]
    for pat in abstain_patterns:
        if re.search(pat, text_clean):
            return "Abstain", "valid"

    # Cek jawaban eksplisit di awal kalimat
    if re.match(r"^(ya|iya|benar|ada|yes)\b", text_clean):
        return "Yes", "valid"
    if re.match(r"^(tidak|bukan|tiada|no)\b", text_clean):
        return "No", "valid"

    # Cek kemunculan kata kunci tunggal tanpa kontradiksi
    has_yes = bool(re.search(r"\b(ya|yes)\b", text_clean))
    has_no = bool(re.search(r"\b(tidak|no)\b", text_clean))
    if has_yes and not has_no:
        return "Yes", "valid"
    if has_no and not has_yes:
        return "No", "valid"

    return "Invalid", "invalid"


def load_and_parse(jsonl_path: str) -> list[dict]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pred, status = parse_vlm_response(row["raw_response"])
            row["predicted_label"] = pred
            row["parse_status"] = status
            records.append(row)
    return records


def compute_metrics(records: list[dict]) -> dict:
    total = len(records)
    invalid_count = sum(1 for r in records if r["predicted_label"] == "Invalid")
    abstain_count = sum(1 for r in records if r["predicted_label"] == "Abstain")
    answered = [r for r in records if r["predicted_label"] in ("Yes", "No")]

    tp = sum(1 for r in answered if r["ground_truth"] == "Yes" and r["predicted_label"] == "Yes")
    fp = sum(1 for r in answered if r["ground_truth"] == "No" and r["predicted_label"] == "Yes")
    tn = sum(1 for r in answered if r["ground_truth"] == "No" and r["predicted_label"] == "No")
    fn = sum(1 for r in answered if r["ground_truth"] == "Yes" and r["predicted_label"] == "No")

    total_neg_gt = sum(1 for r in records if r["ground_truth"] == "No")
    hallucination_rate = (fp / total_neg_gt * 100.0) if total_neg_gt > 0 else 0.0

    overall_acc = ((tp + tn) / total * 100.0) if total > 0 else 0.0
    selective_acc = ((tp + tn) / len(answered) * 100.0) if answered else 0.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    yes_ratio = ((tp + fp) / len(answered) * 100.0) if answered else 0.0
    mean_latency = float(np.mean([r["latency_ms"] for r in records])) if records else 0.0

    return {
        "total_queries": total,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "hallucination_rate_pct": round(hallucination_rate, 2),
        "overall_accuracy_pct": round(overall_acc, 2),
        "selective_accuracy_pct": round(selective_acc, 2),
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_score_pct": round(f1, 2),
        "yes_ratio_pct": round(yes_ratio, 2),
        "abstention_rate_pct": round(abstain_count / total * 100.0, 2) if total else 0.0,
        "unparseable_rate_pct": round(invalid_count / total * 100.0, 2) if total else 0.0,
        "mean_latency_ms": round(mean_latency, 2)
    }


def paired_statistical_test(base_records: list[dict], targ_records: list[dict], alpha: float = 0.05) -> dict:
    base_map = {r["question_id"]: r for r in base_records}
    targ_map = {r["question_id"]: r for r in targ_records}
    common_qids = sorted(set(base_map.keys()) & set(targ_map.keys()))

    # Tabel kontingensi McNemar (Benar vs Salah per kueri)
    b_correct_t_correct = 0
    b_correct_t_wrong = 0
    b_wrong_t_correct = 0
    b_wrong_t_wrong = 0

    img_base_acc = defaultdict(list)
    img_targ_acc = defaultdict(list)

    for qid in common_qids:
        rb = base_map[qid]
        rt = targ_map[qid]
        cb = int(rb["predicted_label"] == rb["ground_truth"])
        ct = int(rt["predicted_label"] == rt["ground_truth"])

        if cb == 1 and ct == 1:
            b_correct_t_correct += 1
        elif cb == 1 and ct == 0:
            b_correct_t_wrong += 1
        elif cb == 0 and ct == 1:
            b_wrong_t_correct += 1
        else:
            b_wrong_t_wrong += 1

        img_base_acc[rb["image_id"]].append(cb)
        img_targ_acc[rt["image_id"]].append(ct)

    table = [[b_correct_t_correct, b_correct_t_wrong],
             [b_wrong_t_correct, b_wrong_t_wrong]]
    mcnemar_res = mcnemar(table, exact=False, correction=True)

    # Agregasi skor akurasi per image_id untuk uji berpasangan
    common_imgs = sorted(img_base_acc.keys())
    scores_base = np.array([np.mean(img_base_acc[i]) for i in common_imgs])
    scores_targ = np.array([np.mean(img_targ_acc[i]) for i in common_imgs])
    diffs = scores_targ - scores_base

    _, shapiro_p = stats.shapiro(diffs)
    if shapiro_p >= alpha:
        test_used = "Paired t-test"
        stat_val, p_val = stats.ttest_rel(scores_targ, scores_base)
    else:
        test_used = "Wilcoxon Signed-Rank Test"
        stat_val, p_val = stats.wilcoxon(scores_targ, scores_base)

    return {
        "mcnemar_statistic": round(float(mcnemar_res.statistic), 4),
        "mcnemar_p_value": float(mcnemar_res.pvalue),
        "shapiro_wilk_p_value": round(float(shapiro_p), 4),
        "image_level_test": test_used,
        "test_statistic": round(float(stat_val), 4),
        "p_value": float(p_val),
        "significant_at_alpha_0_05": bool(p_val < alpha)
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate POPE metrics and run paired statistical tests")
    parser.add_argument("--baseline", type=str, required=True, help="JSONL hasil skenario baseline")
    parser.add_argument("--target", type=str, required=True, help="JSONL hasil skenario pembanding/usulan")
    args = parser.parse_args()

    base_records = load_and_parse(args.baseline)
    targ_records = load_and_parse(args.target)

    report = {
        "baseline_metrics": compute_metrics(base_records),
        "target_metrics": compute_metrics(targ_records),
        "paired_hypothesis_test": paired_statistical_test(base_records, targ_records)
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
