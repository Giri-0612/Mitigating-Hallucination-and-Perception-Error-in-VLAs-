import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FINAL_RESULTS = ROOT / "final_results" / "dissertation_complete_results (1).json"
OUTPUT_DIR = ROOT / "ablation_results"
OUTPUT_DIR.mkdir(exist_ok=True)


METHOD_ORDER = [
    ("baseline", "Baseline"),
    ("cot_self_verify", "CoT + Self-Verify"),
    ("full_pipeline", "Full Pipeline"),
    ("post_grpo", "Post-GRPO"),
]


def load_results():
    with FINAL_RESULTS.open("r", encoding="utf-8") as f:
        return json.load(f)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def build_rows(payload):
    rows = []
    results = payload["results"]
    for key, label in METHOD_ORDER:
        item = results[key]
        existence = item["existence"]
        count = item["count"]
        spatial = item["spatial"]
        misid = item["misidentification"]

        overall_accuracy = mean(
            [
                existence["accuracy"],
                count["accuracy"],
                spatial["accuracy"],
                misid["f1"],
            ]
        )
        overall_hall_rate = mean(
            [
                existence["hallucination_rate"],
                spatial["hallucination_rate"],
            ]
        )

        rows.append(
            {
                "method_key": key,
                "Method": label,
                "Overall Accuracy (%)": overall_accuracy,
                "Overall Hall Rate (%)": overall_hall_rate,
                "Existence Acc (%)": existence["accuracy"],
                "Existence Hall (%)": existence["hallucination_rate"],
                "Existence Precision (%)": existence["precision"],
                "Existence Recall (%)": existence["recall"],
                "Existence F1 (%)": existence["f1"],
                "Misid Precision (%)": misid["precision"],
                "Misid Recall (%)": misid["recall"],
                "Misid F1 (%)": misid["f1"],
                "Count Acc (%)": count["accuracy"],
                "Count MAE": count["mean_absolute_error"],
                "Spatial Acc (%)": spatial["accuracy"],
                "Spatial Hall (%)": spatial["hallucination_rate"],
            }
        )
    return rows


def add_deltas(rows):
    baseline = rows[0]
    for row in rows:
        row["Delta Overall Accuracy vs Baseline"] = (
            row["Overall Accuracy (%)"] - baseline["Overall Accuracy (%)"]
        )
        row["Delta Overall Hall Rate vs Baseline"] = (
            row["Overall Hall Rate (%)"] - baseline["Overall Hall Rate (%)"]
        )
        row["Delta Existence Hall vs Baseline"] = (
            row["Existence Hall (%)"] - baseline["Existence Hall (%)"]
        )
        row["Delta Count Acc vs Baseline"] = (
            row["Count Acc (%)"] - baseline["Count Acc (%)"]
        )
        row["Delta Spatial Acc vs Baseline"] = (
            row["Spatial Acc (%)"] - baseline["Spatial Acc (%)"]
        )
        row["Delta Misid F1 vs Baseline"] = (
            row["Misid F1 (%)"] - baseline["Misid F1 (%)"]
        )
    return rows


def write_csv(rows):
    csv_path = OUTPUT_DIR / "ablation_study_from_final_results.csv"
    fieldnames = [
        "Method",
        "Overall Accuracy (%)",
        "Overall Hall Rate (%)",
        "Existence Acc (%)",
        "Existence Hall (%)",
        "Existence Precision (%)",
        "Existence Recall (%)",
        "Existence F1 (%)",
        "Misid Precision (%)",
        "Misid Recall (%)",
        "Misid F1 (%)",
        "Count Acc (%)",
        "Count MAE",
        "Spatial Acc (%)",
        "Spatial Hall (%)",
        "Delta Overall Accuracy vs Baseline",
        "Delta Overall Hall Rate vs Baseline",
        "Delta Existence Hall vs Baseline",
        "Delta Count Acc vs Baseline",
        "Delta Spatial Acc vs Baseline",
        "Delta Misid F1 vs Baseline",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    return csv_path


def format_pct(value):
    return f"{value:.2f}%"


def format_delta(value):
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f}"


def write_markdown(rows):
    md_path = OUTPUT_DIR / "ablation_study_from_final_results.md"
    best_exist_hall = min(rows, key=lambda x: x["Existence Hall (%)"])
    best_count = max(rows, key=lambda x: x["Count Acc (%)"])
    best_spatial = max(rows, key=lambda x: x["Spatial Acc (%)"])
    best_misid = max(rows, key=lambda x: x["Misid F1 (%)"])
    best_overall = max(rows, key=lambda x: x["Overall Accuracy (%)"])

    lines = [
        "# Ablation Study from Final Model Results",
        "",
        "This ablation study was generated directly from `final_results/dissertation_complete_results (1).json` in the `MC` workspace.",
        "",
        "## Method Comparison",
        "",
        "| Method | Overall Acc | Overall Hall | Exist Hall | Count Acc | Spatial Acc | Misid F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        lines.append(
            "| {Method} | {oa} | {oh} | {eh} | {ca} | {sa} | {mf1} |".format(
                Method=row["Method"],
                oa=format_pct(row["Overall Accuracy (%)"]),
                oh=format_pct(row["Overall Hall Rate (%)"]),
                eh=format_pct(row["Existence Hall (%)"]),
                ca=format_pct(row["Count Acc (%)"]),
                sa=format_pct(row["Spatial Acc (%)"]),
                mf1=format_pct(row["Misid F1 (%)"]),
            )
        )

    lines.extend(
        [
            "",
            "## Improvements Relative to Baseline",
            "",
            "| Method | Delta Overall Acc | Delta Overall Hall | Delta Count Acc | Delta Spatial Acc | Delta Misid F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for row in rows[1:]:
        lines.append(
            "| {Method} | {doa} pts | {doh} pts | {dca} pts | {dsa} pts | {dmf1} pts |".format(
                Method=row["Method"],
                doa=format_delta(row["Delta Overall Accuracy vs Baseline"]),
                doh=format_delta(row["Delta Overall Hall Rate vs Baseline"]),
                dca=format_delta(row["Delta Count Acc vs Baseline"]),
                dsa=format_delta(row["Delta Spatial Acc vs Baseline"]),
                dmf1=format_delta(row["Delta Misid F1 vs Baseline"]),
            )
        )

    lines.extend(
        [
            "",
            "## Key Findings",
            "",
            f"- Best overall configuration: **{best_overall['Method']}** with {format_pct(best_overall['Overall Accuracy (%)'])} overall accuracy.",
            f"- Lowest existence hallucination: **{best_exist_hall['Method']}** with {format_pct(best_exist_hall['Existence Hall (%)'])}.",
            f"- Best counting performance: **{best_count['Method']}** with {format_pct(best_count['Count Acc (%)'])}.",
            f"- Best spatial performance: **{best_spatial['Method']}** with {format_pct(best_spatial['Spatial Acc (%)'])}.",
            f"- Best misidentification performance: **{best_misid['Method']}** with {format_pct(best_misid['Misid F1 (%)'])}.",
            "",
            "## Interpretation",
            "",
            f"- CoT + Self-Verify improves overall accuracy by {format_delta(rows[1]['Delta Overall Accuracy vs Baseline'])} points and cuts overall hallucination by {format_delta(rows[1]['Delta Overall Hall Rate vs Baseline'])} points relative to baseline.",
            f"- Full Pipeline gives the strongest pre-training gain for spatial reasoning, improving spatial accuracy by {format_delta(rows[2]['Delta Spatial Acc vs Baseline'])} points.",
            f"- Post-GRPO delivers the best end-to-end result, with count accuracy improving by {format_delta(rows[3]['Delta Count Acc vs Baseline'])} points and spatial accuracy by {format_delta(rows[3]['Delta Spatial Acc vs Baseline'])} points over baseline.",
            f"- Misidentification F1 rises from {format_pct(rows[0]['Misid F1 (%)'])} at baseline to {format_pct(rows[3]['Misid F1 (%)'])} after GRPO, showing that the trained system is much better grounded than the base model.",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main():
    payload = load_results()
    rows = add_deltas(build_rows(payload))
    csv_path = write_csv(rows)
    md_path = write_markdown(rows)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
