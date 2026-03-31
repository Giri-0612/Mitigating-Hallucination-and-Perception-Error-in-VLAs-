import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FINAL_RESULTS = ROOT / "final_results" / "dissertation_complete_results.json"
OUTPUT_DIR = ROOT / "ablation_results"
OUTPUT_DIR.mkdir(exist_ok=True)


def annotate(ax, bars):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            va="bottom",
            fontsize=10,
        )


def main():
    payload = json.loads(FINAL_RESULTS.read_text(encoding="utf-8"))
    results = payload["results"]
    pope = payload["extended_results"]["pope"]

    labels = [
        "Main Baseline\nExistence",
        "Main Post-GRPO\nExistence",
        "POPE Random\nBenchmark Split",
    ]
    accuracy = [
        results["baseline"]["existence"]["accuracy"],
        results["post_grpo"]["existence"]["accuracy"],
        pope["pope_random"]["accuracy"],
    ]
    hallucination = [
        results["baseline"]["existence"]["hallucination_rate"],
        results["post_grpo"]["existence"]["hallucination_rate"],
        pope["pope_random"]["hallucination_rate"],
    ]

    accuracy_color = "#e76f51"
    hallucination_color = "#577590"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
        }
    )

    x = np.arange(len(labels))

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    bars1 = ax1.bar(
        x,
        accuracy,
        0.55,
        color=accuracy_color,
        edgecolor="black",
        linewidth=0.6,
    )
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.set_title("Accuracy Comparison: Internal Evaluation vs POPE Random")
    annotate(ax1, bars1)
    fig1.tight_layout()

    acc_png = OUTPUT_DIR / "pope_accuracy_comparison.png"
    acc_pdf = OUTPUT_DIR / "pope_accuracy_comparison.pdf"
    fig1.savefig(acc_png, dpi=300, bbox_inches="tight")
    fig1.savefig(acc_pdf, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars2 = ax2.bar(
        x,
        hallucination,
        0.55,
        color=hallucination_color,
        edgecolor="black",
        linewidth=0.6,
    )
    ax2.set_ylabel("Hallucination Rate (%)")
    ax2.set_ylim(0, max(hallucination) * 1.35)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.set_title("Hallucination Comparison: Internal Evaluation vs POPE Random")
    annotate(ax2, bars2)
    fig2.tight_layout()

    hall_png = OUTPUT_DIR / "pope_hallucination_comparison.png"
    hall_pdf = OUTPUT_DIR / "pope_hallucination_comparison.pdf"
    fig2.savefig(hall_png, dpi=300, bbox_inches="tight")
    fig2.savefig(hall_pdf, bbox_inches="tight")
    plt.close(fig2)

    print(f"Wrote {acc_png}")
    print(f"Wrote {acc_pdf}")
    print(f"Wrote {hall_png}")
    print(f"Wrote {hall_pdf}")


if __name__ == "__main__":
    main()
