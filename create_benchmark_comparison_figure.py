import matplotlib.pyplot as plt
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "ablation_results"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 15,
            "figure.titlesize": 17,
        }
    )

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axis("off")

    col_labels = [
        "Evaluation",
        "Scope",
        "Accuracy / Score",
        "Hallucination Rate",
        "Notes",
    ]

    cell_text = [
        [
            "Internal Full Model\n(Post-GRPO)",
            "Four-type internal\nevaluation",
            "78.25% overall\naccuracy",
            "15.74% overall\nhallucination",
            "Primary benchmark:\nexistence, count,\nspatial, misidentification",
        ],
        [
            "Internal Existence\n(Post-GRPO)",
            "Object-existence\nonly",
            "94.03% existence\naccuracy",
            "0.30% existence\nhallucination",
            "Same internal\nCOCO-based protocol",
        ],
        [
            "POPE Random",
            "External object-\nexistence benchmark",
            "95.00% accuracy",
            "2.50% hallucination",
            "Auxiliary external\nvalidation",
        ],
        [
            "MMHal-Bench",
            "External broad\nhallucination benchmark",
            "Pending GPT-\njudge score",
            "Pending",
            "Different protocol;\nreport separately",
        ],
    ]

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 2.2)

    header_color = "#264653"
    row_colors = ["#f4f1ea", "#e9f5f2", "#fdf3dd", "#f3f4f6"]

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor(row_colors[row - 1])

    ax.set_title("Final Model Comparison Across Internal and External Benchmarks", pad=18)

    fig.text(
        0.5,
        0.04,
        "Internal evaluation is the primary result. POPE is an auxiliary external check for object-existence hallucination. MMHal-Bench requires GPT-based judging and should be reported separately once scored.",
        ha="center",
        fontsize=10,
    )

    png = OUTPUT_DIR / "benchmark_comparison_figure.png"
    pdf = OUTPUT_DIR / "benchmark_comparison_figure.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
