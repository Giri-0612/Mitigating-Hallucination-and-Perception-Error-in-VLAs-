import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FINAL_RESULTS = ROOT / "final_results" / "dissertation_complete_results (1).json"
OUTPUT_DIR = ROOT / "ablation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

METHOD_ORDER = [
    ("baseline", "Baseline", "#e76f51"),
    ("cot_self_verify", "CoT + Self-Verify", "#2a9d8f"),
    ("full_pipeline", "Full Pipeline", "#e9c46a"),
    ("post_grpo", "Post-GRPO", "#264653"),
]


def load_results():
    with FINAL_RESULTS.open("r", encoding="utf-8") as f:
        return json.load(f)["results"]


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 18,
        }
    )


def annotate_bars(ax, bars, fmt="{:.1f}%"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            va="bottom",
        )


def save(fig, name):
    png = OUTPUT_DIR / f"{name}.png"
    pdf = OUTPUT_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def build_metric_chart(results):
    labels = [label for _, label, _ in METHOD_ORDER]
    colors = [color for _, _, color in METHOD_ORDER]

    existence_acc = [results[k]["existence"]["accuracy"] for k, _, _ in METHOD_ORDER]
    existence_hall = [results[k]["existence"]["hallucination_rate"] for k, _, _ in METHOD_ORDER]
    count_acc = [results[k]["count"]["accuracy"] for k, _, _ in METHOD_ORDER]
    spatial_acc = [results[k]["spatial"]["accuracy"] for k, _, _ in METHOD_ORDER]
    spatial_hall = [results[k]["spatial"]["hallucination_rate"] for k, _, _ in METHOD_ORDER]
    misid_f1 = [results[k]["misidentification"]["f1"] for k, _, _ in METHOD_ORDER]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Ablation Study Across Hallucination Metrics")

    metric_specs = [
        ("Existence Accuracy", existence_acc, "Accuracy (%)", (0, 100)),
        ("Existence Hallucination", existence_hall, "Hallucination Rate (%)", (0, max(existence_hall) * 1.25)),
        ("Count Accuracy", count_acc, "Accuracy (%)", (0, 100)),
        ("Spatial Accuracy", spatial_acc, "Accuracy (%)", (0, 100)),
        ("Spatial Hallucination", spatial_hall, "Hallucination Rate (%)", (0, max(spatial_hall) * 1.15)),
        ("Misidentification F1", misid_f1, "F1 Score (%)", (0, 100)),
    ]

    for ax, (title, values, ylabel, ylim) in zip(axes.flat, metric_specs):
        bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.tick_params(axis="x", rotation=15)
        annotate_bars(ax, bars)

    fig.tight_layout()
    return save(fig, "ablation_metrics_grid")


def build_improvement_chart(results):
    baseline = results["baseline"]
    labels = [label for _, label, _ in METHOD_ORDER[1:]]
    colors = [color for _, _, color in METHOD_ORDER[1:]]

    improvements = {
        "Count Accuracy Gain": [
            results[k]["count"]["accuracy"] - baseline["count"]["accuracy"]
            for k, _, _ in METHOD_ORDER[1:]
        ],
        "Spatial Accuracy Gain": [
            results[k]["spatial"]["accuracy"] - baseline["spatial"]["accuracy"]
            for k, _, _ in METHOD_ORDER[1:]
        ],
        "Misidentification F1 Gain": [
            results[k]["misidentification"]["f1"] - baseline["misidentification"]["f1"]
            for k, _, _ in METHOD_ORDER[1:]
        ],
        "Existence Hall Reduction": [
            baseline["existence"]["hallucination_rate"] - results[k]["existence"]["hallucination_rate"]
            for k, _, _ in METHOD_ORDER[1:]
        ],
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Improvement Over Baseline")

    for ax, (title, values) in zip(axes.flat, improvements.items()):
        bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel("Percentage Points")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.tick_params(axis="x", rotation=15)
        annotate_bars(ax, bars, fmt="{:.2f}")

    fig.tight_layout()
    return save(fig, "ablation_improvements")


def build_training_chart(payload):
    history = payload["training_history"]
    epochs = [row["epoch"] for row in history]
    loss = [row["loss"] for row in history]
    reward = [row["reward"] for row in history]
    hall = [row["hallucination_rate"] * 100 for row in history]

    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()

    l1 = ax1.plot(epochs, loss, color="#264653", marker="o", label="Loss")
    l2 = ax2.plot(epochs, reward, color="#2a9d8f", marker="s", label="Reward")
    l3 = ax2.plot(epochs, hall, color="#e76f51", marker="^", label="Hallucination Rate (%)")

    ax1.set_title("GRPO Training Dynamics")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="#264653")
    ax2.set_ylabel("Reward / Hallucination Rate", color="#2a9d8f")
    ax1.grid(True, linestyle="--", alpha=0.3)

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right")

    fig.tight_layout()
    return save(fig, "grpo_training_dynamics")


def main():
    style()
    with FINAL_RESULTS.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    results = payload["results"]

    created = []
    created.extend(build_metric_chart(results))
    created.extend(build_improvement_chart(results))
    created.extend(build_training_chart(payload))

    for path in created:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
