#!/usr/bin/env python3
"""
Seaborn Report Generator for Spatial-RAG World Model

Generates an aesthetically polished PDF report using Seaborn and Matplotlib.

Usage:
    python scripts/report_seaborn.py

Output:
    reports/experiment_report_seaborn.pdf
"""

import csv
import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

try:
    import seaborn as sns

    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    print("Warning: seaborn not installed. Using matplotlib defaults.")


CSV_PATH = "logs/experiment_results.csv"
OUT_DIR = "reports"
OUT_PDF = os.path.join(OUT_DIR, "experiment_report_seaborn.pdf")


def load_csv(csv_path: str):
    """Load experiment results from CSV."""
    epochs, baseline, retrieval, improvement = [], [], [], []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            baseline.append(float(row["baseline_mse"]))
            retrieval.append(float(row["retrieval_mse"]))
            improvement.append(float(row["improvement"]))

    return epochs, baseline, retrieval, improvement


def make_report():
    """Generate the Seaborn PDF report."""
    os.makedirs(OUT_DIR, exist_ok=True)

    # Set style
    if SEABORN_AVAILABLE:
        sns.set_theme(style="whitegrid", context="talk", font_scale=1.0)
        palette = sns.color_palette("husl", 2)
    else:
        plt.style.use("seaborn-v0_8-whitegrid")
        palette = ["#1f77b4", "#ff7f0e"]

    epochs, baseline, retrieval, improvement = load_csv(CSV_PATH)

    with PdfPages(OUT_PDF) as pdf:
        # Page 1: Title and Summary
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")

        title_text = "Spatial-RAG World Model\nExperiment Report"
        summary_text = f"""
        Comparison: Baseline vs Retrieval-Conditioned Transition Model

        Configuration:
        • Latent Dimension: 32
        • Retrieval K: 4
        • Training Epochs: {len(epochs)}
        • Memory Backend: Faiss (CPU)

        Results:
        • Final Baseline MSE:  {baseline[-1]:.6f}
        • Final Retrieval MSE: {retrieval[-1]:.6f}
        • Improvement: {baseline[-1] - retrieval[-1]:.6f} ({(baseline[-1] - retrieval[-1])/baseline[-1]*100:.1f}%)

        Conclusion:
        {"Retrieval-conditioning improves prediction accuracy." if improvement[-1] > 0 else "Baseline performs comparably in this scenario."}
        """

        ax.text(
            0.5,
            0.75,
            title_text,
            ha="center",
            va="center",
            fontsize=24,
            fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.35,
            summary_text,
            ha="center",
            va="center",
            fontsize=12,
            family="monospace",
            transform=ax.transAxes,
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

        # Page 2: Learning Curves
        fig, ax = plt.subplots(figsize=(11, 7))

        if SEABORN_AVAILABLE:
            sns.lineplot(
                x=epochs,
                y=baseline,
                label="Baseline",
                linewidth=2.5,
                marker="o",
                markersize=8,
                ax=ax,
            )
            sns.lineplot(
                x=epochs,
                y=retrieval,
                label="Retrieval",
                linewidth=2.5,
                marker="s",
                markersize=8,
                ax=ax,
            )
        else:
            ax.plot(
                epochs, baseline, "o-", label="Baseline", linewidth=2.5, markersize=8
            )
            ax.plot(
                epochs, retrieval, "s-", label="Retrieval", linewidth=2.5, markersize=8
            )

        ax.set_xlabel("Epoch", fontsize=14)
        ax.set_ylabel("Latent MSE", fontsize=14)
        ax.set_title("Latent 1-Step Prediction Error", fontsize=16, fontweight="bold")
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

        # Page 3: Improvement Bar Chart
        fig, ax = plt.subplots(figsize=(11, 7))

        colors = ["#27ae60" if x > 0 else "#e74c3c" for x in improvement]

        if SEABORN_AVAILABLE:
            sns.barplot(x=epochs, y=improvement, palette=colors, ax=ax)
        else:
            ax.bar(epochs, improvement, color=colors, edgecolor="black", linewidth=0.5)

        ax.axhline(0, color="black", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Epoch", fontsize=14)
        ax.set_ylabel("Improvement (Baseline - Retrieval)", fontsize=14)
        ax.set_title(
            "Per-Epoch Improvement from Retrieval Conditioning",
            fontsize=16,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

        # Page 4: Distribution Comparison
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))

        # Boxplot
        ax1 = axes[0]
        if SEABORN_AVAILABLE:
            sns.boxplot(
                data=[baseline, retrieval], palette=["#3498db", "#2ecc71"], ax=ax1
            )
        else:
            ax1.boxplot([baseline, retrieval], labels=["Baseline", "Retrieval"])
        ax1.set_xticklabels(["Baseline", "Retrieval"], fontsize=12)
        ax1.set_ylabel("Latent MSE", fontsize=12)
        ax1.set_title("MSE Distribution", fontsize=14, fontweight="bold")

        # Violin plot (if seaborn available)
        ax2 = axes[1]
        if SEABORN_AVAILABLE:
            data_for_violin = []
            for e, b, r in zip(epochs, baseline, retrieval):
                data_for_violin.append({"Epoch": e, "MSE": b, "Model": "Baseline"})
                data_for_violin.append({"Epoch": e, "MSE": r, "Model": "Retrieval"})

            import pandas as pd

            df = pd.DataFrame(data_for_violin)
            sns.violinplot(
                x="Model", y="MSE", data=df, palette=["#3498db", "#2ecc71"], ax=ax2
            )
        else:
            ax2.hist(baseline, alpha=0.7, label="Baseline", bins=10)
            ax2.hist(retrieval, alpha=0.7, label="Retrieval", bins=10)
            ax2.legend()

        ax2.set_title("MSE Density", fontsize=14, fontweight="bold")

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

        # Page 5: Cumulative Improvement
        fig, ax = plt.subplots(figsize=(11, 7))

        cumulative = [sum(improvement[: i + 1]) for i in range(len(improvement))]

        ax.fill_between(epochs, cumulative, alpha=0.3, color="#27ae60")
        ax.plot(epochs, cumulative, "o-", linewidth=2.5, color="#27ae60", markersize=8)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)

        ax.set_xlabel("Epoch", fontsize=14)
        ax.set_ylabel("Cumulative Improvement", fontsize=14)
        ax.set_title(
            "Cumulative MSE Improvement Over Training", fontsize=16, fontweight="bold"
        )
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

    print(f"Seaborn PDF report saved: {OUT_PDF}")


def main():
    """Main entry point."""
    if not os.path.exists(CSV_PATH):
        print(f"Results not found: {CSV_PATH}")
        print("Run the experiment first:")
        print("  python scripts/experiment_retrieval_vs_baseline.py")
        return

    make_report()


if __name__ == "__main__":
    main()
