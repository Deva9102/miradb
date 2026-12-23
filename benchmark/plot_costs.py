import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from plot_common import (
    METHOD_LABELS, METHOD_COLORS, METHOD_MARKERS,
    map_extractor_names, finish_axes, save_figure,
)

if __name__ == '__main__':
    RESULTS_DIR = Path("results")

    cost_summary_path = RESULTS_DIR / "cost_summary.csv"
    if not cost_summary_path.exists():
        raise SystemExit(f"{cost_summary_path} not found - run compare.py first.")

    cost_df = pd.read_csv(cost_summary_path, index_col="extractor")

    # Skip extractors that have no label or color
    ids, unknown = map_extractor_names(cost_df.index.to_series())
    if unknown:
        print(f"WARNING: {unknown} not found in DB_NAME_TO_ID, skipping")
    cost_df["method_id"] = ids
    cost_df = cost_df.dropna(subset=["method_id"])
    cost_df["method_id"] = cost_df["method_id"].astype(int)

    def scatter_with_labels(ax, df, x_col, y_col="weighted_combined"):
        for m, x, y in zip(df["method_id"], df[x_col], df[y_col]):
            ax.scatter(x, y, s=150, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                       edgecolors="white", linewidths=1.2, zorder=3)
            ax.annotate(METHOD_LABELS[m], (x, y), textcoords="offset points",
                        xytext=(8, 4), fontsize=9)

    # Plots 1-3: cost, storage and GPU against the accuracy score
    tradeoff_specs = [
        ("total_cost_per_paper", "Total cost per paper (USD, log scale)",
         "Cost vs. Weighted Combined Score", "cost_plot_1_cost_vs_weighted_combined.png"),
        ("storage_mb_per_paper", "Storage per paper (MB, log scale)",
         "Storage vs. Weighted Combined Score", "cost_plot_2_storage_vs_weighted_combined.png"),
        ("avg_gpu_util", "Average GPU utilization (%)",
         "GPU Usage vs. Weighted Combined Score", "cost_plot_3_gpu_vs_weighted_combined.png"),
    ]

    for x_col, x_label, title, fname in tradeoff_specs:
        use_log = x_col != "avg_gpu_util"  # GPU % does not need a log scale
        sub = cost_df[cost_df[x_col].notna()]
        if use_log:
            # A log scale cannot show 0, so those methods are left out
            zero = sub.index[sub[x_col] <= 0].tolist()
            if zero:
                print(f"NOTE: {zero} have {x_col} = 0 and are left out of {fname}")
            sub = sub[sub[x_col] > 0]

        fig, ax = plt.subplots(figsize=(9, 7))
        scatter_with_labels(ax, sub, x_col)
        if use_log:
            ax.set_xscale('log')
        finish_axes(ax, title=title, xlabel=x_label, ylabel='Weighted Combined Score')
        save_figure(fig, RESULTS_DIR / fname)

    # Plot 4: final ranking
    ranked = cost_df.sort_values("final_score", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([METHOD_LABELS[m] for m in ranked["method_id"]], ranked["final_score"],
            color=[METHOD_COLORS[m] for m in ranked["method_id"]])
    ax.invert_yaxis()  # Best method at the top
    finish_axes(
        ax,
        title='Final Ranking: Weighted Combined Adjusted for Cost, Storage, and GPU Usage',
        xlabel='Final Score (Weighted Combined \u00d7 (1 \u2212 \u03b1\u00b7Penalty))',
        grid='x',
    )
    save_figure(fig, RESULTS_DIR / "cost_plot_4_final_ranking.png")

    # Plot 5: penalty against the accuracy score
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter_with_labels(ax, cost_df, "penalty")
    finish_axes(ax, title='Penalty vs. Weighted Combined Score',
                xlabel='Penalty (combined cost/storage/GPU burden)',
                ylabel='Weighted Combined Score (Accuracy)', grid='both')
    save_figure(fig, RESULTS_DIR / "cost_plot_5_penalty_vs_weighted_combined.png")
