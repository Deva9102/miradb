import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from plot_common import (
    METHOD_IDS, METHOD_LABELS, METHOD_COLORS, METHOD_MARKERS,
    TICK_FS, LEGEND_FS, finish_axes, save_figure,
)

if __name__ == '__main__':
    RESULTS_DIR = Path("results")

    df = pd.read_csv(RESULTS_DIR / 'report_score.csv', sep=';',
                     names=['pmid', 'method_id', 'comp_jaccard', 'term_jaccard', 'ted', 'combined'])
    df['ted'] = pd.to_numeric(df['ted'], errors='coerce')
    df['combined'] = pd.to_numeric(df['combined'], errors='coerce')
    df = df.drop_duplicates(subset=['pmid', 'method_id'])

    METHODS = [m for m in METHOD_IDS if m in set(df['method_id'])]

    # Plot 1: Box plots
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    score_cols = [
        ('comp_jaccard', 'Compartment Jaccard'),
        ('term_jaccard', 'Term-set Jaccard'),
        ('ted', 'Tree-Edit Similarity'),
    ]

    for ax, (col, title) in zip(axes, score_cols):
        data_by_method = [df[df['method_id'] == m][col].dropna().values for m in METHODS]
        bp = ax.boxplot(
            data_by_method,
            patch_artist=True,
            widths=0.5,
            medianprops=dict(linewidth=2.5),
            whiskerprops=dict(linewidth=1.4),
            capprops=dict(linewidth=1.4),
            flierprops=dict(marker='o', markersize=5, linestyle='none'),
        )
        # Give each box the color of its method
        for i, m in enumerate(METHODS):
            color = METHOD_COLORS[m]
            bp['boxes'][i].set_facecolor(color + '55')
            bp['boxes'][i].set_edgecolor(color)
            bp['medians'][i].set_color(color)
            for line in bp['whiskers'][2 * i:2 * i + 2] + bp['caps'][2 * i:2 * i + 2]:
                line.set_color(color)
            bp['fliers'][i].set_markerfacecolor(color)
            bp['fliers'][i].set_markeredgecolor(color)

        ax.set_xticks(range(1, len(METHODS) + 1))
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS],
                           fontsize=TICK_FS, rotation=45, ha='right')
        ax.set_ylim(-0.05, 1.1)
        finish_axes(ax, title=title, ylabel='Score')

    save_figure(fig, RESULTS_DIR / 'plot_1_boxplots.png')

    # Plot 2: Scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in METHODS:
        sub = df[df['method_id'] == m]
        ax.scatter(
            sub['comp_jaccard'], sub['term_jaccard'],
            c=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
            s=80, alpha=0.85, edgecolors='white', linewidths=0.5,
            label=METHOD_LABELS[m], zorder=3,
        )

    ax.tick_params(axis='both', labelsize=TICK_FS)
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.05, 1.1)
    ax.legend(frameon=False, fontsize=LEGEND_FS)
    finish_axes(ax, title='Compartment Jaccard vs Term-set Jaccard',
                xlabel='Compartment Jaccard', ylabel='Term-set Jaccard', grid='both')
    save_figure(fig, RESULTS_DIR / 'plot_2_scatter.png')

    # Plot 3: Combined score grouped bar
    combined = df.pivot(index='pmid', columns='method_id', values='combined')
    combined = combined.reindex(columns=METHODS).sort_index()
    x = np.arange(len(combined))
    width = 0.8 / len(METHODS)

    fig, ax = plt.subplots(figsize=(28, 6))
    for i, m in enumerate(METHODS):
        ax.bar(x + i * width, combined[m], width, color=METHOD_COLORS[m],
               label=METHOD_LABELS[m], alpha=0.85)

    ax.set_xticks(x + width * (len(METHODS) - 1) / 2)  # center of each group
    ax.set_xticklabels([f"({i + 1})" for i in range(len(combined))],
                       rotation=45, ha='right', fontsize=TICK_FS - 1)
    ax.tick_params(axis='y', labelsize=TICK_FS)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=LEGEND_FS, ncol=5)
    finish_axes(ax, ylabel='Combined score')
    save_figure(fig, RESULTS_DIR / 'plot_3_combined_bar.png')

    # Plots 4 & 5: Heatmaps
    pivot = df.pivot(index='pmid', columns='method_id', values='combined')
    pivot = pivot.reindex(columns=METHODS)
    pivot.columns = [METHOD_LABELS[m] for m in pivot.columns]

    mean_order = pivot.mean(axis=1).sort_values().index
    var_order = pivot.var(axis=1).sort_values(ascending=False).index

    cmap = sns.color_palette("YlGn", as_cmap=True)

    for sort_order, label, fname in [
        (mean_order, 'sorted by mean combined score', 'plot_4_heatmap_mean.png'),
        (var_order, 'sorted by variance across methods', 'plot_5_heatmap_variance.png'),
    ]:
        ordered = pivot.loc[sort_order]
        # Show only the last 5 digits of each PMID. This is done after
        # sorting so two PMIDs with the same ending don't get mixed up.
        ordered.index = [str(int(p))[-5:] for p in ordered.index]

        fig, ax = plt.subplots(figsize=(14, 11))
        sns.heatmap(
            ordered,
            ax=ax,
            cmap=cmap,
            vmin=0, vmax=1,
            annot=True, fmt='.2f',
            annot_kws={'size': 7},
            linewidths=0.5, linecolor='white',
            cbar_kws={'shrink': 0.6, 'label': 'Combined score'},
        )
        ax.set_title(f'Combined score heatmap\n{label}', fontsize=11, pad=10)
        ax.set_xlabel('Method', fontsize=10)
        ax.set_ylabel('PMID (last 5 digits)', fontsize=10)
        ax.tick_params(axis='y', rotation=0)
        ax.tick_params(axis='x', rotation=45)
        save_figure(fig, RESULTS_DIR / fname, dpi=150)
