import matplotlib.pyplot as plt
import seaborn as sns
import math
import numpy as np
from matplotlib.colors import to_rgba


def plot_groups_with_bands_by_x(
    x,
    groups,
    labels,
    xlabel="X",
    ylabel="Y",
    title=None,
    discrete_colors=True,
    show_bands=True,
    subtitle=None,
    lw=1.2,
    is_legend_outside=False
):
    fig, ax = plt.subplots(figsize=(12, 9), dpi=120)

    if discrete_colors:
        colors = sns.color_palette("Set2", len(groups))
    else:
        colors = sns.color_palette("viridis", len(groups))

    for i, (group, label) in enumerate(zip(groups, labels)):
        mean_vals = [np.mean(vals) for vals in group]

        if show_bands:
            q1_vals = [np.percentile(vals, 25) for vals in group]
            q3_vals = [np.percentile(vals, 75) for vals in group]

            ax.fill_between(
                x, q1_vals, q3_vals,
                color=colors[i],
                alpha=0.25,
                edgecolor=colors[i],
                linewidth=(1.5 / 2.2) * lw,
                zorder=1
            )

        ax.plot(
            x, mean_vals,
            color=colors[i],
            linewidth=lw,
            alpha=0.95,
            label=label,
            zorder=2,
            marker='o',
            markersize=3.5
        )

    ax.set_xlabel(xlabel, fontsize=12, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=10)

    if is_legend_outside:
        ax.legend(
            frameon=False,
            fontsize=10,
            bbox_to_anchor=(1.05, 1),
            borderaxespad=0.0,
            loc="upper left"
        )
    else:
        ax.legend(
            frameon=False,
            fontsize=10,
            loc="best"
        )

    sns.despine(ax=ax)
    ax.grid(True, which="major", axis="y", linestyle=(0, (5, 10)), alpha=0.85, linewidth=(0.8 / 2.2) * lw)
    ax.grid(False, axis="x")

    if title:
        ax.set_title(title, fontsize=14, pad=25, fontweight="bold")
    if subtitle:
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=10, color="dimgray")

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show()

    return fig


def plot_groups_in_facets(
    x,
    groups,
    labels,
    xlabel="X",
    ylabel="Y",
    title=None,
    discrete_colors=True,
    show_bands=True,
    footnote=None,
    prominent_ghosts=False,
    show_titles=True,
    muted_ghosts=False
):
    n_groups = len(groups)
    ncols = 3
    nrows = math.ceil(n_groups / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), sharex=True, sharey=True)
    axes = axes.flatten()

    if discrete_colors:
        colors = sns.color_palette("Set1", n_groups)
    else:
        colors = sns.color_palette("viridis", n_groups)

    ghost_alpha = 0.5 if prominent_ghosts else 0.3
    ghost_linewidth = 1.3 if prominent_ghosts else 1.0
    ghost_style = "--"

    for i, (group, label) in enumerate(zip(groups, labels)):
        ax = axes[i]

        for j, other_group in enumerate(groups):
            if j == i:
                continue
            other_mean = [np.mean(vals) for vals in other_group]

            if muted_ghosts:
                ghost_color = to_rgba(colors[j], alpha=ghost_alpha)
            else:
                ghost_color = "grey"

            ax.plot(
                x, other_mean,
                color=ghost_color,
                linestyle=ghost_style,
                linewidth=ghost_linewidth,
                alpha=ghost_alpha,
                zorder=1,
                label=None
            )

        mean_vals = [np.mean(vals) for vals in group]
        if show_bands:
            q1_vals = [np.percentile(vals, 25) for vals in group]
            q3_vals = [np.percentile(vals, 75) for vals in group]
            ax.fill_between(
                x, q1_vals, q3_vals,
                color=colors[i],
                alpha=0.25,
                edgecolor=colors[i],
                linewidth=0.8,
                zorder=2
            )

        ax.plot(
            x, mean_vals,
            color=colors[i],
            linewidth=2,
            alpha=0.9,
            label=label,
            zorder=3
        )

        if show_titles:
            ax.set_title(label, fontsize=12)

        sns.despine(ax=ax)

        if i % ncols == 0:
            ax.set_ylabel(ylabel)
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel(xlabel)

        handles, leg_labels = ax.get_legend_handles_labels()
        if "Other groups" not in leg_labels:
            handles.append(plt.Line2D([], [], color="grey", linestyle=ghost_style,
                                      alpha=ghost_alpha, linewidth=ghost_linewidth))
            leg_labels.append("Other panels")
        ax.legend(handles, leg_labels, fontsize=9)

    for j in range(n_groups, len(axes)):
        fig.delaxes(axes[j])

    if title:
        fig.suptitle(title, fontsize=16, y=0.99)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=9, color="gray")

    plt.subplots_adjust(top=0.92, bottom=0.12, hspace=0.35, wspace=0.25)

    plt.show()


def plot_two_group_sets_side_by_side(
    x,
    groups_left, labels_left,
    groups_right, labels_right,
    title=None,
    subtitle_left=None,
    subtitle_right=None,
    xlabel="X",
    ylabel="Y",
    discrete_colors_left=True,
    discrete_colors_right=True,
    show_bands_left=True,
    show_bands_right=True,
    ghost_right_in_left=False,
    ghost_left_in_right=False,
    prominent_ghosts=False,
    ghosts_in_front=False,
    muted_ghosts=False,
    footnote=None
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    if discrete_colors_left:
        palette_left = sns.color_palette("Set1", len(groups_left))
    else:
        palette_left = sns.color_palette("plasma", len(groups_left))

    if discrete_colors_right:
        palette_right = sns.color_palette("Set2", len(groups_right))
    else:
        palette_right = sns.color_palette("viridis", len(groups_right))

    ghost_alpha = 0.5 if prominent_ghosts else 0.3
    ghost_linewidth = 1.3 if prominent_ghosts else 1.0
    ghost_style = "--"
    ghost_zorder = 5 if ghosts_in_front else 0

    for i, (group, label) in enumerate(zip(groups_left, labels_left)):
        mean_vals = [np.mean(vals) for vals in group]

        if show_bands_left:
            q1_vals = [np.percentile(vals, 25) for vals in group]
            q3_vals = [np.percentile(vals, 75) for vals in group]
            axes[0].fill_between(x, q1_vals, q3_vals, color=palette_left[i], alpha=0.15)

        axes[0].plot(x, mean_vals, color=palette_left[i], linewidth=1.5, alpha=0.8, label=label)

    ghost_line_for_legend = None
    if ghost_right_in_left:
        for j, group in enumerate(groups_right):
            mean_vals = [np.mean(vals) for vals in group]
            if muted_ghosts:
                ghost_color = to_rgba(palette_right[j], alpha=ghost_alpha)
            else:
                ghost_color = "grey"
            ghost_line_for_legend, = axes[0].plot(
                x, mean_vals,
                color=ghost_color, linestyle=ghost_style,
                linewidth=ghost_linewidth, alpha=ghost_alpha,
                label=None, zorder=ghost_zorder
            )

    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    if subtitle_left:
        axes[0].set_title(subtitle_left, fontsize=12)
    if ghost_right_in_left and ghost_line_for_legend:
        axes[0].legend(handles=axes[0].get_legend_handles_labels()[0] + [
                           plt.Line2D([], [], color="grey", linestyle=ghost_style,
                                      alpha=ghost_alpha, linewidth=ghost_linewidth)],
                       labels=labels_left + ["Ghosted (other panel)"])
    else:
        axes[0].legend()
    sns.despine(ax=axes[0])

    ghost_line_for_legend = None
    for i, (group, label) in enumerate(zip(groups_right, labels_right)):
        mean_vals = [np.mean(vals) for vals in group]

        if show_bands_right:
            q1_vals = [np.percentile(vals, 25) for vals in group]
            q3_vals = [np.percentile(vals, 75) for vals in group]
            axes[1].fill_between(x, q1_vals, q3_vals, color=palette_right[i], alpha=0.15)

        axes[1].plot(x, mean_vals, color=palette_right[i], linewidth=1.5, alpha=0.8, label=label)

    if ghost_left_in_right:
        for j, group in enumerate(groups_left):
            mean_vals = [np.mean(vals) for vals in group]
            if muted_ghosts:
                ghost_color = to_rgba(palette_left[j], alpha=ghost_alpha)
            else:
                ghost_color = "grey"
            ghost_line_for_legend, = axes[1].plot(
                x, mean_vals,
                color=ghost_color, linestyle=ghost_style,
                linewidth=ghost_linewidth, alpha=ghost_alpha,
                label=None, zorder=ghost_zorder
            )

    axes[1].set_xlabel(xlabel)
    if subtitle_right:
        axes[1].set_title(subtitle_right, fontsize=12)
    if ghost_left_in_right and ghost_line_for_legend:
        axes[1].legend(handles=axes[1].get_legend_handles_labels()[0] + [
                           plt.Line2D([], [], color="grey", linestyle=ghost_style,
                                      alpha=ghost_alpha, linewidth=ghost_linewidth)],
                       labels=labels_right + ["Ghosted (other panel)"])
    else:
        axes[1].legend()
    sns.despine(ax=axes[1])

    if title:
        fig.suptitle(title, fontsize=16, y=0.98)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    plt.show()


def plot_group_pairs_in_facets(
    x,
    group_pairs,
    labels,
    xlabel="X",
    ylabel="Y",
    title=None,
    facet_titles=None,
    discrete_colors=True,
    show_bands=True,
    footnote=None,
    show_titles=True
):
    n_pairs = len(group_pairs)
    ncols = 3
    nrows = math.ceil(n_pairs / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 4 * nrows),
        sharex=True, sharey=False
    )
    axes = axes.flatten()

    if discrete_colors:
        colors = sns.color_palette("Set1", 2)
    else:
        colors = sns.color_palette("viridis", 2)

    for i, ((group1, group2), (label1, label2)) in enumerate(zip(group_pairs, labels)):
        ax = axes[i]

        for group, color, label in zip([group1, group2], colors, [label1, label2]):
            mean_vals = [np.mean(vals) for vals in group]
            if show_bands:
                q1_vals = [np.percentile(vals, 25) for vals in group]
                q3_vals = [np.percentile(vals, 75) for vals in group]
                ax.fill_between(
                    x, q1_vals, q3_vals,
                    color=color, alpha=0.25,
                    edgecolor=color, linewidth=0.8, zorder=1
                )

            ax.plot(
                x, mean_vals,
                color=color, linewidth=2, alpha=0.9,
                label=label, zorder=2
            )

        if show_titles:
            if facet_titles is not None:
                ax.set_title(facet_titles[i], fontsize=12)
            else:
                ax.set_title(f"{label1} vs {label2}", fontsize=12)

        sns.despine(ax=ax)

        if i % ncols == 0:
            ax.set_ylabel(ylabel)
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel(xlabel)

        ax.legend(fontsize=9)

    for j in range(n_pairs, len(axes)):
        fig.delaxes(axes[j])

    if title:
        fig.suptitle(title, fontsize=16, y=0.99)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=9, color="gray")

    plt.subplots_adjust(top=0.92, bottom=0.12, hspace=0.35, wspace=0.25)
    plt.show()


def plot_single_group(
    x,
    group,
    title=None,
    xlabel="X",
    ylabel="Y",
    show_bands=True,
    color=None,
    footnote=None
):
    fig, ax = plt.subplots(figsize=(6, 4))

    if color is None:
        color = sns.color_palette("Set1", 1)[0]

    mean_vals = [np.mean(vals) for vals in group]

    if show_bands:
        q1_vals = [np.percentile(vals, 25) for vals in group]
        q3_vals = [np.percentile(vals, 75) for vals in group]
        ax.fill_between(x, q1_vals, q3_vals, color=color, alpha=0.2)

    ax.plot(x, mean_vals, color=color, linewidth=2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=14)

    sns.despine(ax=ax)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    plt.show()


def plot_single_group_side_by_side(
    x,
    group_left, group_right,
    title=None,
    subtitle_left=None,
    subtitle_right=None,
    xlabel="X",
    ylabel="Y",
    show_bands_left=True,
    show_bands_right=True,
    colors=None,
    ghost_right_in_left=False,
    ghost_left_in_right=False,
    prominent_ghosts=False,
    ghosts_in_front=False,
    muted_ghosts=False,
    footnote=None
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    if colors is None:
        colors = sns.color_palette("Set1", 2)

    ghost_alpha = 0.5 if prominent_ghosts else 0.3
    ghost_linewidth = 1.3 if prominent_ghosts else 1.0
    ghost_style = "--"
    ghost_zorder = 5 if ghosts_in_front else 0

    mean_vals = [np.mean(vals) for vals in group_left]
    if show_bands_left:
        q1_vals = [np.percentile(vals, 25) for vals in group_left]
        q3_vals = [np.percentile(vals, 75) for vals in group_left]
        axes[0].fill_between(x, q1_vals, q3_vals, color=colors[0], alpha=0.2)
    axes[0].plot(x, mean_vals, color=colors[0], linewidth=2, label="Left Group")

    ghost_line_for_legend = None
    if ghost_right_in_left:
        mean_vals = [np.mean(vals) for vals in group_right]
        ghost_color = to_rgba(colors[1], alpha=ghost_alpha) if muted_ghosts else "grey"
        ghost_line_for_legend, = axes[0].plot(
            x, mean_vals,
            color=ghost_color, linestyle=ghost_style,
            linewidth=ghost_linewidth, alpha=ghost_alpha,
            zorder=ghost_zorder
        )

    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    if subtitle_left:
        axes[0].set_title(subtitle_left, fontsize=12)
    if ghost_right_in_left and ghost_line_for_legend:
        axes[0].legend(handles=[plt.Line2D([], [], color=colors[0], linewidth=2),
                                plt.Line2D([], [], color="grey", linestyle=ghost_style,
                                           alpha=ghost_alpha, linewidth=ghost_linewidth)],
                       labels=["Left Group", "Ghosted (other panel)"])
    else:
        axes[0].legend()
    sns.despine(ax=axes[0])

    mean_vals = [np.mean(vals) for vals in group_right]
    if show_bands_right:
        q1_vals = [np.percentile(vals, 25) for vals in group_right]
        q3_vals = [np.percentile(vals, 75) for vals in group_right]
        axes[1].fill_between(x, q1_vals, q3_vals, color=colors[1], alpha=0.2)
    axes[1].plot(x, mean_vals, color=colors[1], linewidth=2, label="Right Group")

    ghost_line_for_legend = None
    if ghost_left_in_right:
        mean_vals = [np.mean(vals) for vals in group_left]
        ghost_color = to_rgba(colors[0], alpha=ghost_alpha) if muted_ghosts else "grey"
        ghost_line_for_legend, = axes[1].plot(
            x, mean_vals,
            color=ghost_color, linestyle=ghost_style,
            linewidth=ghost_linewidth, alpha=ghost_alpha,
            zorder=ghost_zorder
        )

    axes[1].set_xlabel(xlabel)
    if subtitle_right:
        axes[1].set_title(subtitle_right, fontsize=12)
    if ghost_left_in_right and ghost_line_for_legend:
        axes[1].legend(handles=[plt.Line2D([], [], color=colors[1], linewidth=2),
                                plt.Line2D([], [], color="grey", linestyle=ghost_style,
                                           alpha=ghost_alpha, linewidth=ghost_linewidth)],
                       labels=["Right Group", "Ghosted (other panel)"])
    else:
        axes[1].legend()
    sns.despine(ax=axes[1])

    if title:
        fig.suptitle(title, fontsize=15, y=0.97)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    plt.show()
