"""
NSDI-style plotting utilities, adapted from the illinois-nsai/pretty-plots
house style (https://github.com/illinois-nsai/pretty-plots): serif fonts,
no top/right spines, hatched bars with black edges, TrueType-embedded PDFs.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.serif': 'Times New Roman',
    'font.size': 16,
    'legend.fontsize': 13,
    'axes.labelsize': 16,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': 2,
    'lines.markersize': 8,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

sns.set_palette('deep')

COLOR = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']

HATCH = [None, '//', '\\\\', 'xx', '..', '--', 'oo', '++', '/', '\\']

LINESTYLE = [
    'solid', 'dotted', 'dashed', 'dashdot',
    (0, (5, 5)), (0, (1, 1)), (0, (5, 1)), (0, (3, 1, 1, 1)),
]

MARKER = ['o', '^', 's', 'v', 'd', '<', '>', 'D', 'H', 'p']

# Canonical color/hatch assignment by method name, so the same baseline
# keeps the same color across figures even when a figure omits some
# methods (e.g. Experiment 2 has no FullHistory) -- otherwise colors
# shift by one wherever a method is missing.
METHOD_STYLE_ORDER = ['FullHistory', 'AvgInterarrival', 'Bloom', 'Mithril', 'TARDIS']


def _method_style(name):
    if name in METHOD_STYLE_ORDER:
        i = METHOD_STYLE_ORDER.index(name)
    else:
        i = len(METHOD_STYLE_ORDER) + hash(name) % 10
    return COLOR[i % len(COLOR)], HATCH[i % len(HATCH)]


def save_figures(fig, file_stem, formats=('pdf', 'png')):
    for ext in formats:
        file_name = f'{file_stem}.{ext}'
        if ext == 'png':
            fig.savefig(file_name, bbox_inches='tight', dpi=200)
        else:
            fig.savefig(file_name, bbox_inches='tight')
        print(f'Saved {file_name}')
    plt.close(fig)


def grouped_bar_chart(group_labels, series, title=None, ylabel='Classification Accuracy (%)',
                       xlabel=None, ylim=None, value_fmt='{:.1f}%', bar_width=None,
                       legend_loc='center left', legend_bbox=(1.0, 0.5), figsize=(7.2, 4.2)):
    """
    Grouped bar chart in the style of Figure 9/10 of the TARDIS paper.

    group_labels: list of str, one per x-axis group (e.g. min co-occurrence prob).
    series: dict[name] -> list of values (one per group), plotted as one hatched
            bar series each, annotated with its value on top.
    """
    n_groups = len(group_labels)
    n_series = len(series)
    if bar_width is None:
        bar_width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(n_groups)

    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n_series - 1) / 2) * bar_width
        color, hatch = _method_style(name)
        bars = ax.bar(x + offset, values, width=bar_width * 0.92,
                       label=name, color=color, hatch=hatch,
                       edgecolor='0.1', linewidth=1, clip_on=False)
        # for b, v in zip(bars, values):
        #     ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
        #                 ha='center', va='bottom', fontsize=9, rotation=0,
        #                 xytext=(0, 2), textcoords='offset points')

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if title:
        ax.set_title(title, pad=10)

    if legend_bbox:
        ax.legend(loc=legend_loc, bbox_to_anchor=legend_bbox, frameon=False, ncol=1)
    else:
        ax.legend(loc=legend_loc, frameon=False, ncol=1)

    fig.tight_layout()
    return fig, ax


def _draw_bar_group(ax, group_labels, series, ylabel=None, xlabel=None, ylim=None,
                     bar_width=None, subtitle=None):
    n_groups = len(group_labels)
    n_series = len(series)
    if bar_width is None:
        bar_width = 0.8 / n_series

    x = np.arange(n_groups)
    handles = []
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n_series - 1) / 2) * bar_width
        color, hatch = _method_style(name)
        bars = ax.bar(x + offset, values, width=bar_width * 0.92,
                       label=name, color=color, hatch=hatch,
                       edgecolor='0.1', linewidth=1, clip_on=False)
        handles.append(bars)

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if subtitle:
        ax.set_title(subtitle, pad=10)
    return handles


def paired_bar_chart(group_labels, series_left, series_right,
                      subtitles=('Uniform Random Pairs', 'Popularity-Weighted Random Pairs'),
                      ylabel='Classification Accuracy (%)', xlabel=None, ylim=None,
                      figsize=(11.5, 3.0), legend_ncol=None):
    """
    Two side-by-side grouped bar charts (e.g. uniform vs. popularity-weighted
    negative sampling) sharing one y-axis and one legend row below both.

    series_left/series_right: dict[name] -> list of values, same keys/order
    (drawn in that order, sharing colors/hatches across both subplots).
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize, sharey=True)

    _draw_bar_group(ax_left, group_labels, series_left, ylabel=ylabel, xlabel=xlabel,
                     ylim=ylim, subtitle=subtitles[0])
    handles = _draw_bar_group(ax_right, group_labels, series_right, ylabel=None, xlabel=xlabel,
                               ylim=ylim, subtitle=subtitles[1])

    labels = list(series_left.keys())
    n_series = len(labels)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.14),
               ncol=legend_ncol or n_series, frameon=False)

    fig.tight_layout()
    return fig, (ax_left, ax_right)


def cdf_helper(data, bins=None):
    data = np.asarray(data)
    samples = len(data)
    if samples == 0:
        raise ValueError('No data points to compute CDF')
    if bins is None:
        sorted_data = np.sort(data)
        cdf_probs = (1 + np.arange(samples)) / samples
        return sorted_data, cdf_probs
    if isinstance(bins, int):
        bins = np.linspace(data.min(), data.max(), bins)
    else:
        bins = np.asarray(bins)
    cdf_probs = np.array([(data <= b).sum() for b in bins]) / samples
    return bins, cdf_probs


def results_to_series(results_by_level, neg_mode, method_order):
    """
    results_by_level: dict[level] -> dict[neg_mode] -> dict[method] -> {'test_accuracy': ...}
    Returns (group_labels, series) for grouped_bar_chart, accuracy in %.
    """
    levels = list(results_by_level.keys())
    group_labels = [str(lv) for lv in levels]
    series = {}
    for method in method_order:
        vals = []
        for lv in levels:
            entry = results_by_level[lv][neg_mode].get(method)
            vals.append(100.0 * entry['test_accuracy'] if entry else np.nan)
        series[method] = vals
    return group_labels, series


def roc_curve_plot(roc_data, title=None, figsize=(5.5, 5)):
    """roc_data: dict[name] -> (fpr, tpr, auc)"""
    fig, ax = plt.subplots(figsize=figsize)
    for i, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, color=COLOR[i % len(COLOR)], linestyle=LINESTYLE[i % len(LINESTYLE)],
                label=f'{name} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], color='0.6', linestyle=':', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    if title:
        ax.set_title(title)
    ax.legend(loc='lower right', frameon=False, fontsize=11)
    fig.tight_layout()
    return fig, ax
