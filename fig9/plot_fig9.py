#!/usr/bin/env python3
"""Plot Figure 9 from a fig9_results.json produced by run_fig9.py.

  python plot_fig9.py results/fig9_results.json results/fig9
  python plot_fig9.py expected/fig9_results.json /tmp/fig9_expected
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lib.plotting import paired_bar_chart, save_figures  # noqa: E402

METHOD_ORDER = ['FullHistory', 'AvgInterarrival', 'Bloom', 'Mithril', 'TARDIS']


def plot(results_json, out_stem):
    with open(results_json) as f:
        acc = json.load(f)['accuracy_pct']
    levels = list(acc.keys())
    labels = [f'p ≥ {lv}' for lv in levels]
    left = {m: [acc[lv]['uniform'][m] for lv in levels] for m in METHOD_ORDER}
    right = {m: [acc[lv]['popularity'][m] for lv in levels] for m in METHOD_ORDER}
    fig, _ = paired_bar_chart(labels, left, right, xlabel='Min. Transition Probability (p)', ylim=(0, 105))
    save_figures(fig, out_stem)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    plot(sys.argv[1], sys.argv[2])
