#!/usr/bin/env python3
"""
Turn results/per_trace.csv (from run_table5.py) into Table 5 and compare with the paper.

  python3 summarize_table5.py results/per_trace.csv
  python3 summarize_table5.py expected/per_trace.csv     # the authors' run, if shipped

Writes table5.csv and table5.md next to the input file.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['wiki_upload', 'wiki_text', 'meta_kv', 'tencent_photo', 'tencent_block', 'meta_cdn',
         'alibaba_block', 'twitter']
NAMES = {'wiki_upload': 'Wiki Upload', 'wiki_text': 'Wiki Text', 'meta_kv': 'Meta KV',
         'tencent_photo': 'Tencent Photo', 'tencent_block': 'Tencent Block', 'meta_cdn': 'Meta CDN',
         'alibaba_block': 'Alibaba Block', 'twitter': 'Twitter'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('per_trace_csv')
    ap.add_argument('--params', default=os.path.join(HERE, 'params.json'))
    ap.add_argument('--paper', default=os.path.join(HERE, 'expected', 'table5_paper.csv'))
    args = ap.parse_args()

    cfg = json.load(open(args.params))
    paper = {r['workload']: r for r in csv.DictReader(open(args.paper))}
    mr = {}
    for r in csv.DictReader(open(args.per_trace_csv)):
        mr[(r['trace'], r['algo'], r['params'])] = (r['workload'], float(r['miss_ratio']))

    reductions = defaultdict(lambda: defaultdict(list))  # policy -> workload -> [pct]
    for pol, pc in cfg['policies'].items():
        for (trace, algo, params), (wl, forgive_mr) in mr.items():
            if algo != pc['algo']:
                continue
            base = mr.get((trace, pc['baseline_algo'], ''))
            if base is None or base[1] == 0:
                continue
            reductions[pol][wl].append((base[1] - forgive_mr) / base[1] * 100)

    out_rows = []
    for wl in ORDER:
        row = {'workload': NAMES[wl]}
        for pol in ('LRUForgive', 'S3FIFOForgive'):
            v = reductions[pol].get(wl, [])
            row[pol] = f'{sum(v) / len(v):+.2f}' if v else ''
            row[f'{pol}_n_traces'] = len(v)
            row[f'{pol}_paper'] = paper.get(wl, {}).get(pol, '')
        out_rows.append(row)

    stem = os.path.join(os.path.dirname(os.path.abspath(args.per_trace_csv)), 'table5')
    with open(stem + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    lines = ['| Workload | LRUForgive (this run) | paper | #traces | S3FIFOForgive (this run) | paper | #traces |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in out_rows:
        lines.append(f"| {r['workload']} | {r['LRUForgive'] or '-'} | {r['LRUForgive_paper']} | "
                     f"{r['LRUForgive_n_traces']} | {r['S3FIFOForgive'] or '-'} | {r['S3FIFOForgive_paper']} | "
                     f"{r['S3FIFOForgive_n_traces']} |")
    md = '\n'.join(lines)
    open(stem + '.md', 'w').write('Average relative miss-ratio reduction (%), cache size = 1% of unique objects\n\n'
                                  + md + '\n')
    print('\nTable 5: average relative miss-ratio reduction (%)\n')
    print(md)
    print(f'\nwrote {stem}.csv and {stem}.md')


if __name__ == '__main__':
    main()
