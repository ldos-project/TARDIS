#!/usr/bin/env python3
"""
Download the Table 5 cache traces listed in traces/manifest.tsv and convert them to
libCacheSim's oracleGeneral binary format.

  python3 download_traces.py                          # every trace in the manifest
  python3 download_traces.py --workloads wiki_text    # one workload
  python3 download_traces.py --traces cache-t-00      # specific traces
  python3 download_traces.py --list                   # show what would be fetched

Traces land in traces/data/<workload>/<trace>.oracleGeneral[.zst]. Already-present
files are skipped, so the script can be re-run after an interruption.
Wikipedia CDN traces are gzip'd TSV and are converted with libCacheSim's traceConv;
the CMU-hosted traces are already oracleGeneral.zst and are used as-is.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, 'traces', 'manifest.tsv')
DATA = os.path.join(HERE, 'traces', 'data')
TRACECONV = os.path.join(HERE, 'libCacheSim', '_build', 'bin', 'traceConv')


def read_manifest(path=MANIFEST):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            w, t, url, fmt, params, split = line.rstrip('\n').split('\t')
            rows.append(dict(workload=w, trace=t, url=url, format=fmt, params=params, split=split))
    return rows


def local_path(row):
    d = os.path.join(DATA, row['workload'])
    if row['format'] == 'oracleGeneral':
        return os.path.join(d, os.path.basename(row['url']))
    return os.path.join(d, row['trace'] + '.oracleGeneral')


def fetch(url, dst):
    tmp = dst + '.part'
    print(f'  downloading {url}')
    if shutil.which('wget'):
        subprocess.run(['wget', '-q', '--show-progress', '-c', '-O', tmp, url], check=True)
    else:
        urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workloads', nargs='*')
    ap.add_argument('--traces', nargs='*')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--keep-raw', action='store_true', help='keep the downloaded .gz after conversion')
    args = ap.parse_args()

    rows = read_manifest()
    if args.workloads:
        rows = [r for r in rows if r['workload'] in args.workloads]
    if args.traces:
        rows = [r for r in rows if r['trace'] in args.traces]
    if not rows:
        sys.exit('no traces selected')

    for r in rows:
        dst = local_path(r)
        if args.list:
            print(f"{r['workload']:<14} {r['trace']:<36} {'present' if os.path.exists(dst) else 'missing'}")
            continue
        if os.path.exists(dst):
            print(f"[skip] {r['trace']} (present)")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"[{r['workload']}] {r['trace']}")
        if r['format'] == 'oracleGeneral':
            fetch(r['url'], dst)
        elif r['format'] == 'wiki_csv_gz':
            if not os.path.exists(TRACECONV):
                sys.exit('traceConv not built; run ./setup_libcachesim.sh first')
            gz = dst[:-len('.oracleGeneral')] + '.gz'
            raw = gz[:-3]
            if not os.path.exists(gz):
                fetch(r['url'], gz)
            print('  decompressing + converting to oracleGeneral')
            with open(raw, 'wb') as out:
                subprocess.run(['gzip', '-dc', gz], stdout=out, check=True)
            subprocess.run([TRACECONV, raw, 'csv', '-t', r['params'].replace('\\t', '\t'),
                            '-f', 'oracleGeneral', '-o', dst], check=True)
            os.remove(raw)
            if not args.keep_raw:
                os.remove(gz)
        else:
            sys.exit(f"unknown format {r['format']} for {r['trace']}")
    if not args.list:
        print('done')


if __name__ == '__main__':
    main()
