"""
One-off migration: rebuild results/feature_cache_v2.pkl from the old feature_cache.pkl
using the corrected bot labelling (infected host = source of a From-Botnet flow or
destination of a To-Botnet flow). Graph structure and features do not depend on the
labels, so they are reused and only the labels are recomputed.

Usage: python relabel_cache.py [--dataset-path ./CTU-13-Dataset]
"""
import argparse
import os
import pickle

import pandas as pd

from src.data_loader import get_binetflow_files


def infected_ips(binetflow_path):
    df = pd.read_csv(binetflow_path, usecols=lambda c: c.strip() in ('SrcAddr', 'DstAddr', 'Label'))
    df.columns = df.columns.str.strip()
    lbl = df['Label'].astype(str).str.strip().str.lower()
    src = df.loc[lbl.str.contains('from-botnet', regex=False), 'SrcAddr'].astype(str).str.strip()
    dst = df.loc[lbl.str.contains('to-botnet', regex=False), 'DstAddr'].astype(str).str.strip()
    return set(src) | set(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-path', default=os.environ.get('CTU13_DATASET_PATH', './CTU-13-Dataset'))
    ap.add_argument('--old', default='./results/feature_cache.pkl')
    ap.add_argument('--new', default='./results/feature_cache_v2.pkl')
    args = ap.parse_args()

    with open(args.old, 'rb') as f:
        cache = pickle.load(f)
    files = get_binetflow_files(args.dataset_path)

    for sid in sorted(cache):
        bots = infected_ips(files[sid])
        G = cache[sid]['graph']
        for n in G.nodes():
            G.nodes[n]['label'] = 1 if n in bots else 0
        labels = pd.Series([G.nodes[n]['label'] for n in cache[sid]['labels'].index],
                           index=cache[sid]['labels'].index, dtype=int)
        print(f"Scenario {sid}: {G.number_of_nodes()} nodes, bots {int(cache[sid]['labels'].sum())} -> {int(labels.sum())}", flush=True)
        cache[sid]['labels'] = labels

    with open(args.new, 'wb') as f:
        pickle.dump(cache, f)
    print('Wrote', args.new)


if __name__ == '__main__':
    main()
