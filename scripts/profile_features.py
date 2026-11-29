#!/usr/bin/env python3
"""Describe feature distributions without treating clusters as quality labels."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from sqa import write_json

METADATA = {'id', 'station', 'station_pk', 'frequency', 'instrument_type', 'start',
            'end', 'analysis_status', 'analyzer_version', 'label'}


def profile(table):
    with Path(table).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    distributions = {}
    for name in sorted(set().union(*(r.keys() for r in rows)) - METADATA):
        values = np.array([float(r[name]) for r in rows if r.get(name) not in ('', None)])
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        counts, edges = np.histogram(values, bins=min(20, len(values)))
        distributions[name] = {'count': len(values), 'missing': len(rows)-len(values),
                               'min': float(values.min()), 'max': float(values.max()),
                               'mean': float(values.mean()), 'std': float(values.std()),
                               'p05': float(np.percentile(values, 5)),
                               'p25': float(np.percentile(values, 25)),
                               'p50': float(np.percentile(values, 50)),
                               'p75': float(np.percentile(values, 75)),
                               'p95': float(np.percentile(values, 95)),
                               'histogram_counts': counts.tolist(), 'histogram_edges': edges.tolist()}
    return {'observations': len(rows), 'stations': dict(Counter(r['station'] for r in rows)),
            'analysis_status': dict(Counter(r['analysis_status'] for r in rows)),
            'feature_distributions': distributions,
            'grouping_status': 'Not established. Examine distributions within station, frequency and instrument strata; clusters are not quality labels.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    args = parser.parse_args()
    target = args.table.parent / 'distributions.json'
    result = profile(args.table)
    write_json(target, result)
    print(f'{result["observations"]} observations profiled: {target}')
