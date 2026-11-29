#!/usr/bin/env python3
"""Build one raw-DRF feature record per downloaded catalog observation."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

try:
    from .sqa import VERSION, analyze_dataset, write_json
except ImportError:  # Direct CLI invocation: uv run python scripts/build_features.py
    from sqa import VERSION, analyze_dataset, write_json

ROOT = Path(__file__).resolve().parents[1]


def extract_observation(archive, filename, directory):
    prefix = PurePosixPath(filename)
    if len(prefix.parts) != 1 or filename in ('.', '..'):
        raise ValueError('Unexpected observation directory name')
    count = 0
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            member = PurePosixPath(item.filename)
            if not member.parts or member.parts[0] != filename:
                continue
            if member.is_absolute() or '..' in member.parts or '\\' in item.filename:
                raise ValueError('Unsafe archive member')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Archive symlinks are not supported')
            if item.is_dir():
                continue
            if item.file_size > 2 * 1024**3 or shutil.disk_usage(directory).free < item.file_size + 2 * 1024**3:
                raise ValueError('Extraction exceeds memory/disk safety limits')
            target = directory.joinpath(*member.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as stream, target.open('wb') as output:
                shutil.copyfileobj(stream, output)
            count += 1
    if not count:
        raise ValueError('Observation missing from downloaded archive')
    return directory / filename


def write_table(out):
    rows = []
    for file in sorted((out / 'observations').glob('*.json')):
        record = json.loads(file.read_text())
        if record.get('analyzer_version') != VERSION or record.get('status') not in ('ok', 'partial'):
            continue
        rows.append({**record['observation'], 'analysis_status': record['status'],
                     'analyzer_version': VERSION, 'label': '', **record['features']})
    columns = list(dict.fromkeys(k for row in rows for k in row))
    target = out / 'features.csv'
    temp = target.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--month', default='2026-10')
    parser.add_argument('--limit', type=int, default=0, help='0 analyzes all available DRF observations')
    args = parser.parse_args()
    catalog_path = ROOT / 'data/manifests' / args.month / 'catalog.json'
    catalog = json.loads(catalog_path.read_text())
    raw = ROOT / 'data/raw/unreviewed' / args.month
    out = ROOT / 'data/features' / VERSION / args.month
    out.mkdir(parents=True, exist_ok=True)
    available = {}
    for receipt in sorted(raw.rglob('download.json')):
        for identifier in json.loads(receipt.read_text()).get('catalog_observation_ids', []):
            available.setdefault(identifier, receipt.parent / 'observations.zip')
    selected = sorted((row for row in catalog if row['id'] in available
                       and row['start'].startswith(args.month)
                       and row.get('instrument_type') == 'Grape 1 DRF'), key=lambda r: r['id'])
    if args.limit:
        selected = selected[:args.limit]
    print(f'{len(selected)} downloaded Grape-1 DRF observations selected; Legacy CSV is excluded', flush=True)
    for index, row in enumerate(selected, 1):
        target = out / 'observations' / f'{row["id"]}.json'
        if target.exists():
            saved = json.loads(target.read_text())
            if saved.get('analyzer_version') == VERSION and saved.get('status') == 'ok':
                continue
        archive = available[row['id']]
        observation = {k: row[k] for k in ['id', 'station', 'station_pk', 'frequency',
                                          'instrument_type', 'start', 'end']}
        print(f'{index}/{len(selected)}: {row["id"]} {row["station"]} {row["start"]}', flush=True)
        try:
            # Day-level quality needs leading/trailing gaps measured against the
            # full UTC day, not merely the first/last samples present on disk.
            day = datetime.fromisoformat(row['start'][:10]).replace(tzinfo=timezone.utc)
            with tempfile.TemporaryDirectory(prefix='psws-sqa-') as temp:
                dataset = extract_observation(archive, row['filename'], Path(temp))
                result = analyze_dataset(dataset, day.timestamp(), (day + timedelta(days=1)).timestamp())
            result.update(observation=observation, source_archive=str(archive.relative_to(ROOT)))
            write_json(target, result)
        except Exception as exc:
            write_json(target, {'analyzer_version': VERSION, 'status': 'error',
                                'observation': observation, 'error': f'{type(exc).__name__}: {exc}'})
            print(f'ERROR {row["id"]}: {exc}', flush=True)
        # Publish incremental tables so progress survives interruption.
        if index % 10 == 0:
            write_table(out)
    count = write_table(out)
    print(f'Feature table: {out / "features.csv"} ({count} observations)', flush=True)


if __name__ == '__main__':
    main()
