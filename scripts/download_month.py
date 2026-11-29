#!/usr/bin/env python3
"""Collect a month of Grape-1 raw archives; reruns skip verified downloads."""
import argparse
import hashlib
import json
import re
import shutil
import time
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = 'https://pswsnetwork.eng.ua.edu'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/raw/unreviewed/2026-10'
META = ROOT / 'data/manifests/2026-10'
START, END = '2026-10-01', '2026-11-01'
TYPES = ('Grape 1 DRF', 'Grape 1 Legacy')
SESSION = requests.Session()
SESSION.headers['User-Agent'] = 'PSWS-Data research downloader (sequential, cached)'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def get_html(path, params=None):
    time.sleep(1)
    response = SESSION.get(urljoin(BASE, path), params=params, timeout=(20, 120))
    response.raise_for_status()
    return BeautifulSoup(response.text, 'html.parser')


def catalog(extra):
    records = {}
    page = 1
    while True:
        soup = get_html('/observations/observation_list/', {
            'startDate__gte': START, 'endDate__lte': END,
            'per_page': 100, 'page': page, **extra,
        })
        found = []
        for tr in soup.select('tr'):
            cells = tr.select('td')
            if len(cells) != 9:
                continue
            link = cells[5].find('a')
            station = cells[2].find('a')
            if not link or not station:
                continue
            record = dict(zip(
                ('rate', 'frequency', 'station', 'instrument', 'size_mb',
                 'filename', 'plot_status', 'start', 'end'),
                [c.get_text(' ', strip=True) for c in cells]))
            record.update(id=int(re.search(r'/(\d+)/', link['href']).group(1)),
                          station_pk=int(re.search(r'/(\d+)/', station['href']).group(1)),
                          detail_url=urljoin(BASE, link['href']))
            found.append(record)
        new = [r for r in found if r['id'] not in records]
        if found and not new:
            raise RuntimeError('Catalog pagination repeated a page')
        records.update((r['id'], r) for r in new)
        # Use the table paginator, not the separate page-size-8 paginator
        # which incorrectly advertises more pages for per_page=100.
        next_link = next((a for a in soup.select('a[href]')
                          if a.get_text(' ', strip=True).startswith('next')
                          and 'per_page=100' in a['href']), None)
        if not next_link or len(found) < 100:
            break
        page += 1
    return list(records.values())


def discover():
    cache = META / 'catalog.json'
    if cache.exists():
        return json.loads(cache.read_text())
    records = {}
    for typ in TYPES:
        rows = catalog({'instrument': typ})
        for row in rows:
            row['instrument_type'] = typ
            records[row['id']] = row
        print(f'{typ}: {len(rows)} catalog records (including boundary day)', flush=True)
    save(cache, list(records.values()))
    return list(records.values())


def download(station_id, rows, start=None, end=None):
    start, end = start or START, end or END
    folder = OUT / station_id / f'{start}_{end}'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'observations.zip'
    receipt = folder / 'download.json'
    if target.exists() and receipt.exists():
        expected = json.loads(receipt.read_text())['sha256']
        with target.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual == expected:
            print(f'{station_id}: already downloaded and hash verified', flush=True)
            return
        raise RuntimeError(f'Hash mismatch: {target}')
    error_path = folder / 'error.json'
    if error_path.exists():
        error = json.loads(error_path.read_text())
        if error.get('status') == 404:
            error.update(outcome='unavailable',
                         catalog_observation_ids=[r['id'] for r in rows])
            save(error_path, error)
            print(f'{station_id}: SKIP unavailable batch {start} to {end} (cached HTTP 404)', flush=True)
            return False
    budget_path = ROOT / 'data/manifests/api_requests.json'
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else []
    while True:
        now = datetime.now(timezone.utc)
        recent = [x for x in budget if (now - datetime.fromisoformat(x)).total_seconds() < 86400]
        if len(recent) < 90:
            break
        resume = min(datetime.fromisoformat(x) for x in recent) + timedelta(days=1, seconds=60)
        print(f'API budget reached; waiting until {resume.isoformat()}', flush=True)
        time.sleep(max(1, (resume - now).total_seconds()))
    if shutil.disk_usage(OUT).free < 10 * 1024**3:
        raise RuntimeError('Stopping with less than 10 GiB free')
    params = {'station_id': station_id, 'start_date': start, 'end_date': end}
    save(budget_path, recent + [now.isoformat()])
    time.sleep(2)
    partial = target.with_suffix('.zip.part')
    print(f'{station_id}: requesting {len(rows)} catalog observations', flush=True)
    with SESSION.get(BASE + '/observations/downloadapi/', params=params,
                     stream=True, timeout=(20, 600)) as response:
        if response.status_code != 200:
            message = response.text[:2000]
            save(error_path, {'status': response.status_code, 'body': message,
                              'url': response.url, 'attempted_at': now.isoformat(),
                              'outcome': 'unavailable' if response.status_code == 404 else 'error',
                              'catalog_observation_ids': [r['id'] for r in rows]})
            if response.status_code == 404:
                print(f'{station_id}: SKIP unavailable batch {start} to {end} (HTTP 404)', flush=True)
                return False
            # Authentication, rate limits, server errors and malformed requests
            # remain fatal: do not mislabel them as unavailable data.
            raise RuntimeError(f'{station_id}: HTTP {response.status_code}: {message}')
        digest = hashlib.sha256()
        size = 0
        with partial.open('wb') as output:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > 10 * 1024**3 or shutil.disk_usage(OUT).free < 10 * 1024**3:
                    raise RuntimeError('Archive too large or insufficient free disk space')
                output.write(chunk)
                digest.update(chunk)
        with zipfile.ZipFile(partial) as archive:
            names = archive.namelist()
            if not names or len(names) != len(set(names)):
                raise RuntimeError('Empty archive or duplicate archive paths')
            bad = archive.testzip()
            if bad:
                raise RuntimeError(f'ZIP CRC failure: {bad}')
        partial.replace(target)
        save(receipt, {'url': response.url, 'downloaded_at': now.isoformat(),
                       'bytes': size, 'sha256': digest.hexdigest(),
                       'archive_members': len(names), 'label': 'unreviewed',
                       'requested_month': START[:7],
                       'boundary_note': 'API end_date is inclusive to include midnight-ending recordings. Adjacent archives may overlap. Deduplicate using catalog observation IDs; only recordings starting within requested_month belong to that month.',
                       'catalog_observation_ids': [r['id'] for r in rows]})
        error_path.unlink(missing_ok=True)
        print(f'{station_id}: saved {size / 1024**2:.1f} MiB; ZIP integrity passed', flush=True)


def main():
    global START, END, OUT, META
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--month', default='2026-10', help='Calendar month YYYY-MM')
    parser.add_argument('--discover-only', action='store_true')
    args = parser.parse_args()
    try:
        first = datetime.strptime(args.month + '-01', '%Y-%m-%d')
        if first.strftime('%Y-%m') != args.month:
            raise ValueError('Use YYYY-MM')
    except ValueError as exc:
        parser.error(str(exc))
    next_month = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    START, END = first.date().isoformat(), next_month.date().isoformat()
    OUT = ROOT / 'data/raw/unreviewed' / args.month
    META = ROOT / 'data/manifests' / args.month
    OUT.mkdir(parents=True, exist_ok=True)
    rows = discover()
    if args.discover_only:
        return
    station_pks = sorted({r['station_pk'] for r in rows if START <= r['start'][:10] < END})
    for pk in station_pks:
        matching = [r for r in rows if r['station_pk'] == pk]
        check_path = META / f'station-{pk}.json'
        if check_path.exists():
            checked = json.loads(check_path.read_text())
        else:
            # Compare the station's complete catalog against the Grape-only
            # catalog before using an API that has no instrument-type filter.
            all_rows = catalog({'station': pk})
            known = {r['id'] for r in matching}
            unknown = [r['id'] for r in all_rows if r['id'] not in known]
            detail = get_html(matching[0]['detail_url']).get_text(' ', strip=True)
            sid = re.search(r'Observation_([SN]\d+)_', detail)
            if not sid:
                raise RuntimeError(f'Cannot identify public station ID for {pk}')
            checked = {'station_id': sid.group(1), 'unexpected_observation_ids': unknown,
                       'observations': all_rows}
            save(check_path, checked)
        if checked['unexpected_observation_ids']:
            print(f"SKIP {checked['station_id']}: other instrument observations need instrument-specific selection", flush=True)
            continue
        # Server ZIPs use observation filenames; don't accept collisions.
        counts = Counter(r['filename'] for r in checked['observations'])
        if any(n > 1 for n in counts.values()):
            print(f"SKIP {checked['station_id']}: duplicate observation filenames", flush=True)
            continue
        station_rows = checked['observations']
        if sum(float(r['size_mb']) for r in station_rows) <= 400:
            download(checked['station_id'], station_rows)
        else:
            # Include midnight-ending observations; adjacent archives overlap.
            # Catalog IDs, not archive membership, identify unique samples.
            for offset in range(0, (next_month - first).days, 10):
                start_dt = first + timedelta(days=offset)
                end_dt = min(start_dt + timedelta(days=10), next_month)
                start, end = start_dt.date().isoformat(), end_dt.date().isoformat()
                batch = [r for r in station_rows
                         if r['start'][:10] >= start and r['end'][:10] <= end]
                if batch:
                    download(checked['station_id'], batch, start, end)
    completed_ids = set()
    unavailable_ids = set()
    for path in OUT.rglob('download.json'):
        completed_ids.update(json.loads(path.read_text()).get('catalog_observation_ids', []))
    for path in OUT.rglob('error.json'):
        error = json.loads(path.read_text())
        if error.get('status') == 404:
            unavailable_ids.update(error.get('catalog_observation_ids', []))
    wanted = {r['id'] for r in rows if START <= r['start'][:10] < END}
    summary = {'month': START[:7], 'catalog_observations': len(wanted),
               'downloaded_observation_ids': sorted(wanted & completed_ids),
               'unavailable_observation_ids': sorted((wanted & unavailable_ids) - completed_ids),
               'pending_observation_ids': sorted(wanted - completed_ids - unavailable_ids)}
    save(META / 'summary.json', summary)
    print(f"Download pass finished: {len(summary['downloaded_observation_ids'])} downloaded, "
          f"{len(summary['unavailable_observation_ids'])} unavailable, "
          f"{len(summary['pending_observation_ids'])} pending. Archives remain unreviewed.", flush=True)


if __name__ == '__main__':
    main()
