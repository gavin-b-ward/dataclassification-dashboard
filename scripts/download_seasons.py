#!/usr/bin/env python3
"""Run seasonal downloads sequentially, optionally after an existing downloader."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MONTHS = ('2026-10', '2026-01', '2026-04', '2026-07')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-pid', type=int)
    args = parser.parse_args()
    manifests = ROOT / 'data/manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    with (manifests / 'seasonal-download.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.wait_pid:
            print(f'Waiting for current October downloader (PID {args.wait_pid})', flush=True)
            while True:
                try:
                    os.kill(args.wait_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(15)
        for month in MONTHS:
            directory = manifests / month
            directory.mkdir(parents=True, exist_ok=True)
            print(f'Starting/resuming {month}', flush=True)
            with (directory / 'download.log').open('a') as log:
                result = subprocess.run(
                    [sys.executable, '-u', str(ROOT / 'scripts/download_month.py'), '--month', month],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                print(f'Stopped on {month}; inspect {directory / "download.log"}. '
                      'Rerun this script to resume verified downloads.', flush=True)
                return result.returncode
            print(f'{month}: download pass finished (inspect log for skipped stations)', flush=True)
        print('Seasonal download passes finished.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
