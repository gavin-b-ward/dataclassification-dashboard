"""Discover downloaded observations without treating a receipt as proof of content."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    id: int
    month: str
    station: str
    station_pk: int
    frequency: str
    instrument_type: str
    start: str
    end: str
    filename: str
    archive: Path
    archive_sha256: str

    def metadata(self):
        return {key: getattr(self, key) for key in
                ('id', 'station', 'station_pk', 'frequency', 'instrument_type', 'start', 'end')}


def discover(root):
    """Only downloaded DRF records enter the review queue; no network access."""
    root = Path(root)
    result = []
    for catalog in sorted((root / 'data/manifests').glob('*/catalog.json')):
        month = catalog.parent.name
        receipts = {}
        for receipt in sorted((root / 'data/raw/unreviewed' / month).rglob('download.json')):
            data = json.loads(receipt.read_text())
            archive = receipt.parent / 'observations.zip'
            if not archive.is_file():
                continue
            for identifier in data.get('catalog_observation_ids', []):
                receipts.setdefault(int(identifier), (archive, data['sha256']))
        for row in json.loads(catalog.read_text()):
            identifier = int(row['id'])
            if identifier not in receipts or not row['start'].startswith(month):
                continue
            if row.get('instrument_type') not in ('Grape 1 DRF', 'rx888'):
                continue
            archive, digest = receipts[identifier]
            result.append(Observation(
                month=month, archive=archive, archive_sha256=digest,
                **{key: row[key] for key in ('id', 'station', 'station_pk', 'frequency',
                                           'instrument_type', 'start', 'end', 'filename')}))
    return sorted(result, key=lambda item: (item.start, item.station, item.id))
