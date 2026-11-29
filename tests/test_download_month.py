import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    'download_month', Path(__file__).resolve().parents[1] / 'scripts/download_month.py')
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


class CachedUnavailableTests(unittest.TestCase):
    def test_cached_404_is_skipped_without_network_or_success_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'S000034/2026-01-01_2026-01-11'
            folder.mkdir(parents=True)
            (folder / 'error.json').write_text(json.dumps({
                'status': 404, 'body': 'No valid observation files found to include in archive'}))
            with patch.object(downloader, 'ROOT', root), patch.object(downloader, 'OUT', root), patch.object(
                    downloader.SESSION, 'get', side_effect=AssertionError('Unexpected network request')):
                result = downloader.download('S000034', [{'id': 123}], '2026-01-01', '2026-01-11')
            self.assertIs(result, False)
            self.assertFalse((folder / 'download.json').exists())
            self.assertEqual(json.loads((folder / 'error.json').read_text())['catalog_observation_ids'], [123])


if __name__ == '__main__':
    unittest.main()
