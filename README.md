# PSWS data review

Run the dashboard with Python 3.12.

```bash
uv sync --locked
uv run streamlit run app.py
```

**Observations** is the default review mode. It uses the downloaded catalog and Digital RF data under `PSWS_DATA_ROOT` (the dashboard directory by default). Observation decisions use `research-usability-v1` and bind to the SHA-256 of the sorted feature record. The existing exports are `labels.csv`, `features.csv` and `training_dataset.csv`. Their target is `target_usable`, where `1` means usable and `0` means not usable.

## Review model-ready I/Q windows

Run the ML repository's updated `rf-quality psws-build` and keep the output directory together. See the [PSWS ingestion and review contract](../ml-rf-quality-model/docs/PSWS_INGESTION.md) for build and import commands. Point the dashboard at a successful run or a parent directory containing runs. The default is `data/window-runs` under `PSWS_DATA_ROOT`.

```bash
PSWS_WINDOW_RUNS=../ml-rf-quality-model/results/psws-ingestion/w7lux-185810-window-review \
  uv run streamlit run app.py
```

1. Choose **I/Q windows**, an audited run, and an observation. Enter a reviewer name or initials.
2. Jump by window number or use the previous, next, and next-unreviewed controls. The unreviewed and reviewed filters use your dashboard decisions. The acquisition QC panel lists gaps and rejected candidates for the selected observation.
3. Review the exact I/Q waveform and spectrogram. Choose **Usable**, **Poor**, or **Uncertain**, provide a reason or notes, and save. The dashboard records the UTC save time.
4. Download **Export reviewed windows in this run** and supply the CSV to `psws-build --reviews`. To combine independent exports, pass `--reviews` once per file. When reviewing a previously labeled bundle, its imported evidence is visible. Include its existing review inputs alongside new CSVs when reproducing the reviewed dataset.

The dashboard loads the verified I/Q array from `windows.npz` and checks the selected waveform's SHA-256 before plotting. A model window starts at its recorded sample index and can begin off the UTC minute. Rejected or unreadable candidates appear in acquisition QC. Each saved dashboard decision is bound to the exact window, archive and reviewer. The download includes only current dashboard decisions matching windows in the selected run. The three observation CSVs use their existing storage and export flow.

## Validation

```bash
uv run pytest -q
uv run pytest -q tests/test_psws_window_roundtrip.py
```

The cross-repository test uses a sibling ML checkout with a working `.venv/bin/python`, the pinned raw `185810` ZIP, and the original `w7lux-185810-verified/windows.npz`. Set `PSWS_TEST_ML_REPO`, `PSWS_TEST_ML_PYTHON`, `PSWS_TEST_ARCHIVE` or `PSWS_TEST_PROCESSED` (a run directory) to override those paths. The test skips if its default local inputs are absent and performs no downloads.

The local round trip used the raw ZIP and verified dataset for W7LUX on October 1, 2026. The rebuilt seed matched all 1,435 original waveform IDs and arrays. The test verified every waveform checksum and imported six test-only decisions on four windows. Two windows received binary targets. The uncertain window, disputed window, and 1,431 unreviewed windows remained at `-1`. The four rejected gap windows stayed in QC, all three observation CSVs remained byte-identical, and the I/Q and model feature arrays were unchanged. No human window reviews were available.

The locked dependency install could not resolve PyPI in the local sandbox. The 58 available tests, including the cross-repository test, passed using the ML environment and locally installed Beautiful Soup. The full suite could not collect the Plotly tests. Both Streamlit tests were excluded from the local run because Streamlit was unavailable.
