#!/usr/bin/env python3
"""Apply the explicitly inspected, 39-observation retrospective usability review."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review.storage import LABEL_SCHEMA, export_tables, feature_hash, load_labels
from review.usability import apply_review

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = {
    185810, 185812, 185869, 185870, 185871, 185872, 185873, 185874, 185875,
    185876, 185877, 185878, 185880, 185935, 185936, 185937, 185938, 185939,
    185940, 185941, 185942, 185943, 185944, 185945, 185947, 185950, 186003,
    186006, 186007, 186008, 186009, 186010, 186011, 186012, 186013, 186014,
    186015, 186016, 186018,
}
KD1LE = {185871, 185873, 185874, 185940, 185941, 185942, 186008, 186009, 186010}
PA0RWT = {185880, 185947, 186018}
WA9TKK = {185812, 185945, 186016}
NEW_USABLE = {
    **{i: 'Periodic bursts are visible, but a distinguishable carrier trace remains through most of the observation. Overall usable under the new criterion; occasional interference is retained as a condition, not an automatic failure.' for i in WA9TKK},
    185878: 'A clear carrier is visible across the day despite spreading and level changes. Near-complete readable samples and no sustained raw flatline. Overall usable; propagation variation is not treated as an error.',
    185938: 'The carrier remains distinguishable for most of the day despite recurring broadband bursts and fading. Short boundary gaps do not prevent overall research use.',
    185943: 'A distinguishable, varying carrier is present throughout most of the day. Raw format is verified as complex Digital RF, not Legacy CSV. Small gaps and propagation changes do not justify rejecting the observation.',
    186012: 'A distinguishable carrier is present for most of the recording despite fading and recurring disturbances. Near-complete readable samples; no sustained raw flatline. Overall usable with conditions noted.',
    186014: 'Carrier remains visible over most of the day, with real frequency variation and fading. No evidence in the reviewed overview/features of a whole-observation usability failure.',
    186003: 'Carrier is clear in the available data. Approximately 95.3% of the UTC day is present, with a roughly 67-minute internal gap. Overall usable for analyses accepting that gap, not for analyses requiring continuity through it; the gap remains explicitly flagged.',
}


def decisions_for(labels):
    if set(labels) != REVIEWED:
        raise ValueError('The label set changed. Do not apply this fixed review to additional observations.')
    decisions = []
    for identifier, row in sorted(labels.items()):
        feature_path = ROOT / f'data/features/{row["feature_version"]}/2026-10/observations/{identifier}.json'
        record = json.loads(feature_path.read_text())
        if feature_hash(record) != row['feature_sha256']:
            raise ValueError(f'Stale feature binding for #{identifier}; requires a new review')
        conditions = json.loads(row.get('error_types', '[]'))
        if identifier in KD1LE:
            label = 'needs-review'
            reason = ('The nearly constant daily amplitude envelope is real, but there is no sustained raw-sample flatline. '
                      'Flat amplitude alone is not a valid rejection criterion. The visible band needs confirmation as the desired '
                      'transmitter with a suitable frequency reference before assigning a research-usability training label.')
            conditions = ['Nearly constant amplitude']
        elif identifier in PA0RWT:
            label = 'needs-review'
            reason = ('Multiple persistent narrow lines, broadband level changes and a faint moving component make desired-carrier '
                      'usability ambiguous. An overview does not establish that the entire recording is unusable. Retain for expert '
                      'review rather than train on a speculative negative label; raw features do not support a sustained flatline.')
            conditions = ['Interference', 'Weak / absent desired signal']
        elif identifier == 185950:
            label = 'needs-review'
            reason = ('About 34% of the UTC day is absent at the end, but a visible carrier exists in the available portion. '
                      'Suitability depends on the required time interval. A shortened recording is not automatically unusable '
                      'under the new criterion; duration requirements need an explicit decision.')
            conditions = ['Missing data']
        elif identifier == 186006:
            label = 'needs-review'
            reason = ('This catalog observation starts at 14:12 UTC and contains a visible carrier afterward. The full-day feature '
                      'reports about 59% absent, largely before the declared start. Do not interpret that alone as corruption or '
                      'unusable recorded samples. Required observation duration needs an explicit decision.')
            conditions = ['Missing data']
        elif identifier in NEW_USABLE:
            label, reason = 'usable', NEW_USABLE[identifier]
            if identifier in WA9TKK or identifier in {185938, 186012}:
                conditions = ['Interference']
            elif identifier == 186003:
                conditions = ['Missing data']
        elif row['label'] == 'no-issues':
            label = 'usable'
            reason = ('Retained the existing positive human review after checking the full-day plot and raw-derived feature '
                      'summary. No additional blocking defect was established. Small gaps, fading, and normal frequency '
                      'variation remain conditions rather than automatic whole-observation failures.')
            if identifier == 185876:
                conditions = ['Missing data']
                reason += ' The approximately 69-minute missing beginning remains flagged; usable for analyses accepting that omission.'
        else:
            raise ValueError(f'No explicit reviewed decision for #{identifier}')
        source = 'human-retained' if row['label'] == 'no-issues' else 'assistant-review'
        features = record['features']
        evidence = {key: features.get(key) for key in [
            'missing_fraction_worst', 'longest_gap_seconds_worst', 'unreadable_samples_worst',
            'nonfinite_sample_fraction_worst', 'longest_zero_run_seconds_worst',
            'longest_repeated_run_seconds_worst', 'signal_presence_fraction_valid_min_channel']}
        evidence.update(station=record['observation']['station'], start=record['observation']['start'],
                        frequency=record['observation']['frequency'], analysis_status=record['status'],
                        review_method='Full-day minute-peak plot and spectrogram plus saved raw-derived features; not a fresh reread of every raw sample.')
        decisions.append({'observation_id': identifier, 'expected_label_sha256': feature_hash(row),
                          'label': label, 'reason': reason, 'conditions': conditions,
                          'label_source': source, 'evidence': evidence})
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    labels = load_labels(ROOT)
    if labels and all(row.get('label_schema') == LABEL_SCHEMA for row in labels.values()):
        print('Labels already use the research-usability schema; no changes made.')
        return
    decisions = decisions_for(labels)
    print('Reviewed decisions:', dict(Counter(row['label'] for row in decisions)))
    if args.apply:
        report = apply_review(ROOT, decisions)
        print('Audit report:', report)
        print('Exported feature/training rows:', export_tables(ROOT))
    else:
        print('Dry run only. Use --apply to create a backup, apply these reviewed decisions, and rebuild exports.')


if __name__ == '__main__':
    main()
