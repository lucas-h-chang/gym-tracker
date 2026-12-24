"""Offline flags-only training ablation. Never overwrites the selected artifact.

Compares with the primary's recorded development result ONLY after checking
that the live validation examples are identical under both screening policies.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import native_five_minute as nm
from build_native_five_minute import csv_rows, reconstruct_older
from native_history import TRAINING_POLICY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-json', required=True)
    parser.add_argument('--history-csv', action='append', default=[])
    parser.add_argument('--primary-model', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    primary = json.loads(Path(args.primary_model).read_text())
    source = json.loads(Path(args.source_json).read_text())
    raw = nm.merge_complete_pilot_days(source['history'], source.get('pilot', []))
    for path in args.history_csv:
        raw += csv_rows(path)
    live = source['snapshots']
    older = reconstruct_older(raw, {r['date'] for r in live}, primary['training_since'], historical_screen=False)
    snapshots = [r for r in live + older if primary['training_since'] <= r['date'] < primary['training_before']]
    split = primary['offline_evaluation']['split_date']
    samples = nm.training_samples(snapshots, raw, historical_screen=False)
    train, test = [r for r in samples if r['date'] < split], [r for r in samples if r['date'] >= split]
    model = nm.fit(train, datetime.now(timezone.utc).isoformat(), split, halflife=TRAINING_POLICY['halflife_days'])
    primary_test = nm.training_samples([r for r in live if split <= r['date'] < primary['training_before']], raw, historical_screen=True)
    signature = lambda rows: {(r['issue_at'], r['target_at']): (r['actual'], r['baseline'], r['x']) for r in rows}
    matched = signature(test) == signature(primary_test) and len(test) == primary['offline_evaluation']['multi_year']['points']
    report = {'same_validation_examples': matched, 'primary_recorded': primary['offline_evaluation']['multi_year'],
              'stored_flags_only_training': nm.evaluate(model, test),
              'training_days': len({r['date'] for r in train}),
              'warning': 'Historical low-run screening remains heuristic. This is a development ablation, not proof of sensor truth or a prospective gain.'}
    Path(args.report).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
