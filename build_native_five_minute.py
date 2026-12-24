"""Train ONLY an experimental native model; no Supabase writes or serving artifacts.

Input --source-json is a read-only export {snapshots, history}. Optional
--history-csv preserves original timestamps and reconstructs rolling-origin
baselines for older dates without live snapshots. Never fabricate dense actuals.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import native_five_minute as nm


def csv_rows(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if not {'timestamp', 'people_count'} <= set(reader.fieldnames or []):
            raise ValueError('CSV requires timestamp and people_count columns')
        rows = []
        for row in reader:
            flag = row.get('sensor_ok', 'true').strip().lower()
            if flag not in ('', 'true', 'false', '1', '0'):
                raise ValueError('sensor_ok must be true/false or 1/0')
            rows.append({'timestamp': row['timestamp'], 'people_count': float(row['people_count']) if row['people_count'].strip() else None,
                         'sensor_ok': flag not in ('false', '0')})
    return rows


def reconstruct_older(raw, excluded_dates, training_since, *, historical_screen=False):
    """Existing rolling-origin baseline, genuine coarse inputs and labels.

    Curve origin precedes each target month; trailing residuals use earlier days.
    This can be slow over years and remains labelled reconstructed, not served.
    """
    import pandas as pd
    import curve_model as cm
    import carry_data as cd
    days = nm.normalize_history(raw)  # detects conflicts before any aggregation
    if historical_screen:
        from native_history import screen_day
        days = {day: screen_day(points, day) for day, points in days.items()}
    clean = [{'timestamp': row['time'].isoformat(), 'people_count': row['actual'] * 1.5}
             for points in days.values() for row in points if row['valid']]
    frame = pd.DataFrame(clean)
    frame['timestamp'] = pd.to_datetime(frame['timestamp'], utc=True, format='ISO8601').dt.tz_convert(nm.PT).dt.tz_localize(None)
    slots = cm.prepare_slots(frame)
    dates, actual = cd.build_day_matrix(slots)
    # Prior 28 days need honest raw-curve residuals for the first native day.
    from datetime import date
    first_origin = date.fromisoformat(training_since) - timedelta(days=28)
    first_origin = first_origin.replace(day=1)
    monthly = [d.date() for d in pd.date_range(first_origin, max(dates).replace(day=1), freq='MS')]
    curve, origins = cd.build_base_matrix(slots, dates, origins=monthly)
    baseline = cd.apply_28day_correction(dates, actual, curve)
    out = []
    for i, day in enumerate(dates):
        if day.isoformat() < training_since or day.isoformat() in excluded_dates or day not in origins:
            continue
        lo, hi = nm.get_open_hours(day.strftime('%A'), day)
        base = {str(s): float(v) for s, v in enumerate(baseline[i]) if nm.math.isfinite(v)}
        if not base:
            continue
        for hour in range(lo + 2, hi):
            issued = datetime.combine(day, datetime.min.time(), nm.PT) + timedelta(hours=hour)
            out.append({'date': day.isoformat(), 'computed_at': issued.isoformat(),
                        'inserted_at': issued.isoformat(), 'base': base,
                        'baseline_origin': str(origins[day]), 'source': 'reconstructed'})
    return out


def main():
    from collections import Counter
    from native_history import TRAINING_POLICY, TRAINING_HASH, audit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-json', required=True)
    parser.add_argument('--history-csv', action='append', default=[])
    parser.add_argument('--training-since', default='2020-01-01')
    parser.add_argument('--output', default='models/native_five_minute.json')
    parser.add_argument('--report', default='/tmp/rsf-native-history-report.json')
    parser.add_argument('--training-before', required=True)
    parser.add_argument('--holdout-days', type=int, default=28)
    args = parser.parse_args()
    cutoff = datetime.fromisoformat(args.training_before).date()
    if args.holdout_days < 7 or cutoff > datetime.now(nm.PT).date():
        parser.error('require >=7 evaluation days and cutoff <= today')
    args.training_before = cutoff.isoformat()
    if datetime.fromisoformat(args.training_since).date() >= cutoff:
        parser.error('training-since must precede training-before')
    source = json.loads(Path(args.source_json).read_text())
    raw = nm.merge_complete_pilot_days(source['history'], source.get('pilot', []))
    for path in args.history_csv:
        raw += csv_rows(path)
    days = nm.normalize_history(raw)
    quality = audit(days)
    print('Quality screening by year:', json.dumps(quality['years']), flush=True)
    snapshots = source['snapshots']
    # Older actuals can be in either the source JSON or an optional CSV.
    missing_dates = {day.isoformat() for day in days if args.training_since <= day.isoformat() < args.training_before}
    missing_dates -= {r['date'] for r in snapshots}
    if missing_dates:
        snapshots += reconstruct_older(raw, {r['date'] for r in snapshots}, args.training_since, historical_screen=True)
    snapshots = [r for r in snapshots if args.training_since <= r['date'] < args.training_before]
    rows = nm.training_samples(snapshots, raw, historical_screen=True)
    dates = sorted({r['date'] for r in rows})
    if len(dates) < args.holdout_days + 30:
        raise SystemExit('insufficient distinct training/evaluation days')
    split = dates[-args.holdout_days]
    train, test = [r for r in rows if r['date'] < split], [r for r in rows if r['date'] >= split]
    recent_start = (datetime.fromisoformat(split).date() - timedelta(days=365)).isoformat()
    recent_train = [r for r in train if r['date'] >= recent_start]
    built = datetime.now(timezone.utc).isoformat()
    half = TRAINING_POLICY['halflife_days']
    candidate = nm.fit(train, built, split, halflife=half)
    recent = nm.fit(recent_train, built, split, halflife=half)
    report = {
        'policy_hash': nm.POLICY_HASH, 'training_policy': TRAINING_POLICY,
        'training_policy_hash': TRAINING_HASH, 'split_date': split,
        'multi_year': nm.evaluate(candidate, test), 'recent_year': nm.evaluate(recent, test),
        'multi_year_training_days': len({r['date'] for r in train}),
        'recent_training_days': len({r['date'] for r in recent_train}),
        'evaluation_role': 'chronological development comparison, not a pristine prospective holdout',
        'sensor_quality': quality,
        'temporal_audit': all(datetime.fromisoformat(r['last_input_at']) < datetime.fromisoformat(r['issue_at'])
                              < datetime.fromisoformat(r['target_at'])
                              and datetime.fromisoformat(r['baseline_available_at']) <= datetime.fromisoformat(r['issue_at'])
                              for r in rows),
    }
    report['horizons'] = {}
    for label, low, high in [('next15', 0, 15), ('15to60', 15, 60), ('beyond60', 60, 960)]:
        subset = [r for r in test if low < r['h'] <= high]
        if subset:
            report['horizons'][label] = {'multi_year': nm.evaluate(candidate, subset), 'recent_year': nm.evaluate(recent, subset)}
    # Same captured baseline issues, but retain non-stored-flagged low actuals.
    # This tests sensitivity to treating genuinely quiet stretches as bad sensors.
    validation_snapshots = [r for r in snapshots if r['date'] >= split]
    flags_only = nm.training_samples(validation_snapshots, raw, historical_screen=False)
    report['flags_only_sensitivity'] = {
        'multi_year': nm.evaluate(candidate, flags_only), 'recent_year': nm.evaluate(recent, flags_only),
        'warning': 'Different label/input screening universe. Do not subtract these scores from primary scores as improvement.',
    }
    report['screening_coverage'] = {'primary_validation_points': len(test), 'flags_only_validation_points': len(flags_only)}
    model = nm.fit(rows, built, args.training_before, halflife=half)
    model['training_since'] = args.training_since
    model['first_example_date'] = min(r['date'] for r in rows)
    model['training_policy'] = TRAINING_POLICY
    model['training_policy_hash'] = TRAINING_HASH
    model['training_days_by_year'] = dict(Counter(r['date'][:4] for r in {x['date']: x for x in rows}.values()))
    intervals = []
    for day, points in days.items():
        if args.training_since <= day.isoformat() < args.training_before:
            intervals += [(b['time'] - a['time']).total_seconds() / 60 for a, b in zip(points, points[1:])]
    files = ['native_five_minute.py', 'native_history.py', 'build_native_five_minute.py', 'api/_native_5m.js']
    model['training_provenance'] = {
        'source_sha256': hashlib.sha256(Path(args.source_json).read_bytes()).hexdigest(),
        'history_csv_sha256': {str(Path(path).name): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in args.history_csv},
        'implementation_sha256': hashlib.sha256(b''.join(Path(name).read_bytes() for name in files)).hexdigest(),
        'rows_without_usable_count': sum(r.get('people_count') is None for r in raw),
        'label_source': 'genuine timestamped actuals only; no synthetic dense labels',
        'baseline_source': 'captured live baselines or past-only rolling-origin reconstructed baselines',
        'arrival_limitation': 'historical arrival unknown; 90-second observation guard',
        'sensor_limitation': 'suspected low runs are not confirmed outages; sensitivity included',
        'intervals_near_5m': sum(4 <= v <= 6 for v in intervals),
        'intervals_near_10m': sum(9 <= v <= 11 for v in intervals),
        'intervals_near_15m': sum(14 <= v <= 16 for v in intervals),
        'five_minute_accuracy_verified': False,
    }
    model['offline_evaluation'] = {**report, 'sensor_quality': {k:v for k,v in quality.items() if k != 'suspected_dates'}}
    model['quality_report_sha256'] = hashlib.sha256(json.dumps(quality, sort_keys=True).encode()).hexdigest()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(model, indent=2, allow_nan=False) + '\n')
    Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'sensor_quality'}, indent=2), flush=True)
    print('Wrote experimental artifact:', args.output, flush=True)
    print('No production promotion or raw-data changes.', flush=True)


if __name__ == '__main__':
    main()
