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


def reconstruct_older(raw, excluded_dates, training_since):
    """Existing rolling-origin baseline, genuine coarse inputs and labels.

    Curve origin precedes each target month; trailing residuals use earlier days.
    This can be slow over years and remains labelled reconstructed, not served.
    """
    import pandas as pd
    import curve_model as cm
    import carry_data as cd
    days = nm.normalize_history(raw)  # detects conflicts before any aggregation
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
    monthly = [d for d in cd.origins_through(max(dates)) if d >= first_origin]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-json', required=True)
    parser.add_argument('--history-csv')
    parser.add_argument('--training-since', help='inclusive native-fit date; older data remains baseline context only')
    parser.add_argument('--output', default='models/native_five_minute.json')
    parser.add_argument('--report', default='/tmp/rsf-native-five-minute-report.json')
    parser.add_argument('--training-before', required=True, help='exclusive PT date cutoff, YYYY-MM-DD')
    parser.add_argument('--holdout-days', type=int, default=28)
    args = parser.parse_args()
    if args.holdout_days < 7:
        parser.error('holdout-days must be at least 7')
    cutoff = datetime.fromisoformat(args.training_before).date()
    if cutoff > datetime.now(nm.PT).date():
        parser.error('training cutoff cannot be in the future')
    args.training_before = cutoff.isoformat()
    args.training_since = args.training_since or (cutoff - timedelta(days=365)).isoformat()
    if datetime.fromisoformat(args.training_since).date() >= cutoff:
        parser.error('training-since must precede training-before')
    source = json.loads(Path(args.source_json).read_text())
    raw, snapshots = nm.merge_complete_pilot_days(source['history'], source.get('pilot', [])), source['snapshots']
    if args.history_csv:
        raw += csv_rows(args.history_csv)
        snapshots += reconstruct_older(raw, {r['date'] for r in snapshots}, args.training_since)
    snapshots = [r for r in snapshots if args.training_since <= r['date'] < args.training_before]
    rows = nm.training_samples(snapshots, raw)
    days = sorted({r['date'] for r in rows})
    if len(days) < args.holdout_days + 30:
        raise SystemExit('Need at least 30 training days plus the requested held-out days')
    split = days[-args.holdout_days]
    train, test = [r for r in rows if r['date'] < split], [r for r in rows if r['date'] >= split]
    built = datetime.now(timezone.utc).isoformat()
    candidate = nm.fit(train, built, split)
    report = nm.evaluate(candidate, test)
    report.update({'policy_hash': nm.POLICY_HASH, 'split_date': split, 'train_days': len({r['date'] for r in train}),
                   'training_before': args.training_before, 'features': nm.POLICY['features'],
                   'evaluation_role': 'chronological development check, not an untouched prospective holdout',
                   'temporal_audit': all(datetime.fromisoformat(r['last_input_at']) < datetime.fromisoformat(r['issue_at']) < datetime.fromisoformat(r['target_at']) and datetime.fromisoformat(r['baseline_available_at']) <= datetime.fromisoformat(r['issue_at']) for r in rows)})
    # Compare at several real lead ranges. Never synthesize missing five-minute labels.
    report['horizons'] = {}
    for name, low, high in [('next15', 0, 15), ('15to60', 15, 60), ('beyond60', 60, 960)]:
        subset = [r for r in test if low < r['h'] <= high]
        if subset:
            report['horizons'][name] = nm.evaluate(candidate, subset)
    model = nm.fit(rows, built, args.training_before)
    source_intervals = []
    for day, points in nm.normalize_history(raw).items():
        if not args.training_since <= day.isoformat() < args.training_before:
            continue
        source_intervals += [(b['time'] - a['time']).total_seconds() / 60 for a, b in zip(points, points[1:])]
    model['training_since'] = args.training_since
    model['training_provenance'] = {
        'rows_without_usable_count': sum(r.get('people_count') is None for r in raw),
        'source_sha256': hashlib.sha256(Path(args.source_json).read_bytes()).hexdigest(),
        'implementation_sha256': hashlib.sha256(b''.join(Path(name).read_bytes() for name in ['native_five_minute.py', 'build_native_five_minute.py', 'api/_native_5m.js'])).hexdigest(),
        'history_csv_sha256': hashlib.sha256(Path(args.history_csv).read_bytes()).hexdigest() if args.history_csv else None,
        'label_source': 'genuine observations at original timestamps; no actual interpolation',
        'baseline_source': 'captured live snapshots; optional rolling-origin reconstruction for older CSV days',
        'arrival_limitation': 'raw historical arrival times unavailable; 90-second input availability guard',
        'sensor_limitation': 'historical flags may reflect later repairs; not sensor ground truth',
        'intervals_near_5m': sum(4 <= v <= 6 for v in source_intervals),
        'intervals_near_10m': sum(9 <= v <= 11 for v in source_intervals),
        'intervals_near_15m': sum(14 <= v <= 16 for v in source_intervals),
        'five_minute_accuracy_verified': False,
    }
    model['offline_evaluation'] = report
    # Endpoint remains opt-in even when the artifact exists. No serving model is overwritten.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(model, indent=2, allow_nan=False) + '\n')
    Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))
    print('Wrote experimental artifact:', args.output)
    print('Prospective 5m/10m/15m comparison remains required. No automatic promotion.')


if __name__ == '__main__':
    main()
