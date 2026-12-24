"""Training-local historical quality screening. Never rewrites source or DB flags.

Low runs are suspected readings, not proven outages. Quiet holidays may be real;
flags-only sensitivity is mandatory. Flatlines/jumps are audit-only evidence.
"""
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date

from academic_calendar import get_open_hours

TRAINING_POLICY = {
    'id': 'native-history-recency-sensor-v2',
    'halflife_days': 365.,
    'low_percent': 20., 'low_elapsed_minutes': 30.,
    'historical_max_gap_minutes': 16.5, 'pilot_max_gap_minutes': 7.5,
    'interior_margin_minutes': 15., 'high_percent': 150.,
    'flatline_audit_minutes': 120., 'jump_audit_pp': 50.,
    'flags_only_sensitivity': True,
    'mutate_source': False,
}
TRAINING_HASH = hashlib.sha256(json.dumps(TRAINING_POLICY, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def screen_day(rows, day):
    """Pass only the issue's known prefix for input screening; full days for labels.

    All invalid points remain barriers. Low runs require uninterrupted elapsed
    support; neither three dense observations nor long missing gaps confirm one.
    """
    out, run = [dict(r) for r in rows], []
    lo, hi = get_open_hours(day.strftime('%A'), day)
    for row in out:
        if row['actual'] >= TRAINING_POLICY['high_percent']:
            row['valid'] = False
        low = (row['valid'] and row['actual'] < TRAINING_POLICY['low_percent']
               and lo * 60 + 15 <= row['minute'] <= hi * 60 - 15)
        if not low:
            run = []
            continue
        gap = TRAINING_POLICY['pilot_max_gap_minutes'] if row.get('pilot') else TRAINING_POLICY['historical_max_gap_minutes']
        if run and row['minute'] - run[-1]['minute'] > gap:
            run = []
        run.append(row)
        if row['minute'] - run[0]['minute'] >= TRAINING_POLICY['low_elapsed_minutes']:
            for item in run:
                item['valid'] = False
                item['suspected_low_run'] = True
    return out


def recency_weight(day, reference, halflife=365.):
    age = (date.fromisoformat(reference) - date.fromisoformat(day)).days
    if age < 0 or halflife <= 0:
        raise ValueError('recency requires a past date and positive halflife')
    return 2. ** (-age / halflife)


def audit(days):
    years = defaultdict(Counter)
    dates = []
    for day, points in sorted(days.items()):
        screened = screen_day(points, day)
        year = years[str(day.year)]
        year['normalized_rows'] += len(points)
        year['stored_flag_or_high_excluded'] += sum(not r['valid'] for r in points)
        added = sum(r['valid'] and not s['valid'] for r, s in zip(points, screened))
        year['additional_suspected_low_rows'] += added
        if added:
            dates.append({'date': day.isoformat(), 'additional_low_rows': added})
        flat = []
        for point in points:
            if not point['valid']:
                flat = []
                continue
            if flat and (point['actual'] != flat[-1]['actual'] or point['minute'] - flat[-1]['minute'] > 16.5):
                flat = []
            flat.append(point)
            if len(flat) >= 2 and point['minute'] - flat[0]['minute'] >= 120:
                year['flatline_audit_days'] += 1
                break
        year['jump_audit_pairs'] += sum(a['valid'] and b['valid'] and 0 < b['minute'] - a['minute'] <= 16.5
                                        and abs(b['actual'] - a['actual']) >= 50
                                        for a, b in zip(points, points[1:]))
    return {'policy': TRAINING_POLICY, 'training_policy_hash': TRAINING_HASH,
            'years': {year: dict(values) for year, values in years.items()},
            'suspected_dates': dates,
            'warning': 'Low-run quarantine is heuristic. Flatlines/jumps are audit only; sensor truth remains unverified.'}
