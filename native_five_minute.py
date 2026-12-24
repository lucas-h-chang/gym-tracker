"""Native elapsed-time residual model. Pure fitting/features, no production I/O.

Actual observations stay at original timestamps. Integrals use bounded causal
last-observation support, never invented training targets or 15-minute groups.
"""
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from academic_calendar import get_open_hours

PT = ZoneInfo('America/Los_Angeles')
POLICY = json.loads(Path(__file__).with_name('native_five_minute_policy.json').read_text())
POLICY_HASH = hashlib.sha256(json.dumps(POLICY, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def minute(t):
    t = t.astimezone(PT)
    return t.hour * 60 + t.minute + t.second / 60 + (t.microsecond // 1000) / 60_000


def baseline_at(base, at):
    slot = at / 15
    lo, hi = math.floor(slot), math.ceil(slot)
    a, b = base.get(str(lo), base.get(lo)), base.get(str(hi), base.get(hi))
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (a, b)):
        return None
    return a + (b - a) * (slot - lo)


def features(rows, base, issue_minute, open_minute, max_age=20):
    """Rows: original wall-clock minutes, actual %, valid bool; no row-count weight."""
    rows = sorted((r for r in rows if open_minute <= r['minute'] <= issue_minute), key=lambda r: r['minute'])
    if not rows or not rows[-1].get('valid', True):
        return None
    if len({r['minute'] for r in rows}) != len(rows):
        raise ValueError('duplicate input timestamp')
    obs = []
    intervals = []
    for i, row in enumerate(rows):
        b = baseline_at(base, row['minute'])
        if not row.get('valid', True) or b is None:
            continue
        gap = row['actual'] - b
        if not math.isfinite(gap):
            continue
        stop = min(issue_minute, row['minute'] + POLICY['max_hold_minutes'],
                   rows[i + 1]['minute'] if i + 1 < len(rows) else issue_minute)
        obs.append((row['minute'], gap))
        if stop > row['minute']:
            intervals.append((row['minute'], stop, gap))
    if not obs:
        return None
    age = issue_minute - obs[-1][0]
    if age > max_age or obs[-1][0] - obs[0][0] < POLICY['min_span_minutes']:
        return None

    def integral(window):
        values = [(max(0, end - max(start, issue_minute - window)), gap) for start, end, gap in intervals]
        covered = sum(w for w, _ in values)
        return (sum(w * g for w, g in values) / covered if covered else obs[-1][1], covered)

    day, coverage = integral(1440)
    if coverage < POLICY['min_covered_minutes']:
        return None
    recent, coverage60 = integral(POLICY['recent_minutes'])
    fast, _ = integral(POLICY['fast_minutes'])
    trend_points = [(start, gap, max(0, end - max(start, issue_minute - POLICY['trend_minutes'])))
                    for start, end, gap in intervals if start >= issue_minute - POLICY['trend_minutes']]
    trend_points = [(t, g, w) for t, g, w in trend_points if w > 0]
    trend, available = 0., 0.
    if len(trend_points) >= 2 and trend_points[-1][0] - trend_points[0][0] >= POLICY['trend_min_span_minutes']:
        weight = sum(w for _, _, w in trend_points)
        tmean = sum(t * w for t, _, w in trend_points) / weight
        gmean = sum(g * w for _, g, w in trend_points) / weight
        var = sum(w * (t - tmean) ** 2 for t, _, w in trend_points)
        if var > 0:
            trend = 60 * sum(w * (t - tmean) * (g - gmean) for t, g, w in trend_points) / var
            trend = max(-POLICY['trend_limit_pp_per_hour'], min(POLICY['trend_limit_pp_per_hour'], trend))
            available = 1.
    last = obs[-1][1] / 20
    return [1., day / 20, recent / 20, fast / 20, last, trend / 40, available,
            age / 15, coverage60 / 60, coverage / 480,
            (issue_minute - open_minute) / 480, last * age / 15]


def normalize_history(raw):
    """No rounding/resampling of actuals; preserve flagged points as barriers."""
    days = defaultdict(dict)
    for row in raw:
        t = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
        if t.tzinfo is None:
            raise ValueError('history timestamps require timezone offsets')
        t = t.astimezone(PT)
        count = row.get('people_count')
        if isinstance(count, bool) or not isinstance(count, (int, float)) or not math.isfinite(count) or count < 0:
            continue
        lo, hi = get_open_hours(t.strftime('%A'), t.date())
        if not lo * 60 <= minute(t) < hi * 60:
            continue
        point = {'time': t, 'minute': minute(t), 'actual': count / 1.5,
                 'valid': row.get('sensor_ok') is not False and count < 225,
                 'pilot': row.get('_pilot', False),
                 'arrival': datetime.fromisoformat(row['inserted_at'].replace('Z', '+00:00')) if row.get('inserted_at') else None}
        if t in days[t.date()] and days[t.date()][t]['actual'] != point['actual']:
            raise ValueError('conflicting counts at the same original timestamp')
        if t in days[t.date()]:
            point['valid'] &= days[t.date()][t]['valid']
        days[t.date()][t] = point
    return {day: sorted(points.values(), key=lambda r: r['time']) for day, points in days.items()}


def merge_complete_pilot_days(history, pilot):
    """Prefer >=95%-covered real pilot days; never mix duplicate sensor polls."""
    from five_minute_health import normalize
    normalized = normalize(pilot)
    grouped = defaultdict(list)
    for row in normalized.values():
        grouped[row['tick'].date()].append(row)
    admitted, dates = [], set()
    for day, rows in grouped.items():
        lo, hi = get_open_hours(day.strftime('%A'), day)
        if hi <= lo or len(rows) / ((hi - lo) * 12) < .95:
            continue
        dates.add(day)
        for row in rows:
            if not row.get('inserted_at'):
                raise ValueError('pilot training requires archived arrival timestamps')
            admitted.append({'timestamp': row['observed_at'], 'inserted_at': row['inserted_at'],
                             'people_count': row['people_count'], 'sensor_ok': True, '_pilot': True})
    return [r for r in history if datetime.fromisoformat(r['timestamp'].replace('Z', '+00:00')).astimezone(PT).date() not in dates] + admitted


def screen_pilot(rows, day):
    """Causal when passed an issue prefix; full-day screening is for labels only."""
    out, run = [dict(r) for r in rows], []
    lo, hi = get_open_hours(day.strftime('%A'), day)
    for row in out:
        if not row.get('pilot'):
            continue
        low = row['actual'] < 20 and lo * 60 + 15 <= row['minute'] <= hi * 60 - 15
        if not low:
            run = []
            continue
        if run and row['minute'] - run[-1]['minute'] > 7.5:
            run = []
        run.append(row)
        if row['minute'] - run[0]['minute'] >= 30:
            for r in run:
                r['valid'] = False
    return out


def training_samples(snapshots, raw, *, historical_screen=False):
    """Reconstructed inputs, captured baseline; labels are ONLY real future readings.

    Historical capacity_log has no arrival audit. A 90s input guard is conservative,
    not proof of arrival. These rows are for fitting/offline replay, never served
    accuracy. Original source sensor flags can contain later historical repairs.
    """
    days = normalize_history(raw)
    if historical_screen:
        from native_history import screen_day
        screening = screen_day
    else:
        screening = screen_pilot
    issues = {}
    for snapshot in sorted(snapshots, key=lambda s: datetime.fromisoformat(s['inserted_at'].replace('Z', '+00:00'))):
        available = datetime.fromisoformat(snapshot['inserted_at'].replace('Z', '+00:00')).astimezone(PT)
        computed = datetime.fromisoformat(snapshot['computed_at'].replace('Z', '+00:00')).astimezone(PT)
        if computed > available:
            continue
        # Give the captured production baseline two minutes to become available.
        issue = available + timedelta(minutes=2)
        if issue.date().isoformat() != snapshot['date'] or not snapshot.get('base'):
            continue
        issues.setdefault((issue.date(), issue.hour), (issue, snapshot))
    samples = []
    for (day, _), (issue, snapshot) in sorted(issues.items()):
        lo, hi = get_open_hours(issue.strftime('%A'), day)
        if not lo * 60 <= minute(issue) < hi * 60:
            continue
        points = days.get(day, [])
        cutoff = issue - timedelta(seconds=POLICY['historical_availability_guard_seconds'])
        observed = screening([r for r in points if r['time'] <= cutoff
                                 and (r['arrival'] is None or r['arrival'] <= issue)], day)
        x = features(observed, snapshot['base'], minute(issue), lo * 60)
        if x is None:
            continue
        published = dict(snapshot['base'])
        for point in snapshot.get('preds', []):
            slot = point['x'] * 4
            if float(slot).is_integer():
                published[str(int(slot))] = point['y']
        for target in screening(points, day):
            h = (target['time'] - issue).total_seconds() / 60
            if not target['valid'] or not 0 < h <= POLICY['horizon_edges_minutes'][-1]:
                continue
            b = baseline_at(snapshot['base'], target['minute'])
            if b is not None:
                samples.append({'date': str(day), 'issue_at': issue.isoformat(), 'target_at': target['time'].isoformat(),
                                'baseline_available_at': snapshot['inserted_at'], 'last_input_at': observed[-1]['time'].isoformat(),
                                'x': x, 'h': h, 'y': target['actual'] - b, 'baseline': b,
                                'actual': target['actual'], 'production': baseline_at(published, target['minute']) if 'preds' in snapshot and snapshot.get('source') != 'reconstructed' else None})
    return samples


def bucket(h):
    return next((edge for edge in POLICY['horizon_edges_minutes'] if h <= edge), POLICY['horizon_edges_minutes'][-1])


def day_weights(rows, reference=None, halflife=None):
    counts = defaultdict(int)
    for r in rows:
        counts[r['date']] += 1
    from native_history import recency_weight
    return np.array([(recency_weight(r['date'], reference, halflife) if halflife is not None else 1.)
                     / counts[r['date']] for r in rows])


def fit(rows, built_at, training_before, *, halflife=None):
    if not rows or any(r['date'] >= training_before for r in rows):
        raise ValueError('training must be nonempty and strictly before the cutoff')
    anchors = []
    for edge in POLICY['horizon_edges_minutes']:
        group = [r for r in rows if bucket(r['h']) == edge]
        n_days = len({r['date'] for r in group})
        if n_days < POLICY['min_anchor_days']:
            continue
        x, y, w = np.array([r['x'] for r in group]), np.array([r['y'] for r in group]), day_weights(group, training_before, halflife)
        if float(w.sum()) < POLICY['min_anchor_days']:
            continue
        penalty = np.eye(x.shape[1]) * POLICY['ridge_alpha']
        penalty[0, 0] = .001
        coef = np.linalg.solve(x.T @ (w[:, None] * x) + penalty, x.T @ (w * y))
        anchors.append({'h': float(np.average([r['h'] for r in group], weights=w)),
                        'coef': coef.tolist(), 'days': n_days, 'effective_days': float(w.sum()), 'rows': len(group)})
    if not anchors:
        raise ValueError('insufficient distinct training days')
    return {'version': 1, 'policy': POLICY, 'policy_hash': POLICY_HASH,
            'built_at': built_at, 'training_before': training_before, 'anchors': anchors,
            'training_days': len({r['date'] for r in rows}), 'training_rows': len(rows),
            'min_trained_horizon_minutes': min(r['h'] for r in rows),
            'max_trained_horizon_minutes': max(r['h'] for r in rows)}


def predict(table, x, horizon, baseline):
    anchors = table['anchors']
    coef = [np.interp(horizon, [a['h'] for a in anchors], [a['coef'][i] for a in anchors]) for i in range(len(x))]
    return float(np.clip(baseline + np.dot(coef, x), *POLICY['forecast_clamp']))


def evaluate(table, rows):
    if any(r['date'] < table['training_before'] for r in rows):
        raise ValueError('evaluation overlaps training')
    days = defaultdict(list)
    for row in rows:
        p = predict(table, row['x'], row['h'], row['baseline'])
        days[row['date']].append((abs(p - row['actual']), abs(row['baseline'] - row['actual']),
                                 p - row['actual'], (p - row['actual']) ** 2, abs(p - row['actual']) >= 20))
    if not days:
        raise ValueError('no held-out days')
    averages = np.array([np.mean(values, axis=0) for values in days.values()])
    production_days = defaultdict(list)
    for row in rows:
        if row.get('production') is not None:
            production_days[row['date']].append(abs(row['production'] - row['actual']))
    return {'production_mae': float(np.mean([np.mean(v) for v in production_days.values()])) if production_days else None,
            'production_note': 'captured published forecast interpolated at real target timestamps; older reconstructed dates lack this comparator',
            'days': len(days), 'points': len(rows), 'equal_day_mae': float(averages[:, 0].mean()),
            'equal_day_baseline_mae': float(averages[:, 1].mean()), 'bias': float(averages[:, 2].mean()),
            'rmse': float(np.sqrt(averages[:, 3].mean())), 'large_miss_rate': float(averages[:, 4].mean()),
            'days_won': int(sum(v[0] < v[1] for v in averages)),
            'warning': 'reconstructed coarse-history evaluation, not live 5m accuracy or a promotion gate'}
