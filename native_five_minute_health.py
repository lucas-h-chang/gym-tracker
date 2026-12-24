"""Read-only prospective five-minute carry comparison; never publish or fit."""
import argparse
from collections import defaultdict
from datetime import datetime, time, timedelta
from statistics import mean

from dateutil.parser import isoparse
from forecast_health import load_env, recent_open_dates
from five_minute_health import PT, normalize, flag_outages
from supabase_io import client, execute_read

TABLE = 'native_five_minute_forecasts'
POLICY = 'native-elapsed-5m-v1'
ARMS = ('production', 'native_15m', 'native_10m', 'native_5m')


def pair(issues, actuals):
    """Identical issue/target pairs; no target available before the archive write."""
    points = []
    for row in issues:
        payload = row['payload']
        if payload.get('policy', {}).get('id') != POLICY:
            continue
        issue, computed, archived = [isoparse(row[k]).astimezone(PT)
                                    for k in ('issue_at', 'computed_at', 'inserted_at')]
        if not issue <= computed <= archived:
            continue
        forecasts = payload.get('forecasts', {})
        shared = set.intersection(*(set(forecasts.get(arm, {})) for arm in ARMS))
        for key in shared:
            target_minute = int(key)
            target = datetime.combine(issue.date(), time.min, PT) + timedelta(minutes=target_minute)
            if not payload.get('target_horizon_supported', {}).get(key, False):
                continue
            actual = actuals.get(target)
            if target <= archived or not actual or not actual['valid']:
                continue
            predictions = {arm: forecasts[arm][key] for arm in ARMS}
            if not all(isinstance(v, (int, float)) and 0 <= v <= 150 for v in predictions.values()):
                continue
            points.append({'date': issue.date(), 'lead': (target - issue).total_seconds() / 60,
                           'actual': actual['actual'], **predictions})
    return points


def _render_cohort(issues, raw_actuals):
    points = pair(issues, flag_outages(normalize(raw_actuals)))
    lines = [f'NATIVE FIVE-MINUTE SHADOW — {POLICY}',
             f"Model cohort: {issues[0]['payload'].get('model_hash', 'unversioned') if issues else 'none'}",
             f'Archived issues: {len(issues)}; paired issue/targets: {len(points)}',
             'New fitted elapsed-time model; native_5m/10m/15m share coefficients and issue/target pairs. No automatic promotion.',
             'Targets are genuine 5-minute grid points; actuals are on-time observed pilot counts (<=90s delay). Unsupported trained horizons are excluded.',
             'Sensor-screened actuals are a heuristic, not verified ground truth. Repeated forecasts are not independent.']
    for label, low, high in [('next15', 0, 15), ('15–30m', 15, 30), ('30–60m', 30, 60), ('beyond60', 60, 1440)]:
        subset = [p for p in points if low < p['lead'] <= high]
        if not subset:
            continue
        lines.append(f'\n{label}: {len(subset)} matched points / {len({p["date"] for p in subset})} days')
        for arm in ARMS:
            errors = [p[arm] - p['actual'] for p in subset]
            days = defaultdict(list)
            for p in subset:
                days[p['date']].append(abs(p['native_10m'] - p['actual']) - abs(p[arm] - p['actual']))
            gain = mean(mean(v) for v in days.values())
            lines.append(f'{arm:12}: MAE {mean(abs(e) for e in errors):.2f}pp; bias {mean(errors):+.2f}pp; '
                         f'>=20pp {100 * mean(abs(e) >= 20 for e in errors):.1f}%; '
                         f'equal-day gain vs native_10m {gain:+.2f}pp')
    active = {arm: sum(r['payload'].get('features', {}).get(arm) is not None for r in issues)
              for arm in ('native_5m', 'native_10m', 'native_15m')}
    lines.append(f'Native-active issues: {active}; other issues use the baseline.')
    lines.append('Historical training alone does not establish five-minute accuracy. Evaluate future archived outcomes.')
    versions = {r['payload'].get('policy_hash') for r in issues}
    lines.append(f'Policy versions: {len(versions)}. No automatic tuning, significance claim, or promotion.')
    healthy = bool(points) and len(versions) == 1
    lines.append('Pairing: ' + ('AVAILABLE' if healthy else 'WATCH — no pairs or mixed policies'))
    return '\n'.join(lines), healthy



def render(issues, raw_actuals):
    """Never pool predictions from different fitted models as one experiment."""
    cohorts = defaultdict(list)
    for row in issues:
        cohorts[(row['payload'].get('model_hash'), row['payload'].get('policy_hash'))].append(row)
    if len(cohorts) <= 1:
        return _render_cohort(issues, raw_actuals)
    reports, health = ['Multiple model cohorts; each scored separately. Different date coverage is not a matched model comparison.'], []
    for cohort in cohorts.values():
        report, healthy = _render_cohort(cohort, raw_actuals)
        reports.append(report)
        health.append(healthy)
    return '\n\n'.join(reports), all(health)


def read_rows(sb, table, columns, lower, upper, key):
    rows, offset = [], 0
    while True:
        page = execute_read(lambda: sb.table(table).select(columns).gte(key, lower).lt(key, upper)
                            .order(key).range(offset, offset + 49)).data
        if not page:
            return rows
        rows.extend(page)
        offset += len(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days', type=int, default=14)
    args = parser.parse_args()
    if args.days < 1:
        parser.error('--days must be positive')
    load_env()
    sb = client()
    dates = recent_open_dates(args.days, datetime.now(PT).date() - timedelta(days=1))
    lower = datetime.combine(dates[0], time.min, PT).isoformat()
    upper = datetime.combine(dates[-1] + timedelta(days=1), time.min, PT).isoformat()
    issues = read_rows(sb, TABLE, '*', lower, upper, 'issue_at')
    if not issues:
        raise SystemExit('WATCH: no archived native five-minute forecasts. Activation has not been verified.')
    actuals = read_rows(sb, 'capacity_samples_5m', 'tick_at,observed_at,people_count,experiment,production', lower, upper, 'tick_at')
    report, healthy = render(issues, actuals)
    print(report)
    print('Report window can include partial launch coverage. Do not treat it as 14 complete open days or a promotion gate.')
    if not healthy:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
