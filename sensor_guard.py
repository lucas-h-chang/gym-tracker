"""Python mirror of api/_sensor.js for the manual scraper escape hatch.

Shared fixtures enforce parity. Three consecutive interior quarter-hour readings
below 20% confirm the run invalid; >=150% is invalid immediately. Raw counts stay.
"""
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from academic_calendar import get_open_hours

PT = ZoneInfo('America/Los_Angeles')
FLOOR_COUNT = 150 * .20
HIGH_COUNT = 150 * 1.50
STALL_RUN = 3


def _low(count):
    return isinstance(count, (int, float)) and not isinstance(count, bool) and math.isfinite(count) and 0 <= count < FLOOR_COUNT


def _interior(t):
    start, end = get_open_hours(t.strftime('%A'), t.date())
    minutes = t.hour * 60 + t.minute
    return end > start and start * 60 + 15 <= minutes <= end * 60 - 15


def _slot(t):
    return t.hour * 4 + t.minute // 15


def evaluate_sensor_reading(rows, count, now):
    now = now.astimezone(PT)
    if isinstance(count, (int, float)) and not isinstance(count, bool) and math.isfinite(count) and count >= HIGH_COUNT:
        return {'stalled': True, 'timestamps': []}
    if not _low(count) or not _interior(now):
        return {'stalled': False}
    prior = []
    for row in rows or []:
        try:
            t = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00')).astimezone(PT)
        except (ValueError, TypeError, KeyError):
            continue
        if t < now and t.date() == now.date() and _slot(t) < _slot(now):
            prior.append((t, row))
    prior.sort(key=lambda p: p[0], reverse=True)
    timestamps = []
    for offset in range(1, STALL_RUN):
        entries = [(t, row) for t, row in prior if _slot(t) == _slot(now) - offset]
        if not entries or not _interior(entries[0][0]) or not _low(entries[0][1].get('people_count')):
            return {'stalled': False}
        timestamps.extend(row['timestamp'] for t, row in entries if _low(row.get('people_count')))
    return {'stalled': True, 'since': timestamps[-1], 'timestamps': list(dict.fromkeys(timestamps))}


def is_sensor_stalled(sb, count, now):
    if not _low(count) or not _interior(now.astimezone(PT)):
        return evaluate_sensor_reading([], count, now)
    try:
        rows = (sb.table('capacity_log').select('timestamp,people_count')
                .gte('timestamp', (now - timedelta(minutes=45)).isoformat())
                .lte('timestamp', now.isoformat()).order('timestamp', desc=True)
                .limit(12).execute().data)
        return evaluate_sensor_reading(rows, count, now)
    except Exception as exc:
        print(f'WARNING: sensor lookback failed: {exc}')
        return {'stalled': False}
