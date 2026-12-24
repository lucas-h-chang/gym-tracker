from datetime import date

import pytest

import native_five_minute as nm
from native_history import screen_day, recency_weight, audit

DAY = date(2026, 12, 21)


def points(minutes, actual=10., pilot=False):
    return [{'minute': t, 'actual': actual, 'valid': True, 'pilot': pilot} for t in minutes]


def test_historical_10m_and_15m_runs_require_same_30minute_span():
    for minutes in [[720, 730, 740, 750], [720, 735, 750]]:
        source = points(minutes)
        assert not any(r['valid'] for r in screen_day(source, DAY))
        assert all(r['valid'] for r in source)  # analysis doesn't mutate raw records
    assert all(r['valid'] for r in screen_day(points([720, 725, 730], pilot=True), DAY))


def test_missing_intervals_boundary_values_and_margins_are_preserved():
    assert all(r['valid'] for r in screen_day(points([720, 730, 760]), DAY))
    assert all(r['valid'] for r in screen_day(points([720, 735, 750], 20), DAY))
    assert all(r['valid'] for r in screen_day(points([420, 430, 440, 450]), DAY))
    assert not screen_day(points([420], 150), DAY)[0]['valid']
    assert screen_day(points([420], 149.9), DAY)[0]['valid']


def test_flags_are_never_rehabilitated_and_future_lows_do_not_leak_into_inputs():
    source = points([720, 730, 740, 750])
    assert all(r['valid'] for r in screen_day(source[:3], DAY))
    assert not any(r['valid'] for r in screen_day(source, DAY))
    source[1]['valid'] = False
    result = screen_day(source, DAY)
    assert not result[1]['valid']
    assert result[0]['valid'] and result[2]['valid']


def test_flatlines_and_jumps_are_reported_without_automatic_quarantine():
    source = points(range(600, 731, 10), actual=60)
    report = audit({DAY: source})
    assert report['years']['2026']['flatline_audit_days'] == 1
    assert report['years']['2026']['additional_suspected_low_rows'] == 0
    assert all(r['valid'] for r in screen_day(source, DAY))


def test_recency_is_relative_to_training_cutoff_and_preserves_equal_day_weight():
    assert recency_weight('2025-12-24', '2026-12-24') == pytest.approx(.5)
    assert recency_weight('2024-12-24', '2026-12-24') == pytest.approx(.25)
    rows = [{'date': '2025-12-24'}] * 20 + [{'date': '2026-12-23'}] * 2
    weights = nm.day_weights(rows, '2026-12-24', 365)
    assert weights[:20].sum() == pytest.approx(.5)
    assert weights[20:].sum() == pytest.approx(2 ** (-1 / 365))
    with pytest.raises(ValueError):
        recency_weight('2027-01-01', '2026-12-24')


def test_health_keeps_different_fitted_models_in_separate_cohorts():
    from copy import deepcopy
    from native_five_minute_health import render
    issue = {'issue_at': '2026-12-28T12:02:00-08:00', 'computed_at': '2026-12-28T12:02:01-08:00',
             'inserted_at': '2026-12-28T12:02:02-08:00',
             'payload': {'policy': {'id': 'native-elapsed-5m-v1'}, 'policy_hash': 'same', 'model_hash': 'older',
                         'target_horizon_supported': {'725': True},
                         'forecasts': {arm: {'725': 60} for arm in ['production', 'native_5m', 'native_10m', 'native_15m']}}}
    newer = deepcopy(issue)
    newer['payload']['model_hash'] = 'newer'
    # Same-pair synthetic fixture verifies grouping only, not DB uniqueness.
    actual = [{'tick_at': '2026-12-28T12:05:00-08:00', 'observed_at': '2026-12-28T12:05:10-08:00',
               'people_count': 90, 'experiment': 'cadence-5m-v1', 'production': {'status': 'ok'}}]
    text, healthy = render([issue, newer], actual)
    assert healthy and 'scored separately' in text
    assert 'Model cohort: older' in text and 'Model cohort: newer' in text


def test_training_screen_applies_to_old_unflagged_data_without_future_input_masking():
    from datetime import datetime, timedelta
    start = datetime.fromisoformat('2026-12-21T07:00:00-08:00')
    raw = []
    for i in range(54):
        at = start + timedelta(minutes=i * 10)
        raw.append({'timestamp': at.isoformat(), 'people_count': 0 if 12 * 60 <= at.hour * 60 + at.minute <= 12 * 60 + 30 else 105,
                    'sensor_ok': True})
    snapshot = {'date': '2026-12-21', 'computed_at': '2026-12-21T11:00:00-08:00',
                'inserted_at': '2026-12-21T11:00:10-08:00', 'base': {str(s): 60 for s in range(28, 93)}}
    original = nm.training_samples([snapshot], raw, historical_screen=False)
    screened = nm.training_samples([snapshot], raw, historical_screen=True)
    assert len(original) - len(screened) == 4
    assert original[0]['x'] == screened[0]['x']
    assert all(r['sensor_ok'] for r in raw)
