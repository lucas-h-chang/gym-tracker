import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import native_five_minute as nm
from build_native_five_minute import csv_rows

BASE = {str(s): 60. for s in range(28, 93)}


def constant_rows(step=5):
    return [{'minute': t, 'actual': 70., 'valid': True} for t in range(420, 541, step)]


def node_features(cases):
    script = "const fs=require('fs');const m=require('./api/_native_5m');const x=JSON.parse(fs.readFileSync(0,'utf8'));process.stdout.write(JSON.stringify({hash:m.POLICY_HASH,values:x.map(c=>m.features(c.rows,c.base,c.issue,c.open))}));"
    result = subprocess.run(['node', '-e', script], input=json.dumps(cases), text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def test_sampling_density_does_not_inflate_coverage_or_confidence_features():
    fine = nm.features(constant_rows(5), BASE, 542, 420)
    coarse = nm.features(constant_rows(15), BASE, 542, 420)
    assert fine == pytest.approx(coarse)
    assert fine[9] == pytest.approx(122 / 480)  # time, not number of rows
    assert nm.features(constant_rows()[:6], BASE, 447, 420) is None


def test_recent_window_uses_time_and_cannot_bridge_long_missing_stretches():
    rows = constant_rows()[:10] + [{'minute': 620, 'actual': 90, 'valid': True}]
    x = nm.features(rows, BASE, 622, 420)
    assert x[2] == pytest.approx(1.5)  # 30pp gap; old observations are not last hour
    assert x[8] == pytest.approx(2 / 60)
    assert x[9] < (622 - 420) / 480  # long gap never counted as coverage
    assert nm.features(rows, BASE, 650, 420) is None


def test_python_javascript_features_and_policy_hash_match_on_irregular_inputs():
    cases = []
    for step in [5, 10, 15]:
        rows = [{'minute': t + .25, 'actual': 60 + (t - 420) / 3, 'valid': True}
                for t in range(420, 541, step)]
        cases.append({'rows': rows, 'base': BASE, 'issue': 542, 'open': 420})
    cases.append({'rows': constant_rows()[:6], 'base': BASE, 'issue': 447, 'open': 420})
    result = node_features(cases)
    assert result['hash'] == nm.POLICY_HASH
    for case, js in zip(cases, result['values']):
        py = nm.features(case['rows'], case['base'], case['issue'], case['open'])
        if py is None:
            assert js is None
        else:
            assert js == pytest.approx(py, abs=1e-10)
            assert py[5] == pytest.approx(.5)  # genuine 20pp/hour residual trend


def test_actual_targets_stay_at_original_timestamps_and_inputs_precede_issue():
    start = datetime.fromisoformat('2026-12-21T07:00:10-08:00')
    raw = [{'timestamp': (start + timedelta(minutes=i * 10)).isoformat(), 'people_count': 105, 'sensor_ok': True}
           for i in range(30)]
    snapshots = [{'date': '2026-12-21', 'computed_at': '2026-12-21T09:00:00-08:00',
                  'inserted_at': '2026-12-21T09:00:20-08:00', 'base': BASE}]
    samples = nm.training_samples(snapshots, raw)
    assert samples
    assert all(r['production'] is None for r in samples)  # no fabricated served comparator
    actual_times = {r['timestamp'] for r in raw}
    assert all(r['target_at'] in actual_times for r in samples)
    assert all(datetime.fromisoformat(r['last_input_at']) < datetime.fromisoformat(r['issue_at'])
               < datetime.fromisoformat(r['target_at']) for r in samples)
    assert len({r['target_at'] for r in samples}) < 30


def regression_rows():
    return [{'date': f'2026-10-{day:02d}', 'h': 12., 'x': nm.features(constant_rows(), BASE, 542, 420),
             'y': 10., 'baseline': 60., 'actual': 70.} for day in range(1, 26)]


def test_equal_day_training_weights_resist_dense_day_overweighting_and_enforce_time_split():
    rows = regression_rows()
    model = nm.fit(rows, '2026-12-24T00:00:00Z', '2026-11-01')
    duplicated = rows + [dict(rows[0]) for _ in range(50)]
    model2 = nm.fit(duplicated, '2026-12-24T00:00:00Z', '2026-11-01')
    assert model['anchors'][0]['coef'] == pytest.approx(model2['anchors'][0]['coef'], abs=1e-9)
    with pytest.raises(ValueError, match='strictly before'):
        nm.fit(rows, '2026-12-24T00:00:00Z', '2026-10-10')
    with pytest.raises(ValueError, match='overlaps'):
        nm.evaluate(model, rows)


def test_csv_requires_original_timezone_timestamps_and_conflicts_are_not_silently_merged(tmp_path):
    path = tmp_path / 'history.csv'
    path.write_text('timestamp,people_count,sensor_ok\n2024-01-02T10:10:00-08:00,90,false\n')
    rows = csv_rows(path)
    assert rows[0]['sensor_ok'] is False
    assert nm.normalize_history(rows)
    with pytest.raises(ValueError, match='conflicting'):
        nm.normalize_history(rows + [{**rows[0], 'people_count': 91}])
    with pytest.raises(ValueError, match='timezone'):
        nm.normalize_history([{'timestamp': '2024-01-02T10:10:00', 'people_count': 90}])


def test_javascript_predictor_matches_fitted_python_artifact():
    table = json.loads(Path('models/native_five_minute.json').read_text())
    x = nm.features(constant_rows(), BASE, 542, 420)
    horizons = [1, 5, 10, 15, 30, 60, 90, 240, 600, 1000]
    script = "const fs=require('fs');const m=require('./api/_native_5m');const c=JSON.parse(fs.readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(c.h.map(h=>m.predict(c.table,c.x,h,60))));"
    result = subprocess.run(['node', '-e', script], input=json.dumps({'table': table, 'x': x, 'h': horizons}),
                            text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == pytest.approx([nm.predict(table, x, h, 60) for h in horizons], abs=1e-10)


def test_native_health_scores_only_real_future_5minute_actuals_and_supported_horizons():
    from native_five_minute_health import pair, render
    from five_minute_health import normalize
    issue = {'issue_at': '2026-12-28T12:02:00-08:00', 'computed_at': '2026-12-28T12:02:01-08:00',
             'inserted_at': '2026-12-28T12:02:02-08:00',
             'payload': {'policy': {'id': 'native-elapsed-5m-v1'}, 'policy_hash': 'fixture',
                         'target_horizon_supported': {'725': True, '730': False},
                         'forecasts': {arm: {'725': 60, '730': 60} for arm in
                                       ['production', 'native_5m', 'native_10m', 'native_15m']}}}
    raw = [{'tick_at': '2026-12-28T12:05:00-08:00', 'observed_at': '2026-12-28T12:05:10-08:00',
            'people_count': 90, 'experiment': 'cadence-5m-v1', 'production': {'status': 'ok'}}]
    assert len(pair([issue], normalize(raw))) == 1
    text, healthy = render([issue], raw)
    assert healthy and 'native_10m' in text
    assert not pair([issue], {})  # no fabricated target when a sample is absent
    issue['inserted_at'] = '2026-12-28T12:05:01-08:00'
    assert not pair([issue], normalize(raw))


def test_complete_pilot_days_replace_coarse_duplicates_and_screen_only_past_inputs():
    day = datetime.fromisoformat('2026-12-21T07:00:00-08:00')
    pilot = []
    for i in range(192):
        tick = day + timedelta(minutes=5 * i)
        pilot.append({'tick_at': tick.isoformat(), 'observed_at': (tick + timedelta(seconds=10)).isoformat(),
                      'inserted_at': (tick + timedelta(seconds=11)).isoformat(), 'people_count': 105,
                      'experiment': 'cadence-5m-v1'})
    coarse = [{'timestamp': day.isoformat(), 'people_count': 100, 'sensor_ok': True}]
    assert nm.merge_complete_pilot_days(coarse, pilot[:20]) == coarse
    merged = nm.merge_complete_pilot_days(coarse, pilot)
    assert len(merged) == 192 and all(r['_pilot'] for r in merged)
    points = nm.normalize_history(merged)[day.date()]
    lows = points[60:67]  # noon through 12:30
    for row in lows:
        row['actual'] = 0
    assert all(r['valid'] for r in nm.screen_pilot(points[:64], day.date()))
    assert sum(not r['valid'] for r in nm.screen_pilot(points[:67], day.date())) == 7
    assert all(r['valid'] for r in points)  # no hindsight mutation of stored inputs
