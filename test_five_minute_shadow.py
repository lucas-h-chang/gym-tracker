"""Cross-language parity and cadence-invariant evidence checks."""
import json
import subprocess
from pathlib import Path

import pytest
import carry_model as km


def test_javascript_coefficients_match_production_python_at_all_cut_hours():
    table = json.loads(Path('models/carry.json').read_text())
    cases = [{'hour': hour, 'horizon': horizon, 'gaps': {'day': -7.2, 'recent': 13.4, 'last': 21.1}}
             for hour in range(7, 24) for horizon in [.01, .25, .4, 1, 2.75, 6, 12, 20]]
    script = "const fs=require('fs'); const {correction}=require('./api/_shadow_5m'); const x=JSON.parse(fs.readFileSync(0,'utf8')); process.stdout.write(JSON.stringify(x.cases.map(c=>correction(x.table,c.hour,c.horizon,c.gaps))));"
    result = subprocess.run(['node', '-e', script], input=json.dumps({'table': table, 'cases': cases}),
                            text=True, capture_output=True, check=True)
    actual = json.loads(result.stdout)
    expected = [km.correction_at(table, c['hour'], c['horizon'], -7.2, 13.4, 21.1) for c in cases]
    assert actual == pytest.approx(expected, abs=1e-10)


def test_pairing_excludes_late_archives_and_uses_same_targets_for_every_arm():
    from datetime import datetime, timedelta
    from five_minute_health import normalize
    from five_minute_shadow_health import pair, render
    issue = {'issue_at': '2026-12-21T09:01:00-08:00',
             'computed_at': '2026-12-21T09:01:01-08:00',
             'inserted_at': '2026-12-21T09:01:02-08:00',
             'payload': {'policy': {'id': 'carry-5m-blocks-v1'}, 'policy_hash': 'test',
                         'forecasts': {arm: {'37': value} for arm, value in
                                       [('production', 70), ('shadow_15m', 65), ('shadow_5m', 61)]}}}
    tick = datetime.fromisoformat('2026-12-21T09:15:00-08:00')
    actual = {'tick_at': tick.isoformat(), 'observed_at': (tick + timedelta(seconds=10)).isoformat(),
              'people_count': 90, 'experiment': 'cadence-5m-v1', 'production': {'status': 'ok'}}
    points = pair([issue], normalize([actual]))
    assert len(points) == 1 and points[0]['lead'] == 14
    text, healthy = render([issue], [actual])
    assert healthy and 'MAE 1.00pp' in text
    issue['inserted_at'] = '2026-12-21T09:15:00-08:00'
    assert not pair([issue], normalize([actual]))
    text, healthy = render([], [])
    assert not healthy and 'WATCH' in text


def test_quarter_hour_shadow_reproduces_python_for_regular_quarter_hour_inputs():
    from datetime import datetime, timedelta
    start = datetime.fromisoformat('2026-12-21T07:00:00-08:00')
    counts = [60, 75, 105, 120, 100, 80, 90, 115, 125]
    rows = []
    for i, count in enumerate(counts):
        tick = start + timedelta(minutes=15 * i)
        rows.append({'tick_at': tick.isoformat(), 'observed_at': (tick + timedelta(seconds=10)).isoformat(),
                     'inserted_at': (tick + timedelta(seconds=11)).isoformat(),
                     'people_count': count, 'experiment': 'cadence-5m-v1'})
    base = {s: 60 for s in range(28, 92)}
    script = "const fs=require('fs');const {buildShadow}=require('./api/_shadow_5m');const x=JSON.parse(fs.readFileSync(0,'utf8'));const result=buildShadow(x.rows,{status:'ok',base:x.base,preds:[]},require('./models/carry.json'),new Date('2026-12-21T17:01:00Z'));process.stdout.write(JSON.stringify(result.forecasts.shadow_15m));"
    result = subprocess.run(['node', '-e', script], input=json.dumps({'rows': rows, 'base': base}),
                            text=True, capture_output=True, check=True)
    table = json.loads(Path('models/carry.json').read_text())
    gaps = km.compute_gaps(list(range(28, 37)), [n / 1.5 for n in counts], [60] * 9)
    day, recent, last, last_slot, n = gaps
    expected = km.apply_to_day(table, 36, last_slot, (day, recent, last), base, 28, 92, n_obs=n)
    assert {int(s): v for s, v in json.loads(result.stdout).items()} == pytest.approx(
        {s: round(v, 1) for s, v in expected.items()}, abs=1e-9)
