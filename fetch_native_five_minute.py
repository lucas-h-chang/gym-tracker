"""Read-only source export for native training. Keep the output out of git.

python fetch_native_five_minute.py --since 2026-09-07 --before 2026-12-24 --output /tmp/native-source.json
"""
import argparse
import json
from datetime import date, datetime, time
from pathlib import Path

from forecast_health import load_env
from native_five_minute import PT
from supabase_io import client, execute_read


def scan(sb, table, columns, time_key, start, stop, *, live=False):
    rows = []
    while True:
        def query():
            q = sb.table(table).select(columns).gte(time_key, start).lt(time_key, stop)
            if live:
                q = q.eq('source', 'live').eq('model', 'carry')
            return q.order(time_key).range(len(rows), len(rows) + 199)
        page = execute_read(query).data
        if not page:
            return rows
        rows.extend(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--since', required=True)
    parser.add_argument('--before', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    since, before = date.fromisoformat(args.since), date.fromisoformat(args.before)
    if since >= before or before > datetime.now(PT).date():
        parser.error('require since < before <= today, excluding today')
    load_env()
    sb = client()
    lower, upper = [datetime.combine(d, time.min, PT).isoformat() for d in (since, before)]
    source = {
        'snapshots': scan(sb, 'prediction_snapshots', 'id,date,computed_at,inserted_at,base,preds', 'computed_at', lower, upper, live=True),
        'history': scan(sb, 'capacity_log', 'timestamp,people_count,sensor_ok', 'timestamp', lower, upper),
        'pilot': scan(sb, 'capacity_samples_5m', 'tick_at,observed_at,inserted_at,people_count,experiment', 'tick_at', lower, upper),
    }
    Path(args.output).write_text(json.dumps(source, allow_nan=False))
    print({key: len(rows) for key, rows in source.items()})
    print('Read-only export written to', args.output)


if __name__ == '__main__':
    main()
