const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { PGlite } = require('@electric-sql/pglite');
const { buildNative, TABLE } = require('../api/_native_5m');
const { createHandler } = require('../api/forecast-native-5m');
const model = require('../models/native_five_minute.json');
const before = new Date('2026-12-28T20:02:00Z');
const base = Object.fromEntries(Array.from({ length: 64 }, (_, i) => [i + 28, 60]));
function rows() {
  return Array.from({ length: 61 }, (_, i) => {
    const tick = new Date(Date.parse('2026-12-28T15:00:00Z') + i * 300000);
    return { tick_at: tick.toISOString(), observed_at: new Date(+tick + 10000).toISOString(),
      inserted_at: new Date(+tick + 11000).toISOString(), people_count: 105,
      experiment: 'cadence-5m-v1' };
  });
}
const control = { status: 'ok', computed_at: '2026-12-28T20:00:20Z', base, preds: [] };

test('native candidate has true five-minute targets and matched 5/10/15 input controls', () => {
  const payload = buildNative(rows(), control, model, before);
  assert.ok(payload.forecasts.native_5m[725] !== undefined); // 12:05, off quarter-hour
  assert.deepEqual(Object.keys(payload.forecasts.native_5m), Object.keys(payload.forecasts.native_10m));
  assert.deepEqual(Object.keys(payload.forecasts.production), Object.keys(payload.forecasts.native_15m));
  assert.deepEqual(payload.features.native_5m, payload.features.native_10m);
  assert.deepEqual(payload.features.native_5m, payload.features.native_15m);
  assert.equal(payload.policy.id, 'native-elapsed-5m-v1');
  assert.ok(payload.model_hash && payload.inputs.length === 61);
});

test('newest off-grid input reaches fine model without pretending coarse controls saw it', () => {
  const input = rows();
  const tick = new Date('2026-12-28T20:05:00Z');
  input.push({ tick_at: tick.toISOString(), observed_at: new Date(+tick + 10000).toISOString(),
    inserted_at: new Date(+tick + 11000).toISOString(), people_count: 135, experiment: 'cadence-5m-v1' });
  const payload = buildNative(input, control, model, new Date('2026-12-28T20:07:00Z'));
  assert.equal(payload.features.native_5m[4], 1.5);
  assert.equal(payload.features.native_10m[4], .5);
  assert.equal(payload.features.native_15m[4], .5);
  assert.notDeepEqual(payload.forecasts.native_5m, payload.forecasts.native_10m);
});

test('native build excludes future arrivals, requires a real versioned artifact, and flags horizon support', () => {
  const input = rows(); input[0].inserted_at = '2026-12-28T21:00:00Z';
  assert.equal(buildNative(input, control, model, before).inputs.length, 60);
  assert.throws(() => buildNative(rows(), control, { ...model, policy_hash: 'bad' }, before), /artifact/);
  assert.throws(() => buildNative(rows(), control, { ...model, built_at: '2027-01-01T00:00Z' }, before), /artifact/);
  const payload = buildNative(rows(), control, model, before);
  assert.equal(typeof payload.target_horizon_supported[725], 'boolean');
  assert.ok(Object.keys(payload.forecasts.native_5m).every(k => +k > 722 && +k < 1380));
});

function fixture(enabled = true, fail = false) {
  const reads = [], writes = [];
  const sb = { from(name) {
    const q = { select() { reads.push(name); return q; }, gte() { return q; }, lte() { return q; },
      eq() { return q; }, order() { return q; },
      async limit() { return fail ? { error: {} } : { data: name === 'prediction_snapshots' ? [control] : rows() }; },
      async upsert(row, options) { assert.equal(name, TABLE); assert.equal(options.onConflict, 'issue_tick');
        assert.equal(options.ignoreDuplicates, true); writes.push(row); return {}; } }; return q;
  } };
  const handler = createHandler({ env: { SCRAPE_SECRET: 'test', NATIVE_FIVE_MINUTE_SHADOW_ENABLED: enabled ? 'true' : 'false' },
    now: () => before, makeClient: () => sb, logger: { error() {} } });
  return { reads, writes, async call(headers = { 'x-scrape-secret': 'test' }) {
    const res = { setHeader() {}, status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
    await handler({ method: 'GET', headers }, res); return res;
  } };
}

test('native endpoint is separately opted in and cannot write serving/old-shadow tables', async () => {
  const disabled = fixture(false); assert.equal((await disabled.call()).body.skipped, 'native shadow disabled');
  assert.equal(disabled.reads.length, 0);
  const f = fixture(); assert.equal((await f.call({})).code, 401);
  assert.equal((await f.call()).code, 200);
  assert.deepEqual(f.reads.sort(), ['capacity_samples_5m', 'prediction_snapshots']);
  assert.equal(f.writes.length, 1);
  assert.equal((await fixture(true, true).call()).code, 503);
});

test('native archive migration is immutable and backend-only with no production mutation', async () => {
  const db = new PGlite();
  try {
    await db.exec('create role anon; create role authenticated; create role service_role bypassrls; create table schema_migrations(version text primary key,name text); create table today_summary(value int); insert into today_summary values(7);');
    await db.exec(fs.readFileSync('migrations/020_native_five_minute_shadow.sql', 'utf8'));
    assert.equal((await db.query('select value from today_summary')).rows[0].value, 7);
    const insert = () => db.query("insert into native_five_minute_forecasts(issue_tick,issue_at,computed_at,payload) values('2026-12-28T20:00Z','2026-12-28T20:02Z','2026-12-28T20:02Z',$1) on conflict do nothing", [JSON.stringify(buildNative(rows(), control, model, before))]);
    for (const role of ['anon', 'authenticated']) {
      await db.exec(`set role ${role}`);
      await assert.rejects(db.query('select * from native_five_minute_forecasts'), /permission denied/);
      await assert.rejects(insert(), /permission denied/); await db.exec('reset role');
    }
    await db.exec('set role service_role'); await insert(); await insert();
    assert.equal((await db.query('select count(*) from native_five_minute_forecasts')).rows[0].count, 1);
    await assert.rejects(db.query('delete from native_five_minute_forecasts'), /permission denied/);
    await assert.rejects(db.query("update native_five_minute_forecasts set payload='{}'"), /permission denied/);
  } finally { await db.close(); }
});
