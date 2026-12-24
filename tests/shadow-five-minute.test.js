const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { PGlite } = require('@electric-sql/pglite');
const { prepare, gapsFor, buildShadow } = require('../api/_shadow_5m');
const { createHandler } = require('../api/forecast-5m');
const table = require('../models/carry.json');
const base = Object.fromEntries(Array.from({ length: 64 }, (_, i) => [i + 28, 60]));
function rows(n = 25, step = 5) {
  return Array.from({ length: n }, (_, i) => {
    const t = new Date(Date.parse('2026-12-21T15:00:00Z') + i * step * 60000);
    return { tick_at: t.toISOString(), observed_at: new Date(+t + 10000).toISOString(),
      inserted_at: new Date(+t + 11000).toISOString(), people_count: 105, experiment: 'cadence-5m-v1' };
  });
}
const before = new Date('2026-12-21T17:01:00Z');
const control = { status: 'ok', computed_at: '2026-12-21T17:00:20Z', base, preds: [] };

test('tripling frequency does not triple evidence, recent mean, or correction on constant gaps', () => {
  const fine = gapsFor(prepare(rows(), before), base, before);
  const coarse = gapsFor(prepare(rows(), before), base, before, true);
  assert.equal(fine.n, 9); assert.equal(fine.n, coarse.n);
  assert.equal(fine.day, 10); assert.equal(fine.recent, 10); assert.equal(fine.last, 10);
  const shadow = buildShadow(rows(), control, table, before);
  assert.deepEqual(shadow.forecasts.shadow_5m, shadow.forecasts.shadow_15m);
  assert.equal(shadow.inputs.length, 25); assert.ok(shadow.carry_hash);
});

test('six observations in 25 minutes cannot activate carry; six quarter-hour blocks can', () => {
  const early = new Date('2026-12-21T15:26:00Z');
  assert.equal(gapsFor(prepare(rows(6), early), base, early), null);
  const ready = new Date('2026-12-21T16:16:00Z');
  assert.equal(gapsFor(prepare(rows(16), ready), base, ready).n, 6);
});

test('last hour uses elapsed time and cannot stretch across missing observations', () => {
  const r = rows(37); r[0].people_count = 150;
  const sparse = r.filter((_, i) => i < 21 || i === 36);
  const cutoff = new Date('2026-12-21T18:01:00Z');
  const gap = gapsFor(prepare(sparse, cutoff), base, cutoff);
  assert.equal(gap.recent, 10);
  assert.ok(gap.day > 10);
});

test('new 5m observation changes last signal without fabricating evidence or future targets', () => {
  const input = rows(26); input.at(-1).people_count = 135;
  const at = new Date('2026-12-21T17:06:00Z');
  const out = buildShadow(input, control, table, at);
  assert.equal(out.gaps.shadow_5m.last, 30);
  assert.equal(out.gaps.shadow_15m.last, 10);
  assert.equal(out.gaps.shadow_5m.n, out.gaps.shadow_15m.n);
  assert.notDeepEqual(out.forecasts.shadow_5m, out.forecasts.shadow_15m);
  assert.ok(Object.keys(out.forecasts.production).every(s => +s * 15 > 9 * 60 + 6 && +s < 92));
});

test('future/unavailable/late/duplicate samples cannot leak into a prospective issue', () => {
  const r = rows(); r[0].inserted_at = '2026-12-21T18:00:00Z';
  r[1].observed_at = '2026-12-21T18:00:00Z';
  r[2].observed_at = new Date(Date.parse(r[2].tick_at) + 120000).toISOString();
  assert.equal(prepare(r, before).length, 22);
  assert.throws(() => prepare([...rows(), rows()[0]], before), /duplicate/);
  assert.throws(() => buildShadow(rows(), { status: 'stale' }, table, before), /control/);
});

test('sensor rule is causal, preserves short lows, confirms 30 elapsed minutes, and rejects high immediately', () => {
  const r = rows(); r.slice(-6).forEach(x => { x.people_count = 0; });
  assert.ok(prepare(r, before).every(x => x.valid));
  r[18].people_count = 0;
  assert.equal(prepare(r, before).filter(x => !x.valid).length, 7);
  const high = rows(); high.at(-1).people_count = 225;
  assert.equal(prepare(high, before).at(-1).valid, false);
});

function fixture({ enabled = true, failRead = false, failWrite = false } = {}) {
  const writes = [], reads = [];
  const sb = { from(name) {
    const q = { select() { reads.push(name); return q; }, gte() { return q; }, lte() { return q; },
      eq() { return q; }, order() { return q; },
      async limit() { return failRead ? { error: {} } : { data: name === 'prediction_snapshots' ? [control] : rows() }; },
      async upsert(row, options) {
        assert.equal(name, 'five_minute_shadow_forecasts');
        assert.deepEqual(options, { onConflict: 'issue_tick', ignoreDuplicates: true });
        writes.push(row); return { error: failWrite ? {} : null };
      } }; return q;
  } };
  const handler = createHandler({ env: { SCRAPE_SECRET: 'test', FIVE_MINUTE_SHADOW_ENABLED: enabled ? 'true' : 'false' },
    now: () => before, makeClient: () => sb, logger: { error() {} } });
  return { reads, writes, async call(headers = { 'x-scrape-secret': 'test' }) {
    const res = { setHeader() {}, status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
    await handler({ method: 'GET', headers }, res); return res;
  } };
}

test('shadow route is opt-in, auth gated, and writes only its archive', async () => {
  const disabled = fixture({ enabled: false });
  assert.equal((await disabled.call()).body.skipped, 'shadow disabled');
  assert.equal(disabled.reads.length, 0);
  const f = fixture(); assert.equal((await f.call({})).code, 401);
  assert.equal((await f.call()).code, 200);
  assert.deepEqual(f.reads.sort(), ['capacity_samples_5m', 'prediction_snapshots']);
  assert.equal(f.writes.length, 1);
  assert.equal((await fixture({ failRead: true }).call()).code, 503);
  assert.equal((await fixture({ failWrite: true }).call()).code, 503);
});

test('shadow migration keeps production objects untouched and archive immutable/backend only', async () => {
  const db = new PGlite();
  try {
    await db.exec('create role anon; create role authenticated; create role service_role bypassrls; create table schema_migrations(version text primary key, name text); create table today_summary(value int); insert into today_summary values(7);');
    await db.exec(fs.readFileSync('migrations/019_five_minute_shadow.sql', 'utf8'));
    assert.equal((await db.query('select value from today_summary')).rows[0].value, 7);
    const payload = JSON.stringify(buildShadow(rows(), control, table, before));
    const insert = () => db.query("insert into five_minute_shadow_forecasts(issue_tick,issue_at,computed_at,payload) values('2026-12-21T17:00Z','2026-12-21T17:01Z','2026-12-21T17:01Z',$1) on conflict do nothing", [payload]);
    for (const role of ['anon', 'authenticated']) {
      await db.exec(`set role ${role}`);
      await assert.rejects(db.query('select * from five_minute_shadow_forecasts'), /permission denied/);
      await assert.rejects(insert(), /permission denied/);
      await db.exec('reset role');
    }
    await db.exec('set role service_role'); await insert(); await insert();
    assert.equal((await db.query('select count(*) from five_minute_shadow_forecasts')).rows[0].count, 1);
    await assert.rejects(db.query('delete from five_minute_shadow_forecasts'), /permission denied/);
    await assert.rejects(db.query("update five_minute_shadow_forecasts set payload='{}'"), /permission denied/);
  } finally { await db.close(); }
});


test('last open quarter-hour skips normally instead of causing cron errors', async () => {
  let touched = false;
  const handler = createHandler({ env: { SCRAPE_SECRET: 'test', FIVE_MINUTE_SHADOW_ENABLED: 'true' },
    now: () => new Date('2026-12-21T22:47:00-08:00'), makeClient: () => { touched = true; throw new Error('unexpected'); } });
  const res = { setHeader() {}, status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
  await handler({ method: 'GET', headers: { 'x-scrape-secret': 'test' } }, res);
  assert.equal(res.code, 200); assert.equal(touched, false);
  assert.equal(res.body.skipped, 'no future open quarter-hour targets');
});
