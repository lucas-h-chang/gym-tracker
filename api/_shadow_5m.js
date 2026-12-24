// Experimental only. No production consumer may import this module.
const crypto = require('node:crypto');
const { ptNow, isOpenNow } = require('./_hours');
const POLICY = Object.freeze({ id: 'carry-5m-blocks-v1', minBlocks: 6,
  minSpanMinutes: 75, blockMinutes: 15, recentMinutes: 60,
  minBase: 20, shrinkPerHour: 1.5, maxSampleDelaySeconds: 90,
  maxInputAgeMinutes: 7.5, screening: 'low20-30elapsed-high150-v1',
  evidence: 'one-per-trailing-15min-block; equal-block residual means',
  coefficients: 'existing deployed carry artifact; no refit',
  output: 'strictly future open quarter-hours; no closing zero' });
const POLICY_HASH = crypto.createHash('sha256').update(JSON.stringify(POLICY)).digest('hex');
const TABLE = 'five_minute_shadow_forecasts';
const mean = values => values.reduce((a, b) => a + b, 0) / values.length;

function interpolate(base, minute) {
  const slot = minute / 15, lo = Math.floor(slot), hi = Math.ceil(slot);
  if (!Number.isFinite(base[lo]) || !Number.isFinite(base[hi])) return null;
  return base[lo] + (base[hi] - base[lo]) * (slot - lo);
}

function prepare(rows, before) {
  const date = ptNow(before).date, unique = new Map();
  for (const row of rows) {
    const tick = new Date(row.tick_at), observed = new Date(row.observed_at);
    const inserted = new Date(row.inserted_at);
    if (![tick, observed, inserted].every(t => Number.isFinite(+t))) continue;
    const pt = ptNow(tick);
    const delay = (observed - tick) / 1000;
    if (!Number.isFinite(+tick) || !Number.isFinite(+observed) || !Number.isFinite(+inserted)
        || tick > before || observed > before || inserted > before || pt.date !== date
        || +tick % 300000 || delay < 0 || delay > POLICY.maxSampleDelaySeconds
        || row.experiment !== 'cadence-5m-v1' || !isOpenNow(pt).open
        || !Number.isSafeInteger(row.people_count) || row.people_count < 0) continue;
    if (unique.has(+tick)) throw new Error('duplicate sample tick');
    unique.set(+tick, { tick: +tick, observed: +observed, minute: pt.hour * 60 + pt.minute,
      actual: row.people_count / 1.5, valid: row.people_count < 225 });
  }
  const samples = [...unique.values()].sort((a, b) => a.tick - b.tick);
  let run = [];
  for (const row of samples) {
    const hours = isOpenNow(ptNow(new Date(row.tick)));
    const low = row.actual < 20 && row.minute >= hours.openH * 60 + 15
      && row.minute <= hours.closeH * 60 - 15;
    if (!low) { run = []; continue; }
    if (run.length && row.observed - run.at(-1).observed > 450000) run = [];
    run.push(row);
    if (row.observed - run[0].observed >= 1800000) run.forEach(r => { r.valid = false; });
  }
  return samples;
}

function gapsFor(samples, base, before, coarse = false) {
  const available = samples.filter(r => r.valid && (!coarse || r.minute % 15 === 0))
    .map(r => ({ ...r, baseline: interpolate(base, r.minute) }))
    .filter(r => r.baseline !== null);
  if (!available.length) return null;
  const newest = available.at(-1);
  const rows = available.filter(r => r.baseline >= POLICY.minBase);
  if (!rows.length) return null;
  const last = rows.at(-1);
  // The coarse control may be almost a quarter-hour old by design.
  const maxAge = coarse ? 22.5 : POLICY.maxInputAgeMinutes;
  if (+before - newest.observed > maxAge * 60000) return null;
  const blocks = new Map();
  for (const r of rows) {
    const block = Math.floor((last.tick - r.tick) / 900000);
    if (!blocks.has(block)) blocks.set(block, []);
    blocks.get(block).push(r.actual - r.baseline);
  }
  if (blocks.size < POLICY.minBlocks || last.tick - rows[0].tick < POLICY.minSpanMinutes * 60000) return null;
  const recent = [...blocks].filter(([index]) => index < 4).map(([, values]) => mean(values));
  return { day: mean([...blocks.values()].map(mean)), recent: mean(recent),
    last: last.actual - last.baseline, n: blocks.size, lastMinute: last.minute,
    rawCount: rows.length, cutMinute: newest.minute, latestTick: new Date(last.tick).toISOString() };
}

// Port of carry_model.correction_at only, checked against Python in tests.
function correction(table, cutHour, horizon, gaps) {
  const byCut = table.by_cut || {}, hours = Object.keys(byCut).map(Number).sort((a, b) => a - b);
  const hour = hours.reduce((best, h) => best === null || Math.abs(h - cutHour) < Math.abs(best - cutHour) ? h : best, null);
  const anchors = hour === null ? table.pooled || [] : byCut[hour];
  if (!anchors.length) return 0;
  let coef = anchors[0].coef;
  if (horizon >= anchors.at(-1).h) coef = anchors.at(-1).coef;
  else if (horizon > anchors[0].h) {
    for (let i = 1; i < anchors.length; i++) {
      if (horizon <= anchors[i].h) {
        const lo = anchors[i - 1], hi = anchors[i], t = (horizon - lo.h) / (hi.h - lo.h);
        coef = lo.coef.map((v, j) => v + t * (hi.coef[j] - v)); break;
      }
    }
  }
  return coef[0] + coef[1] * gaps.day + coef[2] * gaps.recent + coef[3] * gaps.last;
}

function buildShadow(rows, control, table, before) {
  if (control.status !== 'ok') throw new Error('production control unavailable');
  const built = Date.parse(table.built_at);
  if (!Number.isFinite(built) || built > +before || table.version !== 1
      || table.params?.min_observed !== 6 || table.params?.recent_slots !== 4
      || table.params?.min_base !== 20) throw new Error('unsupported carry artifact');
  const base = {};
  for (const [key, value] of Object.entries(control.base || {})) {
    if (!Number.isFinite(value) || !Number.isInteger(Number(key))) throw new Error('invalid baseline');
    base[key] = value;
  }
  const samples = prepare(rows, before), fine = gapsFor(samples, base, before), coarse = gapsFor(samples, base, before, true);
  const pt = ptNow(before), hours = isOpenNow(pt), minute = pt.hour * 60 + pt.minute + before.getUTCSeconds() / 60;
  const published = { ...base };
  for (const p of control.preds || []) {
    const slot = p.x * 4;
    if (!Number.isInteger(slot) || !Number.isFinite(p.y)) throw new Error('invalid production point');
    published[slot] = p.y;
  }
  const forecasts = { production: {}, shadow_5m: {}, shadow_15m: {} };
  for (const [key, value] of Object.entries(base)) {
    const slot = Number(key), targetMinute = slot * 15;
    if (targetMinute <= minute || targetMinute < hours.openH * 60 || targetMinute >= hours.closeH * 60
        || !Number.isFinite(published[key])) continue;
    forecasts.production[key] = published[key];
    for (const [arm, gaps] of [['shadow_5m', fine], ['shadow_15m', coarse]]) {
      const horizon = gaps ? (targetMinute - gaps.lastMinute) / 60 : 0;
      const delta = gaps ? correction(table, Math.floor(gaps.cutMinute / 60), horizon, gaps)
        * gaps.n / (gaps.n + POLICY.shrinkPerHour * horizon) : 0;
      forecasts[arm][key] = Math.round(Math.min(110, Math.max(0, value + delta)) * 10) / 10;
    }
  }
  if (!Object.keys(forecasts.production).length) throw new Error('no future paired targets');
  return { policy: POLICY, policy_hash: POLICY_HASH,
    carry_hash: crypto.createHash('sha256').update(JSON.stringify(table)).digest('hex'),
    carry: table, control, baseline: base, forecasts, gaps: { shadow_5m: fine, shadow_15m: coarse },
    // Preserve exact admitted input for reproducibility and cutoff audits.
    inputs: rows.filter(r => samples.some(s => s.tick === Date.parse(r.tick_at))) };
}
module.exports = { TABLE, POLICY, POLICY_HASH, interpolate, prepare, gapsFor, correction, buildShadow };
