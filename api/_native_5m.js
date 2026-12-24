// Native elapsed-time shadow only. No production consumer imports this module.
const crypto = require('node:crypto');
const POLICY = require('../native_five_minute_policy.json');
const { ptNow, isOpenNow } = require('./_hours');
const { prepare } = require('./_shadow_5m');
const canonical = value => Array.isArray(value) ? value.map(canonical)
  : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])])) : value;
const hash = value => crypto.createHash('sha256').update(JSON.stringify(canonical(value))).digest('hex');
const POLICY_HASH = hash(POLICY);
const TABLE = 'native_five_minute_forecasts';
const minuteAt = date => { const pt = ptNow(date); return pt.hour * 60 + pt.minute + date.getUTCSeconds() / 60 + date.getUTCMilliseconds() / 60000; };

function baselineAt(base, minute) {
  const slot = minute / 15, lo = Math.floor(slot), hi = Math.ceil(slot);
  if (!Number.isFinite(base[lo]) || !Number.isFinite(base[hi])) return null;
  return base[lo] + (base[hi] - base[lo]) * (slot - lo);
}

function features(input, base, issue, open, maxAge = 20) {
  const rows = input.filter(r => r.minute >= open && r.minute <= issue).sort((a, b) => a.minute - b.minute);
  if (!rows.length || rows.at(-1).valid === false) return null;
  if (new Set(rows.map(r => r.minute)).size !== rows.length) throw new Error('duplicate input timestamp');
  const obs = [], intervals = [];
  rows.forEach((row, i) => {
    const baseline = baselineAt(base, row.minute);
    if (row.valid === false || baseline === null || !Number.isFinite(row.actual)) return;
    const gap = row.actual - baseline;
    const stop = Math.min(issue, row.minute + POLICY.max_hold_minutes, rows[i + 1]?.minute ?? issue);
    obs.push([row.minute, gap]);
    if (stop > row.minute) intervals.push([row.minute, stop, gap]);
  });
  if (!obs.length) return null;
  const age = issue - obs.at(-1)[0];
  if (age > maxAge || obs.at(-1)[0] - obs[0][0] < POLICY.min_span_minutes) return null;
  const integral = window => {
    let weighted = 0, covered = 0;
    for (const [start, stop, gap] of intervals) {
      const w = Math.max(0, stop - Math.max(start, issue - window));
      covered += w; weighted += w * gap;
    }
    return [covered ? weighted / covered : obs.at(-1)[1], covered];
  };
  const [day, coverage] = integral(1440);
  if (coverage < POLICY.min_covered_minutes) return null;
  const [recent, coverage60] = integral(POLICY.recent_minutes), [fast] = integral(POLICY.fast_minutes);
  const trendPoints = intervals.filter(([start]) => start >= issue - POLICY.trend_minutes)
    .map(([start, stop, gap]) => [start, gap, Math.max(0, stop - Math.max(start, issue - POLICY.trend_minutes))])
    .filter(([, , w]) => w > 0);
  let trend = 0, available = 0;
  if (trendPoints.length >= 2 && trendPoints.at(-1)[0] - trendPoints[0][0] >= POLICY.trend_min_span_minutes) {
    const weight = trendPoints.reduce((sum, [, , w]) => sum + w, 0);
    const tmean = trendPoints.reduce((sum, [t, , w]) => sum + t * w, 0) / weight;
    const gmean = trendPoints.reduce((sum, [, g, w]) => sum + g * w, 0) / weight;
    const variance = trendPoints.reduce((sum, [t, , w]) => sum + w * (t - tmean) ** 2, 0);
    if (variance > 0) {
      trend = 60 * trendPoints.reduce((sum, [t, g, w]) => sum + w * (t - tmean) * (g - gmean), 0) / variance;
      trend = Math.max(-POLICY.trend_limit_pp_per_hour, Math.min(POLICY.trend_limit_pp_per_hour, trend));
      available = 1;
    }
  }
  const last = obs.at(-1)[1] / 20;
  return [1, day / 20, recent / 20, fast / 20, last, trend / 40, available, age / 15,
    coverage60 / 60, coverage / 480, (issue - open) / 480, last * age / 15];
}

function predict(table, x, horizon, baseline) {
  const anchors = table.anchors;
  let coef = anchors[0].coef;
  if (horizon >= anchors.at(-1).h) coef = anchors.at(-1).coef;
  else if (horizon > anchors[0].h) {
    for (let i = 1; i < anchors.length; i++) if (horizon <= anchors[i].h) {
      const lo = anchors[i - 1], hi = anchors[i], t = (horizon - lo.h) / (hi.h - lo.h);
      coef = lo.coef.map((v, j) => v + t * (hi.coef[j] - v)); break;
    }
  }
  const correction = coef.reduce((sum, value, i) => sum + value * x[i], 0);
  return Math.min(POLICY.forecast_clamp[1], Math.max(POLICY.forecast_clamp[0], baseline + correction));
}

function buildNative(raw, control, table, before) {
  if (control.status !== 'ok' || !table || table.version !== 1 || table.policy_hash !== POLICY_HASH
      || !Number.isFinite(Date.parse(table.built_at)) || Date.parse(table.built_at) > +before
      || !Array.isArray(table.anchors) || !table.anchors.length
      || table.training_before > ptNow(before).date) throw new Error('native artifact/control unavailable');
  if (table.anchors.some((a, i) => !Number.isFinite(a.h) || (i > 0 && a.h <= table.anchors[i - 1].h) || a.coef?.length !== POLICY.features.length
      || !a.coef.every(Number.isFinite))) throw new Error('invalid native coefficients');
  const samples = prepare(raw, before);
  if (!samples.length || +before - samples.at(-1).observed > 450000) throw new Error('native samples stale');
  const base = control.base, published = { ...base };
  if (!base || Object.values(base).some(v => !Number.isFinite(v))) throw new Error('invalid native baseline');
  for (const p of control.preds || []) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isInteger(p.x * 4)) throw new Error('invalid production point');
    published[p.x * 4] = p.y;
  }
  const issue = minuteAt(before), hours = isOpenNow(ptNow(before));
  const vectors = {}, forecasts = { production: {}, native_5m: {}, native_10m: {}, native_15m: {} };
  for (const cadence of [5, 10, 15]) {
    // True 5m samples only; no forward substitution for a missing coarse tick.
    const rows = samples.filter(r => r.minute % cadence === 0).map(r => ({ ...r, minute: minuteAt(new Date(r.observed)) }));
    vectors[`native_${cadence}m`] = features(rows, base, issue, hours.openH * 60, cadence + 2.5);
  }
  const support = {};
  for (let target = (Math.floor(issue / 5) + 1) * 5; target < hours.closeH * 60; target += 5) {
    const baseline = baselineAt(base, target), production = baselineAt(published, target);
    if (baseline === null || production === null) continue;
    const horizon = target - issue;
    forecasts.production[target] = production;
    for (const [arm, x] of Object.entries(vectors))
      forecasts[arm][target] = Math.round((x ? predict(table, x, horizon, baseline) : baseline) * 10) / 10;
    support[target] = horizon >= table.min_trained_horizon_minutes && horizon <= table.max_trained_horizon_minutes;
  }
  if (!Object.keys(forecasts.production).length) throw new Error('no native future targets');
  return { policy: POLICY, policy_hash: POLICY_HASH, model_hash: hash(table), model: table,
    control, forecasts, target_horizon_supported: support, features: vectors,
    inputs: raw.filter(r => samples.some(s => s.tick === Date.parse(r.tick_at))),
    limitations: ['Historical fit does not establish real five-minute accuracy.',
      'Off-grid production/baseline values are interpolated; actual labels never are.',
      '10m and 15m controls retain only their nominal ticks; all arms share the causal 5m sensor screen.'] };
}
module.exports = { POLICY, POLICY_HASH, TABLE, baselineAt, minuteAt, features, predict, buildNative };
