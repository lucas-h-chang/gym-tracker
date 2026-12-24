// Separate opt-in shadow job. Never reads Density or publishes to serving tables.
const { createClient } = require('@supabase/supabase-js');
const { ptNow, isOpenNow } = require('./_hours');
const { captureProduction, tickAt } = require('./_five_minute');
const { TABLE, buildNative } = require('./_native_5m');
const native = require('../models/native_five_minute.json');

function createHandler({ env = process.env, now = () => new Date(), artifact = native,
  makeClient = () => createClient(env.SUPABASE_URL, env.SUPABASE_SERVICE_KEY, {
    global: { fetch: (url, options) => fetch(url, { ...options, signal: AbortSignal.timeout(4000) }) },
  }), logger = console } = {}) {
  return async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    if (req.method !== 'GET') return res.status(405).json({ error: 'Method not allowed' });
    if (!env.SCRAPE_SECRET || req.headers['x-scrape-secret'] !== env.SCRAPE_SECRET)
      return res.status(401).json({ error: 'unauthorized' });
    if (env.NATIVE_FIVE_MINUTE_SHADOW_ENABLED !== 'true')
      return res.status(200).json({ skipped: 'native shadow disabled' });
    const before = now();
    const initial = ptNow(before), opening = isOpenNow(initial);
    if (!opening.open) return res.status(200).json({ skipped: 'closed' });
    if ((Math.floor((initial.hour * 60 + initial.minute) / 5) + 1) * 5 > opening.closeH * 60 - 15)
      return res.status(200).json({ skipped: 'no future supported five-minute targets' });
    try {
      const sb = makeClient();
      const [result, control] = await Promise.all([
        sb.from('capacity_samples_5m').select('tick_at,observed_at,inserted_at,people_count,experiment')
          .gte('tick_at', new Date(+before - 86400000).toISOString())
          .lte('tick_at', before.toISOString()).lte('observed_at', before.toISOString())
          .lte('inserted_at', before.toISOString()).order('tick_at').limit(1000),
        captureProduction(sb, before, ptNow(before).date),
      ]);
      if (result.error || !result.data?.length) throw new Error('samples unavailable');
      const latest = result.data.at(-1);
      if (+before - Date.parse(latest.observed_at) > 450000) throw new Error('samples stale');
      const payload = buildNative(result.data, control, artifact, before);
      const completed = now();
      // Do not archive targets already passed while reads/computation ran.
      const pt = ptNow(completed), minute = pt.hour * 60 + pt.minute + completed.getUTCSeconds() / 60;
      if (pt.date !== ptNow(before).date || !isOpenNow(pt).open)
        return res.status(200).json({ skipped: 'closed during computation' });
      for (const arm of Object.values(payload.forecasts))
        for (const key of Object.keys(arm)) if (Number(key) <= minute) delete arm[key];
      if (!Object.keys(payload.forecasts.production).length)
        return res.status(200).json({ skipped: 'no future supported five-minute targets' });
      const row = { issue_tick: tickAt(before), issue_at: before.toISOString(),
        computed_at: completed.toISOString(), payload };
      // First successful issue wins; never overwrite an earlier live forecast.
      const stored = await sb.from(TABLE).upsert(row, { onConflict: 'issue_tick', ignoreDuplicates: true });
      if (stored.error) throw new Error('shadow archive unavailable');
      return res.status(200).json({ status: 'native shadow stored', issue_tick: row.issue_tick,
        targets: Object.keys(payload.forecasts.production).length,
        active_arms: Object.entries(payload.features).filter(([, x]) => x !== null).map(([arm]) => arm) });
    } catch {
      logger.error('[forecast-native-5m] isolated shadow failed; production unaffected');
      return res.status(503).json({ error: 'native shadow unavailable' });
    }
  };
}
module.exports = createHandler();
module.exports.createHandler = createHandler;
