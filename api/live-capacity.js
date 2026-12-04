const { createClient } = require('@supabase/supabase-js');

const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_KEY
);

const { isSensorStalled, HIGH_PCT } = require('./_sensor');

const { readDensity } = require('./_density');
const MAX_CAP     = 150;
const FRESH_SECS  = 30;

module.exports = async function handler(req, res) {
  // Supabase is the one shared 30-second cache for this endpoint. Do not add a
  // second Vercel/browser cache here: stacking the two freshness windows made
  // the first request after an edge entry expired receive the old percentage
  // while Vercel refreshed it in the background.
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Vercel-CDN-Cache-Control', 'no-store');

  if (req.method !== 'GET') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  // 1. Read cached row.
  let cached = null;
  try {
    const { data, error } = await supabase
      .from('live_capacity')
      .select('capacity_pct, recorded_at, sensor_ok')
      .eq('id', 1)
      .maybeSingle();
    if (error) {
      console.error('[live-capacity] cache READ error:', JSON.stringify(error));
    }
    cached = data;
  } catch (err) {
    console.error('[live-capacity] cache read threw:', err);
  }

  const ageSecs = cached
    ? (Date.now() - new Date(cached.recorded_at).getTime()) / 1000
    : Infinity;

  if (cached && ageSecs >= 0 && ageSecs < FRESH_SECS &&
      Number.isFinite(cached.capacity_pct) && cached.capacity_pct >= 0) {
    return res.status(200).json({
      capacity_pct: cached.capacity_pct,
      recorded_at:  cached.recorded_at,
      // Carried through the cache rather than recomputed: the stall check
      // costs a capacity_log query, and the whole point of this row is that
      // 30 seconds of clients share one origin hit.
      sensor_ok:    cached.sensor_ok !== false && cached.capacity_pct < HIGH_PCT,
      source:       'cache',
      age_seconds:  Math.round(ageSecs),
    });
  }

  // 2. Cache miss → fetch Density.
  try {
    const count = await readDensity();
    const pct   = Math.round((count / MAX_CAP) * 1000) / 10;
    const now   = new Date().toISOString();

    // Density does not error when the RSF's hardware dies — it keeps serving a
    // small plausible number. Without this the pill renders that number as
    // fact, and the trend and comparison cards then build confident sentences
    // on top of it. Three consecutive interior quarter-hour readings below
    // 20%, or one reading >=150%, trigger the shared api/_sensor.js rule.
    const stall = await isSensorStalled(supabase, count, new Date(now));
    if (stall.stalled) {
      console.warn(`[live-capacity] SENSOR STALL: ${stall.reason} (since ${stall.since})`);
    }

    // Upsert single row (id=1) — same shape live-capacity-sync.yml used.
    const { error: upsertErr } = await supabase
      .from('live_capacity')
      .upsert(
        { id: 1, capacity_pct: pct, recorded_at: now, sensor_ok: !stall.stalled },
        { onConflict: 'id' }
      );
    if (upsertErr) {
      console.error('[live-capacity] cache WRITE error:', JSON.stringify(upsertErr));
    }

    return res.status(200).json({
      capacity_pct: pct,
      recorded_at:  now,
      sensor_ok:    !stall.stalled,
      source:       'density',
      age_seconds:  0,
    });
  } catch (err) {
    console.error('[live-capacity] density fetch failed:', err);
    // A recent fallback is explicitly marked stale. Never serve an hours-old
    // percentage as a successful live response to older clients.
    if (cached && ageSecs >= 0 && ageSecs <= 120 &&
        Number.isFinite(cached.capacity_pct) && cached.capacity_pct >= 0) {
      return res.status(200).json({
        capacity_pct:   cached.capacity_pct,
        recorded_at:    cached.recorded_at,
        sensor_ok:      cached.sensor_ok !== false && cached.capacity_pct < HIGH_PCT,
        source:         'cache_stale',
        age_seconds:    Math.round(ageSecs),
        upstream_error: err.message,
      });
    }
    return res.status(502).json({ error: 'density unavailable', details: err.message });
  }
};
