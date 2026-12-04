// Shared scraper/live-pill rule: three consecutive interior quarter-hour slots
// below 20% confirm a low run. Counts >=150% are invalid immediately.
// Flag rather than delete: raw readings remain available for investigation.
const { ptNow, getOpenHours } = require('./_hours');
const MAX_CAPACITY = 150;
const OUTAGE_PCT = 20;
const FLOOR_COUNT = MAX_CAPACITY * OUTAGE_PCT / 100;
const HIGH_PCT = 150;
const HIGH_COUNT = MAX_CAPACITY * HIGH_PCT / 100;
const STALL_RUN = 3;
const WINDOW_MS = 45 * 60 * 1000;

function interior(pt) {
  const [open, close] = getOpenHours(pt.weekday, pt.date);
  const minutes = pt.hour * 60 + pt.minute;
  return close > open && minutes >= open * 60 + 15 && minutes <= close * 60 - 15;
}
function slot(pt) { return pt.hour * 4 + Math.floor(pt.minute / 15); }
function low(count) { return Number.isFinite(count) && count >= 0 && count < FLOOR_COUNT; }

// Pure logic, also exercised against fixtures shared with the Python escape hatch.
function evaluateSensorReading(rows, currentCount, now = new Date()) {
  const pt = ptNow(now);
  if (Number.isFinite(currentCount) && currentCount >= HIGH_COUNT) {
    return { stalled: true, reason: 'count at or above 150%', timestamps: [] };
  }
  if (!low(currentCount)) return { stalled: false, reason: 'count at or above 20% or invalid' };
  if (!interior(pt)) return { stalled: false, reason: 'outside interior open hours' };
  const currentSlot = slot(pt);
  const prior = (rows || []).filter(row => {
    const ms = Date.parse(row.timestamp);
    if (!Number.isFinite(ms) || ms >= now.getTime()) return false;
    const previousPT = ptNow(new Date(ms));
    return previousPT.date === pt.date && slot(previousPT) < currentSlot;
  }).sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp));
  const timestamps = [];
  for (let offset = 1; offset < STALL_RUN; offset++) {
    const bin = prior.filter(row => slot(ptNow(new Date(row.timestamp))) === currentSlot - offset);
    const last = bin[0];
    if (!last || !interior(ptNow(new Date(last.timestamp))) || !low(last.people_count)) {
      return { stalled: false, reason: 'previous slot missing, outside margins, or not low' };
    }
    // Latest reading represents each slot; flag all its low duplicates too.
    timestamps.push(...bin.filter(row => low(row.people_count)).map(row => row.timestamp));
  }
  return { stalled: true, reason: 'three consecutive readings below 20%',
    since: timestamps[timestamps.length - 1], timestamps: [...new Set(timestamps)] };
}

async function isSensorStalled(supabase, currentCount, now = new Date()) {
  if (!low(currentCount) || !interior(ptNow(now))) return evaluateSensorReading([], currentCount, now);
  try {
    const { data, error } = await supabase.from('capacity_log')
      .select('timestamp, people_count')
      .gte('timestamp', new Date(now.getTime() - WINDOW_MS).toISOString())
      .lte('timestamp', now.toISOString())
      .order('timestamp', { ascending: false }).limit(12);
    if (error) throw error;
    return evaluateSensorReading(data, currentCount, now);
  } catch (error) {
    console.error('[sensor] stall lookback failed:', error.message);
    return { stalled: false, reason: 'lookback failed' };
  }
}

// Called by the scraper after confirming the third low reading. The live
// endpoint only reads history. Retry this idempotent, timestamp-bounded update.
async function invalidatePriorReadings(supabase, stall, { sleep = ms => new Promise(r => setTimeout(r, ms)) } = {}) {
  if (!stall.stalled || !stall.timestamps?.length) return;
  let failure;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const { error } = await supabase.from('capacity_log').update({ sensor_ok: false })
        // PostgREST parses the filter as an integer, matching people_count.
        // <30 means <=29 for stored whole-person counts.
        .in('timestamp', stall.timestamps).lte('people_count', Math.ceil(FLOOR_COUNT) - 1);
      if (error) throw error;
      return;
    } catch (error) {
      failure = error;
      if (attempt < 2) await sleep(1000 * 2 ** attempt);
    }
  }
  throw failure;
}
module.exports = { isSensorStalled, evaluateSensorReading, invalidatePriorReadings, OUTAGE_PCT, FLOOR_COUNT, HIGH_PCT, HIGH_COUNT, STALL_RUN };
