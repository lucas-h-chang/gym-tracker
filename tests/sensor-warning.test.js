const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const context = vm.createContext({ Date });
vm.runInContext(fs.readFileSync(require.resolve('../docs/js/calendar.js'), 'utf8'), context);

function warning(readings, day = '2026-10-06', nowHour = 23) {
  context.rows = readings.map(([time, pct, sensorOk = true]) => ({
    timestamp: `${day}T${time}:00-07:00`, percent_full: pct, sensor_ok: sensorOk,
  }));
  context.day = day;
  context.nowHour = nowHour;
  return vm.runInContext('hasSensorWarning(rows, day, nowHour)', context);
}

test('three below 20 percent trigger and daily warning remains after recovery', () => {
  assert.equal(warning([['16:00', 19.9, false], ['16:15', 2, false], ['16:30', 3, false], ['16:45', 70]]), true);
});
test('single, pair, interrupted, missing, duplicate and invalid values do not form a triple', () => {
  for (const rows of [
    [['16:15', 2]], [['16:15', 2], ['16:30', 3]],
    [['16:00', 2], ['16:15', 20], ['16:30', 2]],
    [['16:00', 2], ['16:30', 2], ['16:45', 2]],
    [['16:15', 2], ['16:15', 2], ['16:30', 2]],
    [['16:00', null], ['16:15', 2], ['16:30', 2]],
    [['16:00', -1], ['16:15', 2], ['16:30', 2]],
    [['16:00', 20], ['16:15', 20], ['16:30', 20]],
  ]) assert.equal(warning(rows), false, JSON.stringify(rows));
});
test('all three low readings must be within the 15-minute margins', () => {
  assert.equal(warning([['07:00', 2], ['07:15', 2], ['07:30', 2]]), false);
  assert.equal(warning([['07:15', 2], ['07:30', 2], ['07:45', 2]]), true);
  assert.equal(warning([['22:15', 2], ['22:30', 2], ['22:45', 2]]), true);
  assert.equal(warning([['22:30', 2], ['22:45', 2], ['23:00', 2]]), false);
});
test('150 percent is immediately suspect, including during opening grace', () => {
  assert.equal(warning([['16:15', 150]]), true);
  assert.equal(warning([['16:15', 151]]), true);
  assert.equal(warning([['07:00', 150]]), true);
  assert.equal(warning([['16:15', 149.9]]), false);
  assert.equal(warning([['23:00', 150]]), false);
  assert.equal(warning([['16:15', 150]], '2026-10-06', 16), false);
});
test('summer, weekend, closures and current time use the real calendar', () => {
  assert.equal(warning([['19:30', 2], ['19:45', 2], ['20:00', 2]], '2026-07-06'), false);
  assert.equal(warning([['17:15', 2], ['17:30', 2], ['17:45', 2]], '2026-10-10'), true);
  assert.equal(warning([['17:30', 2], ['17:45', 2], ['18:00', 2]], '2026-10-10'), false);
  assert.equal(warning([['10:00', 2], ['10:15', 2], ['10:30', 2]], '2026-08-24'), false);
  assert.equal(warning([['10:00', 150]], '2026-08-24'), false);
  assert.equal(warning([['16:00', 2], ['16:15', 2], ['16:30', 2]], '2026-10-06', 16.25), false);
});
