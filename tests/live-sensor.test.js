const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const sensor=require('../api/_sensor');

async function live({count=225,cached=null}={}) {
  let writes=[],historyQueries=0;
  const sb={from:table=>{
    if(table==='capacity_log') {historyQueries++; throw new Error('high readings should not query history');}
    const q={select:()=>q,eq:()=>q,maybeSingle:async()=>({data:cached,error:null}),
      upsert:async value=>{writes.push(value);return {error:null};}};
    return q;
  }};
  const context=vm.createContext({module:{exports:{}},Date,process:{env:{}},console,
    require:path=>{
      if(path==='@supabase/supabase-js')return {createClient:()=>sb};
      if(path==='./_sensor')return sensor;
      if(path==='./_density')return {readDensity:async()=>count};
      throw new Error(path);
    }});
  vm.runInContext(fs.readFileSync(require.resolve('../api/live-capacity'),'utf8'),context);
  const res={setHeader(){},status(code){this.code=code;return this;},json(body){this.body=body;return this;}};
  await context.module.exports({method:'GET'},res);
  return {res,writes,historyQueries};
}
test('live high count is flagged and cached as invalid immediately',async()=>{
  const {res,writes,historyQueries}=await live();
  assert.equal(res.code,200);assert.equal(res.body.capacity_pct,150);
  assert.equal(res.body.sensor_ok,false);assert.equal(writes[0].sensor_ok,false);
  assert.equal(historyQueries,0);
});
test('pre-existing high cached reading cannot be served as healthy',async()=>{
  const {res,writes}=await live({cached:{capacity_pct:150,recorded_at:new Date().toISOString(),sensor_ok:true}});
  assert.equal(res.body.source,'cache');assert.equal(res.body.sensor_ok,false);
  assert.equal(writes.length,0);
});
test('below high cutoff recovers on a fresh live reading',async()=>{
  const {res}=await live({count:224});assert.equal(res.body.sensor_ok,true);
});
