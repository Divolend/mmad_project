const fs = require('node:fs');
const assert = require('node:assert/strict');
const {localForecast, parseCSV, modelForecast} = require('../web/math.js');
const data = parseCSV(fs.readFileSync(__dirname+'/../data/x5_quarterly.csv','utf8'));
const research = JSON.parse(fs.readFileSync(__dirname+'/../results/research.json','utf8'));
for (const target of ['revenue','gross_profit']) {
  for (const model of ['seasonal_naive','seasonal_growth','ridge','kernel_ridge']) {
    const full = localForecast({target,model,horizon:16,shock:10},data,research);
    assert.equal(full.forecast.at(-1).period,'2028Q1');
    for (const [period,first,last,count,horizon] of [
      ['2026','2026Q1','2026Q4',4,11],
      ['2027','2027Q1','2027Q4',4,15],
      ['2026-2027','2026Q1','2027Q4',8,15]
    ]) {
      const out = localForecast({target,model,forecast_period:period,shock:10},data,research);
      assert.deepEqual(out.forecast,full.forecast.slice(0,horizon));
      assert.equal(out.selected_forecast.length,count);
      assert.equal(out.selected_forecast[0].period,first);
      assert.equal(out.selected_forecast.at(-1).period,last);
      assert.ok(out.long_horizon && out.notice);
      for (const r of out.selected_forecast) {
        assert.ok(Number.isFinite(r.point) && r.point>0);
        assert.equal(r.stress_minus,r.point*.9);
        assert.equal(r.stress_plus,r.point*1.1);
      }
    }
    const old = localForecast({target,model,horizon:4,shock:10},data,research);
    assert.deepEqual(old.forecast,full.forecast.slice(0,4));
    assert.ok(!old.long_horizon && !old.notice);
  }
}
const recent=data.map(r=>{
  const c=Number(r.period.slice(0,4))*4+Number(r.period.at(-1))-1+10;
  return {...r,period:Math.floor(c/4)+'Q'+(c%4+1)};
});
const partial=localForecast({rows:recent,forecast_period:'2026'},data,research);
assert.deepEqual(partial.selected_forecast.map(r=>r.period),['2026Q4']);
assert.equal(partial.long_horizon,false);
const nextYear=localForecast({rows:recent,forecast_period:'2027'},data,research);
assert.equal(nextYear.horizon,5);
assert.equal(nextYear.selected_forecast.length,4);
assert.equal(nextYear.selected_forecast[0].step,2);
for (const period of ['2030',2027,false,[],{}]) assert.throws(()=>localForecast({forecast_period:period},data,research));
assert.throws(()=>localForecast({rows:data.slice(0,28),forecast_period:'2027'},data,research));
assert.throws(()=>localForecast({rows:recent,forecast_period:'2025'},data,research));
for (const horizon of [0,17,1.5,true,null]) assert.throws(()=>modelForecast(data.map(r=>r.revenue),'ridge',{},horizon));
const seasonal=i=>10*1.03**i*[1,1.1,.95,1.2][i%4];
modelForecast(Array.from({length:40},(_,i)=>seasonal(i)),'seasonal_growth',{},16)
  .forEach((value,i)=>assert.ok(Math.abs(value-seasonal(40+i))<1e-9));
console.log('2026/2027 selections, intermediate recursion, recent CSV facts, range guards and 16-quarter growth checks passed.');
