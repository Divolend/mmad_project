const fs=require('fs');const assert=require('assert');
const {modelForecast,validateData}=require('../web/math.js');
const goldens=JSON.parse(fs.readFileSync(__dirname+'/goldens.json','utf8'));
let max=0;
for(const g of goldens){const actual=modelForecast(g.values,g.model,g.params,4,g.startQuarter);actual.forEach((v,i)=>{const error=Math.abs(v-g.expected[i]);max=Math.max(max,error);assert(error<1e-7,`${g.model} ${i}: ${error}`)})}
console.log(`16 model/series cases, 64 forecasts match Python. Max absolute difference: ${max} billion RUB`);

// Invalid uploads must be rejected before they can replace the active dataset.
const {parseCSV,localForecast}=require('../web/math.js');
const data=parseCSV(fs.readFileSync(__dirname+'/../data/x5_quarterly.csv','utf8'));
const research=JSON.parse(fs.readFileSync(__dirname+'/../results/research.json','utf8'));
assert.equal(data.length,53);
assert.equal(parseCSV('\ufeff'+fs.readFileSync(__dirname+'/../data/x5_quarterly.csv','utf8').replace(/\r?\n/g,'\r\n')).length,53);
const csv='period,revenue,gross_profit\n'+data.map(r=>[r.period,r.revenue,r.gross_profit].join(',')).join('\n');
for(const bad of [csv.replace(String(data[0].revenue)+',','112,554,'),csv.replace(String(data[0].revenue)+',','NaN,'),csv.replace('2011Q2','2011Q1'),csv.replace('period,revenue,gross_profit','period;revenue;gross_profit'),csv.replace(String(data[0].revenue)+',','0x10,')])assert.throws(()=>parseCSV(bad));
for(const rows of [[],null,[...data.slice(0,27)],[...data.slice(0,52),null],data.map((r,i)=>i? r:{...r,revenue:true}),data.map((r,i)=>i? r:{...r,gross_profit:0})])assert.throws(()=>validateData(rows));
for(const body of [{rows:[]},{rows:null},{horizon:1.5},{horizon:0},{horizon:17},{horizon:null},{shock:-1},{shock:31},{shock:Infinity},{shock:null},{target:'profit'},{model:'unknown'}])assert.throws(()=>localForecast(body,data,research));
for(const model of ['seasonal_naive','seasonal_growth','ridge','kernel_ridge']){
 const result=localForecast({target:'revenue',model,horizon:4,shock:10},data,research);
 assert.equal(result.forecast[0].period,'2024Q2');assert.equal(result.forecast[3].period,'2025Q1');
 assert.ok(result.original_dataset);
 for(const row of result.forecast){assert.ok(Number.isFinite(row.point)&&row.point>0);assert.equal(row.stress_minus,row.point*.9);assert.equal(row.stress_plus,row.point*1.1);}
}
const custom=data.slice(1).map(r=>({...r,revenue:r.revenue*1.01}));
const result=localForecast({rows:custom,model:'kernel_ridge'},data,research);
assert.ok(!result.original_dataset);assert.deepEqual(result.params,{alpha:.1,gamma:.05});
assert.throws(()=>modelForecast([1e306,...Array(19).fill(1e306),...Array(4).fill(1e307),...Array(4).fill(1e308)],'seasonal_growth',{},1));
for(const model of ['seasonal_naive','seasonal_growth','ridge','kernel_ridge'])assert.ok(modelForecast(Array(32).fill(17),model,{},4).every(v=>Math.abs(v-17)<1e-10));
console.log('CSV parsing, invalid requests, custom rows, overflow and constant-series checks passed.');
