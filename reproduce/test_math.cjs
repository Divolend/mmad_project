const fs=require('fs');const assert=require('assert');
const {modelForecast,validateData}=require('../web/math.js');
const goldens=JSON.parse(fs.readFileSync(__dirname+'/goldens.json','utf8'));
let max=0;
for(const g of goldens){const actual=modelForecast(g.values,g.model,g.params,4,g.startQuarter);actual.forEach((v,i)=>{const error=Math.abs(v-g.expected[i]);max=Math.max(max,error);assert(error<1e-7,`${g.model} ${i}: ${error}`)})}
console.log(`16 model/series cases, 64 forecasts match Python. Max absolute difference: ${max} billion RUB`);
