from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
rows=[]
with (root/'data/x5_quarterly.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f): rows.append({'period':r['period'],'revenue':float(r['revenue']),'gross_profit':float(r['gross_profit'])})
result=json.loads((root/'results/research.json').read_text())
provenance=json.loads((root/'data/provenance.json').read_text())
html=(root/'web/index.html').read_text()
html=html.replace('<script>', '<script>\nconst DATA='+json.dumps(rows)+';\nconst RESEARCH='+json.dumps(result,ensure_ascii=False)+';\nconst PROVENANCE='+json.dumps(provenance,ensure_ascii=False)+';\n'+(root/'web/math.js').read_text()+'''\nasync function localApi(path,opts){try{let data;if(path==='/api/data')data={rows:structuredClone(DATA),research:RESEARCH};else if(path==='/api/provenance')data=PROVENANCE;else data=localForecast(JSON.parse(opts.body),DATA,RESEARCH);return{ok:true,json:async()=>data}}catch(e){return{ok:false,json:async()=>({error:e.message})}}}\n''')
html=html.replace("fetch('/api/", "localApi('/api/")
html=html.replace('href="/data.csv" download="x5_quarterly.csv"','href="#" id="downloadData"')
html=html.replace("$('#run').onclick=run;", "$('#downloadData').onclick=e=>{e.preventDefault();downloadCSV('period,revenue,gross_profit\\n'+DATA.map(r=>[r.period,r.revenue,r.gross_profit].join(',')).join('\\n'),'x5_quarterly.csv')};$('#run').onclick=run;")
html=html.replace('Локальное приложение','Веб-приложение · GitHub Pages')
(root/'index.html').write_text(html,encoding='utf-8')
(root/'START.html').write_text(html,encoding='utf-8')

print('index.html and START.html created; no build dependencies')
