"""Build the self-contained Pages/offline program, using standard-library Python."""
from pathlib import Path
import csv
import json

root = Path(__file__).resolve().parent
with (root/'data/x5_quarterly.csv').open(encoding='utf-8-sig', newline='') as f:
    rows = [{'period':r['period'], 'revenue':float(r['revenue']), 'gross_profit':float(r['gross_profit'])} for r in csv.DictReader(f)]
research = json.loads((root/'results/research.json').read_text(encoding='utf-8'))
provenance = json.loads((root/'data/provenance.json').read_text(encoding='utf-8'))
html = (root/'web/index.html').read_text(encoding='utf-8')
api = """
async function localApi(path, opts) {
  try {
    let data;
    if (path === '/api/data') data = {rows:structuredClone(DATA), research:RESEARCH};
    else if (path === '/api/provenance') data = PROVENANCE;
    else if (path === '/api/predict') data = localForecast(JSON.parse(opts.body), DATA, RESEARCH);
    else throw Error('Неизвестный маршрут');
    return {ok:true, json:async () => data};
  } catch (e) { return {ok:false, json:async () => ({error:e.message})}; }
}
"""
def inline_json(value):
    # Keep data strings from terminating an inline script accidentally.
    return json.dumps(value, ensure_ascii=False).replace('<', '\\u003c')
math_bundle = ('const DATA=' + inline_json(rows) + ';\nconst RESEARCH=' + inline_json(research)
               + ';\nconst PROVENANCE=' + inline_json(provenance) + ';\n'
               + (root/'web/math.js').read_text(encoding='utf-8') + api)
assert html.count('<script src="/math.js"></script>') == 1
html = html.replace('<script src="/math.js"></script>', '<script>\n' + math_bundle + '\n</script>')
html = html.replace("fetch('/api/", "localApi('/api/")
html = html.replace('href="/data.csv"', 'href="#"')
html = html.replace('Локальное приложение', 'Автономное веб-приложение')
for filename in ['index.html', 'START.html']:
    (root/filename).write_text(html, encoding='utf-8')
print('index.html and START.html created; no build dependencies')
