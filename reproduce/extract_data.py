import csv, hashlib, json, re, shutil
from pathlib import Path
import openpyxl
root=Path(__file__).resolve().parents[1]
source=root/'data/x5_source.xlsx'
w=openpyxl.load_workbook(source,data_only=True,read_only=True)
s=w['Profit and Loss']; rows=[]; provenance=[]
for c in range(23,76):
    label=str(s.cell(5,c).value)
    match=re.fullmatch(r'Q([1-4]) (20\d\d)',label)
    assert match, (c,label)
    quarter,year=map(int,match.groups()); record={'period':f'{year}Q{quarter}'}
    assert s.cell(4,c).value=='IAS 17'
    for key,r in [('revenue',6),('gross_profit',8)]:
        record[key]=float(s.cell(r,c).value)/1000
        provenance.append({'period':record['period'],'indicator':key,'sheet':s.title,'cell':s.cell(r,c).coordinate,
                           'source_value_million_rub':s.cell(r,c).value,'value_billion_rub':record[key]})
    rows.append(record)
assert len(rows)==53 and rows[0]['period']=='2011Q1' and rows[-1]['period']=='2024Q1'
checks=[]
for year in range(2011,2024):
    c=year-2011+4
    for key,r in [('revenue',6),('gross_profit',8)]:
        annual=float(s.cell(r,c).value)/1000
        total=sum(x[key] for x in rows if x['period'].startswith(str(year)))
        checks.append({'year':year,'indicator':key,'annual':annual,'quarter_sum':total,'difference':total-annual})
        assert abs(total-annual)<0.002, (year,key,total,annual)
with (root/'data/x5_quarterly.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['period','revenue','gross_profit']); writer.writeheader(); writer.writerows(rows)
metadata={'publisher':'X5 Group','source_url':'https://www.x5.ru/wp-content/uploads/2025/05/financial_and_operating_results_q1_2024.xlsx',
          'landing_url':'https://www.x5.ru/ru/investors/financial-and-operational-results/','access_date':'2026-12-03',
          'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'bytes':source.stat().st_size,
          'scope':'X5 Retail Group N.V. 2011Q1–2024Q1, comparable IAS 17 columns as labelled by publisher',
          'units':'billion nominal RUB','provenance':provenance,'annual_reconciliation':checks,
          'limitation':'Retrospective revised dataset. Publication vintages not reconstructed. Not a real-time trading experiment.'}
(root/'data/provenance.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
# Preserve the original source unchanged
print('53 quarters, 106 values; annual reconciliation passed for 26 totals')
