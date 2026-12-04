"""Local-only research interface. Run: python server.py"""
import csv, io, json, math, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from forecast import ROOT, LABELS, MODELS, MAX_FORECAST_HORIZON, load_data, predict

def validate_rows(rows):
    if not isinstance(rows,list) or not 28<=len(rows)<=500:
        raise ValueError('Нужно от 28 до 500 кварталов.')
    result=[]; previous=None
    for r in rows:
        if not isinstance(r,dict) or not all(k in r for k in ['period',*LABELS]):
            raise ValueError('Каждая строка должна содержать period, revenue и gross_profit.')
        period=r['period']
        if not isinstance(period,str):
            raise ValueError('Формат периода: 2024Q1.')
        if len(period)!=6 or period[4]!='Q' or not period[:4].isdigit() or period[-1] not in '1234':
            raise ValueError('Формат периода: 2024Q1.')
        code=int(period[:4])*4+int(period[-1])-1
        if previous is not None and code!=previous+1:
            raise ValueError('В CSV есть пропуск, повтор или нарушен порядок кварталов.')
        previous=code; item={'period':period}
        for key in LABELS:
            if isinstance(r[key],bool) or r[key] is None:
                raise ValueError('Показатели должны быть конечными положительными числами, млрд руб.')
            try: value=float(r[key])
            except (TypeError,ValueError):
                raise ValueError('Показатели должны быть конечными положительными числами, млрд руб.') from None
            if not math.isfinite(value) or value<=0:
                raise ValueError('Показатели должны быть конечными положительными числами, млрд руб.')
            item[key]=value
        result.append(item)
    return result

def forecast_request(body):
    if not isinstance(body,dict):
        raise ValueError('Запрос должен быть объектом с параметрами прогноза.')
    rows=validate_rows(body['rows'] if 'rows' in body else load_data())
    target=body.get('target','revenue'); model=body.get('model','ridge')
    if target not in LABELS or model not in MODELS:
        raise ValueError('Неизвестный показатель или модель.')
    period=body.get('forecast_period','next')
    if period is None: period='next'
    if period not in ('next','2026','2027','2026-2027'):
        raise ValueError('Выберите ближайшие кварталы, 2026, 2027 или 2026–2027 годы.')
    last=int(rows[-1]['period'][:4])*4+int(rows[-1]['period'][-1])-1
    start=last+1
    horizon=body.get('horizon',4)
    if period!='next':
        first_year=2026 if period=='2026-2027' else int(period)
        last_year=2027 if period=='2026-2027' else first_year
        start=max(start,first_year*4)
        end=last_year*4+3
        if end<=last:
            raise ValueError('В выбранном году уже есть все факты. Выберите более поздний период.')
        horizon=end-last
    if isinstance(horizon,bool) or not isinstance(horizon,int) or not 1<=horizon<=MAX_FORECAST_HORIZON:
        raise ValueError('Горизонт от 1 до 16 кварталов. Для выбранного года загрузите более свежий ряд CSV.')
    if last+horizon>9999*4+3:
        raise ValueError('Прогноз выходит за допустимый диапазон календаря.')
    if isinstance(body.get('shock',5),bool) or body.get('shock',5) is None:
        raise ValueError('Стресс от 0 до 30%.')
    shock=float(body.get('shock',5))
    if not math.isfinite(shock) or not 0<=shock<=30: raise ValueError('Стресс от 0 до 30%.')
    research=json.loads((ROOT/'results/research.json').read_text(encoding='utf-8'))
    original=rows==load_data()
    params=research['targets'][target]['models'][model]['params'] if original else {'alpha':0.1,'gamma':0.05}
    values=[r[target] for r in rows]
    predictions=predict(values,model,params,horizon,int(rows[0]['period'][-1]))
    future=[]
    for h,p in enumerate(predictions,1):
        code=last+h
        if not math.isfinite(p*(1+shock/100)):
            raise ValueError('Стресс-прогноз выходит за допустимый числовой диапазон.')
        future.append({'period':f'{code//4}Q{code%4+1}','point':p,'stress_minus':p*(1-shock/100),'stress_plus':p*(1+shock/100),'step':h})
    return {'rows':rows,'forecast':future,'params':params,'original_dataset':original,'shock':shock,
            'selected_forecast':[r for r in future if int(r['period'][:4])*4+int(r['period'][-1])-1>=start],
            'forecast_period':period,'horizon':horizon,'long_horizon':horizon>4,
            'selection_start':f'{start//4}Q{start%4+1}',
            'selection_end':future[-1]['period'],
            'notice':'Дальний сценарный прогноз: точность на горизонтах более 4 кварталов не проверена. Метрики исследования X5 к этому горизонту не относятся.' if horizon>4 else ''}

class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,mime='application/json; charset=utf-8'):
        raw=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status); self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(raw))); self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/': return self.send(200,(ROOT/'web/index.html').read_bytes(),'text/html; charset=utf-8')
        if path=='/math.js': return self.send(200,(ROOT/'web/math.js').read_bytes(),'text/javascript; charset=utf-8')
        if path=='/api/data': return self.send(200,{'rows':load_data(),'research':json.loads((ROOT/'results/research.json').read_text(encoding='utf-8'))})
        if path=='/api/provenance': return self.send(200,json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8')))
        if path=='/data.csv': return self.send(200,(ROOT/'data/x5_quarterly.csv').read_bytes(),'text/csv; charset=utf-8')
        return self.send(404,{'error':'Страница не найдена'})
    def do_POST(self):
        if self.path!='/api/predict': return self.send(404,{'error':'Маршрут не найден'})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=200000: raise ValueError('Недопустимый размер запроса.')
            body=json.loads(self.rfile.read(length))
            self.send(200,forecast_request(body))
        except (ValueError,TypeError,KeyError,OverflowError,np.linalg.LinAlgError) as e:
            self.send(400,{'error':str(e)})
    def log_message(self,fmt,*args): pass

if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
    print(f'Откройте http://127.0.0.1:{port} . Остановка: Ctrl+C',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
