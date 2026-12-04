"""Reproducible quarterly forecasting. Python 3.10+ and NumPy only."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = {'revenue': 'Выручка', 'gross_profit': 'Валовая прибыль'}
MODELS = ['seasonal_naive', 'seasonal_growth', 'ridge', 'kernel_ridge']
MAX_FORECAST_HORIZON = 16
NAMES = {'seasonal_naive': 'Сезонный наивный', 'seasonal_growth': 'Сезонный с ростом', 'ridge': 'Гребневая регрессия', 'kernel_ridge': 'Ядерная регрессия'}
FEATURES = ['Рост год к году: лаг 1', 'Рост год к году: лаг 2', 'Рост год к году: лаг 4', 'Средний рост за 4 квартала', 'Синус квартала', 'Косинус квартала']

def load_data(path=None):
    with open(path or ROOT/'data/x5_quarterly.csv', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 28:
        raise ValueError('Нужно не менее 28 последовательных кварталов.')
    for i, r in enumerate(rows):
        year, quarter = r['period'].split('Q')
        code = int(year)*4+int(quarter)-1
        if int(quarter) not in range(1,5):
            raise ValueError('Квартал должен быть от 1 до 4.')
        if i and code != previous+1:
            raise ValueError('Кварталы должны идти подряд, без пропусков и повторений.')
        previous = code
        for key in LABELS:
            r[key] = float(r[key])
            if not np.isfinite(r[key]) or r[key] <= 0:
                raise ValueError('Показатели должны быть конечными положительными числами, млрд руб.')
    return rows

def features(log_values, t, quarter):
    # Every input at target t is strictly earlier than t.
    g = log_values[4:] - log_values[:-4]
    j = t-4
    return np.array([g[j-1],g[j-2],g[j-4],g[j-4:j].mean(),
                     math.sin(2*math.pi*quarter/4), math.cos(2*math.pi*quarter/4)])

def training(values, start_quarter):
    z=np.log(values)
    X=np.array([features(z,t,(start_quarter-1+t)%4+1) for t in range(8,len(z))])
    target=z[8:]-z[4:-4]
    return X,target

def fit(values, model, params=None, start_quarter=1):
    params=params or {}
    a=np.asarray(values,dtype=float)
    if a.ndim != 1 or len(a)<12 or np.any(a<=0) or not np.all(np.isfinite(a)):
        raise ValueError('Для модели нужны положительные значения минимум за 12 кварталов.')
    if isinstance(start_quarter, bool) or start_quarter not in (1, 2, 3, 4):
        raise ValueError('Начальный квартал должен быть от 1 до 4.')
    result={'model':model,'values':a,'start_quarter':start_quarter}
    if model in ['seasonal_naive','seasonal_growth']:
        return result
    if model not in MODELS:
        raise ValueError('Неизвестная модель.')
    X,y=training(a,start_quarter)
    mu=X.mean(0); scale=X.std(0); scale[scale<1e-10]=1
    X=(X-mu)/scale
    result.update(mu=mu,scale=scale,mean=float(y.mean()))
    centered=y-y.mean()
    alpha=float(params.get('alpha',1.0))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Параметр α должен быть конечным положительным числом.')
    if model=='ridge':
        result['beta']=np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@centered)
    else:
        gamma=float(params.get('gamma',0.2))
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError('Параметр γ должен быть конечным положительным числом.')
        K=np.exp(-gamma*((X[:,None,:]-X[None,:,:])**2).sum(2))
        result.update(X=X,gamma=gamma,weights=np.linalg.solve(K+alpha*np.eye(len(X)),centered))
    return result

def next_value(fitted, history):
    a=np.asarray(history,dtype=float); z=np.log(a)
    model=fitted['model']
    if model=='seasonal_naive':
        g=0.
    elif model=='seasonal_growth':
        g=float(np.median(z[-4:]-z[-8:-4]))
    else:
        q=(fitted['start_quarter']-1+len(a))%4+1
        x=(features(z,len(a),q)-fitted['mu'])/fitted['scale']
        if model=='ridge':
            g=float(fitted['mean']+x@fitted['beta'])
        else:
            kernel=np.exp(-fitted['gamma']*((fitted['X']-x)**2).sum(1))
            g=float(fitted['mean']+kernel@fitted['weights'])
    # A numerical guard, not a fitted economic constraint.
    if not math.isfinite(g) or abs(g)>5:
        raise ValueError('Модель дала неустойчивый прогноз. Проверьте ряд.')
    log_value = math.log(float(a[-4])) + g
    if log_value > math.log(np.finfo(float).max):
        raise ValueError('Прогноз выходит за допустимый числовой диапазон.')
    value = float(a[-4]) * math.exp(g)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Прогноз выходит за допустимый числовой диапазон.')
    return value

def predict(values, model, params=None, horizon=1, start_quarter=1):
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= MAX_FORECAST_HORIZON:
        raise ValueError('Горизонт должен быть от 1 до 16 кварталов.')
    fitted=fit(values,model,params,start_quarter)
    history=list(values); out=[]
    for _ in range(horizon):
        value=next_value(fitted,history); out.append(value); history.append(value)
    return out

def metrics(records):
    y=np.array([r['actual'] for r in records]); p=np.array([r['prediction'] for r in records])
    error=y-p
    return {'MAE':float(np.abs(error).mean()),'RMSE':float(np.sqrt((error**2).mean())),
            'sMAPE':float((200*np.abs(error)/(np.abs(y)+np.abs(p))).mean()),
            'MASE':float(np.mean([abs(r['actual']-r['prediction'])/r['scale'] for r in records]))}

def backtest(values, periods, model, params, origins, horizon=1):
    out=[]; q=int(periods[0][-1])
    for origin in origins:
        if origin+horizon>len(values): continue
        predictions=predict(values[:origin],model,params,horizon,q)
        scale=float(np.abs(np.array(values[4:origin])-values[:origin-4]).mean())
        for h,p in enumerate(predictions,1):
            out.append({'origin':periods[origin-1],'period':periods[origin+h-1],'horizon':h,
                        'actual':float(values[origin+h-1]),'prediction':p,'scale':scale,
                        'log_error':float(math.log(values[origin+h-1]/p))})
    return out

def candidates(model):
    if model=='ridge': return [{'alpha':a} for a in [0.1,1.,10.,100.]]
    if model=='kernel_ridge': return [{'alpha':a,'gamma':g} for a in [0.01,0.1,1.] for g in [0.05,0.2,1.]]
    return [{}]

def empirical_radius(records, coverage=0.8):
    errors=sorted(abs(r['log_error']) for r in records)
    k=min(len(errors),math.ceil((len(errors)+1)*coverage))
    return float(errors[k-1])

def run_research(rows):
    periods=[r['period'] for r in rows]
    # Fixed retrospective protocol. 2018-2020 selects models, 2021+ tests them.
    validation=[i for i,p in enumerate(periods) if '2018Q1'<=p<='2020Q4']
    test=[i for i,p in enumerate(periods) if p>='2021Q1']
    if not validation or min(validation)<24 or not test:
        raise ValueError('Исследование рассчитано на ряд X5 2011Q1–2024Q1. Для другого ряда используйте прогноз в интерфейсе.')
    result={'protocol':{'validation':'2018Q1–2020Q4','test':'2021Q1–2024Q1','horizon':1,
                        'selection':'minimum validation sMAPE','data_cutoff':periods[-1]},'targets':{}}
    for target in LABELS:
        values=np.array([r[target] for r in rows])
        models={}; val_records={}
        for model in MODELS:
            trials=[]
            for params in candidates(model):
                records=backtest(values,periods,model,params,validation)
                trials.append((metrics(records)['sMAPE'],params,records))
            score,params,records=min(trials,key=lambda item:item[0])
            val_records[model]=records
            test_records=backtest(values,periods,model,params,test)
            models[model]={'params':params,'validation':metrics(records),'test':metrics(test_records),'test_records':test_records}
        selected=min(MODELS,key=lambda m:models[m]['validation']['sMAPE'])
        params=models[selected]['params']
        # Multi-step intervals use only validation outcomes through 2020Q4.
        radii={}
        for h in range(1,5):
            origins=[i for i in validation if i+h-1<=max(validation)]
            rec=[r for r in backtest(values,periods,selected,params,origins,h) if r['horizon']==h]
            radii[h]=empirical_radius(rec)
        forecast=predict(values,selected,params,4,int(periods[0][-1]))
        last=int(periods[-1][:4])*4+int(periods[-1][-1])-1
        future=[]
        for h,p in enumerate(forecast,1):
            code=last+h
            future.append({'period':f'{code//4}Q{code%4+1}','point':p,
                           'lower80':p*math.exp(-radii[h]),'upper80':p*math.exp(radii[h]),
                           'stress_minus5':p*0.95,'stress_plus5':p*1.05})
        coverage=float(np.mean([abs(r['log_error'])<=radii[1] for r in models[selected]['test_records']]))
        fixed=[]
        for year in [2021,2022,2023]:
            i=periods.index(f'{year}Q1')
            rec=backtest(values,periods,selected,params,[i],4)
            fixed.append({'year':year,**metrics(rec)})
        fitted=fit(values,'ridge',models['ridge']['params'])
        result['targets'][target]={'label':LABELS[target],'selected':selected,'models':models,'forecast':future,
                                   'radius80':radii,'coverage80_test':coverage,'fixed_origin':fixed,
                                   'ridge_beta':fitted['beta'].tolist(),'ridge_mean':fitted['mean'],
                                   'ridge_mu':fitted['mu'].tolist(),'ridge_scale':fitted['scale'].tolist()}
    return result

def main():
    rows=load_data(); result=run_research(rows)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/research.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    # Keep every exported table in sync with the same completed experiment.
    metric_fields = ['indicator','model','selected','validation_smape','test_mae_billion_rub',
                     'test_rmse_billion_rub','test_smape','test_mase']
    forecast_fields = ['indicator','origin','period','point_billion_rub','lower_empirical80',
                       'upper_empirical80','stress_minus5','stress_plus5']
    with (ROOT/'results/metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=metric_fields);writer.writeheader()
        for target,r in result['targets'].items():
            for model,m in r['models'].items():
                writer.writerow(dict(zip(metric_fields,[target,model,model==r['selected'],
                    m['validation']['sMAPE'],m['test']['MAE'],m['test']['RMSE'],m['test']['sMAPE'],m['test']['MASE']])))
    with (ROOT/'results/forecast.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=forecast_fields);writer.writeheader()
        for target,r in result['targets'].items():
            for row in r['forecast']:
                writer.writerow(dict(zip(forecast_fields,[target,rows[-1]['period'],row['period'],row['point'],
                    row['lower80'],row['upper80'],row['stress_minus5'],row['stress_plus5']])))
    for target,r in result['targets'].items():
        print(target,'selected:',r['selected'])
        for model,m in r['models'].items(): print(model,m['params'],'validation',round(m['validation']['sMAPE'],3),'test',m['test'])
        print('coverage',r['coverage80_test'],'forecast',r['forecast'])

if __name__=='__main__': main()
