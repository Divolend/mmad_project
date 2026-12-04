import math, unittest, copy
import numpy as np
from forecast import load_data, predict, fit, training, backtest, run_research, MODELS
from server import validate_rows, forecast_request

class ForecastTests(unittest.TestCase):
    def test_constant_growth(self):
        a=[10*1.03**i*[1,1.1,.95,1.2][i%4] for i in range(40)]
        expected=[10*1.03**i*[1,1.1,.95,1.2][i%4] for i in range(40,44)]
        np.testing.assert_allclose(predict(a,'seasonal_growth',horizon=4),expected,rtol=1e-12)
    def test_no_future_information(self):
        rows=load_data(); y=np.array([r['revenue'] for r in rows]); periods=[r['period'] for r in rows]
        before=backtest(y,periods,'ridge',{'alpha':.1},[40])[0]['prediction']
        y[40:]*=10
        after=backtest(y,periods,'ridge',{'alpha':.1},[40])[0]['prediction']
        self.assertEqual(before,after)
    def test_ridge_normal_equation(self):
        y=np.array([r['revenue'] for r in load_data()]); f=fit(y,'ridge',{'alpha':.1})
        X,t=training(y,1); X=(X-f['mu'])/f['scale']
        residual=(X.T@X+.1*np.eye(6))@f['beta']-X.T@(t-t.mean())
        self.assertLess(float(np.max(abs(residual))),1e-10)
    def test_source_controls(self):
        rows=load_data(); self.assertEqual(len(rows),53)
        self.assertAlmostEqual(sum(r['revenue'] for r in rows if r['period'].startswith('2023')),3145.859,places=6)
        self.assertAlmostEqual(rows[-1]['revenue'],886.220,places=6)
    def test_upload_invalid(self):
        rows=load_data(); rows[1]['period']=rows[0]['period']
        with self.assertRaises(ValueError): validate_rows(rows)
        rows=load_data(); rows[0]['revenue']=float('nan')
        with self.assertRaises(ValueError): validate_rows(rows)
    def test_upload_valid_non_january_start(self):
        rows=load_data()[1:]; out=forecast_request({'rows':rows,'model':'kernel_ridge','horizon':4})
        self.assertEqual(out['forecast'][0]['period'],'2024Q2')
        self.assertTrue(all(x['point']>0 for x in out['forecast']))
    def test_stress_is_separate(self):
        out=forecast_request({'shock':10,'horizon':1})['forecast'][0]
        self.assertAlmostEqual(out['stress_minus'],out['point']*.9)
        self.assertNotIn('lower80',out)

    def test_constant_series_all_models(self):
        for model in MODELS:
            with self.subTest(model=model):
                np.testing.assert_allclose(predict([17.0]*32,model,horizon=4),[17.0]*4,atol=1e-12)

    def test_kernel_system_and_prediction(self):
        values=np.array([r['gross_profit'] for r in load_data()])
        f=fit(values,'kernel_ridge',{'alpha':.1,'gamma':.05})
        X,target=training(values,1); X=(X-f['mu'])/f['scale']
        K=np.exp(-.05*((X[:,None,:]-X[None,:,:])**2).sum(2))
        np.testing.assert_allclose((K+.1*np.eye(len(X)))@f['weights'],target-target.mean(),atol=1e-11)

    def test_all_models_ignore_future_suffix(self):
        rows=load_data(); y=np.array([r['revenue'] for r in rows]); periods=[r['period'] for r in rows]
        for model in MODELS:
            before=backtest(y,periods,model,{'alpha':.1,'gamma':.05},[40],4)
            changed=y.copy();changed[40:]*=2
            after=backtest(changed,periods,model,{'alpha':.1,'gamma':.05},[40],4)
            self.assertEqual([r['prediction'] for r in before],[r['prediction'] for r in after])

    def test_selection_does_not_use_control_values(self):
        rows=load_data(); before=run_research(rows)
        changed=copy.deepcopy(rows)
        for i in range(40,len(changed)):
            for k in ['revenue','gross_profit']: changed[i][k]*=1.03
        after=run_research(changed)
        for k in ['revenue','gross_profit']:
            self.assertEqual(before['targets'][k]['selected'],after['targets'][k]['selected'])
            for m in MODELS:
                self.assertEqual(before['targets'][k]['models'][m]['params'],after['targets'][k]['models'][m]['params'])
                self.assertEqual(before['targets'][k]['models'][m]['validation'],after['targets'][k]['models'][m]['validation'])
            self.assertEqual(before['targets'][k]['radius80'],after['targets'][k]['radius80'])

    def test_request_rejects_empty_rows_and_bad_parameters(self):
        cases=[{'rows':[]},{'rows':None},{'horizon':1.5},{'horizon':True},{'horizon':0},
               {'horizon':17},{'shock':float('inf')},{'shock':-1},{'shock':31},{'shock':True},
               {'target':'profit'},{'model':'unknown'},[],None]
        for body in cases:
            with self.subTest(body=body),self.assertRaises((ValueError,TypeError)):
                forecast_request(body)

    def test_missing_fields_and_invalid_values(self):
        for item in [None,{}, {'period':'2024Q5','revenue':1,'gross_profit':1},
                     {'period':'2024Q1','revenue':True,'gross_profit':1},
                     {'period':'2024Q1','revenue':None,'gross_profit':1}]:
            rows=load_data();rows[0]=item
            with self.subTest(item=item),self.assertRaises(ValueError):validate_rows(rows)
        with self.assertRaises(ValueError): validate_rows(load_data()[:27])

    def test_invalid_regularization_and_horizon(self):
        values=[r['revenue'] for r in load_data()]
        for params in [{'alpha':0},{'alpha':-1},{'alpha':float('nan')},{'gamma':-1}]:
            with self.subTest(params=params),self.assertRaises(ValueError):
                predict(values,'kernel_ridge',params)
        for h in [True,1.5,0,17]:
            with self.subTest(h=h),self.assertRaises(ValueError):predict(values,'ridge',horizon=h)

    def test_numeric_overflow_is_rejected(self):
        values=[1e306]*20+[1e307]*4+[1e308]*4
        with self.assertRaises(ValueError):predict(values,'seasonal_growth')

    def test_calendar_forecasts_for_2026_and_2027(self):
        for target in ['revenue','gross_profit']:
            for model in MODELS:
                full=forecast_request({'target':target,'model':model,'horizon':16})
                for period,first,last,count,horizon in [
                    ('2026','2026Q1','2026Q4',4,11),
                    ('2027','2027Q1','2027Q4',4,15),
                    ('2026-2027','2026Q1','2027Q4',8,15)]:
                    with self.subTest(target=target,model=model,period=period):
                        out=forecast_request({'target':target,'model':model,'forecast_period':period})
                        self.assertEqual(len(out['forecast']),horizon)
                        self.assertEqual(out['forecast'],full['forecast'][:horizon])
                        selected=out['selected_forecast']
                        self.assertEqual(len(selected),count)
                        self.assertEqual(selected[0]['period'],first)
                        self.assertEqual(selected[-1]['period'],last)
                        self.assertTrue(out['long_horizon'])
                        self.assertTrue(out['notice'])
                        self.assertTrue(all(math.isfinite(r['point']) and r['point']>0 for r in selected))

    def test_calendar_selection_after_recent_uploaded_facts(self):
        rows=copy.deepcopy(load_data())
        for r in rows:
            code=int(r['period'][:4])*4+int(r['period'][-1])-1+10
            r['period']=f'{code//4}Q{code%4+1}'
        self.assertEqual(rows[-1]['period'],'2026Q3')
        out=forecast_request({'rows':rows,'forecast_period':'2026'})
        self.assertEqual([r['period'] for r in out['selected_forecast']],['2026Q4'])
        self.assertFalse(out['long_horizon'])
        out=forecast_request({'rows':rows,'forecast_period':'2027'})
        self.assertEqual(len(out['forecast']),5)
        self.assertEqual(len(out['selected_forecast']),4)
        self.assertEqual(out['selected_forecast'][0]['step'],2)

    def test_calendar_selection_rejects_invalid_or_unreachable_years(self):
        for period in ['2030',2027,False,[],{}]:
            with self.subTest(period=period),self.assertRaises((ValueError,TypeError)):
                forecast_request({'forecast_period':period})
        rows=load_data()[:28]
        with self.assertRaises(ValueError):forecast_request({'rows':rows,'forecast_period':'2027'})
        rows=copy.deepcopy(load_data())
        for i,r in enumerate(rows):
            code=2028*4-len(rows)+1+i
            r['period']=f'{code//4}Q{code%4+1}'
        with self.assertRaises(ValueError):forecast_request({'rows':rows,'forecast_period':'2027'})

    def test_long_recursive_forecast_matches_known_growth(self):
        values=[10*1.03**i*[1,1.1,.95,1.2][i%4] for i in range(40)]
        expected=[10*1.03**i*[1,1.1,.95,1.2][i%4] for i in range(40,56)]
        np.testing.assert_allclose(predict(values,'seasonal_growth',horizon=16),expected,rtol=1e-12)

if __name__=='__main__': unittest.main()

