import math, unittest
import numpy as np
from forecast import load_data, predict, fit, training, backtest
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

if __name__=='__main__': unittest.main()
