import importlib
import unittest
import numpy as np
import pandas as pd
w=importlib.import_module('32_engagement_within_period')
b=w.b

class WithinPeriodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42); rows=[]
        for month in pd.period_range('2021-01','2024-12',freq='M'):
            for i in range(50):
                llm=i%2
                rows.append(dict(post_id=str(len(rows)),subreddit='MachineLearning',month=str(month),llm=llm,
                    visible=True,excluded_capture=str(month) in b.BAD_MONTHS,
                    latest_hours=0.01 if str(month)>='2023-11' else 480,
                    regime='pre' if str(month)<b.BREAK else 'early_post' if str(month)<'2023-06' else 'excluded' if str(month)<'2023-11' else 'late_post',
                    num_comments=int(rng.poisson(2+5*llm)),score=int(rng.integers(0,10)),title_tokens=int(rng.integers(1,20)),
                    question=int(rng.integers(0,2)),has_body=int(rng.integers(0,2)),link_category=rng.choice(['none','code']),tag=rng.choice(['none','research']),weekday=int(rng.integers(0,7)),hour=int(rng.integers(0,24))))
        cls.df=pd.DataFrame(rows)
        cls.r=b.rank_outcomes(cls.df)
    def test_pre_positive(self):
        result=w.estimate(self.r[self.r.regime.eq('pre')],'comments_pct','pre')
        self.assertEqual(result['status'],'exploratory pre-period association'); self.assertGreater(result['estimate_pp'],20)
    def test_early_no_inference(self):
        result=w.estimate(self.r[self.r.regime.eq('early_post')],'comments_pct','early_post',min_cell=100)
        self.assertEqual(result['status'],'exploratory point estimate only'); self.assertNotIn('p_value_unadjusted',result)
    def test_late_no_inference(self):
        result=w.estimate(self.r[self.r.regime.eq('late_post')],'comments_pct','late_post')
        self.assertEqual(result['status'],'exploratory point estimate only'); self.assertNotIn('p_value_unadjusted',result)
    def test_insufficient_support(self):
        self.assertEqual(w.estimate(self.r.iloc[:5],'comments_pct','pre')['status'],'insufficient support')
    def test_zero_late_capture_support(self):
        m,d=w.analyze(self.df)
        x=m[(m.regime=='late_post') & (m.scope=='7_to_90_days')]
        self.assertTrue(x.status.eq('insufficient support').all());self.assertNotIn('excluded',d.regime.unique())

if __name__=='__main__':unittest.main()
