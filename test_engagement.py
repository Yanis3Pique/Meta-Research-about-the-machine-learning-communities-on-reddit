"""Synthetic tests; run python -m unittest test_engagement from this directory."""
import importlib
import unittest
import numpy as np
import pandas as pd
b=importlib.import_module('30_engagement')

class EngagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        rows=[]; preds=[]; links=[]
        for month in pd.period_range('2021-01','2024-12',freq='M'):
            for i in range(48):
                k=str(len(rows)); llm=i%2; post=str(month)>=b.BREAK
                t=month.to_timestamp().tz_localize('UTC')
                t+=pd.Timedelta(days=int(rng.integers(0,27)),hours=int(rng.integers(0,24)))
                comment=int(rng.poisson(3+8*llm*post))
                rows.append(dict(post_id=k,subreddit='MachineLearning',created_utc=t.timestamp(),title=('How can I train?' if i%3==0 else 'A test of '+ 'words '*int(rng.integers(1,8))),body='body' if i%5==0 else '',is_removed=int(i==1),stickied=int(i==2),num_comments=comment,score=int(rng.integers(-2,20)) if i!=3 else np.nan,title_tag=['research','project','none'][int(rng.integers(0,3))],retrieved_on=t.timestamp()+86400))
                preds.append(dict(post_id=k,llm_pred=bool(llm),llm_prob=.8 if llm else .2))
                links.append(dict(post_id=k,link_category=['none','academic','code'][int(rng.integers(0,3))]))
        cls.c=pd.DataFrame(rows);cls.p=pd.DataFrame(preds);cls.l=pd.DataFrame(links)
        cls.d=b.prepare(cls.c,cls.p,cls.l);cls.r=b.rank_outcomes(cls.d)
    def test_exact_join_rejects_missing(self):
        with self.assertRaises(ValueError): b.prepare(self.c,self.p.iloc[:-1],self.l)
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError): b.prepare(self.c,pd.concat([self.p,self.p.iloc[:1]]),self.l)
    def test_reordered_inputs(self):
        d=b.prepare(self.c,self.p.iloc[::-1],self.l.iloc[::-1]);self.assertEqual(d.llm.tolist(),self.d.llm.tolist())
    def test_filter(self):
        self.assertFalse(self.r.month.isin(b.BAD_MONTHS).any());self.assertTrue(self.r.visible.all())
    def test_missing_score_retained(self):
        self.assertTrue(self.r[self.r.score.isna()].comments_pct.notna().all())
    def test_rank_ties(self):
        d=pd.DataFrame(dict(visible=[True]*3,excluded_capture=[False]*3,subreddit=['x']*3,month=['2021-01']*3,num_comments=[0,0,3],score=[1,1,1]))
        result=b.rank_outcomes(d);np.testing.assert_allclose(result.comments_pct,[.5,.5,1.]);np.testing.assert_allclose(result.score_pct,[2/3]*3)
    def test_positive_known_effect(self):
        result=b.estimate(self.r,'comments_pct');change=[r for r in result if r['contrast']=='change'][0]
        self.assertEqual(change['status'],'ok');self.assertGreater(change['estimate_pp'],15);self.assertLess(change['p_value'],.05)
    def test_insufficient_cells(self):
        self.assertEqual(b.estimate(self.r.iloc[:5],'comments_pct')[0]['status'],'insufficient support')
    def test_validity(self):
        d=b.validity(self.d);self.assertEqual(int(d.excluded_capture.sum()),5);self.assertEqual(d.submitted.sum(),len(self.c))

if __name__=='__main__':unittest.main()
