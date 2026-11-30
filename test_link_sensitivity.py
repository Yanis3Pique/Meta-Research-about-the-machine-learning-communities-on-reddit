import importlib
import unittest
import pandas as pd
import numpy as np
from types import SimpleNamespace
s=importlib.import_module('22_link_sensitivity')

class Tests(unittest.TestCase):
    def setUp(self):
        self.g=pd.DataFrame(dict(period=['pre','pre','post','post'],fully_mapped=[1,0,1,1],categories=[{'code'},{'unclassified','code'},{'academic'},{'academic','code'}],domains=[{'github.com'},{'github.com','x'},{'arxiv.org'},{'github.com','arxiv.org'}]))
    def test_bounds(self):
        a=s.compare_periods(self.g,['code'])[0]
        self.assertAlmostEqual(a['observed_pre'],75)
        self.assertAlmostEqual(a['complete_case_pre'],100)
        self.assertAlmostEqual(a['delta_lower_pp'],-75)
        self.assertAlmostEqual(a['delta_upper_pp'],-25)
        self.assertEqual(a['sign_robust'],'decrease')
    def test_no_missing(self):
        g=self.g[self.g.fully_mapped.eq(1)]
        a=s.compare_periods(g,['code'])[0]
        self.assertEqual(a['delta_lower_pp'],a['delta_upper_pp'])
        self.assertEqual(a['observed_delta_pp'],a['complete_case_delta_pp'])
    def test_site_presence(self):
        a=[r for r in s.site_summary(self.g) if r['condition']=='all' and r['domain']=='github.com'][0]
        self.assertEqual(a['pre_yes'],2);self.assertEqual(a['post_yes'],1)
        self.assertEqual(a['delta_pp'],-50)
    def test_month(self):
        g=self.g.assign(month=['2022-01']*2+['2023-01']*2,subreddit='MachineLearning')
        a=s.month_table(g,[('category','code'),('domain','github.com')]);self.assertEqual(len(a),8)
        self.assertEqual(a.query("condition=='all' and kind=='category' and month=='2022-01'").share_pct.iloc[0],75)
    def test_q(self):
        a=s.qvalues(pd.DataFrame({'condition':['all']*3,'p_value':[.01,.04,np.nan]}),['p_value'])
        self.assertAlmostEqual(a.q_value.iloc[0],.02); self.assertTrue(np.isnan(a.q_value.iloc[2]))
    def test_scan_and_reject(self):
        c=pd.DataFrame([dict(post_id='a',subreddit='MachineLearning',month='2022-01',title_tag='research',is_removed=0,stickied=0)])
        f=pd.DataFrame([dict(post_id='a',subreddit='MachineLearning',month='2022-01',has_link=1,fully_mapped=1,n_categories=1,n_links=1,n_mapped_links=1,n_primary=1,n_mapped_primary=1,n_domains=1,n_mapped_domains=1,categories=['code'],link_category='code')])
        link=SimpleNamespace(post_urls=lambda r:('primary',['url']),classify_url=lambda u,m:('github.com','code',True))
        self.assertEqual(s.scan(c,f,link,{})['domains'].iloc[0],{'github.com'})
        with self.assertRaises(ValueError):s.scan(c,f.assign(fully_mapped=0),link,{})

if __name__=='__main__':unittest.main()
