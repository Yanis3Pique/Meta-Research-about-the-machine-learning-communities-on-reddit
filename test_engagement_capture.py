import importlib
import unittest
import numpy as np
import pandas as pd
c=importlib.import_module('31_engagement_capture')

class CaptureTests(unittest.TestCase):
    def test_latest_valid_timestamp(self):
        df=pd.DataFrame({'created_utc':[100,100,100], 'retrieved_on':[3700,90,100], 'updated_on':[7300,90,np.nan], 'month':['2021-01','2023-07','2023-12']})
        d=c.add_capture(df)
        self.assertEqual(d.latest_hours.iloc[0],2)
        self.assertTrue(np.isnan(d.latest_hours.iloc[1]))
        self.assertEqual(d.latest_hours.iloc[2],0)
        self.assertEqual(d.regime.tolist(),['pre','excluded','late_post'])
    def test_missing_update_preserves_retrieval(self):
        df=pd.DataFrame({'created_utc':[100], 'retrieved_on':[86500], 'updated_on':[np.nan], 'month':['2023-01']})
        self.assertEqual(c.add_capture(df).latest_hours.iloc[0],24)
    def test_no_support_is_not_inferred(self):
        b=c.b
        df=pd.DataFrame(dict(subreddit=['MachineLearning']*2,month=['2021-01','2023-01'],post=[0,1],llm=[0,1],visible=[True,True],excluded_capture=[False,False],latest_hours=[200,200],num_comments=[1,2],score=[2,3],post_id=['a','b']))
        m,counts,desc=c.sensitivity(df)
        self.assertTrue(m.status.eq('insufficient support').all())
        self.assertFalse(counts.empty)
        self.assertFalse(desc.empty)

if __name__=='__main__': unittest.main()
