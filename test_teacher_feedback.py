"""Synthetic unit tests for the teacher-feedback extension."""
import unittest
import numpy as np
import pandas as pd
from teacher_feedback_start import binary, metrics
from teacher_feedback_controls import design, MONTHS, HIST, CTRL
from teacher_feedback_verify import decomposition
from teacher_feedback_closeout import indicator, cits

class FeedbackTests(unittest.TestCase):
    def test_binary(self):
        self.assertEqual(binary(pd.Series(['0','1','yes','False'])).tolist(),[0,1,1,0])
        with self.assertRaises(ValueError): binary(pd.Series(['']))
    def test_metrics(self):
        r=metrics([0,0,1,1],[0,1,1,1],'synthetic','ALL'); self.assertEqual((r['tn'],r['fp'],r['fn'],r['tp']),(1,1,0,2)); self.assertAlmostEqual(r['f1'],.8)
    def test_explicit_indicator(self):
        t=pd.Series(['ChatGPT','Stable Diffusion','GPT-3.5','large language models','a CNN for detection','ML engineer','diffusion equation','transformer architecture','GPT-3 is useful',None]); self.assertEqual(indicator(t).tolist(),[1,1,1,1,0,0,0,0,1,0])
    def test_design(self):
        x=design(MONTHS,'2022-12',True); self.assertEqual(x.loc['2022-11','post'],0); self.assertEqual(x.loc['2022-12','post'],1); self.assertEqual(x.loc['2022-12','t_since'],0); self.assertEqual(x.loc['2023-01','t_since'],1); self.assertEqual(x.loc['2023-06','blackout'],1)
    def test_decomposition(self):
        g=pd.DataFrame({'author_hash':['a','b','a','c'],'month':['2022-01','2022-01','2023-01','2023-01'],'y':[0,0,1,0]}); r=decomposition(g); self.assertAlmostEqual(r['change_pp'],50); self.assertAlmostEqual(r['within_author_pp'],100); self.assertAlmostEqual(r['turnover_pp'],-50); self.assertAlmostEqual(r['activity_reweighting_pp'],0)
    def test_cits_known_shift(self):
        d=pd.DataFrame([{'month':m,'subreddit':s,'y':.10+(.20 if s in HIST and m>='2022-12' else 0)+.001*i+.002*np.sin(i)} for i,m in enumerate(MONTHS) for s in HIST+CTRL]); r=cits(d); self.assertTrue(np.allclose(r.level_pp,20)); self.assertTrue(np.allclose(r.slope_pp_month,0))

if __name__=='__main__': unittest.main()
