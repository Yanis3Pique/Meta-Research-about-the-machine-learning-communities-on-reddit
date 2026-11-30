import importlib
import unittest
import numpy as np
import pandas as pd

m=importlib.import_module('42_convergence_robustness')

class RobustnessTests(unittest.TestCase):
    def test_crosspost_window(self):
        c=pd.DataFrame({'title':['Same title',' same  TITLE ','Same title','Same title','Different',''], 'subreddit':['MachineLearning','deeplearning','MachineLearning','learnmachinelearning','deeplearning','MachineLearning'],'created_utc':[0,7*86400,30*86400,100*86400,0,0]})
        self.assertEqual(m.crossposts(c).tolist(),[True,True,False,False,False,False])
    def test_same_community_not_crosspost(self):
        c=pd.DataFrame({'title':['X','X'],'subreddit':['MachineLearning']*2,'created_utc':[0,1]})
        self.assertFalse(m.crossposts(c).any())
    def test_alignment(self):
        a=pd.DataFrame({'post_id':['a','b']}); b=pd.DataFrame({'post_id':['b','a'],'v':[2,1]})
        self.assertEqual(m.align(a,b).v.tolist(),[1,2])
        with self.assertRaises(ValueError):m.align(a,b.iloc[:1])
    def test_balanced_distance(self):
        X=np.repeat(np.eye(3,dtype=np.float32),10,axis=0); pools={s:np.arange(i*10,(i+1)*10) for i,s in enumerate(m.SUBS)}
        rows=m.pair_boot(X,pools,10,20,np.random.default_rng(42),m.jsd)
        self.assertEqual(len(rows),3)
        for r in rows:self.assertAlmostEqual(r['distance'],1);self.assertGreater(r['excess'],0.5)
    def test_mask(self):
        t='build code model stable diffusion chatgpt llama2'
        self.assertEqual(m.MASK.sub(' ',t).split(),['build','code','model'])
    def test_trend(self):
        a=pd.DataFrame({'quarter':m.QUARTERS,'condition':'all','distance':np.arange(16)[::-1]})
        self.assertAlmostEqual(m.trends(a,['condition'],'distance').kendall_tau.iloc[0],-1)
    def test_reference(self):
        W=np.tile([1.,0.],(10,1)); a=m.ref_boot(W,np.arange(10),5,np.array([1.,0.]),np.array([0.,1.]),5,np.random.default_rng(42))
        self.assertAlmostEqual(a['jsd_to_localllama2023'],0);self.assertAlmostEqual(a['drift_from_2021h1'],1)
    def test_distinctive_terms(self):
        c=pd.DataFrame({'subreddit':m.SUBS*2*10,'quarter':['2021Q1']*30+['2023Q1']*30})
        text=c.subreddit.map(dict(zip(m.SUBS,['apple apple','banana banana','carrot carrot'])))
        r=m.fightin_words(c,text,np.ones(len(c),bool),[])
        self.assertEqual(len(r),6);self.assertTrue((r.z>0).all())
    def test_cv(self):
        from sklearn.linear_model import LogisticRegression
        X=np.repeat(np.eye(3),10,axis=0); y=np.repeat(m.SUBS,10)
        f,c=m.cv_result(X,y,LogisticRegression());self.assertAlmostEqual(f,1);self.assertEqual(c.trace(),30)

if __name__=='__main__':unittest.main()
