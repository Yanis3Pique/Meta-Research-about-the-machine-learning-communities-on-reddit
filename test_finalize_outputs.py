import importlib
import unittest
import pandas as pd

m=importlib.import_module('66_finalize_outputs')

class IntegrationTests(unittest.TestCase):
    def inputs(self):
        c=pd.DataFrame({'post_id':['a','b','c','d'],'subreddit':['MachineLearning']*4,'month':['2022-11','2022-12','2023-01','2023-02'],'title_tag':['research','project','none','none'],'is_removed':[0,0,1,0],'stickied':[0,0,0,1]})
        s=pd.DataFrame({'post_id':['d','c','b','a'],'has_link':[1,1,1,0],'fully_mapped':[1,0,1,0]})
        l=pd.DataFrame({'post_id':['b','c','d'],'categories':[{'reddit-internal'},{'unclassified','academic'},{'code','models/hubs','reddit-media'}],'domains':[{'reddit.com'},{'arxiv.org','unknown.example'},{'github.com','huggingface.co','reddit-media'}]})
        t=pd.DataFrame({'post_id':['a','b','c','d'],'t00':[0,.4,.9,0],'t01':[0,.6,.1,1],'unassigned':[True,False,False,False]})
        labels=pd.DataFrame({'topic_id':[0,1],'family':['research','compute_tooling']})
        pred=pd.DataFrame({'post_id':['d','c','b','a'],'llm_pred':[True,True,False,False]})
        return c,s,l,t,labels,pred
    def test_denominators(self):
        d=m.build_h4(*self.inputs()).set_index('post_id')
        self.assertEqual(d.has_link.sum(),3)
        self.assertEqual(d.has_external_link.to_dict(),{'a':0,'b':0,'c':1,'d':1})
        self.assertEqual(d.fully_mapped.to_dict(),{'a':0,'b':1,'c':0,'d':1})
        self.assertEqual(d.applied_link.sum(),1)
        self.assertEqual(d.arxiv.sum(),1)
        self.assertEqual(d.github.sum(),1)
        self.assertEqual(d.huggingface.sum(),1)
        self.assertEqual(d.visible.sum(),2)
        self.assertEqual(d.loc['a','dominant_family'],'unassigned')
        self.assertTrue(d.loc['d','llm_pred'])
        self.assertEqual(d.loc['b','period'],'post')
    def test_missing_link_rejected(self):
        a=list(self.inputs()); a[2]=a[2].iloc[1:]
        with self.assertRaises(ValueError): m.build_h4(*a)
    def test_missing_model_row_rejected(self):
        a=list(self.inputs()); a[5]=a[5].iloc[1:]
        with self.assertRaises(ValueError): m.build_h4(*a)
    def test_classifier_cross(self):
        d=m.build_h4(*self.inputs()); x=m.classifier_cross(d)
        r=x[(x['sample']=='submitted') & (x.period=='post') & x.llm_pred].iloc[0]
        self.assertEqual(r.external_posts,2)
        self.assertEqual(r.academic_ext_pct,50)
        self.assertEqual(r.applied_link_ext_pct,50)

if __name__=='__main__': unittest.main()
