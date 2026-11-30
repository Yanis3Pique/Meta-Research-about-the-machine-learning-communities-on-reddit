import importlib
import unittest
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

v=importlib.import_module('62_human_validation')

class ValidationTests(unittest.TestCase):
    def test_stratified_disjoint(self):
        rows=[dict(post_id=f'{s}-{y}-{i}',subreddit=s,year=y,text=f'{s} {y} {i}') for s in v.HIST for y in range(2021,2025) for i in range(10)]
        t=pd.DataFrame(rows); train=t.iloc[[0,10,20]]; t.loc[1,'text']=train.iloc[0].text.upper()
        hold=v.sample_holdout(t,train,5)
        self.assertEqual(len(hold),60); self.assertTrue((hold.groupby(['subreddit','year']).size()==5).all())
        self.assertTrue(set(hold.post_id).isdisjoint(train.post_id)); self.assertTrue(set(hold.text.map(v.normal)).isdisjoint(train.text.map(v.normal)))
        self.assertEqual(hold.post_id.tolist(),v.sample_holdout(t,train,5).post_id.tolist())
    def test_bad_labels(self):
        with self.assertRaises(ValueError): v.binary(pd.Series(['false','unknown']))
        self.assertEqual(v.binary(pd.Series(['False','true',0,1])).tolist(),[0,1,0,1])
    def test_missing_ids(self):
        with self.assertRaises(ValueError): v.unique(pd.DataFrame({'post_id':['a','a']}))
    def test_reviewer_validation(self):
        s=pd.DataFrame({'review_id':['V0001'],'text':['hello']})
        with TemporaryDirectory() as root:
            p=Path(root)/'review.csv'; s.assign(llm_genai='yes',post_type='question',note='').to_csv(p,index=False)
            self.assertEqual(v.reviewer(p,s).llm_genai.tolist(),['yes'])
            s.assign(text='edited',llm_genai='yes',post_type='question').to_csv(p,index=False)
            with self.assertRaises(ValueError): v.reviewer(p,s)
    def test_adjudicate(self):
        a=pd.DataFrame({'review_id':['1','2'],'text':['a','b'],'llm_genai':['yes','no'],'post_type':['question','other']})
        b=a.copy(); b.loc[0,'llm_genai']='no'
        j,d=v.disagreements(a,b); self.assertEqual(len(d),1)
        with self.assertRaises(ValueError): v.adjudicated(j,d,d)
        d['final_llm_genai']='yes'; g=v.adjudicated(j,d,d)
        self.assertEqual(g.llm_genai.tolist(),['yes','no'])
        d['final_post_type']='other'
        with self.assertRaises(ValueError): v.adjudicated(j,d,d)
    def test_no_disagreements(self):
        a=pd.DataFrame({'review_id':['1'],'text':['a'],'llm_genai':['yes'],'post_type':['question']}); j,d=v.disagreements(a,a)
        self.assertEqual(v.adjudicated(j,d,d).llm_genai.tolist(),['yes'])
    def test_known_metrics(self):
        m=v.metrics([1,1,0,0],[1,0,0,1]); self.assertEqual(m['tp'],1); self.assertEqual(m['f1'],.5)
    def test_full_workflow_mock_parquet(self):
        # Actual CSV/JSON processing with deterministic synthetic parquet frames.
        with TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/'processed'; r=root/'results'; cfg=root/'config'; p.mkdir(); r.mkdir(); cfg.mkdir()
            t=pd.DataFrame([dict(post_id=f'{s}-{y}-{i}',subreddit=s,year=y,text=f'{s} {y} title {i}') for s in v.HIST for y in range(2021,2025) for i in range(195)])
            tr=t.groupby(['subreddit','year']).head(166).copy().reset_index().rename(columns={'index':'row'}); hand=tr.iloc[:200][['post_id','subreddit','year','text']]; hand.to_csv(p/'hand_labels.csv',index=False)
            t[['post_id','text']].rename(columns={'text':'title'}).to_csv(p/'modeling_corpus.csv',index=False)
            lab=tr[['post_id']].assign(llm_genai=[i%2==0 for i in range(len(tr))],post_type='question'); lab.to_json(p/'llm_labels.jsonl',orient='records',lines=True)
            pred=t[['post_id']].assign(llm_pred=[i%2==0 for i in range(len(t))]); nmf=t[['post_id']].assign(t00=.7,t01=.3,unassigned=False); bt=t[['post_id']].assign(topic=0)
            frames={'titles_for_embedding.parquet':t,'llm_sample.parquet':tr,'llm_pred.parquet':pred,'doc_topics.parquet':nmf,'bertopic_doc_topics.parquet':bt}
            for f in frames: (p/f).write_text('mock parquet')
            extras=[cfg/'topic_labels.csv',r/'a_bertopic_family_map.csv',r/'a_llm_classifier_cv.csv']; pd.DataFrame({'topic_id':[0,1],'family':['llm_genai','generic']}).to_csv(extras[0],index=False); pd.DataFrame({'topic_id':[0],'family':['llm_genai']}).to_csv(extras[1],index=False); extras[2].write_text('threshold\n0.6\n')
            with patch.multiple(v,ROOT=root,P=p,R=r,V=p/'human_validation',EXTRA=extras),patch.object(pd,'read_parquet',side_effect=lambda path:frames[Path(path).name].copy()):
                v.prepare(2); folder=v.V; a=v.read_csv(folder/'reviewer_A.csv'); self.assertEqual(set(a.columns),{'review_id','text','llm_genai','post_type','note'}); self.assertEqual(len(a),224)
                a['llm_genai']=['yes' if i%2==0 else 'no' for i in range(len(a))]; a['post_type']='question'; a.to_csv(folder/'reviewer_A.csv',index=False); a.to_csv(folder/'reviewer_B.csv',index=False)
                v.agreement(); v.evaluate(); out=pd.read_csv(r/'a_human_validation.csv'); self.assertEqual(set(out[out.model=='classifier']['sample']),{'classifier_holdout'}); self.assertEqual(set(out[out.model=='qwen']['sample']),{'annotator_audit'})
                v.prepare(2); self.assertEqual(v.read_csv(folder/'reviewer_A.csv').llm_genai.tolist(),a.llm_genai.tolist())

if __name__=='__main__': unittest.main()
