"""Control-community extension. Run commands separately; original corpus/model outputs read-only.
Local: prepare, fit, analyze, review-sheets, review-results. GPU: infer (portable --work).
Private artifacts in processed/teacher_feedback/controls. Only aggregate outputs in results/teacher_feedback.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pandas as pd

HIST=['MachineLearning','learnmachinelearning','deeplearning']
CTRL=['statistics','datascience']
MONTHS=pd.period_range('2021-01','2024-12',freq='M').astype(str).tolist()
SEED=20261205
THRESHOLD=.60

def need(ok,msg):
    if not ok: raise ValueError(msg)

def unique(x,key='post_id'):
    need(x[key].notna().all() and x[key].is_unique, f'Invalid or duplicate {key}')
    return x

def labels(s):
    x=s.astype(str).str.strip().str.lower().map({'true':1,'false':0,'1':1,'0':0,'yes':1,'no':0,'1.0':1,'0.0':0})
    need(x.notna().all(),'Missing or invalid binary label')
    return x.astype(int)

def read_csv(p,**kwargs): return pd.read_csv(p,dtype=str,keep_default_na=False,**kwargs)

def prepare(root,work,raw,cap):
    for sub in CTRL: need((raw/f'{sub}_submissions.zst').is_file(),f'Missing {raw/sub}_submissions.zst')
    work.mkdir(parents=True,exist_ok=True)
    target=work/'control_sample.csv'; need(not target.exists(),f'{target} already exists; preserve the sample')
    iso=work/'isolated_cleaning'; iso.mkdir(exist_ok=True)
    src=(root/'clean_data.py').read_text(encoding='utf-8-sig')
    src,n=re.subn(r'^DATA_DIR\s*=.*$',lambda m:f'DATA_DIR = Path({str(raw.resolve())!r})',src,flags=re.M); need(n==1,'Could not isolate raw data path')
    src,n=re.subn(r'^FILES\s*=\s*\{.*?^\}',lambda m:'FILES = '+repr({s:f'{s}_submissions.zst' for s in CTRL}),src,flags=re.M|re.S); need(n==1,'Could not isolate control file list')
    (iso/'clean_data.py').write_text(src,encoding='utf-8'); (iso/'build_corpus.py').write_bytes((root/'build_corpus.py').read_bytes())
    subprocess.run([sys.executable,str(iso/'clean_data.py')],cwd=iso,check=True)
    subprocess.run([sys.executable,str(iso/'build_corpus.py')],cwd=iso,check=True)
    d=unique(read_csv(iso/'processed'/'modeling_corpus.csv',usecols=['post_id','subreddit','created_utc','title','is_removed','stickied']))
    d['subreddit']=d.subreddit.str.lower(); need(set(d.subreddit)==set(CTRL),'Unexpected control subreddit names')
    d['month']=pd.to_datetime(pd.to_numeric(d.created_utc),unit='s',utc=True).dt.strftime('%Y-%m'); d=d[d.month.isin(MONTHS)].copy()
    d['text']=d.title.str.replace(r'(?:https?://|www\.)\S+',' ',regex=True,flags=re.I).str.replace(r'^\s*[\[(]\s*[a-z]+\s*[\])]\s*','',regex=True,flags=re.I).str.strip()
    # Match frozen title representation; retain empty strings, as original export did.
    d['visible']=(pd.to_numeric(d.is_removed,errors='coerce').eq(0)&pd.to_numeric(d.stickied,errors='coerce').fillna(0).eq(0)).astype(int)
    grouped=d.groupby(['subreddit','month'],sort=True); counts=grouped.size().rename('eligible_posts').reset_index()
    need(len(counts)==96,'Missing one or more subreddit-months; investigate archive coverage before CITS')
    parts=[g.sample(n=min(cap,len(g)),random_state=SEED+i) if cap else g for i,(_,g) in enumerate(grouped)]
    s=pd.concat(parts,ignore_index=True); s=s[['post_id','subreddit','month','text','visible']]
    counts=counts.merge(s.groupby(['subreddit','month']).size().rename('sampled_posts').reset_index(),on=['subreddit','month'],validate='one_to_one')
    s.to_csv(target,index=False,encoding='utf-8-sig'); counts.to_csv(work/'control_sampling_counts.csv',index=False)
    print(f'Control posts eligible={len(d):,}; sampled={len(s):,}; minimum month n={counts.sampled_posts.min()}')
    print('Private GPU transfer files: control_sample.csv and classifier_weights.npz (after fit).')

def fit(root,work):
    from sklearn.linear_model import LogisticRegressionCV
    p=root/'processed'; work.mkdir(parents=True,exist_ok=True); dst=work/'classifier_weights.npz'; need(not dst.exists(),'Weights already exist; do not silently replace')
    sample=unique(pd.read_parquet(p/'llm_sample.parquet')); lab=unique(pd.read_json(p/'llm_labels.jsonl',lines=True)); lab['y']=labels(lab.llm_genai)
    need(len(sample)==1992 and set(sample.post_id)==set(lab.post_id),'Expected frozen Qwen training sample')
    train=sample.merge(lab[['post_id','y']],on='post_id',validate='one_to_one')
    ids=unique(pd.read_parquet(p/'titles_for_embedding.parquet')[['post_id']]); old=unique(pd.read_parquet(p/'llm_pred.parquet')[['post_id','llm_prob','llm_pred']]); need(set(ids.post_id)==set(old.post_id),'Frozen prediction IDs mismatch')
    old=ids.merge(old,on='post_id',validate='one_to_one'); E=np.load(p/'embeddings_qwen3-embedding-4b.npy',mmap_mode='r'); need(len(E)==len(ids),'Embedding length mismatch')
    rows=pd.to_numeric(train.row,errors='raise').to_numpy(); need(np.all(rows==rows.astype(int)) and np.all(rows>=0) and np.all(rows<len(E)),'Invalid training rows'); rows=rows.astype(int); need(np.array_equal(ids.iloc[rows].post_id.to_numpy(),train.post_id.to_numpy()),'Training/embedding row mismatch')
    clf=LogisticRegressionCV(Cs=8,cv=5,max_iter=3000,scoring='f1',class_weight='balanced'); clf.fit(E[rows].astype(np.float32),train.y.to_numpy())
    rng=np.random.default_rng(SEED); idx=np.unique(np.r_[rows,rng.choice(len(E),min(4096,len(E)),replace=False)])
    new=clf.predict_proba(E[idx].astype(np.float32))[:,1]; reference=old.iloc[idx].llm_prob.astype(float).to_numpy(); agree=float(np.mean((new>=THRESHOLD)==labels(old.iloc[idx].llm_pred).to_numpy())); mae=float(np.mean(np.abs(new-reference))); maximum=float(np.max(np.abs(new-reference)))
    check=dict(n=len(idx),prediction_agreement=agree,probability_mae=mae,probability_max_abs_error=maximum,threshold=THRESHOLD,selected_C=float(clf.C_[0])); print(json.dumps(check,indent=2)); (work/'classifier_reconstruction_check.json').write_text(json.dumps(check,indent=2))
    need(agree>=.995 and mae<=.001 and maximum<=.01,'Reconstructed classifier does not match frozen predictions sufficiently; do not use these weights')
    np.savez(dst,coef=clf.coef_,intercept=clf.intercept_,threshold=THRESHOLD); print(f'Saved verified reconstruction: {dst}')

def infer(work,batch,model_name):
    import torch
    from sentence_transformers import SentenceTransformer
    from scipy.special import expit
    d=unique(read_csv(work/'control_sample.csv')); w=np.load(work/'classifier_weights.npz'); target=work/'control_predictions.csv'; need(not target.exists(),f'{target} already exists')
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device,flush=True)
    need(device=='cuda','GPU required for this six-hour plan. Use the original GPU environment; do not start a slow CPU job.')
    model=SentenceTransformer(model_name,device=device,model_kwargs={'torch_dtype':torch.float16}); model.max_seq_length=64
    texts=d.text.tolist(); order=np.argsort([len(t) for t in texts]); probs=np.empty(len(d),dtype=np.float64)
    for offset in range(0,len(order),max(batch,512)):
        idx=order[offset:offset+max(batch,512)]
        x=model.encode([texts[i] for i in idx],batch_size=batch,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True).astype(np.float16).astype(np.float32)
        need(x.shape[1]==w['coef'].shape[1],'Embedding dimension mismatch'); probs[idx]=expit(x@w['coef'].reshape(-1)+w['intercept'][0]); print(f'{offset+len(idx):,}/{len(d):,}',flush=True)
    pd.DataFrame({'post_id':d.post_id,'llm_prob':probs,'llm_pred':(probs>=float(w['threshold'])).astype(int)}).to_csv(target,index=False); print('Saved private predictions:',target)

def joined(work):
    d=unique(read_csv(work/'control_sample.csv')); p=unique(read_csv(work/'control_predictions.csv')); need(set(d.post_id)==set(p.post_id),'Control sample/prediction IDs mismatch'); d=d.merge(p,on='post_id',validate='one_to_one'); d['llm']=labels(d.llm_pred); d['visible']=labels(d.visible); return d

def design(months,break_month,extra=False):
    idx=pd.PeriodIndex(months,freq='M'); t=np.array((idx.year-2021)*12+idx.month-1); b=pd.Period(break_month,freq='M'); bidx=(b.year-2021)*12+b.month-1
    x=pd.DataFrame({'const':1.,'trend':t,'post':(t>=bidx).astype(int),'t_since':np.maximum(0,t-bidx),'academic_term':np.isin(idx.month,[2,3,4,5,9,10,11,12]).astype(int)},index=months)
    if '2023-06' in months: x['blackout']=(idx.astype(str)=='2023-06').astype(int)
    if extra: x['stable_diffusion_step']=(idx.astype(str)>='2022-09').astype(int); x['llama_gpt4_step']=(idx.astype(str)>='2023-04').astype(int)
    return x.astype(float)

def analyze(root,work):
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=joined(work); out=root/'results'/'teacher_feedback'; out.mkdir(parents=True,exist_ok=True)
    counts=pd.read_csv(work/'control_sampling_counts.csv'); monthly=[]
    hist=pd.read_csv(root/'results'/'a_robustness_monthly.csv'); hist=hist[hist.family.eq('llm_genai') & hist.subreddit.isin(HIST)]
    # Exact classifier specifications are selected by sample names, not by NMF/BERTopic.
    available=hist['sample'].unique().tolist(); print('Available historical specifications:',available)
    for scope,subd in [('submitted',d),('visible',d[d.visible.eq(1)])]:
        matches=[s for s in available if 'classifier' in s.lower() and scope in s.lower()]
        if len(matches)!=1:
            if scope=='submitted':
                h=pd.read_csv(root/'results'/'a_llm_classifier_monthly.csv'); h=h[h['sample'].eq('submitted')&h.family.eq('llm_genai')&h.subreddit.isin(HIST)]
            else: print('Visible historical specification not identified; skipping visible sensitivity'); continue
        else: h=hist[hist['sample'].eq(matches[0])]
        c=subd.groupby(['subreddit','month']).llm.agg(posts='size',prevalence='mean',positive='sum').reset_index(); c['scope']=scope
        h=h[['subreddit','month','posts','prevalence']].copy(); h['scope']=scope; h['positive']=np.nan
        both=pd.concat([h,c],ignore_index=True); need(not both.duplicated(['subreddit','month']).any(),'Duplicate monthly key')
        monthly.append(both)
    monthly=pd.concat(monthly,ignore_index=True); monthly.to_csv(out/'g_monthly_prevalence.csv',index=False); counts.to_csv(out/'g_control_sampling_counts.csv',index=False)
    rows=[]; placebo=[]
    for scope,g in monthly.groupby('scope'):
        p=g.pivot(index='month',columns='subreddit',values='prevalence').reindex(MONTHS); n=g.pivot(index='month',columns='subreddit',values='posts').reindex(MONTHS)
        if p.reindex(columns=HIST+CTRL).isna().any().any(): print('Incomplete month support:',scope); continue
        need(p.min().min()>=0 and p.max().max()<=1,'Prevalence must be proportions')
        if (n[HIST+CTRL]<50).any().any(): print('WARNING: some monthly cells have fewer than 50 posts',scope)
        ml=p[HIST].mean(axis=1); controls={'both_controls':p[CTRL].mean(axis=1),**{s:p[s] for s in CTRL}}
        for name,c in controls.items():
            y=(100*(ml-c));
            for spec,extra in [('primary',False),('other_event_sensitivity',True)]:
                X=design(MONTHS,'2022-12',extra); f=sm.OLS(y,X).fit(cov_type='HAC',cov_kwds={'maxlags':3}); ci=f.conf_int()
                rows.append(dict(scope=scope,comparison=name,spec=spec,n_months=len(y),pre_difference_pp=y.loc[:'2022-11'].mean(),post_difference_pp=y.loc['2022-12':].mean(),pretrend_pp_month=f.params.trend,p_pretrend=f.pvalues.trend,level_change_pp=f.params.post,level_ci_low=ci.loc['post',0],level_ci_high=ci.loc['post',1],p_level=f.pvalues.post,slope_change_pp_month=f.params.t_since,slope_ci_low=ci.loc['t_since',0],slope_ci_high=ci.loc['t_since',1],p_slope=f.pvalues.t_since,r2=f.rsquared,min_monthly_posts=int(n[HIST+CTRL].min().min())))
            pre=y.loc[:'2022-11'];
            for b in ['2021-07','2022-01','2022-06']:
                x=design(pre.index.tolist(),b); f=sm.OLS(pre,x).fit(cov_type='HAC',cov_kwds={'maxlags':3}); placebo.append(dict(scope=scope,comparison=name,breakpoint=b,level_pp=f.params.post,p_level=f.pvalues.post))
    r=pd.DataFrame(rows); need(len(r)>0,'No complete CITS results')
    for (scope,spec),g in r.groupby(['scope','spec']):
        q=multipletests(np.r_[g.p_level,g.p_slope],method='fdr_bh')[1]; r.loc[g.index,'q_level']=q[:len(g)]; r.loc[g.index,'q_slope']=q[len(g):]
    pl=pd.DataFrame(placebo); mx=pl.groupby(['scope','comparison']).level_pp.agg(lambda x:x.abs().max()).rename('max_abs_placebo_level_pp').reset_index(); r=r.merge(mx,on=['scope','comparison'],validate='many_to_one'); r['exceeds_placebo_magnitudes']=r.level_change_pp.abs()>r.max_abs_placebo_level_pp
    r.to_csv(out/'g_controlled_its.csv',index=False); pl.to_csv(out/'g_control_placebo.csv',index=False)
    g=monthly[monthly.scope.eq('submitted')]; p=g.pivot(index='month',columns='subreddit',values='prevalence').reindex(MONTHS); dates=pd.to_datetime(p.index+'-01'); fig,ax=plt.subplots(figsize=(6,3.3),layout='constrained'); ax.plot(dates,100*p[HIST].mean(axis=1),label='ML communities (equal-weight)',lw=2); ax.plot(dates,100*p.statistics,label='r/statistics',lw=1.5); ax.plot(dates,100*p.datascience,label='r/datascience',lw=1.5); ax.axvline(pd.Timestamp('2022-12-01'),ls=':',color='gray'); ax.set_ylabel('Classifier-estimated GenAI posts (%)'); ax.legend(frameon=False,fontsize=8); ax.spines[['right','top']].set_visible(False); fig.savefig(out/'fig_g_control_prevalence.pdf'); fig.savefig(out/'fig_g_control_prevalence.png',dpi=200); plt.close(fig)
    print(r[['scope','comparison','spec','level_change_pp','q_level','slope_change_pp_month','q_slope','exceeds_placebo_magnitudes']].round(4).to_string(index=False)); print('Comparison groups are exposed to GenAI too. Interpret differential associations, not causal effects.')

def review_sheets(work,per_year):
    d=unique(read_csv(work/'control_sample.csv')); v=work/'manual'; v.mkdir(exist_ok=True); need(not any(v.iterdir()),'Control review already prepared')
    d['year']=d.month.str[:4]; s=d.groupby(['subreddit','year'],group_keys=False).sample(n=per_year,random_state=SEED).sample(frac=1,random_state=SEED+2).reset_index(drop=True); s.insert(0,'review_id',[f'C{i+1:04d}' for i in range(len(s))]); s[['review_id','post_id','subreddit','year','text']].to_csv(v/'private_key.csv',index=False,encoding='utf-8-sig')
    for who in 'AB': s[['review_id','text']].assign(llm_genai='',note='').to_csv(v/f'reviewer_{who}.csv',index=False,encoding='utf-8-sig')
    print(f'{len(s)} blinded control titles per reviewer at {v}')

def review_results(root,work):
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, confusion_matrix
    v=work/'manual'; s=unique(read_csv(v/'private_key.csv'),'review_id'); p=unique(read_csv(work/'control_predictions.csv')); s=s.merge(p[['post_id','llm_pred']],on='post_id',validate='one_to_one'); s['pred']=labels(s.llm_pred)
    for who in 'AB':
        a=unique(read_csv(v/f'reviewer_{who}.csv'),'review_id'); need(set(a.review_id)==set(s.review_id),'Review IDs differ'); a=a.set_index('review_id').loc[s.review_id].reset_index(); need(a.text.equals(s.text),'Review text changed'); s[who]=labels(a.llm_genai)
    diff=s[s.A!=s.B][['review_id','text','A','B']]; a_path=v/'human_adjudication.csv'
    if len(diff) and not a_path.exists(): diff.assign(llm_genai='',note='').to_csv(a_path,index=False,encoding='utf-8-sig'); print('Resolve disagreements manually, then rerun review-results:',a_path); return
    if len(diff):
        a=unique(read_csv(a_path),'review_id'); need(set(a.review_id)==set(diff.review_id),'Adjudication IDs differ'); a['label']=labels(a.llm_genai); s['consensus']=s.review_id.map(a.set_index('review_id').label).fillna(s.A).astype(int)
    else: s['consensus']=s.A
    rows=[]
    for scope,g in [('ALL',s),*s.groupby('subreddit')]:
        for ref,pred,name in [(g.A,g.B,'Human A vs B'),(g.A,g.pred,'Classifier vs Human A'),(g.B,g.pred,'Classifier vs Human B'),(g.consensus,g.pred,'Classifier vs consensus')]:
            tn,fp,fn,tp=confusion_matrix(ref,pred,labels=[0,1]).ravel(); pr,rc,f1,_=precision_recall_fscore_support(ref,pred,average='binary',zero_division=0); rows.append(dict(scope=scope,comparison=name,n=len(g),agreement=(ref==pred).mean(),kappa=cohen_kappa_score(ref,pred) if len(np.unique(np.r_[ref,pred]))>1 else np.nan,precision=pr,recall=rc,f1=f1,tn=tn,fp=fp,fn=fn,tp=tp,reference_positive=int(ref.sum())))
    out=root/'results'/'teacher_feedback'; out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out/'g_control_human_validation.csv',index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['prepare','fit','infer','analyze','review-sheets','review-results']); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--work',type=Path); p.add_argument('--raw',type=Path); p.add_argument('--per-month',type=int,default=150); p.add_argument('--batch',type=int,default=32); p.add_argument('--per-year',type=int,default=10); p.add_argument('--model',default='Qwen/Qwen3-Embedding-4B'); a=p.parse_args(); root=a.root.resolve(); work=(a.work or root/'processed'/'teacher_feedback'/'controls').resolve(); raw=(a.raw or root/'reddit'/'subreddits24').resolve(); need(a.per_month>=0 and a.batch>0 and a.per_year>0,'Invalid sample or batch size')
    {'prepare':lambda:prepare(root,work,raw,a.per_month),'fit':lambda:fit(root,work),'infer':lambda:infer(work,a.batch,a.model),'analyze':lambda:analyze(root,work),'review-sheets':lambda:review_sheets(work,a.per_year),'review-results':lambda:review_results(root,work)}[a.command]()
if __name__=='__main__': main()
