"""Isolated first-stage analysis for teacher feedback. Run from repository root.
Never writes to the original processed artifacts or existing results.
Private files: processed/teacher_feedback/. Aggregate outputs: results/teacher_feedback/.
"""
import argparse
from pathlib import Path
import hashlib
import json
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, confusion_matrix

HIST = ['MachineLearning','learnmachinelearning','deeplearning']
CTRL = ['statistics','datascience']
BREAK = '2022-12'
SEED = 20261205

def need(ok, msg):
    if not ok: raise ValueError(msg)

def unique(df, key):
    need(df[key].notna().all() and df[key].is_unique, f'Invalid or duplicate {key}')
    return df

def binary(x):
    v = x.astype(str).str.strip().str.lower().map({'yes':1,'no':0,'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0})
    need(v.notna().all(), 'Missing or invalid binary label: use 0 or 1')
    return v.astype(int)

def read_csv(p, **kwargs):
    return pd.read_csv(p, dtype=str, keep_default_na=False, **kwargs)

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def normal(x): return ' '.join(unicodedata.normalize('NFKC',str(x)).casefold().split())

def prepare(root, per_cell):
    p=root/'processed'; v=p/'teacher_feedback'/'manual'; v.mkdir(parents=True,exist_ok=True)
    need(not any(v.iterdir()), f'{v} is not empty. Refusing to overwrite manual review.')
    train=unique(pd.read_parquet(p/'llm_sample.parquet'),'post_id')
    lab=unique(pd.read_json(p/'llm_labels.jsonl',lines=True),'post_id')
    need(len(train)==1992 and set(train.post_id)==set(lab.post_id),'Original Qwen training sample differs from expected 1,992 titles')
    lab['qwen']=binary(lab.llm_genai)
    train=train.merge(lab[['post_id','qwen']],on='post_id',validate='one_to_one')
    # Fresh blind audit excluding previous 200-title audit where available.
    old=p/'hand_labels.csv'
    if old.exists(): train=train[~train.post_id.astype(str).isin(read_csv(old).post_id)].copy()
    train['year']=train.year.astype(int)
    train=train[train.subreddit.isin(HIST)&train.year.between(2021,2024)&train.text.fillna('').str.strip().ne('')]
    need(train.groupby(['subreddit','year']).size().size==12,'Expected 12 historical subreddit/year cells')
    sample=train.groupby(['subreddit','year'],group_keys=False).sample(n=per_cell,random_state=SEED).sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    sample.insert(0,'review_id',[f'H{i+1:04d}' for i in range(len(sample))])
    private=v/'private_key.csv'; sample[['review_id','post_id','subreddit','year','text','qwen']].to_csv(private,index=False,encoding='utf-8-sig')
    for who in 'AB': sample[['review_id','text']].assign(llm_genai='',note='').to_csv(v/f'reviewer_{who}.csv',index=False,encoding='utf-8-sig')
    (v/'manifest.json').write_text(json.dumps({'n':len(sample),'per_cell':per_cell,'seed':SEED,'key_sha256':digest(private),'scope':'new random subset of original Qwen-labeled titles; previous 200-title audit excluded if present'},indent=2))
    print(f'Created {len(sample)} fresh blind titles per reviewer at {v}. Do not open private_key.csv before review.')

def metrics(ref, pred, name, scope):
    ref=np.asarray(ref,dtype=int); pred=np.asarray(pred,dtype=int)
    tn,fp,fn,tp=confusion_matrix(ref,pred,labels=[0,1]).ravel()
    pr,rc,f1,_=precision_recall_fscore_support(ref,pred,average='binary',zero_division=0)
    kap=cohen_kappa_score(ref,pred) if len(np.unique(np.r_[ref,pred]))>1 else np.nan
    return dict(scope=scope,comparison=name,n=len(ref),agreement=(ref==pred).mean(),kappa=kap,reference_positive=int(ref.sum()),prediction_positive=int(pred.sum()),precision=pr,recall=rc,f1=f1,tn=tn,fp=fp,fn=fn,tp=tp)

def evaluate(root):
    v=root/'processed'/'teacher_feedback'/'manual'; out=root/'results'/'teacher_feedback'; out.mkdir(parents=True,exist_ok=True)
    private=v/'private_key.csv'; manifest=json.loads((v/'manifest.json').read_text()); need(digest(private)==manifest['key_sha256'],'Private key altered')
    s=unique(read_csv(private),'review_id'); s['qwen']=binary(s.qwen)
    for who in 'AB':
        d=unique(read_csv(v/f'reviewer_{who}.csv'),'review_id'); need(set(d.review_id)==set(s.review_id),f'Reviewer {who}: wrong IDs')
        d=d.set_index('review_id').loc[s.review_id].reset_index(); need(d.text.equals(s.text),f'Reviewer {who}: title text modified'); s[who]=binary(d.llm_genai)
    rows=[]
    for scope,g in [('ALL',s),*s.groupby('subreddit')]:
        rows += [metrics(g.A,g.B,'Human A vs Human B',scope),metrics(g.A,g.qwen,'Qwen vs Human A',scope),metrics(g.B,g.qwen,'Qwen vs Human B',scope)]
    # Freeze reviewer files; disagreements are resolved without seeing Qwen.
    lock=v/'review_lock.json'; current={x:digest(v/f'reviewer_{x}.csv') for x in 'AB'}
    if lock.exists(): need(json.loads(lock.read_text())==current,'Reviewer files modified after agreement evaluation')
    else: lock.write_text(json.dumps(current))
    diff=s[s.A!=s.B][['review_id','text','A','B']].copy(); adj=v/'human_adjudication.csv'
    if len(diff) and not adj.exists():
        diff.assign(llm_genai='',note='').to_csv(adj,index=False,encoding='utf-8-sig'); print(f'{len(diff)} disagreements: jointly label {adj} without looking at Qwen. Then rerun evaluate-manual.')
    elif len(diff):
        a=unique(read_csv(adj),'review_id'); need(set(a.review_id)==set(diff.review_id),'Adjudication IDs mismatch')
        a['label']=binary(a.llm_genai); s['human_consensus']=s.review_id.map(a.set_index('review_id').label).fillna(s.A).astype(int)
    else: s['human_consensus']=s.A
    if 'human_consensus' in s:
        for scope,g in [('ALL',s),*s.groupby('subreddit')]: rows.append(metrics(g.human_consensus,g.qwen,'Qwen vs human consensus',scope))
    res=pd.DataFrame(rows); res.to_csv(out/'h_manual_agreement.csv',index=False); print(res[['scope','comparison','n','agreement','kappa','reference_positive']].round(4).to_string(index=False))

def authors(root):
    p=root/'processed'; out=root/'results'/'teacher_feedback'; out.mkdir(parents=True,exist_ok=True)
    df=unique(read_csv(p/'modeling_corpus.csv',usecols=['post_id','subreddit','created_utc','author_hash']),'post_id')
    pred=unique(pd.read_parquet(p/'llm_pred.parquet')[['post_id','llm_pred']],'post_id'); pred.post_id=pred.post_id.astype(str); pred['llm']=binary(pred.llm_pred)
    need(set(df.post_id)==set(pred.post_id),'Corpus and predictions differ')
    df=df.merge(pred[['post_id','llm']],on='post_id',validate='one_to_one'); dt=pd.to_datetime(pd.to_numeric(df.created_utc),unit='s',utc=True,errors='raise'); df['month']=dt.dt.strftime('%Y-%m'); df['post']=df.month>=BREAK
    df=df[df.subreddit.isin(HIST+['LocalLLaMA'])&df.month.between('2021-01','2024-12')].copy()
    df['known']=df.author_hash.str.strip().ne('')&~df.author_hash.str.lower().isin(['nan','none','[deleted]','[removed]'])
    cover=df.groupby(['subreddit','post']).known.agg(['size','sum']).rename(columns={'size':'posts','sum':'known_author_posts'}).reset_index(); cover['coverage']=cover.known_author_posts/cover.posts; cover.to_csv(out/'ij_author_coverage.csv',index=False)
    d=df[df.known].copy(); need(len(d)>0,'No known authors')
    # Observed submission overlap in matched post-period only, not membership.
    overlap=[]
    for period,g in [('post',d[d.post]),('2023',d[d.month.str.startswith('2023')]),('2024',d[d.month.str.startswith('2024')])]:
        local=set(g.loc[g.subreddit=='LocalLLaMA','author_hash'])
        for sub in HIST:
            a=set(g.loc[g.subreddit==sub,'author_hash']); both=len(a&local); union=len(a|local)
            overlap.append(dict(period=period,subreddit=sub,authors=len(a),local_authors=len(local),shared=both,jaccard=both/union if union else np.nan,fraction_sub_also_local=both/len(a) if a else np.nan,fraction_local_also_sub=both/len(local) if local else np.nan))
    pd.DataFrame(overlap).to_csv(out/'i_author_overlap.csv',index=False)
    # Equal-duration 12-month baseline ending Nov 2022 and 12-month follow-up Mar 2023-Feb 2024.
    # Baseline LLM-oriented = >=1 classified GenAI submission; stratify by baseline activity.
    base=d[d.month.between('2021-12','2022-11')]; follow=d[d.month.between('2023-03','2024-02')]
    local=set(follow.loc[follow.subreddit=='LocalLLaMA','author_hash']); trans=[]
    for sub in HIST:
        b=base[base.subreddit==sub].groupby('author_hash').llm.agg(['size','sum']); b['prior_genai']=b['sum']>0
        b['activity']=pd.cut(b['size'],[0,1,3,9,np.inf],labels=['1','2-3','4-9','10+']); stay=set(follow.loc[follow.subreddit==sub,'author_hash']); b['local']=b.index.isin(local); b['stay']=b.index.isin(stay)
        for activity, g in [('ALL',b),*b.groupby('activity',observed=True)]:
            for prior,h in g.groupby('prior_genai'):
                n=len(h); trans.append(dict(subreddit=sub,baseline_activity=str(activity),prior_genai=bool(prior),baseline_authors=n,source_only=int((h.stay&~h.local).sum()),both=int((h.stay&h.local).sum()),local_only=int((~h.stay&h.local).sum()),neither=int((~h.stay&~h.local).sum()),local_rate=h.local.mean(),source_retention=h.stay.mean()))
    pd.DataFrame(trans).to_csv(out/'i_author_transitions.csv',index=False)
    # Exact decomposition of aggregate known-author prevalence change by cohort and posting weights.
    comp=[]; decomp=[]
    for sub in HIST:
        g=d[d.subreddit==sub]; pre=g[~g.post].groupby('author_hash').llm.agg(['size','sum']); post=g[g.post].groupby('author_hash').llm.agg(['size','sum']); cont=pre.index.intersection(post.index); entering=post.index.difference(pre.index); exiting=pre.index.difference(post.index)
        def cohort(tab,ids,period,name):
            q=tab.loc[ids]; n=int(q['size'].sum()); k=int(q['sum'].sum()); comp.append(dict(subreddit=sub,period=period,cohort=name,authors=len(q),posts=n,genai_posts=k,genai_share=k/n if n else np.nan,mean_author_share=(q['sum']/q['size']).mean()))
        cohort(pre,cont,'pre','continuing'); cohort(pre,exiting,'pre','exiting'); cohort(post,cont,'post','continuing'); cohort(post,entering,'post','entering')
        need(len(cont)>0 and pre['size'].sum()>0 and post['size'].sum()>0,f'Insufficient cohort support in {sub}')
        p0=pre['sum'].sum()/pre['size'].sum(); p1=post['sum'].sum()/post['size'].sum(); a=pre.loc[cont]; b=post.loc[cont]; r0=a['sum']/a['size']; r1=b['sum']/b['size']; w0=a['size']/a['size'].sum(); w1=b['size']/b['size'].sum(); c0=float((w0*r0).sum()); c1=float((w1*r1).sum()); within=float(((w0+w1)/2*(r1-r0)).sum()); activity=float(((r0+r1)/2*(w1-w0)).sum()); turnover=float((p1-c1)-(p0-c0)); need(np.isclose(p1-p0,within+activity+turnover),'Decomposition failed')
        decomp.append(dict(subreddit=sub,pre_share=p0,post_share=p1,change_pp=100*(p1-p0),within_author_pp=100*within,activity_reweighting_pp=100*activity,turnover_pp=100*turnover,continuing_authors=len(cont),entering_authors=len(entering),exiting_authors=len(exiting)))
    pd.DataFrame(comp).to_csv(out/'j_author_cohorts.csv',index=False); pd.DataFrame(decomp).to_csv(out/'j_author_decomposition.csv',index=False)
    print('Author-level aggregate results (known hashes only):'); print(pd.DataFrame(decomp).round(3).to_string(index=False)); print('Verify consistent original salt and review coverage before interpreting. No identities exported.')

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=['prepare-manual','evaluate-manual','authors']); parser.add_argument('--root',type=Path,default=Path.cwd()); parser.add_argument('--per-cell',type=int,default=16); args=parser.parse_args(); need(args.per_cell>0,'Positive sample size required')
    {'prepare-manual':lambda:prepare(args.root,args.per_cell),'evaluate-manual':lambda:evaluate(args.root),'authors':lambda:authors(args.root)}[args.command]()
if __name__=='__main__': main()
