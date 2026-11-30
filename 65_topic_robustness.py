"""Task A sensitivity: visibility, dominant topics, paired title+body projection.
Run from project root. No training, no change to canonical results.
The saved title TF-IDF/NMF model is reused for longer text (not an independent
body-trained topic model). eligible_50 is the existing corpus flag, not a word count.
"""
import importlib
import pickle
import re
import numpy as np
import pandas as pd
import common

tt = importlib.import_module('13_topics_time')
FAMILIES = tt.FAMILY_ORDER


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def binary(s):
    x = s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    require(x.notna().all(), 'Invalid/missing boolean: '+str(s.name))
    return x.astype(bool)


def align(corpus, other):
    require(corpus.post_id.is_unique and other.post_id.is_unique, 'Duplicate post IDs')
    require(set(corpus.post_id)==set(other.post_id), 'Post ID sets differ')
    return other.set_index('post_id').loc[corpus.post_id].reset_index()


def aggregate(c, w, mask, variant):
    d = pd.DataFrame(w, index=c.index).loc[mask].copy()
    d['subreddit']=c.loc[mask,'subreddit']; d['month']=c.loc[mask,'month']
    g=d.groupby(['subreddit','month'])
    p=g.mean().stack().rename('prevalence').reset_index().rename(columns={'level_2':'family'})
    p=p.merge(g.size().rename('posts').reset_index(),on=['subreddit','month'])
    return p.assign(sample=variant)


def family_weights(w, families):
    return pd.DataFrame({f:w[:,np.array(families)==f].sum(axis=1) for f in FAMILIES})


def dominant(w, families):
    return pd.get_dummies(pd.Series(np.array(families)[w.argmax(axis=1)])).reindex(columns=FAMILIES,fill_value=0).astype(float)


def fit_checked(prev):
    # Keep the existing >=100 posts/month rule; skip incomplete 48-month series
    # rather than quietly applying HAC to irregularly spaced time points.
    expected=set(pd.period_range('2021-01','2024-12',freq='M').astype(str))
    keep=[]; audit=[]
    for (sample,sub,fam),g in prev.groupby(['sample','subreddit','family']):
        if sub not in common.HISTORICAL: continue
        eligible=g[g.posts>=tt.MIN_POSTS]
        ok=set(eligible.month)==expected and len(eligible)==48
        audit.append(dict(sample=sample,subreddit=sub,family=fam,months_total=len(g),months_eligible=len(eligible),minimum_monthly_posts=int(g.posts.min()),status='ok' if ok else 'insufficient monthly support'))
        if ok: keep.append(eligible)
    require(bool(audit),'No historical series')
    if not keep: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame(audit)
    p=pd.concat(keep,ignore_index=True)
    its,pl=tt.run_its(p,FAMILIES)
    mx=pl.assign(abs_level=pl.beta_level.abs()).groupby(['sample','subreddit','family']).abs_level.max().rename('max_placebo_abs_level')
    its=its.join(mx,on=['sample','subreddit','family'])
    its['beats_all_placebos']=its.beta_level.abs()>its.max_placebo_abs_level
    return its,pl,pd.DataFrame(audit)


def project_body(c, idx, bundle):
    import spacy
    nlp=spacy.load('en_core_web_sm',disable=['parser','ner'])
    model,vec=bundle['model'],bundle['vectorizer']
    out=[]
    # Process in bounded batches; single process avoids Windows multiprocessing issues.
    for start in range(0,len(idx),512):
        part=c.loc[idx[start:start+512]]
        cleaned=[common.clean_title(t+' '+b) for t,b in zip(part.title.fillna(''),part.body.fillna(''))]
        nlp.max_length=max(nlp.max_length,max(map(len,cleaned),default=0)+1)
        lemmas=[]
        for doc in nlp.pipe(cleaned,batch_size=32,n_process=1):
            tokens=[]
            for tok in doc:
                if not any(ch.isalpha() for ch in tok.text): continue
                lemma=tok.text if tok.text.isupper() or any(ch.isdigit() for ch in tok.text) else tok.lemma_
                lemma=common.LEMMA_FIXES.get(lemma.lower().strip("-.'"),lemma.lower().strip("-.'"))
                if len(lemma)>=2: tokens.append(lemma)
            lemmas.append(' '.join(tokens))
        out.append(model.transform(vec.transform(lemmas)))
        if start%5120==0: print(f'Body projection: {min(start+512,len(idx)):,}/{len(idx):,}',flush=True)
    require(bool(out),'No eligible body posts')
    return common.normalize_rows(np.vstack(out))


def main():
    require(tt.design(pd.Index(['2022-11','2022-12','2023-01']),'2022-12').t_since.tolist()==[0,0,1],'ITS correction missing')
    c=common.load_corpus(['title','body','eligible_50','is_removed','stickied'])
    nmf=align(c,pd.read_parquet(common.PROCESSED/'doc_topics.parquet'))
    bt=align(c,pd.read_parquet(common.PROCESSED/'bertopic_doc_topics.parquet'))
    pred=align(c,pd.read_parquet(common.PROCESSED/'llm_pred.parquet'))
    labels=pd.read_csv(common.CONFIG/'topic_labels.csv').set_index('topic_id')
    tc=sorted([x for x in nmf if re.fullmatch(r't\d+',x)],key=lambda x:int(x[1:]))
    require(labels.index.is_unique and set(labels.index)=={int(x[1:]) for x in tc},'Topic IDs mismatch')
    families=labels.loc[[int(x[1:]) for x in tc],'family'].tolist()
    require(set(families)<=set(FAMILIES),'Unknown family')
    w=nmf[tc].to_numpy(float); assigned=~binary(nmf.unassigned)
    require(np.isfinite(w).all() and (w>=0).all() and np.allclose(w.sum(1),assigned.astype(float),atol=1e-5),'Invalid normalized NMF weights')
    hist=c.subreddit.isin(common.HISTORICAL)
    visible=binary(c.is_removed).eq(False)&binary(c.stickied.fillna(0)).eq(False)
    fam=family_weights(w,families); dom=dominant(w,families)
    mapping=pd.read_csv(common.RESULTS/'a_bertopic_family_map.csv').set_index('topic_id').family
    require(mapping.index.is_unique,'Duplicate BERTopic mapping')
    bf=bt.topic.map(mapping); bv=bf.isin(FAMILIES)
    bw=pd.get_dummies(bf).reindex(columns=FAMILIES,fill_value=0).astype(float)
    cp=pd.DataFrame({'llm_genai':binary(pred.llm_pred).astype(float)})
    rows=[]
    for name,weights,valid in [('nmf_weight',fam,assigned),('nmf_dominant',dom,assigned),('bertopic',bw,bv),('classifier',cp,pd.Series(True,index=c.index))]:
        for suffix,mask in [('submitted',hist),('visible',hist&visible)]:
            rows.append(aggregate(c,weights,mask&valid,name+'_'+suffix))
    eligible=hist&binary(c.eligible_50)&c.body.fillna('').str.strip().ne('')
    idx=c.index[eligible].to_numpy()
    with open(common.PROCESSED/'nmf_model.pkl','rb') as f: bundle=pickle.load(f)
    require(bundle['model'].components_.shape[0]==len(tc) and [int(x[1:]) for x in tc]==list(range(len(tc))),'Saved NMF topic order mismatch')
    body=project_body(c,idx,bundle)
    body_assigned=body.sum(axis=1)>0
    paired=assigned.loc[idx].to_numpy()&body_assigned
    audit=c.loc[idx,['subreddit','month']].assign(title_assigned=assigned.loc[idx].to_numpy(),body_assigned=body_assigned,paired=paired)
    coverage=audit.groupby(['subreddit','month']).agg(eligible=('paired','size'),title_assigned=('title_assigned','sum'),body_assigned=('body_assigned','sum'),paired=('paired','sum')).reset_index()
    pc=c.loc[idx].reset_index(drop=True); mask=pd.Series(paired)
    rows.append(aggregate(pc,family_weights(w[idx],families),mask,'nmf_paired_title'))
    rows.append(aggregate(pc,family_weights(body,families),mask,'nmf_paired_title_body'))
    prev=pd.concat(rows,ignore_index=True)
    its,pl,support=fit_checked(prev)
    for name,df in [('monthly',prev),('its',its),('placebo',pl),('support',support),('body_coverage',coverage)]:
        df.to_csv(common.RESULTS/f'a_robustness_{name}.csv',index=False)
    print('Paired eligible body posts:',int(paired.sum()),'/',len(idx))
    print(support.groupby(['sample','status']).size().to_string())
    if len(its): print(its[its.family.isin(['llm_genai','classic_dl_cv'])][['sample','subreddit','family','beta_level','q_level','beta_slope','q_slope','gap_pp','beats_all_placebos']].round(4).to_string(index=False))
    print('Sensitivity only. No model or canonical result overwritten.')

if __name__=='__main__': main()
