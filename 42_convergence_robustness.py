"""Task D closeout sensitivity (aggregate-only). Uses existing fitted artifacts.
Run from project root, e.g. python 42_convergence_robustness.py.
No embedding generation, no topic/classifier refit, no canonical outputs overwritten.
Balanced quarterly samples are matched in size across four conditions; cap 1000
for runtime. Subreddit-prediction classifiers are fitted in CV, not the LLM classifier.
"""
import argparse
import re
import unicodedata
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import common

SUBS = common.HISTORICAL
SHORT = {'MachineLearning':'ML','learnmachinelearning':'learnML','deeplearning':'DL'}
QUARTERS = [f'{y}Q{q}' for y in range(2021,2025) for q in range(1,5)]
CONDITIONS = ['all','no_crossposts','non_llm','non_llm_no_crossposts']
# Deliberately narrow lexical mask; no generic words such as model, code, build.
MASK = re.compile(r'\b(?:chat\s*gpt|gpt\d*|llms?|large language models?|generative ai|genai|llama\d*|mistral|mixtral|claude|gemini|qwen\d*|rag|retrieval augmented generation|stable diffusion|dall\s*e\d*|midjourney|lora|qlora|prompt engineering)\b',re.I)
LEAK = re.compile(r'\b(?:machinelearning|learnmachinelearning|deeplearning|localllama|learnml)\b|\br\s*/\s*(?:ml|dl|machinelearning|learnmachinelearning|deeplearning|localllama)\b',re.I)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def align(c,d):
    require(c.post_id.is_unique and d.post_id.is_unique,'Duplicate post IDs')
    require(set(c.post_id)==set(d.post_id),'Post ID sets differ')
    return d.set_index('post_id').loc[c.post_id].reset_index()

def binary(s):
    a=s.astype(str).str.strip().str.lower().map({'1':True,'1.0':True,'true':True,'0':False,'0.0':False,'false':False})
    require(a.notna().all(),f'Invalid boolean {s.name}')
    return a.to_numpy(bool)

def title_key(t):
    # Exact after Unicode/case/whitespace normalization; no fuzzy matching.
    return ' '.join(unicodedata.normalize('NFKC',str(t)).casefold().split())

def crossposts(c):
    keys=c.title.fillna('').map(title_key)
    hit=np.zeros(len(c),bool)
    # Only repeated nonempty titles can be matches.
    dup=keys.ne('') & keys.duplicated(keep=False)
    x=c.loc[dup,['subreddit','created_utc']].assign(key=keys[dup])
    for _,g in x.groupby('key',sort=False):
        if g.subreddit.nunique()<2: continue
        for s,h in g.groupby('subreddit'):
            other=np.sort(g.loc[g.subreddit.ne(s),'created_utc'].to_numpy(np.int64))
            v=h.created_utc.to_numpy(np.int64)
            pos=np.searchsorted(other,v-7*86400)
            valid=pos<len(other)
            good=np.zeros(len(v),bool)
            good[valid]=other[pos[valid]]<=v[valid]+7*86400
            hit[h.index.to_numpy()]=good
    return hit

def clean_lexical(s):
    return s.fillna('').astype(str).str.replace(LEAK,' ',regex=True)

def jsd(a,b):
    return float(jensenshannon(a,b,base=2)**2)

def cosine_distance(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    require(den>0,'Zero centroid')
    return float(1-np.clip(a@b/den,-1,1))

def cv_result(X,y,est):
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    pred=cross_val_predict(est,X,y,cv=cv,n_jobs=1)
    return f1_score(y,pred,average='macro'),confusion_matrix(y,pred,labels=SUBS)

def sample_indices(pools,n,rng):
    return np.concatenate([rng.choice(pools[s],n,replace=False) for s in SUBS])

def pair_boot(X,pools,n,boots,rng,metric):
    pairs=list(combinations(SUBS,2)); real={p:[] for p in pairs}; null={p:[] for p in pairs}
    for _ in range(boots):
        vals={s:np.asarray(X[rng.choice(pools[s],n,replace=True)],dtype=np.float32) for s in SUBS}
        means={s:v.mean(axis=0) for s,v in vals.items()}
        for a,b in pairs:
            real[a,b].append(metric(means[a],means[b]))
            # Permute pooled bootstrap rows, retaining equal sample sizes.
            pooled=np.concatenate([vals[a],vals[b]],axis=0)
            perm=rng.permutation(2*n)
            null[a,b].append(metric(pooled[perm[:n]].mean(axis=0),pooled[perm[n:]].mean(axis=0)))
    rows=[]
    for a,b in pairs:
        r=np.array(real[a,b]); z=np.array(null[a,b]); ex=r-z
        rows.append(dict(pair=f'{SHORT[a]}–{SHORT[b]}',distance=r.mean(),null=z.mean(),excess=ex.mean(),excess_lo=np.quantile(ex,.025),excess_hi=np.quantile(ex,.975)))
    return rows

def ref_boot(W,idx,n,ref,own,boots,rng):
    r=[]; d=[]
    for _ in range(boots):
        mu=W[rng.choice(idx,n,replace=True)].mean(axis=0)
        r.append(jsd(mu,ref)); d.append(jsd(mu,own))
    return dict(jsd_to_localllama2023=np.mean(r),ref_lo=np.quantile(r,.025),ref_hi=np.quantile(r,.975),drift_from_2021h1=np.mean(d))

def trends(df,keys,value):
    out=[]
    for key,g in df.groupby(keys,sort=False):
        g=g.sort_values('quarter'); q=g.quarter.tolist(); y=g[value].to_numpy(float)
        t=np.array([QUARTERS.index(x) for x in q]); post=t>=8
        tau,p=kendalltau(t,y)
        # Exploratory OLS trend + first full post quarter, not a causal ITS.
        fit=sm.OLS(y,sm.add_constant(np.column_stack([t,post.astype(int)]))).fit(cov_type='HAC',cov_kwds={'maxlags':1})
        out.append(dict(zip(keys,key if isinstance(key,tuple) else (key,)))|dict(n_quarters=len(y),kendall_tau=tau,p_tau=p,mean_pre=y[~post].mean(),mean_post=y[post].mean(),ols_trend=fit.params[1],p_trend=fit.pvalues[1],ols_post=fit.params[2],p_post=fit.pvalues[2]))
    a=pd.DataFrame(out)
    for p in ['p_tau','p_trend','p_post']:
        good=a[p].notna(); a['q_'+p[2:]]=np.nan
        if good.any(): a.loc[good,'q_'+p[2:]]=multipletests(a.loc[good,p],method='fdr_bh')[1]
    return a

def fightin_words(c,lemmas,keep,stop):
    """Monroe-style log odds with informative Dirichlet prior from pooled counts.
    Prior total mass 1000 tokens; descriptive rankings, not hypothesis tests.
    """
    idx=np.flatnonzero(keep & c.subreddit.isin(SUBS).to_numpy())
    v=CountVectorizer(stop_words=stop,min_df=5,token_pattern=r'(?u)\b\w\w+\b')
    X=v.fit_transform(lemmas.iloc[idx]); words=v.get_feature_names_out()
    total=np.asarray(X.sum(axis=0)).ravel().astype(float)
    alpha=1000*total/total.sum(); a0=alpha.sum(); rows=[]
    for period,mask in [('2021-22',c.quarter.iloc[idx].str[:4].astype(int).to_numpy()<=2022),('2023-24',c.quarter.iloc[idx].str[:4].astype(int).to_numpy()>=2023)]:
        ss=c.subreddit.iloc[idx].to_numpy()
        for s in SUBS:
            a=np.asarray(X[mask&(ss==s)].sum(axis=0)).ravel(); b=np.asarray(X[mask&(ss!=s)].sum(axis=0)).ravel()
            x=a+alpha; y=b+alpha
            delta=np.log(x/(a.sum()+a0-x))-np.log(y/(b.sum()+a0-y))
            zz=delta/np.sqrt(1/x+1/y)
            # Suppress extremely rare community terms; no raw titles in exports.
            order=np.argsort(zz)[::-1]; order=order[a[order]>=5][:15]
            for rank,k in enumerate(order,1): rows.append(dict(period=period,subreddit=s,rank=rank,term=words[k],z=zz[k],log_odds=delta[k],count_sub=a[k],count_other=b[k]))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--cap',type=int,default=1000); ap.add_argument('--embedding-boots',type=int,default=100); args=ap.parse_args()
    require(args.cap>=100 and args.embedding_boots>=20,'Insufficient cap or bootstrap count')
    c=common.load_corpus(['title']).reset_index(drop=True)
    pred=align(c,pd.read_parquet(common.PROCESSED/'llm_pred.parquet'))
    topic=align(c,pd.read_parquet(common.PROCESSED/'doc_topics.parquet'))
    lem=align(c,pd.read_parquet(common.PROCESSED/'titles_lemma.parquet'))
    export=pd.read_parquet(common.PROCESSED/'titles_for_embedding.parquet')
    require(c.post_id.is_unique and np.array_equal(c.post_id.to_numpy(),export.post_id.to_numpy()),'Embedding export order differs from corpus; stop before using cached embeddings')
    training=pd.read_parquet(common.PROCESSED/'llm_sample.parquet'); r=training.row.to_numpy(int)
    require((r>=0).all() and (r<len(c)).all() and np.array_equal(export.post_id.iloc[r].to_numpy(),training.post_id.to_numpy()),'Training row alignment failed')
    cols=sorted([x for x in topic if re.fullmatch(r't\d+',x)],key=lambda x:int(x[1:])); W=topic[cols].to_numpy(np.float32)
    assigned=~binary(topic.unassigned); llm=binary(pred.llm_pred)
    require(np.isfinite(W).all() and (W>=0).all() and np.allclose(W.sum(1),assigned.astype(float),atol=1e-5),'Invalid NMF weights')
    embeddings={}
    for slug in ['qwen3-embedding-0-6b','qwen3-embedding-4b']:
        p=common.PROCESSED/f'embeddings_{slug}.npy'; E=np.load(p,mmap_mode='r')
        require(E.ndim==2 and len(E)==len(c),f'Embedding length mismatch {slug}')
        # Check finite vectors and nonzero norm in bounded batches.
        for start in range(0,len(E),8192):
            b=np.asarray(E[start:start+8192],np.float32)
            require(np.isfinite(b).all() and (np.linalg.norm(b,axis=1)>0).all(),f'Invalid embedding rows {slug}')
        embeddings[slug]=E
    cross=crossposts(c); print(f'Cross-post matched titles: {cross.sum():,} / {len(c):,}',flush=True)
    hist=c.subreddit.isin(SUBS).to_numpy(); texts=clean_lexical(lem.lemma)
    stop=common.stopwords(); sub=c.subreddit.to_numpy(); quarter=c.quarter.to_numpy()
    masks={'all':assigned,'no_crossposts':assigned&~cross,'non_llm':assigned&~llm,'non_llm_no_crossposts':assigned&~cross&~llm}
    audit=c[['subreddit','quarter']].assign(cross=cross,llm=llm,assigned=assigned).groupby(['subreddit','quarter']).agg(posts=('cross','size'),crossposts=('cross','sum'),llm_posts=('llm','sum'),nmf_assigned=('assigned','sum')).reset_index()
    audit['crosspost_rate']=audit.crossposts/audit.posts
    # Fixed reference across conditions (including non-LLM sensitivity); H8 reported
    # primarily for all and no_crossposts. Reference does not change with quarter.
    refidx=(sub=='LocalLLaMA')&np.char.startswith(quarter.astype(str),'2023')&assigned&~cross
    require(refidx.sum()>0,'Missing LocalLLaMA 2023 reference')
    ref=W[refidx].mean(0)
    own={s:W[(sub==s)&np.isin(quarter,['2021Q1','2021Q2'])&assigned&~cross].mean(0) for s in SUBS}
    rng=np.random.default_rng(42); distances=[]; classes=[]; conf=[]; refs=[]; support=[]
    for q in QUARTERS:
        pools={k:{s:np.flatnonzero(m&hist&(quarter==q)&(sub==s)) for s in SUBS} for k,m in masks.items()}
        n=min(args.cap,min(len(v) for p in pools.values() for v in p.values()))
        require(n>=100,f'Insufficient matched support in {q}: {n}')
        for condition,p in pools.items():
            for s,i in p.items(): support.append(dict(quarter=q,condition=condition,subreddit=s,available=len(i),n_per_sub=n))
            idx=sample_indices(p,n,rng); y=sub[idx]
            text=texts.iloc[idx]
            lex=[('tfidf',text)]
            if condition=='all': lex.append(('tfidf_focused_mask',text.str.replace(MASK,' ',regex=True)))
            for model,X in lex+[(slug,np.asarray(E[idx],np.float32)) for slug,E in embeddings.items()]:
                est=LogisticRegression(max_iter=3000,C=1.0)
                if model.startswith('tfidf'): est=make_pipeline(TfidfVectorizer(stop_words=stop,ngram_range=(1,2),min_df=3,sublinear_tf=True),est)
                score,cm=cv_result(X,y,est)
                classes.append(dict(quarter=q,condition=condition,model=model,n_per_sub=n,macro_f1=score))
                for i,s in enumerate(SUBS):
                    for j,t in enumerate(SUBS): conf.append(dict(quarter=q,condition=condition,model=model,actual=s,predicted=t,n=int(cm[i,j])))
            for model,X,metric,boots in [('nmf_jsd',W,jsd,200)]+[(s,E,cosine_distance,args.embedding_boots) for s,E in embeddings.items()]:
                for row in pair_boot(X,p,n,boots,rng,metric): distances.append(row|dict(quarter=q,condition=condition,model=model,n_per_sub=n,boots=boots))
            for s,i in p.items(): refs.append(ref_boot(W,i,n,ref,own[s],200,rng)|dict(quarter=q,condition=condition,subreddit=s,n_per_sub=n,reference_posts=int(refidx.sum())))
        print(f'{q} complete (matched n={n:,} per subreddit)',flush=True)
    D=pd.DataFrame(distances); C=pd.DataFrame(classes); R=pd.DataFrame(refs)
    T=pd.concat([trends(D,['model','condition','pair'],'excess').assign(measure='excess_distance'),trends(C,['model','condition'],'macro_f1').assign(measure='macro_f1'),trends(R,['condition','subreddit'],'jsd_to_localllama2023').assign(measure='reference_jsd')],ignore_index=True)
    F=fightin_words(c,texts,assigned&~cross,stop)
    for name,df in [('crossposts',audit),('support',pd.DataFrame(support)),('distance',D),('classifier',C),('confusion',pd.DataFrame(conf)),('reference',R),('trends',T),('fightin_words',F)]:
        df.to_csv(common.RESULTS/f'd_robustness_{name}.csv',index=False)
    print(T[['measure','model','condition','pair','subreddit','kendall_tau','p_tau','q_tau']].round(4).to_string(index=False))
    print('Sensitivity only. No canonical results overwritten.')

if __name__=='__main__': main()
