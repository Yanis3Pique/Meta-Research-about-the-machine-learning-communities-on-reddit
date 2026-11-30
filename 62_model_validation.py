"""Model-reference title validation (Grok, Claude and ChatGPT adjudication; NOT human validation). Run from repository root.
All text, individual labels and review files stay in processed/human_validation/.
Only aggregate CSV metrics go to results/. No model training or threshold tuning.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, precision_recall_fscore_support,
                             confusion_matrix, f1_score)

ROOT = Path(__file__).resolve().parent
P = ROOT / 'processed'
R = ROOT / 'results'
V = P / 'human_validation'
HIST = ['MachineLearning', 'learnmachinelearning', 'deeplearning']
TYPES = ['question','project','news','discussion','resource','career','research','other']
FIELDS = ['llm_genai','post_type']
SEED = 62026
FILES = ['titles_for_embedding.parquet','llm_sample.parquet','llm_labels.jsonl','llm_pred.parquet','hand_labels.csv', 'doc_topics.parquet', 'bertopic_doc_topics.parquet']
EXTRA = [ROOT/'config/topic_labels.csv', R/'a_bertopic_family_map.csv', R/'a_llm_classifier_cv.csv']


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def unique(df, key='post_id'):
    require(key in df and df[key].notna().all() and df[key].is_unique,
            f'Expected unique nonmissing {key}')
    return df


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def normal(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def binary(series):
    x = series.astype(str).str.strip().str.lower().map({'true':1,'false':0,'1':1,'0':0,'yes':1,'no':0,'1.0':1,'0.0':0})
    require(x.notna().all(), 'Missing or invalid binary label')
    return x.astype(int)


def hash_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def fingerprints():
    return {str(p.relative_to(ROOT)):hash_file(p) for p in [*(P/f for f in FILES),*EXTRA]}


def check_frozen():
    meta = json.loads((V/'manifest.json').read_text(encoding='utf-8'))
    require(meta['sha256']==fingerprints(), 'Inputs changed after preparation. Keep original predictions and samples frozen; do not overwrite this review.')
    require(meta['sample_sha256']==hash_file(V/'private_sample.csv'), 'Private sample changed')
    return read_csv(V/'private_sample.csv')


def sample_holdout(titles, train, per_cell=20):
    """Random within subreddit-year, no training IDs or normalized training titles."""
    unique(titles); unique(train)
    t = titles.copy()
    t['year'] = t.year.astype(int)
    t['key'] = t.text.fillna('').map(normal)
    keys = set(train.text.fillna('').map(normal))
    pool = t[t.subreddit.isin(HIST) & t.year.between(2021,2024) & t.key.ne('') &
             ~t.post_id.isin(train.post_id) & ~t.key.isin(keys)].copy()
    # Global deduplication (including cross-community copies), randomized before keeping first.
    pool = pool.sample(frac=1, random_state=SEED).drop_duplicates('key')
    parts = []
    for sub in HIST:
        for year in range(2021,2025):
            cell = pool[(pool.subreddit==sub)&(pool.year==year)]
            require(len(cell)>=per_cell, f'Insufficient holdout candidates: {sub}/{year}')
            parts.append(cell.sample(per_cell, random_state=SEED+year))
    return pd.concat(parts,ignore_index=True).drop(columns='key')


def validate_source(titles, train, hand, labels, pred):
    for df in [titles,train,hand,labels,pred]: unique(df)
    require(set(train.post_id)==set(labels.post_id), 'Qwen labels do not exactly cover training sample')
    require(len(train)==1992, 'Expected original 1,992-title training sample')
    require(len(hand)==200 and set(hand.post_id)<=set(train.post_id), 'Expected original 200-title hand sheet inside training sample')
    require(set(pred.post_id)==set(titles.post_id), 'Predictions and title export have different IDs')
    t = titles.reset_index(drop=True)
    row = pd.to_numeric(train.row,errors='raise').to_numpy()
    require(np.all(row==row.astype(int)) and np.all((row>=0)&(row<len(t))), 'Invalid training row indices')
    require(np.array_equal(t.iloc[row.astype(int)].post_id.to_numpy(),train.post_id.to_numpy()), 'Training row indices not aligned to title export')
    for d in [train,hand]:
        x=d.merge(t[['post_id','text','subreddit','year']],on='post_id',suffixes=('_old','_new'),validate='one_to_one')
        require(len(x)==len(d) and all(x[f'{c}_old'].astype(str).eq(x[f'{c}_new'].astype(str)).all() for c in ['text','subreddit','year']), 'Title sample no longer matches export')
    binary(labels.llm_genai); binary(pred.llm_pred)
    require(labels.post_type.isin(TYPES).all(),'Invalid Qwen post type')


def prepare(per_cell):
    V.mkdir(parents=True,exist_ok=True)
    if (V/'manifest.json').exists():
        check_frozen(); print('Existing frozen review preserved.'); return
    require(not any(V.glob('reviewer_*.csv')),'Existing reviewer sheets without manifest; refusing overwrite')
    titles = pd.read_parquet(P/FILES[0]); train=pd.read_parquet(P/FILES[1]); labels=pd.read_json(P/FILES[2],lines=True)
    pred=pd.read_parquet(P/FILES[3]); hand=read_csv(P/FILES[4])
    # Check title-export order against current corpus; never regenerate embeddings here.
    corpus=pd.read_csv(P/'modeling_corpus.csv',usecols=['post_id','title'],dtype={'post_id':str},low_memory=False)
    require(corpus.post_id.tolist()==titles.post_id.tolist(),'Corpus and embedding export order differ')
    clean = corpus.title.fillna('').astype(str).str.replace(r'(?:https?://|www\.)\S+', ' ', regex=True, flags=re.I).str.replace(r'^\s*[\[(]\s*[a-z]+\s*[\])]\s*', '', regex=True, flags=re.I).str.strip()
    require(clean.eq(titles.text.fillna('').astype(str)).all(), 'Corpus title text differs from frozen embedding export')
    validate_source(titles,train,hand,labels,pred)
    hold=sample_holdout(titles,train,per_cell)
    cols=['post_id','subreddit','year','text']
    combined=pd.concat([hand[cols].assign(sample='annotator_audit'),hold[cols].assign(sample='classifier_holdout')],ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True)
    combined.insert(0,'review_id',[f'V{i:04d}' for i in range(1,len(combined)+1)])
    combined.to_csv(V/'private_sample.csv',index=False,encoding='utf-8-sig')
    blind=combined[['review_id','text']].assign(llm_genai='',post_type='',note='')
    for who in 'AB': blind.to_csv(V/f'reviewer_{who}.csv',index=False,encoding='utf-8-sig')
    meta={'seed':SEED,'holdout_per_cell':per_cell,'counts':combined['sample'].value_counts().to_dict(), 'sha256':fingerprints(),'sample_sha256':hash_file(V/'private_sample.csv')}
    (V/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'Created two blind sheets: {len(hand)} annotator-audit + {len(hold)} classifier-holdout titles = {len(combined)} titles per reviewer.')
    print('Keep original hand_labels.csv unchanged. Do not inspect private_sample.csv or model outputs while labeling.')


def reviewer(path, sample):
    df=unique(read_csv(path),'review_id')
    require(set(df.review_id)==set(sample.review_id), f'{path.name}: missing or extra IDs')
    df=sample[['review_id','text']].merge(df,on='review_id',validate='one_to_one',suffixes=('_source',''))
    require(df.text.eq(df.text_source).all(), f'{path.name}: title text modified')
    for col in FIELDS: df[col]=df[col].str.strip().str.lower()
    require(df.llm_genai.isin(['yes','no']).all(),f'{path.name}: fill every llm_genai with yes/no')
    require(df.post_type.isin(TYPES).all(),f'{path.name}: invalid/missing post_type')
    return df[['review_id','text',*FIELDS]]


def disagreements(a,b):
    joined=a.merge(b,on=['review_id','text'],suffixes=('_A','_B'),validate='one_to_one')
    diff=joined[(joined.llm_genai_A!=joined.llm_genai_B)|(joined.post_type_A!=joined.post_type_B)].copy()
    for col in FIELDS:
        diff['final_'+col]=np.where(diff[col+'_A']==diff[col+'_B'],diff[col+'_A'],'')
    return joined,diff.assign(adjudication_note='')


def agreement():
    s=check_frozen(); a=reviewer(V/'reviewer_A.csv',s); b=reviewer(V/'reviewer_B.csv',s)
    joined,diff=disagreements(a,b)
    target=V/'adjudication.csv'
    if target.exists():
        old=read_csv(target)
        cols=[c for c in diff if not c.startswith('final_') and c!='adjudication_note']
        require(old[cols].equals(diff[cols].reset_index(drop=True)), 'Reviewer sheets changed after adjudication was prepared')
    else: diff.to_csv(target,index=False,encoding='utf-8-sig')
    reviewer_hashes={who:hash_file(V/f'reviewer_{who}.csv') for who in 'AB'}
    lock=V/'reviewer_lock.json'
    if lock.exists(): require(json.loads(lock.read_text())==reviewer_hashes, 'Reviewer sheets changed after agreement')
    else: lock.write_text(json.dumps(reviewer_hashes),encoding='utf-8')
    j=joined.merge(s[['review_id','sample']],on='review_id',validate='one_to_one')
    rows=[]
    for group,g in [('all',j),*j.groupby('sample')]:
        for col in FIELDS:
            x,y=g[col+'_A'],g[col+'_B']; rows.append(dict(sample=group,field=col,n=len(g),agreement=accuracy_score(x,y),kappa=kappa(x,y)))
    R.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(R/'a_model_interannotator.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(f'{len(diff)} rows require joint review: {target}')


def adjudicated(joined, diff, adjud):
    unique(adjud,'review_id')
    require(set(adjud.review_id)==set(diff.review_id),'Adjudication IDs do not match disagreements')
    fixed=[c for c in diff if not c.startswith('final_') and c!='adjudication_note']
    require(adjud[fixed].reset_index(drop=True).equals(diff[fixed].reset_index(drop=True)), 'Adjudication evidence was changed or reordered')
    gold=joined[['review_id']].copy()
    for c,valid in [('llm_genai',['yes','no']),('post_type',TYPES)]:
        v=adjud['final_'+c].str.strip().str.lower()
        require(v.isin(valid).all(),f'Complete final_{c} for every disagreement')
        same=adjud[c+'_A']==adjud[c+'_B']
        require(v[same].eq(adjud.loc[same,c+'_A']).all(),f'Do not change an agreed {c} label in adjudication')
        lookup=dict(zip(adjud.review_id,v)); gold[c]=joined.review_id.map(lookup).fillna(joined[c+'_A'])
    return gold


def kappa(a,b):
    if len(set(a)|set(b)) < 2: return float('nan')
    return cohen_kappa_score(a,b)


def metrics(gold,pred):
    y=np.asarray(gold,dtype=int); p=np.asarray(pred,dtype=int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    precision,recall,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    return dict(n=len(y),positive_n=int(y.sum()),predicted_positive_n=int(p.sum()),accuracy=accuracy_score(y,p),precision=precision,recall=recall,f1=f1,macro_f1=f1_score(y,p,average='macro',labels=[0,1],zero_division=0),kappa=kappa(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def evaluate():
    s=check_frozen(); a=reviewer(V/'reviewer_A.csv',s); b=reviewer(V/'reviewer_B.csv',s)
    require(json.loads((V/'reviewer_lock.json').read_text())=={who:hash_file(V/f'reviewer_{who}.csv') for who in 'AB'}, 'Reviewer sheets changed after agreement')
    gold_lock=V/'gold_lock.txt'
    gold_hash=hash_file(V/'adjudication.csv')
    if gold_lock.exists(): require(gold_lock.read_text()==gold_hash,'Model-reference labels changed after predictions were revealed')
    j,d=disagreements(a,b); gold=adjudicated(j,d,read_csv(V/'adjudication.csv'))
    g=s.merge(gold,on='review_id',validate='one_to_one'); g['gold']=binary(g.llm_genai)
    lab=unique(pd.read_json(P/FILES[2],lines=True)); lab['qwen']=binary(lab.llm_genai)
    pred=unique(pd.read_parquet(P/FILES[3])); pred['classifier']=binary(pred.llm_pred)
    nmf=unique(pd.read_parquet(P/FILES[5])); bt=unique(pd.read_parquet(P/FILES[6])); topic=pd.read_csv(EXTRA[0]); mapping=pd.read_csv(EXTRA[1])
    require(set(nmf.post_id)==set(pred.post_id)==set(bt.post_id),'Topic/prediction ID sets differ')
    tc=sorted(c for c in nmf if re.fullmatch(r't\d+',c)); require(tc and set(int(c[1:]) for c in tc)==set(topic.topic_id),'NMF topics and mapping differ')
    require(topic.topic_id.is_unique and mapping.topic_id.is_unique,'Duplicate topic map')
    w=nmf[tc].to_numpy(float); require(np.isfinite(w).all() and (w>=0).all(),'Invalid topic weights')
    assigned=~binary(nmf.unassigned).astype(bool); llmcols=[f't{i:02d}' for i in topic.loc[topic.family=='llm_genai','topic_id']]
    require(llmcols,'No LLM family in NMF labels')
    nmf['nmf_dominant']=pd.Series(w.argmax(axis=1),index=nmf.index).map(lambda i:int(tc[i][1:])).map(topic.set_index('topic_id').family).eq('llm_genai').astype(float).where(assigned)
    for cut in [.3,.5]: nmf[f'nmf_weight_{cut}']=(nmf[llmcols].sum(axis=1)>=cut).astype(float).where(assigned)
    bt['bertopic']=bt.topic.map(mapping.set_index('topic_id').family).map(lambda x: float(x=='llm_genai') if pd.notna(x) and x not in {'outlier','unassigned'} else np.nan)
    g=g.merge(lab[['post_id','qwen','post_type']].rename(columns={'post_type':'qwen_type'}),on='post_id',how='left',validate='one_to_one').merge(pred[['post_id','classifier']],on='post_id',validate='one_to_one').merge(nmf[['post_id','nmf_dominant','nmf_weight_0.3','nmf_weight_0.5']],on='post_id',validate='one_to_one').merge(bt[['post_id','bertopic']],on='post_id',validate='one_to_one')
    require(len(g)==len(s),'Some review IDs lost in model join')
    rows=[]
    for sample,sg in g.groupby('sample'):
        models=['qwen'] if sample=='annotator_audit' else ['classifier','nmf_dominant','nmf_weight_0.3','nmf_weight_0.5','bertopic']
        for model in models:
            for group,h in [('ALL',sg),*sg.groupby('subreddit')]:
                x=h[h[model].notna()]; n=len(x)
                if n: rows.append(dict(sample=sample,model=model,subreddit=group,n_reviewed=len(h),coverage=n/len(h),**metrics(x.gold,x[model])))
    out=pd.DataFrame(rows); out.to_csv(R/'a_model_reference_validation.csv',index=False)
    h=g[g['sample']=='annotator_audit']; require(h.qwen_type.notna().all(),'Missing Qwen type')
    pd.DataFrame([dict(n=len(h),accuracy=accuracy_score(h.post_type,h.qwen_type),macro_f1=f1_score(h.post_type,h.qwen_type,labels=TYPES,average='macro',zero_division=0),kappa=kappa(h.post_type,h.qwen_type))]).to_csv(R/'a_model_reference_post_type.csv',index=False)
    gold_lock.write_text(gold_hash,encoding='utf-8')
    g.to_csv(V/'private_gold_and_predictions.csv',index=False,encoding='utf-8-sig')
    print(out[out.subreddit=='ALL'][['sample','model','n','positive_n','coverage','precision','recall','f1','kappa']].round(4).to_string(index=False))
    print('Only aggregate files in results/ may be shared or committed. No classifier fit or threshold changes.')


def topics():
    """Prepare blind topic review AFTER title labels are frozen."""
    require((R/'a_model_reference_validation.csv').exists(),'Complete title validation first to avoid priming reviewers')
    t=pd.read_csv(R/'a_topics.csv'); labels=pd.read_csv(EXTRA[0]); nmf=unique(pd.read_parquet(P/FILES[5])); titles=unique(pd.read_parquet(P/FILES[0])); require(set(nmf.post_id)==set(titles.post_id),'NMF title ID mismatch')
    require(t.topic_id.is_unique and set(t.topic_id)==set(labels.topic_id)==set(range(20)),'Expected 20 topics')
    df=nmf.merge(titles[['post_id','text']],on='post_id',validate='one_to_one'); rows=[]
    for row in t.sort_values('topic_id').itertuples():
        c=f't{row.topic_id:02d}'; eligible=df[df[c]>=.5].drop_duplicates('text'); mode='random weight >= 0.5'
        if len(eligible)<12: eligible=df[df[c]>0].sort_values(c,ascending=False).drop_duplicates('text').head(12); mode='highest positive weights'
        else: eligible=eligible.sample(12,random_state=SEED+row.topic_id)
        ex='\n'.join(f'{i+1}. {x}' for i,x in enumerate(eligible.text))
        rows.append(dict(topic_id=row.topic_id,terms=row.terms,example_method=mode,examples=ex,label='',family='',coherent='',note=''))
    sheet=pd.DataFrame(rows)
    for who in 'AB':
        path=V/f'topics_reviewer_{who}.csv'
        if not path.exists(): sheet.to_csv(path,index=False,encoding='utf-8-sig')
    print('Review 20 topics independently. Families:', ', '.join(sorted(labels.family.unique())))
    print('Do not inspect config/topic_labels.csv until independent reviews are finished.')


def topic_agreement():
    a,b=(unique(read_csv(V/f'topics_reviewer_{who}.csv'),'topic_id') for who in 'AB'); labels=pd.read_csv(EXTRA[0]); families=set(labels.family)
    for x in [a,b]:
        require(set(x.topic_id)==set(map(str,range(20))),'Missing topic IDs')
        for c in ['label','family','coherent']: x[c]=x[c].str.strip()
        require(x.label.ne('').all() and x.family.isin(families).all() and x.coherent.isin(['yes','partly','no']).all(),'Fill all topic labels, family and coherence')
    j=a.merge(b,on=['topic_id','terms','example_method','examples'],suffixes=('_A','_B'),validate='one_to_one'); require(len(j)==20,'Topic review evidence differs')
    rows=[]
    for c in ['family','coherent']: rows.append(dict(field=c,n=len(j),agreement=accuracy_score(j[c+'_A'],j[c+'_B']),kappa=kappa(j[c+'_A'],j[c+'_B'])))
    pd.DataFrame(rows).to_csv(R/'a_model_topic_agreement.csv',index=False)
    target=V/'topics_adjudication.csv'
    if not target.exists():
        j.assign(final_label='',final_family='',final_coherent='',adjudication_note='').to_csv(target,index=False,encoding='utf-8-sig')
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print('Discuss all topics; final decisions stay local until reviewed. No config edits made.')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('action',choices=['prepare','agreement','evaluate','topics','topic-agreement']); ap.add_argument('--per-cell',type=int,default=20); args=ap.parse_args()
    require(args.per_cell>0,'per-cell must be positive')
    if args.action=='prepare': prepare(args.per_cell)
    else: {'agreement':agreement,'evaluate':evaluate,'topics':topics,'topic-agreement':topic_agreement}[args.action]()


if __name__=='__main__': main()
