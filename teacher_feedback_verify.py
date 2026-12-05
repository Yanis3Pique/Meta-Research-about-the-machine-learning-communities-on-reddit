"""Post-feedback verification; no retraining and no changes to frozen artifacts.
Run from repo root: python teacher_feedback_verify.py sensitivity|hash-audit|prepare-holdout|evaluate-holdout
All review sheets private. Aggregate CSVs only in results/teacher_feedback/.
"""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from teacher_feedback_start import HIST, binary, metrics, unique, need, read_csv
from teacher_feedback_controls import CTRL, MONTHS, design, joined

SEED = 20261206
CUTS = [.4,.5,.6,.7,.8]

def paths(root):
    p=root/'processed'; w=p/'teacher_feedback'; o=root/'results'/'teacher_feedback'; o.mkdir(parents=True,exist_ok=True)
    return p,w,o

def history(root):
    p,_,_=paths(root)
    d=unique(read_csv(p/'modeling_corpus.csv',usecols=['post_id','subreddit','created_utc','author_hash']),'post_id')
    q=unique(pd.read_parquet(p/'llm_pred.parquet')[['post_id','llm_prob','llm_pred']],'post_id'); q.post_id=q.post_id.astype(str)
    need(set(d.post_id)==set(q.post_id),'Historical IDs mismatch')
    d=d.merge(q,on='post_id',validate='one_to_one'); d['month']=pd.to_datetime(pd.to_numeric(d.created_utc),unit='s',utc=True).dt.strftime('%Y-%m')
    d['llm_prob']=pd.to_numeric(d.llm_prob,errors='raise'); need(d.llm_prob.between(0,1).all(),'Invalid probabilities')
    need((d.llm_prob.ge(.6).astype(int)==binary(d.llm_pred)).all(),'Threshold mismatch')
    d['known']=d.author_hash.str.strip().ne('')&~d.author_hash.str.lower().isin(['nan','none','[deleted]','[removed]'])
    return d

def decomposition(g):
    pre=g[g.month<'2022-12'].groupby('author_hash').y.agg(['size','sum']); post=g[g.month>='2022-12'].groupby('author_hash').y.agg(['size','sum']); ids=pre.index.intersection(post.index)
    need(len(ids)>0,'No continuing authors'); a=pre.loc[ids]; b=post.loc[ids]; r0=a['sum']/a['size']; r1=b['sum']/b['size']; w0=a['size']/a['size'].sum(); w1=b['size']/b['size'].sum(); p0=pre['sum'].sum()/pre['size'].sum(); p1=post['sum'].sum()/post['size'].sum()
    within=((w0+w1)/2*(r1-r0)).sum(); activity=((r0+r1)/2*(w1-w0)).sum(); turnover=(p1-(w1*r1).sum())-(p0-(w0*r0).sum()); need(np.isclose(p1-p0,within+activity+turnover),'Decomposition failed')
    return dict(change_pp=100*(p1-p0),within_author_pp=100*within,activity_reweighting_pp=100*activity,turnover_pp=100*turnover,continuing_authors=len(ids),mean_author_change_pp=100*(r1-r0).mean())

def sensitivity(root):
    _,w,o=paths(root); d=history(root); c=joined(w/'controls'); c['llm_prob']=pd.to_numeric(c.llm_prob,errors='raise'); need(c.llm_prob.between(0,1).all() and (c.llm_prob.ge(.6).astype(int)==c.llm).all(),'Control probability/label mismatch')
    mrows=[]; arows=[]; trows=[]; curves=[]; coverage=[]
    from statsmodels.stats.contingency_tables import StratifiedTable
    for cut in CUTS:
        h=d.assign(y=d.llm_prob.ge(cut).astype(int)); cc=c.assign(y=c.llm_prob.ge(cut).astype(int)); allp=pd.concat([h[h.subreddit.isin(HIST)],cc],ignore_index=True); p=allp.groupby(['month','subreddit']).y.mean().unstack().reindex(MONTHS)
        need(p[HIST+CTRL].notna().all().all(),'Missing monthly support')
        for name,control in [('both_controls',p[CTRL].mean(axis=1)),*[(s,p[s]) for s in CTRL]]:
            y=100*(p[HIST].mean(axis=1)-control)
            for extra in [False,True]:
                fit=sm.OLS(y,design(MONTHS,'2022-12',extra)).fit(cov_type='HAC',cov_kwds={'maxlags':3}); ci=fit.conf_int(); mrows.append(dict(threshold=cut,comparison=name,spec='other_events' if extra else 'primary',level_pp=fit.params.post,ci_low=ci.loc['post',0],ci_high=ci.loc['post',1],p_level=fit.pvalues.post,slope_pp_month=fit.params.t_since,p_slope=fit.pvalues.t_since))
        k=h[h.known]; local=set(k.loc[k.subreddit.eq('LocalLLaMA')&k.month.between('2023-03','2024-02'),'author_hash'])
        for sub in HIST:
            g=k[k.subreddit.eq(sub)]; arows.append(dict(threshold=cut,subreddit=sub,**decomposition(g)))
            b=g[g.month.between('2021-12','2022-11')].groupby('author_hash').y.agg(['size','sum']); b['prior']=b['sum'].gt(0); b['local']=b.index.isin(local); b['activity']=pd.cut(b['size'],[0,1,3,9,np.inf],labels=['1','2-3','4-9','10+']); arr=[]
            for _,z in b.groupby('activity',observed=True):
                tab=pd.crosstab(z.prior,z.local).reindex(index=[True,False],columns=[True,False],fill_value=0).to_numpy();
                if (tab.sum(axis=1)>0).all() and (tab.sum(axis=0)>0).all(): arr.append(tab)
            if arr:
                st=StratifiedTable(np.stack(arr,axis=2)); lo,hi=st.oddsratio_pooled_confint()
                trows.append(dict(threshold=cut,subreddit=sub,odds_ratio=st.oddsratio_pooled,ci_low=lo,ci_high=hi,n_strata=len(arr)))
            if cut==.6:
                follow=k[k.month.between('2023-03','2024-12')&k.subreddit.eq('LocalLLaMA')].groupby('author_hash').month.min()
                for prior,z in b.groupby('prior'):
                    first=follow.reindex(z.index)
                    for end in pd.period_range('2023-03','2024-12',freq='M').astype(str):
                        n=int(first.le(end).sum()); curves.append(dict(subreddit=sub,prior_genai=bool(prior),month=end,baseline_authors=len(z),cumulative_local_authors=n,cumulative_rate=n/len(z)))
        if cut==.6:
            for (sub,post),g in h[h.subreddit.isin(HIST)].groupby(['subreddit',h.month.ge('2022-12')]):
                coverage.append(dict(subreddit=sub,post=post,all_posts=len(g),known_posts=int(g.known.sum()),known_share=g.loc[g.known,'y'].mean(),unknown_share=g.loc[~g.known,'y'].mean(),all_share=g.y.mean()))
    r=pd.DataFrame(mrows); r['q_level_all_sensitivity']=multipletests(r.p_level,method='fdr_bh')[1]; r['q_slope_all_sensitivity']=multipletests(r.p_slope,method='fdr_bh')[1]
    for name,table in [('g_threshold_sensitivity',r),('j_threshold_sensitivity',pd.DataFrame(arows)),('i_threshold_sensitivity',pd.DataFrame(trows)),('i_cumulative_transitions',pd.DataFrame(curves)),('ij_author_missingness',pd.DataFrame(coverage))]: table.to_csv(o/f'{name}.csv',index=False)
    print(r[r.comparison.eq('both_controls')].round(4).to_string(index=False)); print(pd.DataFrame(arows).round(3).to_string(index=False)); print('Sensitivity outputs saved. Thresholds are checks, not tuned choices.')

def hash_audit(root):
    import zstandard as zstd
    import io
    _,_,o=paths(root); d=history(root); raw=root/'reddit'/'subreddits24'; names={}; hashes={}; counts=[]
    # Use ephemeral digest of raw author names, never save names or digests. Cross-check all matched known posts.
    import secrets
    salt=secrets.token_bytes(32)
    for sub in HIST+['LocalLLaMA']:
        g=d[d.subreddit.eq(sub)&d.known]; expected=dict(zip(g.post_id,g.author_hash)); seen=set(); pairs=0; invalid=0
        with (raw/f'{sub}_submissions.zst').open('rb') as f, zstd.ZstdDecompressor().stream_reader(f,read_across_frames=True) as reader, io.TextIOWrapper(reader,encoding='utf-8',errors='replace') as lines:
            for line in lines:
                try: row=json.loads(line)
                except ValueError: continue
                pid=str(row.get('id',''))
                if pid not in expected or pid in seen: continue
                seen.add(pid); name=row.get('author'); digest=expected[pid]
                if not isinstance(name,str) or name in ('','[deleted]','[removed]'): invalid+=1; continue
                token=hashlib.sha256(salt+name.encode()).digest(); names.setdefault(token,set()).add(digest); hashes.setdefault(digest,set()).add(token); pairs+=1
        counts.append(dict(subreddit=sub,known_corpus_posts=len(expected),matched_raw_posts=len(seen),usable_pairs=pairs,invalid_raw_author=invalid)); print(counts[-1],flush=True)
    totals=dict(distinct_raw_authors=len(names),distinct_frozen_hashes=len(hashes),raw_authors_with_multiple_hashes=sum(len(v)>1 for v in names.values()),frozen_hashes_with_multiple_authors=sum(len(v)>1 for v in hashes.values()))
    pd.DataFrame(counts).to_csv(o/'ij_hash_audit_coverage.csv',index=False); pd.DataFrame([totals]).to_csv(o/'ij_hash_audit_consistency.csv',index=False); print(totals)

def norm(x): return ' '.join(unicodedata.normalize('NFKC',str(x)).casefold().split())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare_holdout(root,per_cell):
    p,w,_=paths(root); v=w/'independent_holdout'; v.mkdir(exist_ok=True); need(not any(v.iterdir()),'Holdout already exists; preserve annotations')
    titles=unique(pd.read_parquet(p/'titles_for_embedding.parquet'),'post_id'); train=unique(pd.read_parquet(p/'llm_sample.parquet'),'post_id'); titles['year']=titles.year.astype(int); titles['key']=titles.text.fillna('').map(norm)
    exclude=set(train.text.fillna('').map(norm)); excluded_ids=set(train.post_id.astype(str)); old=p/'human_validation'/'private_sample.csv'
    if old.exists():
        a=read_csv(old); exclude.update(a.text.map(norm)); excluded_ids.update(a.post_id.astype(str))
    pool=titles[titles.subreddit.isin(HIST)&titles.year.between(2021,2024)&titles.key.ne('')&~titles.key.isin(exclude)&~titles.post_id.astype(str).isin(excluded_ids)].sample(frac=1,random_state=SEED).drop_duplicates('key')
    need(pool.groupby(['subreddit','year']).size().size==12,'Missing historical cell')
    s=pool.groupby(['subreddit','year'],group_keys=False).sample(n=per_cell,random_state=SEED).sample(frac=1,random_state=SEED+1).reset_index(drop=True); s.insert(0,'review_id',[f'V2{i+1:04d}' for i in range(len(s))]); key=v/'private_key.csv'; s[['review_id','post_id','subreddit','year','text']].to_csv(key,index=False,encoding='utf-8-sig'); (v/'manifest.json').write_text(json.dumps({'key_sha256':sha(key),'n':len(s),'per_cell':per_cell,'seed':SEED}));
    for who in 'AB': s[['review_id','text']].assign(llm_genai='',note='').to_csv(v/f'reviewer_{who}.csv',index=False,encoding='utf-8-sig')
    print(f'{len(s)} fresh out-of-training titles per reviewer at {v}. Do not open private key or use AI. Import CSV as text, not formulas.')

def evaluate_holdout(root):
    p,w,o=paths(root); v=w/'independent_holdout'; key=v/'private_key.csv'; need(sha(key)==json.loads((v/'manifest.json').read_text())['key_sha256'],'Key changed'); s=unique(read_csv(key),'review_id'); lock=v/'review_lock.json'; hashes={}
    for who in 'AB':
        f=v/f'reviewer_{who}.csv'; a=unique(read_csv(f),'review_id'); need(set(a.review_id)==set(s.review_id),'Review IDs changed'); a=a.set_index('review_id').loc[s.review_id].reset_index(); need(a.text.equals(s.text),'Review text changed'); s[who]=binary(a.llm_genai); hashes[who]=sha(f)
    if lock.exists(): need(json.loads(lock.read_text())==hashes,'Reviewer files modified after evaluation')
    else: lock.write_text(json.dumps(hashes))
    diff=s[s.A.ne(s.B)][['review_id','text','A','B']]; adj=v/'human_adjudication.csv'
    if len(diff) and not adj.exists(): diff.assign(llm_genai='',note='').to_csv(adj,index=False,encoding='utf-8-sig'); print(f'{len(diff)} disagreements: resolve blindly in {adj}, rerun'); return
    if len(diff):
        a=unique(read_csv(adj),'review_id'); need(set(a.review_id)==set(diff.review_id),'Adjudication IDs mismatch'); a=a.set_index('review_id').loc[diff.review_id].reset_index(); need(a.text.equals(diff.reset_index(drop=True).text),'Adjudication text changed'); s['consensus']=s.review_id.map(pd.Series(binary(a.llm_genai).values,index=a.review_id)).fillna(s.A).astype(int)
    else: s['consensus']=s.A
    pred=unique(pd.read_parquet(p/'llm_pred.parquet')[['post_id','llm_pred']],'post_id'); pred.post_id=pred.post_id.astype(str); n=len(s); s=s.merge(pred,on='post_id',validate='one_to_one'); need(len(s)==n,'Missing predictions'); s['pred']=binary(s.llm_pred); rows=[]
    for scope,g in [('ALL',s),*s.groupby('subreddit')]:
        for ref,pr,name in [(g.A,g.B,'Human A vs B'),(g.A,g.pred,'Classifier vs Human A'),(g.B,g.pred,'Classifier vs Human B'),(g.consensus,g.pred,'Classifier vs consensus')]: rows.append(metrics(ref,pr,name,scope))
    r=pd.DataFrame(rows); r.to_csv(o/'h_independent_classifier_validation.csv',index=False); print(r.round(4).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('command',choices=['sensitivity','hash-audit','prepare-holdout','evaluate-holdout']); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--per-cell',type=int,default=10); a=ap.parse_args(); need(a.per_cell>0,'Invalid sample size'); {'sensitivity':lambda:sensitivity(a.root),'hash-audit':lambda:hash_audit(a.root),'prepare-holdout':lambda:prepare_holdout(a.root,a.per_cell),'evaluate-holdout':lambda:evaluate_holdout(a.root)}[a.command]()
