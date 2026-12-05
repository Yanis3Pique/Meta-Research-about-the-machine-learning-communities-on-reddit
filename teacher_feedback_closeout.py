"""Final CPU-only feedback checks. No model fitting, no new annotations.
Run from repo root: python teacher_feedback_closeout.py lexical|replay
Lexical indicator is a narrow alternative measurement, not human truth.
Replay uses cached local inputs in an isolated temporary directory; no raw or GPU regeneration.
"""
import argparse
import re
import os
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from teacher_feedback_start import HIST, binary, metrics, unique, need, read_csv, authors, evaluate
from teacher_feedback_controls import CTRL, MONTHS, design, joined, analyze, review_results
from teacher_feedback_verify import history, decomposition, sensitivity, hash_audit, evaluate_holdout

# Fixed high-specificity vocabulary; avoid generic AI, transformer, chatbot, diffusion,
# embedding, prompt, attention and generic model names on their own.
# This is a conservative explicit-mention proxy, not a comprehensive semantic label.
PATTERN = re.compile(r"\b(?:large[ -]language[ -]models?|llms?|generative[ -](?:ai|artificial intelligence)|"
    r"chat[ -]?gpt|gpt[ -]?(?:2|3(?:\.5)?|4(?:o|\.0)?)(?![\w.])|gpt[ -]?neo(?:x)?|"
    r"llama[ -]?[123](?:\.\d+)?|llama\.cpp|alpaca[ -]?7b|vicuna[ -]?(?:7b|13b)|"
    r"stable[ -]diffusion|sdxl|dall[ -]?[eé](?:[ -]?[23])?|midjourney|"
    r"text[ -]to[ -](?:image|video|audio)|image[ -]generation|generative adversarial networks?|"
    r"retrieval[ -]augmented[ -]generation|prompt[ -]engineering)\b", re.I)

def indicator(text):
    return text.fillna('').astype(str).str.contains(PATTERN, na=False).astype(int)

def cits(d):
    p=d.groupby(['month','subreddit']).y.mean().unstack().reindex(MONTHS)
    need(p[HIST+CTRL].notna().all().all(),'Missing monthly lexical support')
    rows=[]
    for name,c in [('both_controls',p[CTRL].mean(axis=1)),*[(s,p[s]) for s in CTRL]]:
        y=100*(p[HIST].mean(axis=1)-c)
        for extra in [False,True]:
            X=design(MONTHS,'2022-12',extra); f=sm.OLS(y,X).fit(cov_type='HAC',cov_kwds={'maxlags':3}); ci=f.conf_int()
            rows.append(dict(comparison=name,spec='other_events' if extra else 'primary',n_months=len(y),level_pp=f.params.post,ci_low=ci.loc['post',0],ci_high=ci.loc['post',1],p_level=f.pvalues.post,slope_pp_month=f.params.t_since,p_slope=f.pvalues.t_since))
    r=pd.DataFrame(rows); q=multipletests(np.r_[r.p_level,r.p_slope],method='fdr_bh')[1]; r['q_level']=q[:len(r)]; r['q_slope']=q[len(r):]; return r

def author_results(h):
    k=h[h.known]; local=set(k.loc[k.subreddit.eq('LocalLLaMA')&k.month.between('2023-03','2024-02'),'author_hash']); t=[]; j=[]
    for sub in HIST:
        g=k[k.subreddit.eq(sub)]; j.append(dict(subreddit=sub,**decomposition(g)))
        b=g[g.month.between('2021-12','2022-11')].groupby('author_hash').y.agg(['size','sum']); b['prior']=b['sum'].gt(0); b['local']=b.index.isin(local); b['activity']=pd.cut(b['size'],[0,1,3,9,np.inf],labels=['1','2-3','4-9','10+']); arr=[]
        for _,z in b.groupby('activity',observed=True):
            tab=pd.crosstab(z.prior,z.local).reindex(index=[True,False],columns=[True,False],fill_value=0).to_numpy()
            if (tab.sum(axis=1)>0).all() and (tab.sum(axis=0)>0).all(): arr.append(tab)
        odds=lo=hi=np.nan
        if arr:
            st=StratifiedTable(np.stack(arr,axis=2)); odds=st.oddsratio_pooled; lo,hi=st.oddsratio_pooled_confint()
        for prior,z in b.groupby('prior'):
            t.append(dict(subreddit=sub,prior_explicit_mention=bool(prior),baseline_authors=len(z),local_authors=int(z.local.sum()),local_rate=z.local.mean(),adjusted_odds_ratio=odds,ci_low=lo,ci_high=hi,n_strata=len(arr)))
    return pd.DataFrame(t),pd.DataFrame(j)

def human_reference(folder):
    s=unique(read_csv(folder/'private_key.csv'),'review_id')
    for who in 'AB':
        a=unique(read_csv(folder/f'reviewer_{who}.csv'),'review_id'); need(set(a.review_id)==set(s.review_id),'Review IDs changed'); a=a.set_index('review_id').loc[s.review_id].reset_index(); need(a.text.equals(s.text),'Review text changed'); s[who]=binary(a.llm_genai)
    diff=s[s.A.ne(s.B)]
    if len(diff):
        a=unique(read_csv(folder/'human_adjudication.csv'),'review_id'); need(set(a.review_id)==set(diff.review_id),'Adjudication IDs mismatch'); a=a.set_index('review_id').loc[diff.review_id].reset_index(); need(a.text.equals(diff.reset_index(drop=True).text),'Adjudication text changed'); s['ref']=s.review_id.map(pd.Series(binary(a.llm_genai).values,index=a.review_id)).fillna(s.A).astype(int)
    else: s['ref']=s.A
    return s

def lexical(root):
    p=root/'processed'; w=p/'teacher_feedback'; out=root/'results'/'teacher_feedback'; out.mkdir(parents=True,exist_ok=True)
    h=history(root); titles=unique(pd.read_parquet(p/'titles_for_embedding.parquet')[['post_id','text']],'post_id'); titles.post_id=titles.post_id.astype(str); need(set(h.post_id)==set(titles.post_id),'Title IDs mismatch'); h=h.merge(titles,on='post_id',validate='one_to_one'); h['y']=indicator(h.text)
    c=joined(w/'controls'); c['y']=indicator(c.text)
    d=pd.concat([h[h.subreddit.isin(HIST)],c],ignore_index=True); d=d[d.month.isin(MONTHS)]
    m=d.groupby(['subreddit','month']).y.agg(posts='size',explicit_mentions='sum',prevalence='mean').reset_index(); m.to_csv(out/'g_lexical_monthly.csv',index=False)
    r=cits(d); r.to_csv(out/'g_lexical_cits.csv',index=False)
    t,j=author_results(h); t.to_csv(out/'i_lexical_transitions.csv',index=False); j.to_csv(out/'j_lexical_decomposition.csv',index=False)
    val=[]
    for name,folder in [('historical_holdout',w/'independent_holdout'),('controls',w/'controls'/'manual')]:
        s=human_reference(folder); s['pred']=indicator(s.text)
        for scope,g in [('ALL',s),*s.groupby('subreddit')]: val.append(dict(sample=name,**metrics(g.ref,g.pred,'Explicit mention vs consensus',scope)))
    v=pd.DataFrame(val); v.to_csv(out/'h_lexical_validation.csv',index=False)
    print('EXPLICIT GENAI MENTION PROXY (not equivalent to semantic classifier)'); print(r.round(4).to_string(index=False)); print(t.round(4).to_string(index=False)); print(j.round(3).to_string(index=False)); print(v[v.scope.eq('ALL')].round(4).to_string(index=False))

BASE_CSVS=['g_controlled_its','g_control_human_validation','g_control_placebo','g_control_sampling_counts','g_monthly_prevalence','g_threshold_sensitivity','h_independent_classifier_validation','h_manual_agreement','ij_author_coverage','ij_author_missingness','ij_hash_audit_consistency','ij_hash_audit_coverage','i_author_overlap','i_author_transitions','i_cumulative_transitions','i_threshold_sensitivity','j_author_cohorts','j_author_decomposition','j_threshold_sensitivity']
LEX_CSVS=['g_lexical_monthly','g_lexical_cits','i_lexical_transitions','j_lexical_decomposition','h_lexical_validation']

def compare_csv(a,b):
    x=pd.read_csv(a); y=pd.read_csv(b); pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-9); return len(x)

def replay(root,include_hash=False):
    # Inputs hard-linked read-only by convention: only functions that read these files
    # are invoked. Review directories are copied because evaluation may write lock files.
    src=root/'processed'; work=src/'teacher_feedback'; out=root/'results'/'teacher_feedback'
    expected=BASE_CSVS+LEX_CSVS
    if not include_hash: expected=[s for s in expected if not s.startswith('ij_hash_audit_')]
    for name in expected: need((out/f'{name}.csv').is_file(),f'Missing published aggregate: {name}')
    with tempfile.TemporaryDirectory(prefix='feedback_replay_',dir=src) as tmp:
        r=Path(tmp); p=r/'processed'; p.mkdir(); w=p/'teacher_feedback'; w.mkdir(); res=r/'results'; res.mkdir(); c=w/'controls'; c.mkdir()
        def link(s,d):
            need(s.is_file(),f'Missing cached input: {s.name}')
            try: os.link(s,d)
            except OSError: shutil.copy2(s,d)
        for f in ['modeling_corpus.csv','llm_pred.parquet','titles_for_embedding.parquet']: link(src/f,p/f)
        for f in ['control_sample.csv','control_predictions.csv','control_sampling_counts.csv']: link(work/'controls'/f,c/f)
        for folder in ['manual','independent_holdout','controls/manual']: shutil.copytree(work/folder,w/folder)
        for f in ['a_robustness_monthly.csv','a_llm_classifier_monthly.csv']:
            if (root/'results'/f).exists(): link(root/'results'/f,res/f)
        authors(r); evaluate(r); analyze(r,c); review_results(r,c); sensitivity(r); evaluate_holdout(r); lexical(r)
        if include_hash:
            raw=r/'reddit'/'subreddits24'; raw.mkdir(parents=True)
            for sub in HIST+['LocalLLaMA']: link(root/'reddit'/'subreddits24'/f'{sub}_submissions.zst',raw/f'{sub}_submissions.zst')
            hash_audit(r)
        records=[]
        for name in expected:
            try: n=compare_csv(out/f'{name}.csv',res/'teacher_feedback'/f'{name}.csv'); records.append(dict(artifact=name,status='match',rows=n))
            except (AssertionError,FileNotFoundError) as e:
                records.append(dict(artifact=name,status='mismatch',rows=np.nan)); print('MISMATCH:',name,type(e).__name__)
        report=pd.DataFrame(records); report.to_csv(out/'verification_replay.csv',index=False); print(report.to_string(index=False)); need(report.status.eq('match').all(),'Cached replay mismatch; investigate without replacing original results')
        print(f'PASS: {len(report)} aggregate CSVs match. Cached-input replay only; not fresh model training or GPU inference.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('command',choices=['lexical','replay']); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--include-hash',action='store_true'); a=ap.parse_args()
    if a.command=='lexical': lexical(a.root.resolve())
    else: replay(a.root.resolve(),a.include_hash)
