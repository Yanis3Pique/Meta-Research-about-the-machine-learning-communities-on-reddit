"""Task B capture-time sensitivity; requires the original 30_engagement.py.
Recorded timestamps are proxies for outcome observation age, not proof of it.
Outputs are aggregate only and do not overwrite the original H6 results.
"""
import argparse
import importlib
from pathlib import Path
import numpy as np
import pandas as pd

b = importlib.import_module('30_engagement')
WINDOWS = {'at_least_24h': (24, np.inf), '7_to_90_days': (168, 2160)}


def add_capture(df):
    df = df.copy()
    created = pd.to_numeric(df.created_utc, errors='coerce')
    for col in ('retrieved_on', 'updated_on'):
        t = pd.to_numeric(df[col], errors='coerce')
        age = (t - created) / 3600
        df[col + '_hours'] = age.where(np.isfinite(age) & age.ge(0))
    df['latest_hours'] = df[['retrieved_on_hours','updated_on_hours']].max(axis=1)
    df['regime'] = np.select([df.month.lt(b.BREAK), df.month.lt('2023-06'), df.month.lt('2023-11')],
                             ['pre', 'early_post', 'excluded'], default='late_post')
    return df


def audit(df):
    rows = []
    for (sub, regime, llm), g in df[df.visible].groupby(['subreddit','regime','llm']):
        age = g.latest_hours.dropna()
        rows.append(dict(subreddit=sub, regime=regime, llm=llm, n=len(g),
                         known_age=len(age), updated_known=int(g.updated_on_hours.notna().sum()),
                         median_retrieval_hours=g.retrieved_on_hours.median(),
                         median_updated_hours=g.updated_on_hours.median(), median_latest_hours=age.median(),
                         pct_ge_24h=100*g.latest_hours.ge(24).mean(),
                         pct_7_to_90d=100*g.latest_hours.between(168,2160).mean(),
                         comments_median=g.num_comments.median(),
                         zero_comments_pct=100*g.num_comments.dropna().eq(0).mean(),
                         score_le1_pct=100*g.score.dropna().le(1).mean()))
    return pd.DataFrame(rows)


def sensitivity(df):
    rows, counts, desc = [], [], []
    for name, (lo, hi) in WINDOWS.items():
        for period in ('all_eligible_months', 'early_post_only'):
            keep = df.latest_hours.between(lo,hi) & ~df.excluded_capture & df.visible
            if period == 'early_post_only':
                keep &= df.month.lt('2023-06')
            ranked = b.rank_outcomes(df.loc[keep].copy())
            # Rank among eligible posts only; this deliberately changes the reference population.
            if not ranked.empty:
                desc.append(b.descriptive(ranked).assign(window=name, period_scope=period))
            for sub in b.HISTORICAL:
                g = ranked[ranked.subreddit.eq(sub)]
                for (p,l), h in g.groupby(['post','llm']):
                    counts.append(dict(subreddit=sub,window=name,period_scope=period,post=p,llm=l,n=len(h),months=h.month.nunique()))
                for outcome in ('comments_pct','score_pct','no_reply'):
                    # Early post has at most six months. Report descriptive/point estimates only;
                    # no confirmatory p-values or CIs are justified for this sensitivity.
                    fits = b.estimate(g, outcome, min_cell=b.MIN_CELL, min_months=4 if period=='early_post_only' else b.MIN_MONTHS)
                    for fit in fits:
                        if period=='early_post_only':
                            for key in ('se_pp','ci_low_pp','ci_high_pp','p_value'):
                                fit.pop(key,None)
                            if fit['status']=='ok':
                                fit['status']='exploratory point estimate only (short post period)'
                        rows.append(dict(subreddit=sub,window=name,period_scope=period,**fit))
    return pd.DataFrame(rows),pd.DataFrame(counts),pd.concat(desc,ignore_index=True) if desc else pd.DataFrame()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args(); root=args.project.resolve(); processed=root/'processed'; results=root/'results'; results.mkdir(exist_ok=True,parents=True)
    corpus=pd.read_csv(processed/'modeling_corpus.csv',usecols=[*b.COLS,'updated_on'],dtype={'post_id':'string'},low_memory=False)
    df=add_capture(b.prepare(corpus,pd.read_parquet(processed/'llm_pred.parquet'),pd.read_parquet(processed/'link_features.parquet')))
    a=audit(df); m,c,d=sensitivity(df)
    a.to_csv(results/'b_capture_audit.csv',index=False)
    m.to_csv(results/'b_capture_models.csv',index=False)
    c.to_csv(results/'b_capture_counts.csv',index=False)
    d.to_csv(results/'b_capture_descriptive.csv',index=False)
    print(a.to_string(index=False))
    cols=['subreddit','window','period_scope','n','pre_overlap_months','post_overlap_months','status','estimate_pp']
    for col in cols:
        if col not in m: m[col]=np.nan
    print(m.loc[m.outcome.eq('comments_pct') & m.contrast.eq('change'),cols].to_string(index=False))
    print('Sensitivity only: timestamps may not identify when final engagement values were measured; no causal claim.')

if __name__=='__main__': main()
