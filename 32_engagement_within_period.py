"""Task B fallback after the capture-comparability gate failed.
Report within-regime associations, not pre/post changes. The capture ages are
proxies, not verified engagement observation times. Outputs are aggregate only.
Requires 30_engagement.py and 31_engagement_capture.py in the project root.
"""
import argparse
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

b = importlib.import_module('30_engagement')
c = importlib.import_module('31_engagement_capture')
REGIMES = ('pre', 'early_post', 'late_post')
OUTCOMES = ('comments_pct', 'score_pct', 'no_reply')


def estimate(g, outcome, regime, min_cell=b.MIN_CELL):
    g = g.loc[g[outcome].notna()].copy()
    overlap = g.groupby('month').llm.nunique().eq(2)
    # Within-month comparisons only. Exclude months with no LLM/non-LLM overlap.
    g = g[g.month.isin(overlap[overlap].index)].copy()
    cells = g.llm.value_counts().reindex([0, 1], fill_value=0)
    meta = dict(outcome=outcome, n=len(g), n_non_llm=int(cells[0]), n_llm=int(cells[1]),
                months=g.month.nunique())
    if cells.min() < min_cell or meta['months'] < 4:
        return dict(**meta, status='insufficient support')
    fit = smf.ols(f'{outcome} ~ llm + {b.CONTROLS}', data=g, missing='raise').fit()
    if fit.model.rank < fit.model.exog.shape[1]:
        return dict(**meta, status='rank deficient')
    effect = 100 * float(fit.params['llm'])
    # Do not publish inferential statistics for short early-post periods or
    # the late-post regime with unverified observation ages.
    if regime != 'pre' or meta['months'] < b.MIN_MONTHS:
        return dict(**meta, status='exploratory point estimate only', estimate_pp=effect)
    robust = fit.get_robustcov_results(cov_type='cluster', groups=g.month, use_correction=True, use_t=True)
    i = fit.model.exog_names.index('llm')
    low, high = 100 * np.asarray(robust.conf_int())[i]
    p = float(robust.pvalues[i]); se = 100 * float(robust.bse[i])
    if not np.isfinite([effect, low, high, p, se]).all():
        return dict(**meta, status='nonfinite inference')
    return dict(**meta, status='exploratory pre-period association', estimate_pp=effect,
                se_pp=se, ci_low_pp=low, ci_high_pp=high, p_value_unadjusted=p)


def analyze(df):
    rows, desc = [], []
    for scope, mask in [('all_visible', pd.Series(True, index=df.index)),
                        ('at_least_24h', df.latest_hours.ge(24)),
                        ('7_to_90_days', df.latest_hours.between(168,2160))]:
        for regime in REGIMES:
            ranked = b.rank_outcomes(df.loc[mask & df.regime.eq(regime)].copy())
            for sub in b.HISTORICAL:
                g = ranked[ranked.subreddit.eq(sub)]
                if not g.empty:
                    for llm, h in g.groupby('llm'):
                        desc.append(dict(subreddit=sub, scope=scope, regime=regime, llm=int(llm), n=len(h),
                            months=h.month.nunique(), n_comments=int(h.num_comments.notna().sum()),
                            n_score=int(h.score.notna().sum()), mean_comments_pct=h.comments_pct.mean(),
                            mean_score_pct=h.score_pct.mean(), no_reply_rate=h.no_reply.mean(),
                            median_comments=h.num_comments.median(), median_score=h.score.median(),
                            median_recorded_capture_hours=h.latest_hours.median()))
                for outcome in OUTCOMES:
                    rows.append(dict(subreddit=sub, scope=scope, regime=regime, **estimate(g,outcome,regime)))
    return pd.DataFrame(rows), pd.DataFrame(desc)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    root=p.parse_args().project.resolve(); processed=root/'processed'; results=root/'results'; results.mkdir(parents=True,exist_ok=True)
    corpus=pd.read_csv(processed/'modeling_corpus.csv',usecols=[*b.COLS,'updated_on'],dtype={'post_id':'string'},low_memory=False)
    df=c.add_capture(b.prepare(corpus,pd.read_parquet(processed/'llm_pred.parquet'),pd.read_parquet(processed/'link_features.parquet')))
    models, desc=analyze(df)
    models.to_csv(results/'b_within_period_models.csv',index=False)
    desc.to_csv(results/'b_within_period_descriptive.csv',index=False)
    print(models.loc[(models.outcome=='comments_pct') & (models.scope=='all_visible')].reindex(columns=['subreddit','regime','n','months','status','estimate_pp']).to_string(index=False))
    print('Within-regime associations only. No H6 before/after inference; late-period outcome age unverified.')

if __name__=='__main__': main()
