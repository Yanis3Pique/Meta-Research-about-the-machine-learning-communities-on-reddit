"""Task B / H6: relative engagement of LLM posts before and after ChatGPT.

Run from the repository root, after 61_llm_classifier.py and 20_links.py.
Uses the existing common.py, no model downloads. Outputs aggregate results only.
This is the binary H6 core, not the complete family/count-model analysis.
"""
from pathlib import Path
import argparse
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

HISTORICAL = ('MachineLearning', 'learnmachinelearning', 'deeplearning')
BREAK = '2022-12'
BAD_MONTHS = tuple(f'2023-{m:02d}' for m in range(6, 11))
NOVELTY = ('2022-12', '2023-01', '2023-02')
MIN_CELL = 200
MIN_MONTHS = 12
COLS = ['post_id', 'subreddit', 'created_utc', 'title', 'body', 'is_removed',
        'stickied', 'num_comments', 'score', 'title_tag', 'retrieved_on']
QUESTION = re.compile(r'^\s*(?:\[[^\]]+\]\s*)?(?:who|what|when|where|why|which|how|can|could|should|would|is|are|do|does|did)\b', re.I)


def require_columns(df, columns, name):
    absent = set(columns) - set(df.columns)
    if absent:
        raise ValueError(f'{name} missing columns: {sorted(absent)}')


def ids(df, name):
    df = df.copy()
    require_columns(df, ['post_id'], name)
    df['post_id'] = df['post_id'].astype('string').str.strip()
    if df['post_id'].isna().any() or df['post_id'].eq('').any() or df['post_id'].duplicated().any():
        raise ValueError(f'{name}: missing or duplicate post_id')
    return df


def binary(values, name, allow_missing=False):
    text = values.astype('string').str.strip().str.lower()
    out = text.map({'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0,
                    'yes': 1, 'no': 0, 't': 1, 'f': 0})
    bad = out.isna() & text.notna() & text.ne('')
    if bad.any() or (not allow_missing and out.isna().any()):
        raise ValueError(f'{name}: invalid or missing binary values')
    return out.astype(float)


def join_exact(corpus, other, columns, name):
    other = ids(other, name)
    require_columns(other, columns, name)
    missing = set(corpus.post_id) - set(other.post_id)
    extra = set(other.post_id) - set(corpus.post_id)
    if missing or extra:
        raise ValueError(f'{name}: corpus mismatch ({len(missing)} missing, {len(extra)} extra IDs). Regenerate inputs.')
    return corpus.merge(other[['post_id', *columns]], on='post_id', validate='one_to_one')


def prepare(corpus, predictions, links):
    require_columns(corpus, COLS, 'corpus')
    df = ids(corpus, 'corpus')
    # Match the full corpus before restricting to historical communities.
    df = join_exact(df, predictions, ['llm_pred', 'llm_prob'], 'LLM predictions')
    df = join_exact(df, links, ['link_category'], 'link features')
    df = df[df.subreddit.isin(HISTORICAL)].copy()
    date = pd.to_datetime(pd.to_numeric(df.created_utc, errors='coerce'), unit='s', utc=True, errors='coerce')
    if date.isna().any():
        raise ValueError('Missing or invalid created_utc')
    df['month'] = date.dt.strftime('%Y-%m')
    df['post'] = (df.month >= BREAK).astype(int)
    df['weekday'] = date.dt.dayofweek
    df['hour'] = date.dt.hour
    df['llm'] = binary(df.llm_pred, 'llm_pred').astype(int)
    df['llm_prob'] = pd.to_numeric(df.llm_prob, errors='coerce')
    if not df.llm_prob.between(0, 1).all():
        raise ValueError('Invalid llm_prob')
    removed = binary(df.is_removed, 'is_removed', allow_missing=True)
    sticky = binary(df.stickied, 'stickied', allow_missing=True)
    df['unknown_visibility'] = removed.isna() | sticky.isna()
    df['visible'] = removed.eq(0) & sticky.eq(0)
    df['excluded_capture'] = df.month.isin(BAD_MONTHS)
    for col in ('num_comments', 'score', 'retrieved_on'):
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    df.loc[(df.num_comments < 0) | (df.num_comments.mod(1) != 0), 'num_comments'] = np.nan
    df['capture_hours'] = (df.retrieved_on - pd.to_numeric(df.created_utc)) / 3600
    df.loc[df.capture_hours < 0, 'capture_hours'] = np.nan
    df['title_tokens'] = df.title.fillna('').astype(str).str.split().str.len()
    df['question'] = df.title.fillna('').astype(str).map(lambda s: int('?' in s or bool(QUESTION.search(s))))
    body = df.body.fillna('').astype(str).str.strip().str.lower()
    df['has_body'] = (~body.isin(['', '[removed]', '[deleted]'])).astype(int)
    df['tag'] = df.title_tag.fillna('none').astype(str).replace('', 'none')
    if df.link_category.isna().any() or df.link_category.astype(str).str.strip().eq('').any():
        raise ValueError('Missing link_category; do not silently treat missing mapping as no link')
    return df


def tied_fraction(values):
    values = values.dropna()
    return float(values.duplicated(keep=False).mean()) if len(values) else np.nan


def validity(df):
    rows = []
    for (sub, month), g in df.groupby(['subreddit', 'month'], sort=True):
        v = g[g.visible]
        scores = v.score.dropna()
        rows.append(dict(subreddit=sub, month=month, submitted=len(g), visible=len(v),
                         unknown_visibility=int(g.unknown_visibility.sum()),
                         excluded_capture=bool(g.excluded_capture.iloc[0]),
                         score_n=len(scores), comments_n=int(v.num_comments.notna().sum()),
                         score_le1_pct=100*scores.le(1).mean() if len(scores) else np.nan,
                         zero_comments_pct=100*v.num_comments.dropna().eq(0).mean(),
                         score_tied_pct=100*tied_fraction(v.score),
                         comments_tied_pct=100*tied_fraction(v.num_comments),
                         median_capture_hours=v.capture_hours.median()))
    return pd.DataFrame(rows)


def rank_outcomes(df):
    d = df.loc[df.visible & ~df.excluded_capture].copy()
    # Average-rank ties within the visible subreddit-month, separately for each outcome.
    # Missing score never removes a post from the primary comments outcome.
    groups = d.groupby(['subreddit', 'month'], sort=False)
    d['comments_pct'] = groups.num_comments.rank(method='average', pct=True)
    d['score_pct'] = groups.score.rank(method='average', pct=True)
    d['no_reply'] = d.num_comments.eq(0).astype(float).where(d.num_comments.notna())
    return d


CONTROLS = 'np.log1p(title_tokens) + question + has_body + C(link_category) + C(tag) + C(weekday) + C(hour) + C(month)'


def estimate(g, outcome, variant='main', min_cell=MIN_CELL, min_months=MIN_MONTHS):
    g = g.loc[g[outcome].notna()].copy()
    if variant == 'exclude_novelty':
        g = g.loc[~g.month.isin(NOVELTY)].copy()
    # A post main effect is exactly collinear with month fixed effects. Omit it.
    # Within each month llm:post measures the additional post-intervention gap.
    cells = g.groupby(['post', 'llm']).size().reindex(pd.MultiIndex.from_product([[0, 1], [0, 1]]), fill_value=0)
    meta = dict(outcome=outcome, variant=variant, n=len(g), months=g.month.nunique(),
                pre_non_llm=int(cells.loc[(0, 0)]), pre_llm=int(cells.loc[(0, 1)]),
                post_non_llm=int(cells.loc[(1, 0)]), post_llm=int(cells.loc[(1, 1)]))
    support = g.groupby(['post', 'month']).llm.nunique().eq(2).groupby(level=0).sum().reindex([0,1], fill_value=0)
    meta.update(pre_overlap_months=int(support.loc[0]), post_overlap_months=int(support.loc[1]))
    if cells.min() < min_cell or support.min() < min_months:
        return [dict(**meta, status='insufficient support', contrast=c) for c in ('pre_gap','post_gap','change')]
    formula = f'{outcome} ~ llm + llm:post + {CONTROLS}'
    fit = smf.ols(formula, data=g, missing='raise').fit(cov_type='cluster', cov_kwds={'groups':g.month, 'use_correction':True}, use_t=True)
    # Refuse to report rank-deficient fits rather than trusting a pseudoinverse.
    # Sparse dummy categories can make some controls redundant; report for review.
    if fit.model.rank < fit.model.exog.shape[1]:
        return [dict(**meta, status='rank deficient; inspect controls', contrast=c) for c in ('pre_gap','post_gap','change')]
    rows = []
    for name, expr in [('pre_gap','llm = 0'),('post_gap','llm + llm:post = 0'),('change','llm:post = 0')]:
        test = fit.t_test(expr)
        coef = float(np.asarray(test.effect).ravel()[0]); se = float(np.asarray(test.sd).ravel()[0]); p = float(np.asarray(test.pvalue).ravel()[0]); ci = np.asarray(test.conf_int()).ravel()
        if not np.isfinite([coef,se,p,*ci]).all():
            rows.append(dict(**meta,status='nonfinite inference',contrast=name)); continue
        rows.append(dict(**meta,status='ok',contrast=name,estimate_pp=100*coef,se_pp=100*se,ci_low_pp=100*ci[0],ci_high_pp=100*ci[1],p_value=p))
    return rows


def models(d, min_cell=MIN_CELL, min_months=MIN_MONTHS):
    rows = []
    for sub in HISTORICAL:
        g = d[d.subreddit.eq(sub)]
        for outcome, variant in [('comments_pct','main'),('score_pct','main'),('no_reply','main'),('comments_pct','exclude_novelty')]:
            rows.extend(dict(subreddit=sub, **r) for r in estimate(g,outcome,variant,min_cell,min_months))
    out = pd.DataFrame(rows)
    out['q_h6'] = np.nan
    if 'p_value' in out:
        mask = out.status.eq('ok') & out.outcome.eq('comments_pct') & out.variant.eq('main') & out.contrast.eq('change')
        # Three planned H6 tests: missing/unsupported tests retain p=1 for multiplicity.
        pvals = out.loc[mask,'p_value'].tolist()
        if pvals:
            out.loc[mask,'q_h6'] = multipletests(pvals + [1.]*(len(HISTORICAL)-len(pvals)), method='fdr_bh')[1][:len(pvals)]
    return out


def descriptive(d):
    return d.groupby(['subreddit','post','llm'],sort=True).agg(
        n=('post_id','size'), n_comments=('num_comments','count'), n_score=('score','count'),
        mean_comments_pct=('comments_pct','mean'), mean_score_pct=('score_pct','mean'),
        no_reply_rate=('no_reply','mean')).reset_index()


def plot_main(results, target):
    if 'estimate_pp' not in results:
        return False
    p = results[(results.status=='ok') & (results.outcome=='comments_pct') & (results.variant=='main')]
    if p.empty:
        return False
    fig, axes = plt.subplots(1,3,figsize=(11,3.8),sharex=True,sharey=True)
    order = ['pre_gap','post_gap','change']
    for ax, sub in zip(axes,HISTORICAL):
        g = p[p.subreddit.eq(sub)].set_index('contrast').reindex(order)
        for y, row in enumerate(g.itertuples()):
            if pd.notna(row.estimate_pp):
                ax.errorbar(row.estimate_pp,y,xerr=[[row.estimate_pp-row.ci_low_pp],[row.ci_high_pp-row.estimate_pp]],fmt='o',capsize=3)
        ax.axvline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_title(sub,fontsize=10)
        ax.set_yticks(range(3),['Pre gap','Post gap','Change (H6)'])
        ax.set_xlabel('Adjusted comment-rank gap (pp)')
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('LLM vs non-LLM engagement: month-clustered 95% CIs')
    fig.tight_layout()
    fig.savefig(target,dpi=200,bbox_inches='tight'); plt.close(fig)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args(); root=args.project.resolve(); processed=root/'processed'; results=root/'results'; figures=results/'figures'
    inputs=[processed/'modeling_corpus.csv',processed/'llm_pred.parquet',processed/'link_features.parquet']
    for path in inputs:
        if not path.is_file(): raise FileNotFoundError(f'Missing {path}; regenerate upstream input first.')
    corpus=pd.read_csv(inputs[0],usecols=COLS,dtype={'post_id':'string'},low_memory=False)
    df=prepare(corpus,pd.read_parquet(inputs[1]),pd.read_parquet(inputs[2])); d=rank_outcomes(df)
    results.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    validity(df).to_csv(results/'b_validity.csv',index=False)
    descriptive(d).to_csv(results/'b_descriptive.csv',index=False)
    out=models(d); out.to_csv(results/'b_models.csv',index=False)
    target=figures/'fig_b_engagement_h6.png'
    if not plot_main(out,target) and target.exists():
        warnings.warn(f'No valid primary fits; stale figure exists at {target}. Do not use it.')
    print(out[(out.outcome=='comments_pct') & (out.variant=='main') & (out.contrast=='change')].to_string(index=False))
    print('H6 results are conditional associations; inspect capture/visibility diagnostics and validate classifier labels before conclusions.')


if __name__=='__main__':
    main()
