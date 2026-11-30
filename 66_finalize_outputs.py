"""Refresh H4 using final URL extraction and regenerate the reviewed three-model figure.

Read-only canonical inputs; outputs are staged under processed/integration_review/.
Run from the repository root with the locked CPU environment. No refit or annotations.
21_links_h4.py remains the historical aggregation implementation, but its old loader
is not used. 22_link_sensitivity.scan verifies exact agreement with saved link features.
"""
import importlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

REDDIT = {'reddit-internal', 'reddit-media'}
SITES = {'arxiv': 'arxiv.org', 'github': 'github.com', 'huggingface': 'huggingface.co'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def boolean(s):
    values = s.astype(str).str.strip().str.lower().map(
        {'true': 1, 'false': 0, 'yes': 1, 'no': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
    require(values.notna().all(), f'Invalid or missing boolean: {s.name}')
    return values.astype(bool)


def build_h4(corpus, saved, linked, topics, labels, pred, breakpoint='2022-12'):
    """One row per corpus post; link and topic presence are not mutually exclusive."""
    for name, d in [('corpus', corpus), ('features', saved), ('linked', linked),
                    ('topics', topics), ('predictions', pred)]:
        require(d.post_id.is_unique and d.post_id.notna().all(), f'Invalid IDs in {name}')
    ids = set(corpus.post_id)
    require(ids == set(saved.post_id) == set(topics.post_id) == set(pred.post_id), 'Post ID sets differ')
    require(set(linked.post_id) == set(saved.loc[boolean(saved.has_link), 'post_id']), 'Linked post IDs differ')
    require(labels.topic_id.is_unique, 'Duplicate topic labels')
    tc = sorted(c for c in topics if re.fullmatch(r't\d+', c))
    fam = {f't{int(r.topic_id):02d}': r.family for r in labels.itertuples()}
    require(set(tc) == set(fam), 'NMF columns and topic labels differ')
    w = topics[tc].to_numpy(float)
    require(np.isfinite(w).all() and (w >= 0).all(), 'Invalid topic weights')
    assigned = ~boolean(topics.unassigned)
    require(np.allclose(w[assigned].sum(1), 1, atol=1e-5), 'Assigned weights are not normalized')
    require(np.allclose(w[~assigned], 0, atol=1e-5), 'Unassigned weights are not zero')
    research = [c for c in tc if fam[c] == 'research']
    applied = [c for c in tc if fam[c] in {'compute_tooling', 'data_applied'}]
    require(bool(research) and bool(applied), 'Missing research or applied topics')
    t = topics[['post_id']].copy()
    t['research_weight'] = topics[research].sum(axis=1)
    t['applied_weight'] = topics[applied].sum(axis=1)
    t['assigned'] = assigned.astype(int)
    t['dominant_family'] = topics[tc].idxmax(axis=1).map(fam)
    t.loc[w.max(axis=1) < .4, 'dominant_family'] = 'mixed'
    t.loc[~assigned, 'dominant_family'] = 'unassigned'

    f = linked[['post_id']].copy()
    f['has_external_link'] = linked.categories.map(lambda cs: bool(set(cs) - REDDIT)).astype(int)
    for category, name in [('academic', 'academic'), ('code', 'code'), ('models/hubs', 'models')]:
        f[name] = linked.categories.map(lambda cs: category in cs).astype(int)
    f['applied_link'] = (f.code.eq(1) | f.models.eq(1)).astype(int)
    for name, site in SITES.items():
        f[name] = linked.domains.map(lambda ds: site in ds).astype(int)
    d = corpus[['post_id','subreddit','month','title_tag','is_removed','stickied']].copy()
    d = d.merge(saved[['post_id','fully_mapped','has_link']], on='post_id', validate='one_to_one')
    d = d.merge(t, on='post_id', validate='one_to_one').merge(f, on='post_id', how='left', validate='one_to_one')
    flagcols = list(f.columns[1:])
    d[flagcols] = d[flagcols].fillna(0).astype(int)
    d = d.merge(pred[['post_id','llm_pred']], on='post_id', validate='one_to_one')
    d['llm_pred'] = boolean(d.llm_pred)
    d['removed'] = boolean(d.is_removed)
    d['stickied_bool'] = boolean(d.stickied)
    d['visible'] = ~d.removed & ~d.stickied_bool
    d['tag'] = d.title_tag.fillna('none').astype(str).str.lower().str.strip()
    d['research_tag'] = d.tag.eq('research').astype(int)
    d['project_tag'] = d.tag.eq('project').astype(int)
    d['period'] = np.where(d.month < breakpoint, 'pre', 'post')
    require(len(d) == len(corpus), 'H4 join lost posts')
    require(not ((d.academic.eq(1) | d.applied_link.eq(1)) & d.has_external_link.eq(0)).any(), 'Inconsistent external link flags')
    return d


def classifier_cross(d):
    """Descriptive external-link presence by frozen binary classifier; all and visible posts."""
    rows = []
    for sample, part in [('submitted', d), ('visible', d[d.visible])]:
        for (sub, period, llm), g in part.groupby(['subreddit','period','llm_pred']):
            h = g[g.has_external_link.eq(1)]
            row = dict(sample=sample, subreddit=sub, period=period, llm_pred=llm,
                       posts=len(g), external_posts=len(h), fully_mapped_external_posts=int(h.fully_mapped.sum()))
            for flag in ['academic','applied_link','code','models',*SITES]:
                row[flag+'_all_pct'] = 100*g[flag].mean()
                row[flag+'_ext_pct'] = 100*h[flag].mean() if len(h) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def three_measure_figure(results, out, common, tt):
    specs = [('NMF (reviewed mapping)', 'a_prevalence_monthly.csv', '#2a78d6'),
             ('BERTopic (reviewed mapping)', 'a_bertopic_prevalence_monthly.csv', '#eb6834'),
             ('Embedding classifier', 'a_llm_classifier_monthly.csv', '#1baf7a')]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True)
    for name, file, color in specs:
        p = pd.read_csv(results/file)
        for ax, sub in zip(axes, common.HISTORICAL):
            g = p[(p['sample']=='submitted') & (p.family=='llm_genai') & (p.subreddit==sub) & (p.posts>=tt.MIN_POSTS)].sort_values('month')
            require(len(g)>0 and g.month.is_unique, f'Invalid monthly series: {name}/{sub}')
            ax.plot(pd.to_datetime(g.month+'-01'), 100*g.prevalence, label=name, color=color, lw=1.8)
    for ax, sub in zip(axes, common.HISTORICAL):
        tt.style(ax); tt.mark_events(ax); ax.set_ylim(bottom=0)
        ax.set_title('r/'+sub, fontsize=10, loc='left')
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0].set_ylabel('LLM & GenAI prevalence (%)')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0,.13,1,1))
    for ext in ['png','svg']:
        fig.savefig(out/f'fig_a_llm_three_measures.{ext}', dpi=300)
    plt.close(fig)


def main():
    import common
    link = importlib.import_module('20_links')
    sens = importlib.import_module('22_link_sensitivity')
    h4 = importlib.import_module('21_links_h4')
    tt = importlib.import_module('13_topics_time')
    require(tt.design(pd.Index(['2022-11','2022-12','2023-01']), common.INTERVENTION_MONTH).t_since.tolist()==[0,0,1], 'Incorrect ITS intervention coding')
    corpus = common.load_corpus(['is_self','url','body','domain','title_tag','is_removed','stickied'])
    saved = pd.read_parquet(common.PROCESSED/'link_features.parquet')
    counts = link.coverage_table(saved)
    expected = pd.read_csv(common.RESULTS/'f_coverage.csv')
    keys = ['subreddit','period','metric']; cols=keys+['mapped','unmapped','total']
    pd.testing.assert_frame_equal(counts[cols].sort_values(keys).reset_index(drop=True), expected[cols].sort_values(keys).reset_index(drop=True), check_dtype=False)
    linked = sens.scan(corpus, saved, link, link.load_mapping())
    topics = pd.read_parquet(common.PROCESSED/'doc_topics.parquet')
    labels = pd.read_csv(common.CONFIG/'topic_labels.csv')
    pred = pd.read_parquet(common.PROCESSED/'llm_pred.parquet')
    d = build_h4(corpus, saved, linked, topics, labels, pred, common.INTERVENTION_MONTH)
    results, figures = common.RESULTS, common.FIGURES
    out = common.PROCESSED/'integration_review'; figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    # The legacy analysis functions use common.RESULTS/FIGURES at runtime.
    # Redirect their writes only; the outdated legacy load_data() is never called.
    try:
        common.RESULTS, common.FIGURES = out, figs
        monthly, prepost = h4.make_aggregates(d)
        h4.run_h4_its(monthly)
        h4.make_tag_crossovers(d)
        h4.make_topic_crossovers(d)
        h4.make_coverage_sensitivity(d)
        h4.make_figure(monthly)
        classifier_cross(d).to_csv(out/'f_h4_llm_link_cross.csv',index=False)
        three_measure_figure(results, figs, common, tt)
    finally:
        common.RESULTS, common.FIGURES = results, figures
    audit = dict(corpus_posts=len(d), link_bearing_posts=int(d.has_link.sum()), external_link_posts=int(d.has_external_link.sum()), fully_mapped_posts=int(d.fully_mapped.sum()),
                 external_denominator='at least one eligible non-Reddit link, including unclassified external sources',
                 complete_case='all eligible links in a post mapped, as in Task F',
                 verified_saved_features=True, models_refit=False, canonical_outputs_overwritten=False)
    (out/'integration_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2)); print(f'Review-only outputs: {out}')

if __name__=='__main__':
    main()
