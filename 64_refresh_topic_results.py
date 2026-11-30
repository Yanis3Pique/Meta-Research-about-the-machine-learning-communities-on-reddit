"""Refresh Task A after reviewed topic mapping; preserve frozen title validation.
Run from project root: python 64_refresh_topic_results.py
No model fit, no changes to annotation files or original manifest.
"""
import importlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import common

v = importlib.import_module('62_model_validation')
tt = importlib.import_module('13_topics_time')
B = v.V / 'baseline_before_topic_review'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def frozen_reference():
    """Only the two explicitly reviewed maps may differ from frozen manifest."""
    meta = json.loads((v.V/'manifest.json').read_text(encoding='utf-8'))
    expected = meta['sha256']
    actual = v.fingerprints()
    replacements = {'config/topic_labels.csv': B/'topic_labels.csv',
                    'results/a_bertopic_family_map.csv': B/'results/a_bertopic_family_map.csv'}
    require(set(actual)==set(expected), 'Fingerprint keys differ')
    for key in expected:
        # Manifest paths use OS-specific separators; lookup uses POSIX keys.
        p = replacements.get(key.replace('\\', '/'))
        got = v.hash_file(p) if p else actual[key]
        require(got==expected[key], f'Frozen baseline changed: {key}')
    require(v.hash_file(v.V/'private_sample.csv')==meta['sample_sha256'], 'Sample changed')
    require(json.loads((v.V/'reviewer_lock.json').read_text())=={who:v.hash_file(v.V/f'reviewer_{who}.csv') for who in 'AB'}, 'Reviewer labels changed')
    require((v.V/'gold_lock.txt').read_text()==v.hash_file(v.V/'adjudication.csv'), 'Adjudication changed')
    s = v.read_csv(v.V/'private_sample.csv')
    a,b = [v.reviewer(v.V/f'reviewer_{who}.csv',s) for who in 'AB']
    j,d = v.disagreements(a,b)
    g = s.merge(v.adjudicated(j,d,v.read_csv(v.V/'adjudication.csv')),on='review_id',validate='one_to_one')
    g['gold'] = v.binary(g.llm_genai)
    return g, actual


def topic_predictions(nmf,bt,labels,mapping):
    tc=sorted(c for c in nmf if re.fullmatch(r't\d+',c))
    require(set(int(c[1:]) for c in tc)==set(labels.topic_id) and labels.topic_id.is_unique, 'NMF mapping mismatch')
    require(mapping.topic_id.is_unique and labels.family.isin(tt.FAMILY_ORDER).all(), 'Invalid mapping')
    w=nmf[tc].to_numpy(float)
    require(np.isfinite(w).all() and (w>=0).all(), 'Invalid NMF weights')
    assigned=~v.binary(nmf.unassigned).astype(bool)
    ids=labels.loc[labels.family=='llm_genai','topic_id']
    require(len(ids)>0,'Empty LLM family')
    llmcols=[f't{i:02d}' for i in ids]
    out=nmf[['post_id']].copy()
    out['nmf_dominant']=pd.Series(w.argmax(axis=1),index=nmf.index).map(lambda i:int(tc[i][1:])).map(labels.set_index('topic_id').family).eq('llm_genai').astype(float).where(assigned)
    for cut in [.3,.5]:
        out[f'nmf_weight_{cut}']=(nmf[llmcols].sum(axis=1)>=cut).astype(float).where(assigned)
    b=bt[['post_id']].copy()
    b['bertopic']=bt.topic.map(mapping.set_index('topic_id').family).map(lambda x:float(x=='llm_genai') if pd.notna(x) and x not in {'outlier','unassigned'} else np.nan)
    return out.merge(b,on='post_id',validate='one_to_one')


def evaluate_topics(g):
    nmf=v.unique(pd.read_parquet(v.P/'doc_topics.parquet'))
    bt=v.unique(pd.read_parquet(v.P/'bertopic_doc_topics.parquet'))
    pred=v.unique(pd.read_parquet(v.P/'llm_pred.parquet'))
    require(set(nmf.post_id)==set(bt.post_id)==set(pred.post_id),'Model ID mismatch')
    hold=g[g['sample']=='classifier_holdout'].copy()
    require(len(hold)==240,'Unexpected holdout size')
    pred['classifier']=v.binary(pred.llm_pred)
    rows=[]
    for version,lp,mp in [('original',B/'topic_labels.csv',B/'results/a_bertopic_family_map.csv'),('reviewed',v.EXTRA[0],v.EXTRA[1])]:
        x=hold.merge(topic_predictions(nmf,bt,pd.read_csv(lp),pd.read_csv(mp)),on='post_id',validate='one_to_one').merge(pred[['post_id','classifier']],on='post_id',validate='one_to_one')
        require(len(x)==len(hold),'Holdout IDs lost')
        for model in ['classifier','nmf_dominant','nmf_weight_0.3','nmf_weight_0.5','bertopic']:
            for sub,h in [('ALL',x),*x.groupby('subreddit')]:
                h2=h[h[model].notna()]
                if len(h2): rows.append(dict(mapping_version=version,model=model,subreddit=sub,n_reviewed=len(h),coverage=len(h2)/len(h),**v.metrics(h2.gold,h2[model])))
    out=pd.DataFrame(rows)
    # Verify original scores reproduce the frozen evaluation before accepting refresh.
    old=pd.read_csv(B/'results/a_model_reference_validation.csv').query("sample=='classifier_holdout'")
    a=out.query("mapping_version=='original'").merge(old,on=['model','subreddit'],suffixes=('_new','_old'),validate='one_to_one')
    require(len(a)==len(old)==len(out.query("mapping_version=='original'")), 'Baseline metric keys differ')
    for c in ['n','positive_n','tn','fp','fn','tp','f1','coverage']:
        require(np.allclose(a[c+'_new'],a[c+'_old'],equal_nan=True,atol=1e-6),'Baseline metric changed: '+c)
    return out


def fit_version(prev,model,version):
    prev=prev[(prev['sample']=='submitted') & (prev.family=='llm_genai')].copy()
    require(not prev.duplicated(['subreddit','month','family']).any(),'Duplicate monthly values')
    its,pl=tt.run_its(prev,['llm_genai'])
    mx=pl.assign(abs_level=pl.beta_level.abs()).groupby('subreddit').abs_level.max()
    its['max_placebo_abs_level']=its.subreddit.map(mx)
    its['beats_all_placebos']=its.beta_level.abs()>its.max_placebo_abs_level
    return its.assign(measure=model,mapping_version=version),pl.assign(measure=model,mapping_version=version)


def refresh_its():
    # Check first intervention month has t_since=0 (old code had +1).
    require(tt.design(pd.Index(['2022-11','2022-12','2023-01']), '2022-12').t_since.tolist()==[0,0,1], 'Correct ITS t_since before running')
    rows=[]; placebo=[]; series={}
    for version,folder in [('original',B/'results'),('reviewed',common.RESULTS)]:
        for model,name in [('NMF topic family','a_prevalence_monthly.csv'),('BERTopic family','a_bertopic_prevalence_monthly.csv')]:
            prev=pd.read_csv(folder/name)
            a,b=fit_version(prev,model,version); rows.append(a);placebo.append(b)
            series[(version,model)]=prev
    model='Embedding classifier (LLM-annotator labels)'
    prev=pd.read_csv(common.RESULTS/'a_llm_classifier_monthly.csv')
    pd.testing.assert_frame_equal(prev,pd.read_csv(B/'results/a_llm_classifier_monthly.csv'))
    a,b=fit_version(prev,model,'unchanged');rows.append(a);placebo.append(b);series[('unchanged',model)]=prev
    return pd.concat(rows,ignore_index=True),pd.concat(placebo,ignore_index=True),series


def figures(series):
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,sub in zip(axes,common.HISTORICAL):
        for version,model in [('original','NMF topic family'),('reviewed','NMF topic family'),('original','BERTopic family'),('reviewed','BERTopic family'),('unchanged','Embedding classifier (LLM-annotator labels)')]:
            p=series[(version,model)]; d=p[(p['sample']=='submitted')&(p.family=='llm_genai')&(p.subreddit==sub)&(p.posts>=tt.MIN_POSTS)].sort_values('month')
            color={'NMF topic family':'#2a78d6','BERTopic family':'#eb6834','Embedding classifier (LLM-annotator labels)':'#1baf7a'}[model]
            label=('Classifier' if version=='unchanged' else model.split()[0]+' '+version)
            ax.plot(pd.to_datetime(d.month+'-01'),100*d.prevalence,color=color,ls='--' if version=='original' else '-',lw=1.6,label=label)
        tt.style(ax);tt.mark_events(ax);ax.set_ylim(bottom=0);ax.set_title('r/'+sub,fontsize=10,loc='left');ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0].set_ylabel('LLM & GenAI prevalence (%)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.13,1,1));common.FIGURES.mkdir(exist_ok=True,parents=True)
    for ext in ['png','svg']:fig.savefig(common.FIGURES/f'fig_a_topic_mapping_sensitivity.{ext}',dpi=300)
    plt.close(fig)


def main():
    g,hashes=frozen_reference()
    metrics=evaluate_topics(g)
    its,pl,series=refresh_its()
    figures(series)
    metrics.to_csv(common.RESULTS/'a_reviewed_holdout_comparison.csv',index=False)
    its.to_csv(common.RESULTS/'a_reviewed_its_comparison.csv',index=False)
    pl.to_csv(common.RESULTS/'a_reviewed_placebo_comparison.csv',index=False)
    # Canonical three-measure output now reflects reviewed maps, with older version in backup.
    its.query("mapping_version!='original'").drop(columns='mapping_version').round(5).to_csv(common.RESULTS/'a_its_three_measures.csv',index=False)
    # Provenance only; no individual labels.
    (common.RESULTS/'a_reviewed_mapping_manifest.json').write_text(json.dumps({'sha256':hashes,'baseline_reproduced':True,'classifier_refit':False},indent=2),encoding='utf-8')
    print(metrics.query("subreddit=='ALL'")[['mapping_version','model','n','precision','recall','f1','kappa']].round(4).to_string(index=False))
    print(its[['mapping_version','measure','subreddit','beta_level','q_level','gap_pp','beats_all_placebos']].round(4).to_string(index=False))
    print('Original gold, reviewer and training fingerprints verified. No refit or threshold tuning.')

if __name__=='__main__':main()
