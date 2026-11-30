"""Task F final coverage sensitivity. Read-only inputs, new f_sensitivity_* outputs.
Run from the project root using the dedicated NLP environment.
"""
import importlib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

SITES = ('arxiv.org', 'github.com', 'huggingface.co')
TARGET = ('academic', 'code', 'models/hubs')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def frac(num, den):
    return 100 * num / den if den else np.nan


def qvalues(frame, pcols, group='condition'):
    frame = frame.copy()
    for p in pcols:
        frame['q_' + p.removeprefix('p_')] = np.nan
    for _, g in frame.groupby(group):
        p = g[pcols].to_numpy(float).ravel()
        good = np.isfinite(p)
        q = np.full(len(p), np.nan)
        if good.any():
            q[good] = multipletests(p[good], method='fdr_bh')[1]
        frame.loc[g.index, ['q_' + k.removeprefix('p_') for k in pcols]] = q.reshape(len(g), len(pcols))
    return frame


def compare_periods(g, cats):
    """Equal-category weight per post; conservative bounds if partial posts can take any weight 0..1."""
    out = []
    for cat in cats:
        vals = {}
        for period in ('pre', 'post'):
            h = g[g.period.eq(period)]
            n = len(h)
            complete = h.fully_mapped.eq(1)
            m = int(complete.sum())
            w = h.categories.map(lambda cs: (1 / len(cs)) if cat in cs else 0.)
            known_mass = w[complete].sum()
            vals[period] = dict(n=n, complete=m, coverage=frac(m, n), observed=frac(w.sum(), n),
                                complete_case=frac(known_mass, m), lower=frac(known_mass, n),
                                upper=frac(known_mass + n-m, n))
        a, b = vals['pre'], vals['post']
        low, high = b['lower'] - a['upper'], b['upper'] - a['lower']
        out.append(dict(category=cat, **{f'{k}_{period}': v for period, d in vals.items() for k,v in d.items()},
                        observed_delta_pp=b['observed']-a['observed'], complete_case_delta_pp=b['complete_case']-a['complete_case'],
                        delta_lower_pp=low, delta_upper_pp=high,
                        sign_robust='increase' if low > 0 else 'decrease' if high < 0 else 'not established'))
    return out


def scan(corpus, saved, link, mapping):
    """Use exactly the current extractor; compare per-post counts and category sets to stored features."""
    require(corpus.post_id.is_unique and saved.post_id.is_unique, 'Duplicate post IDs')
    require(set(corpus.post_id)==set(saved.post_id), 'Link feature IDs differ from corpus')
    saved = saved.set_index('post_id').loc[corpus.post_id].reset_index()
    records=[]
    numeric=['has_link','fully_mapped','n_categories','n_links','n_mapped_links','n_primary','n_mapped_primary','n_domains','n_mapped_domains']
    for i, row in enumerate(corpus.itertuples(index=False)):
        origin, urls = link.post_urls(row)
        items = [x for u in urls if (x:=link.classify_url(u,mapping)) is not None]
        ds = frozenset(d for d,c,m in items); cs = frozenset(c for d,c,m in items)
        n = len(items); m = sum(bool(x[2]) for x in items); primary=int(bool(n) and origin=='primary')
        full=int(bool(n) and m==n)
        actual=(int(bool(n)),full,len(cs),n,m,primary,m if primary else 0,len(ds),len({d for d,c,k in items if k}))
        exp=saved.iloc[i]
        require(tuple(exp[k] for k in numeric)==actual and frozenset(exp.categories)==cs and exp.subreddit==row.subreddit and exp.month==row.month and exp.link_category==(items[0][1] if n else 'none'), f'Extraction differs from saved features at row {i}; reconcile 20_links.py/taxonomy/environment first')
        if n:
            records.append(dict(post_id=row.post_id,subreddit=row.subreddit,month=row.month,fully_mapped=full,
                                categories=cs,domains=ds,title_tag=row.title_tag,is_removed=row.is_removed,stickied=row.stickied))
        if (i+1)%50000==0: print(f'Checked {i+1:,}/{len(corpus):,} posts',flush=True)
    return pd.DataFrame(records)


def site_summary(g):
    rows=[]
    for condition,h in [('all',g),('fully_mapped',g[g.fully_mapped.eq(1)])]:
        for site in SITES:
            pre=h[h.period.eq('pre')]; post=h[h.period.eq('post')]
            a=int(pre.domains.map(lambda ds:site in ds).sum()); b=int(post.domains.map(lambda ds:site in ds).sum())
            na,nb=len(pre),len(post)
            table=np.array([[a,na-a],[b,nb-b]])
            p=v=np.nan
            if (table.sum(axis=0)>0).all() and (table.sum(axis=1)>0).all():
                chi,p,_,_=chi2_contingency(table,correction=False); v=np.sqrt(chi/table.sum())
            rows.append(dict(condition=condition,domain=site,pre_n=na,post_n=nb,pre_yes=a,post_yes=b,
                             pre_pct=frac(a,na),post_pct=frac(b,nb),delta_pp=frac(b,nb)-frac(a,na),p_value=p,cramers_v=v))
    return rows


def month_table(linked, targets):
    rows=[]
    for condition,h in [('all',linked),('fully_mapped',linked[linked.fully_mapped.eq(1)])]:
        for (sub,month),g in h.groupby(['subreddit','month']):
            for k, item in targets:
                if k=='category':
                    mass=g.categories.map(lambda cs: (1/len(cs)) if item in cs else 0.).sum()
                else:
                    mass=g.domains.map(lambda ds:item in ds).sum()
                rows.append(dict(condition=condition,subreddit=sub,month=month,kind=k,item=item,n=len(g),share_pct=frac(mass,len(g))))
    return pd.DataFrame(rows)


def fit_matched(monthly, tt, link, breakpoint):
    """All-available baseline plus matched months (>=100 fully mapped posts) for both sensitivity samples; BH by kind/condition."""
    out=[]
    for (sub,kind,item),g in monthly.groupby(['subreddit','kind','item']):
        full=g[g.condition.eq('fully_mapped') & g.n.ge(100)]
        months=full.month
        for cond in ('all_available','all','fully_mapped'):
            h=(g[g.condition.eq('all') & g.n.ge(100)] if cond=='all_available' else g[g.condition.eq(cond)&g.month.isin(months)]).sort_values('month')
            s=h.set_index('month').share_pct/100
            pre=s[s.index<breakpoint]; post=s[s.index>=breakpoint]
            base=dict(subreddit=sub,kind=kind,item=item,condition=cond,n_pre=len(pre),n_post=len(post))
            if min(len(pre),len(post))<12 or not link.estimable_its(tt,s,breakpoint):
                out.append(base|dict(status='insufficient support',p_level=np.nan,p_slope=np.nan)); continue
            res,_=tt.fit_its(s,breakpoint)
            levels=[abs(tt.fit_its(pre,f)[0]['beta_level']) for f in tt.PLACEBO_MONTHS if link.estimable_its(tt,pre,f)]
            ok=len(levels)==len(tt.PLACEBO_MONTHS)
            out.append(base|res|dict(status='ok',n_placebos=len(levels),max_placebo_abs_level=max(levels) if ok else np.nan,beats_all_placebos=abs(res['beta_level'])>max(levels) if ok else np.nan))
    df=pd.DataFrame(out)
    df['family']=df.kind+'_'+df.condition
    return qvalues(df,['p_level','p_slope'],'family').drop(columns='family')


def tag_summary(df):
    visible=pd.to_numeric(df.is_removed,errors='raise').eq(0)&pd.to_numeric(df.stickied,errors='raise').eq(0)
    h=df[visible&df.subreddit.eq('MachineLearning')&df.title_tag.isin(['research','project','discussion','news'])]
    rows=[]
    for cond,g in [('all',h),('fully_mapped',h[h.fully_mapped.eq(1)])]:
        for (period,tag),j in g.groupby(['period','title_tag']):
            for kind,items,col in [('category',TARGET,'categories'),('domain',SITES,'domains')]:
                for item in items:
                    rows.append(dict(condition=cond,period=period,title_tag=tag,kind=kind,item=item,n=len(j),presence_pct=100*j[col].map(lambda x:item in x).mean()))
    return pd.DataFrame(rows)


def main():
    import common
    link=importlib.import_module('20_links'); tt=importlib.import_module('13_topics_time')
    design=tt.design(pd.Index(['2022-11','2022-12','2023-01']),common.INTERVENTION_MONTH)
    require(design.t_since.tolist()==[0,0,1], 'ITS must use zero at intervention month')
    corpus=common.load_corpus(['is_self','url','body','domain','title_tag','is_removed','stickied'])
    saved=pd.read_parquet(common.PROCESSED/'link_features.parquet')
    actual=link.coverage_table(saved)
    expected=pd.read_csv(common.RESULTS/'f_coverage.csv')
    keys=['subreddit','period','metric']; cols=keys+['mapped','unmapped','total']
    a=actual[cols].sort_values(keys).reset_index(drop=True); b=expected[cols].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    linked=scan(corpus,saved,link,link.load_mapping())
    require(len(linked)==int(saved.has_link.sum()),'Linked post count mismatch')
    linked['period']=np.where(linked.month<common.INTERVENTION_MONTH,'pre','post')
    hist=linked[linked.subreddit.isin(common.HISTORICAL)]
    cats=pd.DataFrame([r|dict(subreddit=sub) for sub,g in hist.groupby('subreddit') for r in compare_periods(g,link.CATEGORIES)])
    sites=qvalues(pd.DataFrame([r|dict(subreddit=sub) for sub,g in hist.groupby('subreddit') for r in site_summary(g)]),['p_value'])
    monthly=month_table(hist,[('category',x) for x in TARGET]+[('domain',x) for x in SITES])
    its=fit_matched(monthly,tt,link,common.INTERVENTION_MONTH)
    chi=pd.concat([link.run_chi2(saved).assign(condition='all'),link.run_chi2(saved[saved.fully_mapped.eq(1)]).assign(condition='fully_mapped')],ignore_index=True)
    for name,d in [('coverage',actual),('category_bounds',cats),('domain_prepost',sites),('monthly',monthly),('its',its),('chi2',chi),('h4_tags',tag_summary(linked))]:
        d.to_csv(common.RESULTS/f'f_sensitivity_{name}.csv',index=False)
    print(cats[cats.category.isin(TARGET)][['subreddit','category','observed_delta_pp','complete_case_delta_pp','delta_lower_pp','delta_upper_pp','sign_robust']].round(3).to_string(index=False))
    print(sites[['subreddit','domain','condition','delta_pp','q_value']].round(4).to_string(index=False))
    print(its[['subreddit','kind','item','condition','status','q_level','beats_all_placebos']].to_string(index=False))
    print('All saved link features and coverage counts reproduced. No canonical files overwritten.')

if __name__=='__main__': main()
