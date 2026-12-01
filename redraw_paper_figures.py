"""Redraw compact ACL figures and supplementary source plots from saved aggregates.
Run from the analysis repository: python redraw_paper_figures.py --root .
Only reads results/*.csv; writes to --output (default results/figures).
The original figures are not overwritten except the two corrected Task F plots.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

S=['MachineLearning','learnmachinelearning','deeplearning']
SHORT=['ML','learnML','DL']
ALL=S+['LocalLLaMA']
COL=['#2474AD','#D47A22','#18846F']
STYLES=['-','--','-.']
DOM=['arxiv.org','github.com','huggingface.co']
DOM_LABEL=['arXiv','GitHub','Hugging Face']
CAT=['academic','code','models/hubs','blog/tutorial','video']
CAT_LABEL=['Academic','Code','Models/hubs','Blog/tutorial','Video']
BREAK=pd.Timestamp('2022-12-01')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.labelsize':8.6,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'lines.linewidth':1.4,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})

def date_axis(ax):
    ax.set_xlim(pd.Timestamp('2021-01-01'),pd.Timestamp('2024-12-31'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.axvline(BREAK,color='#555555',ls=':',lw=.9,zorder=1)
    ax.grid(axis='y',color='#d9d9d9',lw=.5)
    ax.set_axisbelow(True)

def save(fig,output,name):
    for suffix in ('png','pdf'):
        fig.savefig(output/f'{name}.{suffix}',dpi=400,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def line_legend(ax):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,handlelength=1.6,columnspacing=.85,borderaxespad=.1)

def verify_months(df,month='month'):
    assert len(df)==48 and not df[month].duplicated().any(),f'Expected 48 unique months, got {len(df)}'

def main(root,output):
    r=root/'results';output.mkdir(parents=True,exist_ok=True)
    # A. Primary classifier, one shared axis. Alternative topic measures remain in appendix.
    a=pd.read_csv(r/'a_llm_classifier_monthly.csv')
    a=a[(a['sample']=='submitted')&(a.family=='llm_genai')]
    fig,ax=plt.subplots(figsize=(3.25,1.92));fig.subplots_adjust(left=.16,right=.98,bottom=.15,top=.83)
    for s,short,col,ls in zip(S,SHORT,COL,STYLES):
        p=a[a.subreddit==s].sort_values('month');verify_months(p)
        ax.plot(pd.to_datetime(p.month),100*p.prevalence,color=col,ls=ls,label=short)
    date_axis(ax);ax.set_ylim(0,42);ax.set_yticks([0,10,20,30,40]);ax.set_ylabel('LLM/GenAI posts (%)');line_legend(ax)
    save(fig,output,'fig_a_paper_classifier')
    # B. Same all-visible comment estimates; only pre-period whiskers.
    b=pd.read_csv(r/'b_within_period_models.csv');b=b[(b.scope=='all_visible')&(b.outcome=='comments_pct')]
    assert len(b)==9 and not b.duplicated(['subreddit','regime']).any()
    b=b.set_index(['subreddit','regime'])
    fig,ax=plt.subplots(figsize=(3.25,2.0));fig.subplots_adjust(left=.17,right=.97,bottom=.2,top=.82)
    regimes=['pre','early_post','late_post']; labels=['Pre','Early post','Late post']; offsets=[-.24,0,.24]
    for i,s in enumerate(S):
        for j,(reg,col,off) in enumerate(zip(regimes,COL,offsets)):
            row=b.loc[s,reg];v=row.estimate_pp;y=i+off
            if reg=='pre' and np.isfinite(row.ci_low_pp) and np.isfinite(row.ci_high_pp):
                ax.errorbar(v,y,xerr=[[v-row.ci_low_pp],[row.ci_high_pp-v]],fmt='o',ms=4,color=col,capsize=2,lw=1)
            else: ax.scatter(v,y,marker='D',s=18,color=col)
    ax.axvline(0,color='#555',ls=':',lw=.9);ax.set_yticks(range(3),SHORT);ax.set_ylim(2.55,-.55);ax.set_xlim(-9,13)
    ax.set_xlabel('Adjusted comment-rank gap (pp)');ax.grid(axis='x',color='#ddd',lw=.5);ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([0],[0],marker='o' if j==0 else 'D',color=c,linestyle='none',label=l,markersize=4) for j,(c,l) in enumerate(zip(COL,labels))],loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,handlelength=1,columnspacing=.75)
    save(fig,output,'fig_b_paper_engagement')
    # D. Use exactly the reference definition behind the reported robustness tests.
    d=pd.read_csv(r/'d_robustness_reference.csv');d=d[d.condition=='all']
    assert set(d.reference_posts)=={12303}
    fig,ax=plt.subplots(figsize=(3.25,1.95));fig.subplots_adjust(left=.17,right=.98,bottom=.15,top=.83)
    for s,short,col,ls in zip(S,SHORT,COL,STYLES):
        p=d[d.subreddit==s].sort_values('quarter');assert len(p)==16 and not p.quarter.duplicated().any()
        x=pd.PeriodIndex(p.quarter,freq='Q').to_timestamp()
        ax.plot(x,p.jsd_to_localllama2023,color=col,ls=ls,label=short)
        ax.fill_between(x,p.ref_lo.to_numpy(float),p.ref_hi.to_numpy(float),color=col,alpha=.09,lw=0)
    date_axis(ax);ax.set_ylim(.08,.24);ax.set_yticks([.08,.12,.16,.20,.24]);ax.set_ylabel('Jensen–Shannon divergence');line_legend(ax)
    save(fig,output,'fig_d_paper_reference')
    # F. Pre/post domain differences from all link-bearing posts, not ITS estimates.
    f=pd.read_csv(r/'f_sensitivity_domain_prepost.csv');f=f[f.condition=='all']
    assert len(f)==9 and not f.duplicated(['subreddit','domain']).any()
    f=f.set_index(['subreddit','domain']);fig,ax=plt.subplots(figsize=(3.25,1.94));fig.subplots_adjust(left=.16,right=.97,bottom=.2,top=.82)
    for j,(domain,label,col,off) in enumerate(zip(DOM,DOM_LABEL,COL,offsets)):
        vs=[f.loc[(s,domain),'delta_pp'] for s in S];ax.barh(np.arange(3)+off,vs,height=.20,color=col,label=label)
    ax.axvline(0,color='#555',lw=.8);ax.set_yticks(range(3),SHORT);ax.set_ylim(2.55,-.55);ax.set_xlim(-6.3,3.2);ax.set_xticks([-6,-4,-2,0,2]);ax.set_xlabel('Post minus pre prevalence (pp)');ax.grid(axis='x',color='#ddd',lw=.5);ax.set_axisbelow(True);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,handlelength=1.2,columnspacing=.8)
    save(fig,output,'fig_f_paper_domains')
    # F. Full-resolution monthly panels, with a single y-label and correct denominators.
    def monthly_panels(file,key,val,keys,labels,cols,ylabel,name):
        frame=pd.read_csv(r/file)
        ymax=float(frame.loc[frame[key].isin(keys)&frame.subreddit.isin(ALL),val].max())
        ymax=10*np.ceil(ymax/10)
        fig,axes=plt.subplots(2,2,figsize=(6.8,4.35),sharex=True,sharey=True)
        fig.subplots_adjust(left=.115,right=.98,bottom=.17,top=.96,hspace=.22,wspace=.12)
        for s,ax in zip(ALL,axes.flat):
            for k,lab,col in zip(keys,labels,cols):
                p=frame[(frame.subreddit==s)&(frame[key]==k)].sort_values('month')
                assert len(p)==(22 if s=='LocalLLaMA' else 48) and not p.month.duplicated().any(),(s,k,len(p))
                ax.plot(pd.to_datetime(p.month),p[val],label=lab,color=col,lw=1.05)
            date_axis(ax);ax.set_title('r/'+s,loc='left',fontsize=9);ax.set_ylim(0,ymax);ax.set_ylabel('')
        fig.supylabel(ylabel,x=.025,fontsize=9)
        handles,leg=axes[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',bbox_to_anchor=(.5,.015),ncol=len(keys),frameon=False,handlelength=1.4,columnspacing=1.0,fontsize=8)
        save(fig,output,name)
    monthly_panels('f_domain_monthly.csv','domain','pct_of_link_posts',DOM,DOM_LABEL,COL,'Posts containing domain (% of link-bearing posts)','fig_f_h5_domains')
    monthly_panels('f_category_presence_monthly.csv','category','presence_pct_of_external',CAT,CAT_LABEL,['#2474AD','#D47A22','#18846F','#B8464C','#7957A3'],'Posts containing category (% of external-link posts)','fig_f_category_presence')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path)
    a=p.parse_args();main(a.root,a.output or a.root/'results'/'figures')
