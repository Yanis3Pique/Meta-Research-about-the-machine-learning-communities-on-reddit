"""Task B closeout figure, generated from aggregate CSVs only.
Run from the repository root: python 33_engagement_figures.py
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    results = args.root / 'results'
    models = pd.read_csv(results / 'b_within_period_models.csv')
    audit = pd.read_csv(results / 'b_capture_audit.csv')
    m = models.loc[(models.scope == 'all_visible') & (models.outcome == 'comments_pct')]
    subs = ['MachineLearning', 'learnmachinelearning', 'deeplearning']
    regimes = ['pre', 'early_post', 'late_post']
    if len(m) != 9 or m.duplicated(['subreddit','regime']).any() or set(zip(m.subreddit, m.regime)) != {(s,r) for s in subs for r in regimes}:
        raise ValueError('Expected exactly one comment model per historical subreddit and regime.')
    if not np.isfinite(m.estimate_pp).all():
        raise ValueError('Missing within-period estimate; review model outputs first.')
    m = m.set_index(['subreddit','regime'])
    a = audit.assign(ge24=audit.n * audit.pct_ge_24h / 100, d7_90=audit.n * audit.pct_7_to_90d / 100)
    a = a.groupby('regime')[['n','ge24','d7_90']].sum()
    order = ['pre','early_post','excluded','late_post']
    a = a.loc[order]
    if (a.n <= 0).any():
        raise ValueError('Capture audit contains an empty period.')
    a[['ge24','d7_90']] = a[['ge24','d7_90']].div(a.n, axis=0)*100

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.labelcolor':'#263445','xtick.color':'#34465a','ytick.color':'#34465a','text.color':'#18283a','svg.fonttype':'none'})
    fig, (ax,bx) = plt.subplots(1,2,figsize=(13.6,6.7),gridspec_kw={'width_ratios':[1.30,1]})
    fig.subplots_adjust(left=.18,right=.97,top=.75,bottom=.29,wspace=.50)
    fig.text(.055,.95,'TASK B  /  ENGAGEMENT ANALYSIS',fontsize=10,weight='bold',color='#52667a')
    fig.text(.055,.895,'LLM engagement: early advantage, uncertain long-term change',fontsize=19,weight='bold')
    fig.text(.055,.845,'Within-period estimates and the limits of engagement comparability, 2021–2024',fontsize=11,color='#52667a')
    colors=['#64748b','#167c80','#b66a36']
    labels=['Jan 2021–Nov 2022','Dec 2022–May 2023','Nov 2023–Dec 2024']
    offsets=[-.24,0,.24]
    for i,sub in enumerate(subs):
        for j,regime in enumerate(regimes):
            row=m.loc[(sub,regime)]; v=row.estimate_pp; y=i+offsets[j]
            if np.isfinite(row.ci_low_pp) and np.isfinite(row.ci_high_pp):
                ax.errorbar(v,y,xerr=[[v-row.ci_low_pp],[row.ci_high_pp-v]],fmt='o',color=colors[j],capsize=3,markersize=7,lw=1.5,zorder=3)
            else:
                ax.scatter(v,y,s=54,marker='D',color=colors[j],zorder=3)
            ax.annotate(f'{v:+.2f}',(v,y),xytext=(7,8) if j==0 else (7,0),textcoords='offset points',va='center',fontsize=9,color=colors[j],weight='bold')
    ax.axvline(0,color='#68788a',ls='--',lw=1)
    ax.set_yticks(range(3),['r/'+s for s in subs]);ax.set_ylim(2.55,-.55)
    ax.set_xlim(min(-9,float(m.estimate_pp.min())-2),max(14,float(m.estimate_pp.max())+3))
    ax.set_xlabel('Adjusted LLM − non-LLM comment percentile (pp)')
    ax.grid(axis='x',alpha=.16); ax.tick_params(axis='y',length=0)
    ax.set_title('A   Relative comment engagement',loc='left',weight='bold',pad=13)
    ax.legend(handles=[Line2D([0],[0],marker='o' if j==0 else 'D',color=c,linestyle='none',label=l,markersize=6) for j,(c,l) in enumerate(zip(colors,labels))],loc='upper left',bbox_to_anchor=(0,-.16),frameon=False,fontsize=8,ncol=1)
    y=np.arange(4);h=.30
    for col,dy,c,lab in [('ge24',-.17,'#167c80','At least 24 hours'),('d7_90',.17,'#94a3b8','7–90 days')]:
        vals=a[col].to_numpy(); bx.barh(y+dy,vals,height=h,color=c,label=lab,zorder=3)
        for yy,v in zip(y+dy,vals):
            bx.text(v+1.6,yy,f'{v:.1f}%',va='center',fontsize=9,color='#34465a')
    bx.set_yticks(y,['Pre-ChatGPT','Early post','Jun–Oct 2023\n(excluded)','Late post']);bx.invert_yaxis();bx.set_xlim(0,115);bx.set_xticks([0,25,50,75,100]);bx.set_xlabel('Share of visible posts (%)');bx.grid(axis='x',alpha=.16);bx.tick_params(axis='y',length=0)
    bx.set_title('B   Recorded capture-age support',loc='left',weight='bold',pad=13)
    bx.legend(loc='upper left',bbox_to_anchor=(0,-.16),frameon=False,fontsize=8)
    fig.text(.055,.064,'H6: INCONCLUSIVE',fontsize=10,weight='bold',color='#b66a36')
    fig.text(.22,.067,'Pre-period whiskers: exploratory 95% CIs; post-period diamonds: point estimates only.',fontsize=9,color='#52667a')
    fig.text(.22,.038,'Capture timestamps are proxies for outcome age; periods are not directly comparable. June–October 2023 excluded from A.',fontsize=9,color='#52667a')
    out=results/'figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg']:
        path=out/f'fig_b_engagement_closeout.{ext}';fig.savefig(path,dpi=300,facecolor='white');print(f'Saved: {path}')
    plt.close(fig)

if __name__=='__main__':
    main()
