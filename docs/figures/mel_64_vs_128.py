import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=pd.read_csv('results/nas_comparison/trials.csv')
b=d[d.run.isin(['baseline1','baseline2'])]
boards=[('ESP32-S3','#E07B39','o'),('Pi4','#1A9E8F','^'),('RP2040','#3B6FB6','s')]
label={'ESP32-S3':'ESP32-S3','Pi4':'Pi 4','RP2040':'RP2040'}
groups=[('baseline1',64),('baseline1',128),('baseline2',64),('baseline2',128)]
xs=[0,1,2.6,3.6]
plt.rcParams.update({'font.size':15,'font.family':'DejaVu Sans'})
fig,(a1,a2)=plt.subplots(1,2,figsize=(16,7.2),gridspec_kw={'wspace':0.28})
INK='#222'; MUTED='#666'
# panel a: stacked counts
for x,(r,m) in zip(xs,groups):
    bottom=0
    for bd,c,_ in boards:
        n=((b.run==r)&(b.mel_bins==m)&(b.platform==bd)).sum()
        if n:
            a1.bar(x,n,bottom=bottom,color=c,width=0.72,edgecolor='white',linewidth=2)
            if n>=4: a1.text(x,bottom+n/2,str(n),ha='center',va='center',color='white',fontsize=12 if n<6 else 13,fontweight='bold')
        bottom+=n
    a1.text(x,bottom+2,str(bottom),ha='center',va='bottom',color=INK,fontsize=14,fontweight='bold')
a1.set_xticks(xs); a1.set_xticklabels(['64 mel','128 mel','64 mel','128 mel'])
for x,t in [(0.5,'baseline1 (seed 42)'),(3.1,'baseline2 (seed 43)')]:
    a1.text(x,-0.13,t,ha='center',va='top',transform=a1.get_xaxis_transform(),fontsize=14,color=INK)
a1.set_ylabel('Evaluations (of 150)'); a1.set_ylim(0,140)
a1.set_title('(a) Evaluations by mel bins and board',loc='left',fontsize=16)
handles=[plt.Rectangle((0,0),1,1,color=c) for _,c,_ in boards]
a1.legend(handles,[label[bd] for bd,_,_ in boards],frameon=False,loc='upper right')
# panel b: F1 of feasible models
rng=np.random.default_rng(0)
f=b[b.v3_outcome=='feasible']
for x,(r,m) in zip(xs,groups):
    g=f[(f.run==r)&(f.mel_bins==m)]
    for bd,c,mk in boards:
        gg=g[g.platform==bd]
        if len(gg): a2.scatter(x+rng.uniform(-0.22,0.22,len(gg)),gg.macro_f1,s=38,facecolors='none',edgecolors=c,marker=mk,linewidths=1.4,alpha=0.85)
    med=g.macro_f1.median()
    a2.plot([x-0.32,x+0.32],[med,med],color=INK,lw=3)
    a2.text(x,0.795,f'n={len(g)}\nmed {med:.3f}',ha='center',va='bottom',fontsize=12,color=MUTED)
a2.set_xticks(xs); a2.set_xticklabels(['64 mel','128 mel','64 mel','128 mel'])
for x,t in [(0.5,'baseline1 (seed 42)'),(3.1,'baseline2 (seed 43)')]:
    a2.text(x,-0.13,t,ha='center',va='top',transform=a2.get_xaxis_transform(),fontsize=14,color=INK)
a2.set_ylabel('Validation macro-F1 (feasible models)'); a2.set_ylim(0.55,0.84)
a2.set_title('(b) Accuracy of feasible models',loc='left',fontsize=16)
mh=[plt.Line2D([],[],ls='',marker=mk,mfc='none',mec=c,mew=1.5,ms=9) for _,c,mk in boards[:2]]+[plt.Line2D([],[],color=INK,lw=3)]
a2.legend(mh,['ESP32-S3','Pi 4','median'],frameon=False,loc='lower right',bbox_to_anchor=(1.0,1.04),ncol=3,fontsize=13,handletextpad=0.3,columnspacing=1.0)
for ax in (a1,a2):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#e5e5e5'); ax.set_axisbelow(True)
fig.text(0.01,0.005,'RP2040: no feasible model at L = 1 s in either seed, so it appears only in (a). Medians differ by ≤ 0.01, below the training noise (median |ΔF1| 0.016, p90 0.037).',fontsize=12,color=MUTED)
fig.subplots_adjust(left=0.06,right=0.99,top=0.87,bottom=0.17)
fig.savefig('docs/figures/mel_64_vs_128.png',dpi=200,facecolor='white')
