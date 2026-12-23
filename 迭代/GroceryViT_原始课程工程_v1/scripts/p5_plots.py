"""Regenerate all P5 figures and their data index."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import pandas as pd
import numpy as np
from scripts.p5_lock import ROOT

OUT = ROOT/'figures'
COL = ['#254570','#14847c','#e58a32','#944775','#5068ce']
MODELS = ['M1','M2','M3','M4','M5']
LEVELS = ['fine','coarse']
INDEX = []
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
    'axes.prop_cycle':plt.cycler(color=COL),'font.size':10,'axes.titleweight':'bold',
    'axes.edgecolor':'#aab5bf','text.color':'#16304a'})


def save(fig,name,title,source):
    fig.suptitle(title,fontsize=14,fontweight='bold')
    fig.savefig(OUT/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)
    INDEX.append(dict(figure=name+'.png',source=source))
    print(name)


def panels(n=2,rows=1,w=5,h=3.6):
    fig,axs = plt.subplots(rows,n,figsize=(w*n,h*rows),layout='constrained',squeeze=False)
    for a in axs.flat:
        a.grid(axis='y',alpha=.2)
        a.set_axisbelow(True)
    return fig,axs


def table(name,split='test'):
    df = pd.read_csv(ROOT/(name+'.csv'))
    return df[df.split==split]


def classification():
    d = table('classification_summary').query("stage=='raw'")
    for j,level in enumerate(LEVELS):
        fig,axs = panels(1,w=9,h=4.5)
        a = axs[0,0]
        for i,m in enumerate(MODELS):
            r = d[(d.level==level)&(d.model==m)].iloc[0]
            fields = ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']
            a.errorbar(np.arange(5)+.13*(i-2),[100*r[k+'_mean'] for k in fields],
                       yerr=[100*r[k+'_std'] for k in fields],fmt='o',capsize=4,label=m)
        a.set_xticks(range(5),['Accuracy','Macro P','Macro R','Macro F1','Weighted F1'])
        a.set_ylabel('Score (%)')
        a.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,-.24))
        save(fig,'0'+str(j+1)+'_'+level,f'Test  /  {level.title()} classification   ·   three seeds, mean ± SD',
             'classification.csv')
    fig,axs = panels()
    for a,level in zip(axs[0],LEVELS):
        sub = d[d.level==level]
        a.bar(sub.model,sub.accuracy_mean*100,yerr=sub.accuracy_std*100,color=COL,capsize=5)
        for i,v in enumerate(sub.accuracy_mean):
            a.text(i,v*100+3,f'{v:.2%}',ha='center')
        a.set(title=level.title(),ylabel='Accuracy (%)',ylim=(0,100))
    save(fig,'03_accuracy','Test  /  Top-1 accuracy   ·   mean ± sample SD','classification.csv')


def calibration(split):
    bins = table('bins',split)
    fig,axs = panels(5,2,w=2.7,h=2.7)
    for j,level in enumerate(LEVELS):
        for i,m in enumerate(MODELS):
            a = axs[j,i]
            a.plot([0,1],[0,1],':',color='gray')
            for stage,color in zip(['raw','scaled'],COL[1:3]):
                sub = bins[(bins.level==level)&(bins.model==m)&(bins.stage==stage)&(bins.n>0)]
                group = sub.groupby('bin')
                avg = sub[['confidence','accuracy']].mul(sub.n,axis=0).groupby(sub.bin).sum().div(group.n.sum(),axis=0)
                a.plot(avg.confidence,avg.accuracy,'o-',markersize=3,color=color,label=stage)
            a.set(title=m+' / '+level,xlim=(0,1),ylim=(0,1.02))
            if not i:
                a.set_ylabel('Observed accuracy')
            if j:
                a.set_xlabel('Mean confidence')
    axs[0,0].legend(fontsize=8)
    save(fig,'04_reliability_'+split,split.title()+'  /  Reliability   ·   15 equal-width bins pooled over seeds','bins.csv')
    d = table('calibration_summary',split)
    fig,axs = panels(3,2,w=3.7,h=2.8)
    for j,level in enumerate(LEVELS):
        for a,k in zip(axs[j],['ece','nll','brier']):
            for i,stage in enumerate(['raw','scaled']):
                sub = d[(d.stage==stage)&(d.level==level)]
                a.bar(np.arange(5)+.19*(2*i-1),sub[k+'_mean'],width=.36,yerr=sub[k+'_std'],
                      capsize=2,color=COL[i+1],label=stage)
            a.set_xticks(range(5),MODELS)
            a.set_title(level.title()+' / '+k.upper())
    axs[0,0].legend(fontsize=8)
    save(fig,'05_calibration_'+split,split.title()+'  /  Calibration scores   ·   mean ± SD, lower is better','calibration.csv')


def curves(split):
    d = table('curves_summary',split)
    for name,fields,x,curve,title in [
        ('06_accuracy',['fine_acc','coarse_acc'],'threshold','diagonal','Conditional accuracy'),
        ('07_coverage',['coverage','fine_rate'],'threshold','diagonal','Coverage'),
        ('08_risk',['risk'],'coverage_mean','fixed_fine','Risk vs coverage')]:
        fig,axs = panels(2,len(fields))
        for j,k in enumerate(fields):
            for m,a in zip(MODELS[-2:],axs[j]):
                sub = d[(d.model==m)&(d.curve==curve)]
                for s,g in sub.groupby('strategy'):
                    if s=='S0' and x=='threshold':
                        if g[k+'_mean'].notna().any():
                            a.axhline(g[k+'_mean'].iloc[0],linestyle=':',label=s,color=COL[0])
                        continue
                    i = int(s[-1])
                    a.plot(g[x],g[k+'_mean'],marker='os^xD'[i],ls=['',':','-','--','-'][i],
                           markersize=5,color=COL[i],label=s)
                a.set(title=m+' / '+k.replace('_',' '),xlabel='Coverage' if x!='threshold' else 'Threshold')
                a.legend(fontsize=8,ncol=3)
        note = 'locked fine cutoff for S2–S4' if name=='08_risk' else 'equal cutoffs for S2–S4'
        save(fig,name+'_'+split,split.title()+'  /  '+title+'   ·   '+note,'curves.csv')


def routes():
    d = table('strategies_summary')
    fig,axs = panels(5,w=2.7)
    for m,a in zip(MODELS,axs[0]):
        g = d[d.model==m]
        b = np.zeros(5)
        for k,color in zip(['fine','coarse','reject'],[COL[0],COL[1],'#c5ced9']):
            v = g[k+'_rate_mean'].to_numpy()*100
            a.bar(g.strategy,v,bottom=b,label=k,color=color)
            b += v
        a.set(title=m,ylim=(0,100))
    axs[0,0].set_ylabel('Share (%)')
    axs[0,2].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.10))
    save(fig,'09_routes','Test  /  Output shares at locked operating points','strategies.csv')
    fig,axs = panels()
    for k,a in zip(['error_rate','risk'],axs[0]):
        for m,g in d.groupby('model'):
            a.plot(g.strategy,100*g[k+'_mean'],'o-',label=m)
        a.set_ylabel('Errors / '+('all images' if k=='error_rate' else 'outputs')+' (%)')
        a.legend(fontsize=8)
    save(fig,'10_errors','Test  /  Errors across strategies','strategies.csv')
    fig,axs = panels(3,2,w=3.6,h=2.9)
    for a,k in zip(axs.flat,['fine_rate','coarse_rate','coverage','fine_acc','coarse_acc','risk']):
        for i,m in enumerate(MODELS[-2:]):
            g = d[d.model==m]
            a.errorbar(np.arange(5)+.08*(2*i-1),100*g[k+'_mean'],yerr=100*g[k+'_std'],
                       fmt='o-',capsize=3,label=m,color=COL[i+1])
        a.set_xticks(range(5),g.strategy)
        a.set_title(k.replace('_',' ')+' (%)')
    axs[0,0].legend()
    save(fig,'13_paired','Test  /  M4 vs M5   ·   locked points, mean ± SD','strategies.csv')


def matrices():
    for j,level in enumerate(LEVELS):
        fig,axs = plt.subplots(2,3,figsize=(14,9),layout='constrained')
        matrices = [sum(np.loadtxt(ROOT/f'test/{m}_{s}_raw_{level}.csv',delimiter=',')
                        for s in [42,43,44]) for m in MODELS]
        for a,m,cm in zip(axs.flat,MODELS,matrices):
            im = a.imshow(cm,norm=PowerNorm(.5,vmin=0,vmax=np.max(matrices)),cmap='Blues')
            a.set(title=m,xlabel='Predicted index',ylabel='True index')
            np.savetxt(OUT/f'{level}_{m}.csv',cm,fmt='%d',delimiter=',')
        axs[-1,-1].axis('off')
        fig.colorbar(im,ax=axs,label='Count (square-root scale)',shrink=.65)
        save(fig,str(11+j)+'_'+level,'Test  /  '+level.title()+' confusion   ·   counts summed over three seeds',
             'figures/'+level+'_M*.csv')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    classification()
    for split in ['val','test']:
        calibration(split)
        curves(split)
    routes()
    matrices()
    pd.DataFrame(INDEX).to_csv(OUT/'sources.csv',index=False)
