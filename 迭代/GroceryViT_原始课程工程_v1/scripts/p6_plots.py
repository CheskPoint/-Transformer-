import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scripts.p6_metrics import KINDS,OUT

DEST = OUT/'figures'
MODELS = [f'M{i}' for i in range(1,6)]
SHORT = ['Clean','Dim','Bright','Blur 1','Blur 2','Mask 10%','Mask 25%']
COL = ['#245588','#109581','#df8131','#9b4266','#6052b4']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'text.color':'#17314b','axes.titleweight':'bold','axes.edgecolor':'#c3ced9'})
index = []


def panels(rows=1,cols=2,w=5.6,h=4):
    fig,axes = plt.subplots(rows,cols,figsize=(w*cols,h*rows),layout='constrained',squeeze=False)
    for a in axes.flat:
        a.grid(axis='y',alpha=.22)
        a.set_axisbelow(True)
    return fig,axes.flat


def save(fig,key,title,*sources):
    fig.suptitle(title,weight='bold',fontsize=15)
    fig.savefig(DEST/(key+'.png'),dpi=160,bbox_inches='tight')
    plt.close(fig)
    index.append(dict(figure=key+'.png',sources=' | '.join(sources)))
    print(key)


def matrix(d,k):
    return d.pivot(index='model',columns='condition',values=k).loc[MODELS,KINDS].to_numpy()


def heat(fig,a,x,title,cmap,drop=False):
    a.grid(False)
    im = a.imshow(x,aspect='auto',cmap=cmap)
    a.set_xticks(range(x.shape[1]),SHORT[1:] if drop else SHORT)
    a.set_yticks(range(5),MODELS)
    a.set_title(title)
    for (i,j),v in np.ndenumerate(x):
        z = im.norm(v)
        a.text(j,i,f'{v:+.2f}' if drop else f'{v:.2f}',ha='center',va='center',
               color='white' if z>.61 else '#142f42',weight='bold')
    fig.colorbar(im,ax=a,shrink=.8)


def robustness():
    df = pd.read_csv(OUT/'classification_summary.csv')
    src = 'classification.csv'
    for key,ids,desc,labels in [
            ('01_brightness',[1,0,2],'Brightness factor',['0.6','1.0  clean','1.4']),
            ('02_blur',[0,3,4],'Gaussian blur sigma (px)',['0  clean','1','2']),
            ('03_occlusion',[0,5,6],'Nominal occluded area',['0%  clean','10%','25%'])]:
        fig,axs = panels()
        for a,level in zip(axs,['fine','coarse']):
            d = df[df.level==level]
            for i,m in enumerate(MODELS):
                a.errorbar(np.arange(3)+.035*(i-2),100*matrix(d,'accuracy_mean')[i,ids],
                    yerr=100*matrix(d,'accuracy_std')[i,ids],color=COL[i],marker='os^DX'[i],label=m,capsize=3)
            a.set_xticks(range(3),labels)
            a.set(title=level.title()+' Top-1',xlabel=desc,ylabel='Accuracy (%)')
        fig.axes[0].legend(ncol=5,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18))
        save(fig,key,desc+'   /   mean ± sample SD across three seeds',src)
    fig,axs = panels(2,1,w=10,h=3.2)
    for j,level in enumerate(['fine','coarse']):
        d = df[df.level==level]
        heat(fig,axs[j],matrix(d,'accuracy_mean')*100,level.title()+' accuracy (%)','Blues')
        f,ax = panels(1,1,w=9,h=4)
        heat(f,ax[0],matrix(d,'accuracy_drop_pp_mean')[:,1:],'Positive = lower accuracy than clean','OrRd',True)
        save(f,'0'+str(5+j)+'_'+level+'_drop',level.title()+' accuracy loss   /   percentage points',src)
    save(fig,'04_robustness','Clean and six independent perturbations',src)
    s = pd.read_csv(OUT/'strategies_summary.csv').query("strategy=='S4'")
    fig,axs = panels(2,1,w=10,h=3.2)
    for a,k,title in zip(axs,['coverage','error_rate'],['Coverage (%)','Wrong outputs / all images (%)']):
        heat(fig,a,matrix(s,k+'_mean')*100,title,'BuGn' if k=='coverage' else 'OrRd')
    save(fig,'07_coverage_errors','S4   /   locked thresholds','strategies.csv')
    fig,axs = panels(1,1,w=11,h=4)
    a = axs[0]
    for i,m in enumerate(MODELS):
        a.bar(np.arange(7)+.16*(i-2),100*matrix(s,'coarse_rate_mean')[i],.15,label=m,color=COL[i])
    a.set_xticks(range(7),SHORT)
    a.set_ylabel('Coarse-only outputs (%)')
    a.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.1))
    save(fig,'08_fallback','S4   /   coarse fallback share','strategies.csv')
    fig,axs = panels(2,2,w=6,h=3.5)
    for a,d,k,title in zip(axs,[df[df.level=='fine'],df[df.level=='coarse'],s,s],
            ['accuracy','accuracy','fine_rate','risk'],['Fine accuracy','Coarse accuracy','S4 fine coverage','S4 errors / outputs']):
        for i in [3,4]:
            a.errorbar(np.arange(7)+(i-3.5)*.16,100*matrix(d,k+'_mean')[i],yerr=100*matrix(d,k+'_std')[i],
                       fmt='o',color=COL[i],label=MODELS[i],capsize=3)
        a.set_xticks(range(7),SHORT,rotation=18)
        a.set_title(title+' (%)')
    fig.axes[0].legend()
    save(fig,'09_m4_m5','Matched seeds   /   M4 and M5, mean ± SD',src,'strategies.csv')


def efficiency():
    d = pd.read_csv(OUT/'speed/summary.csv').set_index('model').loc[MODELS]
    fig,axs = panels()
    a,b = axs
    a.bar(MODELS,d.total_mean/1e6,color=COL)
    a.bar(MODELS,d.trainable_mean/1e6,color='#f3bc57',label='Trainable subset')
    a.set_ylabel('Parameters (millions)')
    a.legend()
    for j,k in enumerate(['forward','total']):
        b.bar(np.arange(5)+(j-.5)*.36,d[k+'_ms_median_mean'],.35,color=COL[j],
              yerr=d[k+'_ms_median_std'],capsize=3,label=['Full forward','Read to S4'][j])
    b.set_xticks(range(5),MODELS)
    b.set_ylabel('Mean of run medians (ms)')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2)
    save(fig,'10_efficiency','Model size and CPU latency   /   batch 1, eight threads','speed/efficiency.csv')
    df = pd.read_csv(OUT/'classification_summary.csv').query("level=='fine'")
    fig,axs = panels(1,1,w=8,h=4.6)
    a = axs[0]
    for i,m in enumerate(MODELS):
        y = matrix(df,'accuracy_mean')[i]*100
        x = d.loc[m,'total_ms_median_mean']
        a.plot([x,x],[y[0],y[1:].mean()],color=COL[i],alpha=.45)
        a.scatter(x,y[0],s=65,color=COL[i],label=m)
        a.scatter(x,y[1:].mean(),s=65,marker='D',facecolors='none',edgecolors=COL[i])
    a.set(xlabel='Read to S4, mean of run medians (ms)',ylabel='Fine accuracy (%)',
          title='Filled circles: clean     /     Open diamonds: mean over six perturbations')
    a.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.15))
    save(fig,'11_tradeoff','Fine accuracy and CPU latency','classification.csv','speed/efficiency.csv')


def cases():
    d = pd.read_csv(OUT/'cases/evidence.csv').query('primary')
    fig,axs = plt.subplots(5,4,figsize=(10,13),layout='constrained')
    for j,r in enumerate(d.itertuples()):
        a = axs[(j//2)%5,2*(j//10)+j%2]
        a.imshow(Image.open(OUT/'cases'/r.preview))
        a.set_title(f'{r.case:02}   {r.condition}',fontsize=10)
        a.axis('off')
    save(fig,'12_cases','Same image   /   resized clean and perturbed inputs','cases/evidence.csv','manifest.csv')
    fig,axes = plt.subplots(10,2,figsize=(14,10),layout='constrained')
    for j,r in enumerate(d.itertuples()):
        a = axes[j//2,j%2]
        a.set_xlim(0,1)
        a.set_ylim(-.5,1.5)
        a.barh([1,0],[r.scaled_pf,r.scaled_pc],height=.8,color=[COL[1] if hit else '#c54a40'
                for hit in [r.true_f==r.scaled_f,r.true_c==r.scaled_c]],alpha=.32)
        for y,name,score in [(1,r.fine,r.scaled_pf),(0,r.coarse,r.scaled_pc)]:
            a.text(.01,y,f'{name}  {score:.1%}',va='center',fontsize=9)
        a.set_title(f'{r.case:02}  {r.model}/{r.seed}   {r.truth_f}   |   {r.condition}   |   S4: {r.S4_type}',fontsize=9,loc='left')
        a.set_yticks([1,0],['Fine','Coarse'])
        a.set_xticks([])
    save(fig,'13_predictions','Calibrated confidence   /   green correct, red incorrect','cases/evidence.csv')


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    robustness()
    cases()
    efficiency()
    pd.DataFrame(index).sort_values('figure').to_csv(DEST/'sources.csv',index=False)
