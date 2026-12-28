"""重绘收敛诊断与误差排序图。输入逐轮记录和汇总表，图件为 PNG。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager
HERE=Path(__file__).resolve().parent
root=HERE/'runs'
out=HERE/'诊断图'
out.mkdir(exist_ok=True)
for f in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simhei.ttf','C:/Windows/Fonts/simsun.ttc']:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        break
family=font_manager.FontProperties(fname=f).get_name()
plt.rcParams.update({'font.family':family,'font.size':10.5,'axes.unicode_minus':False,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#ccd5dd',
                     'text.color':'#1F3343','xtick.color':'#364754','ytick.color':'#364754','axes.titlecolor':'#142936',
                     'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':12,
                     'xtick.major.size':0,'ytick.major.size':0})
cn={'gpm':'IMERG','era5':'ERA5','station':'实测','forward':'正向','backcast':'回溯'}
modes=dict(full="完整模型",drop_tcwv="删除整层水汽",drop_d2m="删除露点",drop_both="同时删除两项")
blue='#21629b';teal='#00796B';red='#ba431d';slate='#617180';light='#e4eaee'
def curves(dr,p,s):
    parent=root/dr/(p+'_'+str(s))
    if not all((parent/k/'metrics.json').is_file() for k in modes):return
    entries=[json.loads((parent/k/'metrics.json').read_text())for k in modes]
    end=max(e['stop'] for e in entries)+2
    fig,axs=plt.subplots(2,2,figsize=(11,6.35))
    fig.subplots_adjust(left=.065,right=.985,top=.83,bottom=.125,hspace=.47,wspace=.14)
    for e,ax,(key,label) in zip(entries,axs.flat,modes.items()):
        x=np.arange(25,e['stop']+1)
        a=np.array(e['val']); b=np.array(e['train'])
        ax.grid(axis='y',color=light,linewidth=.9)
        ax.axvline(42,color='#6f7781',ls=(0,(3,3)),lw=1.2)
        ax.plot(x,b[24:],lw=1.6,color=teal)
        ax.plot(x,a[24:],lw=1.7,color=blue)
        ax.scatter(e['best'],a.min(),s=52,color=red,edgecolor='white',zorder=5)
        ax.set_title(label,pad=10)
        ax.text(1,1.05,f"最佳 {e['old_best']} → {e['best']} 轮    停止于 {e['stop']} 轮",transform=ax.transAxes,ha='right',va='bottom',fontsize=10.4,color=slate)
        ax.set_xlim(24,end); ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(min(a[24:].min(),b[24:].min())*.98,max(a[24:].max(),b[24:].max())*1.015)
    fig.text(.027,.951,cn[p]+'  '+cn[dr]+'    随机种子 '+str(s),fontsize=15,weight='bold')
    fig.text(.027,.895,'对数雨量 Huber 损失，显示第 25 轮至早停。横轴为训练轮次。',fontsize=10,color=slate)
    fig.legend(handles=[Line2D([0],[0],color=teal,lw=2,label='训练'),Line2D([0],[0],color=blue,lw=2,label='验证'),
        Line2D([0],[0],color=slate,ls='--',label='原上限 42 轮'),Line2D([0],[0],marker='o',color=red,ls='',label='验证最优')],
        loc='upper right',frameon=False,bbox_to_anchor=(.99,.995),ncol=4,columnspacing=1.3)
    fig.text(.027,.028,'训练损失为当轮各批次按样本数加权的均值。验证损失用轮末权重在评估模式下计算。各面板纵轴范围独立。',fontsize=10,color=slate)
    fig.savefig(out/(cn[dr]+'_'+cn[p]+'_'+str(s)+'.png'),dpi=190,facecolor='white')
    plt.close(fig)

def compare():
    tab=HERE/'统计表'
    if not tab.exists():return
    df=pd.read_csv(next(tab.glob('10_*.csv')))
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.45),sharex=True,sharey=True)
    limits=np.array([df.D_42.min(),df.D_ext.min(),df.D_42.max(),df.D_ext.max()])
    for ax,dr in zip(axs,['forward','backcast']):
        q=df[df.dr==dr].set_index(['product','seed'])
        ax.axvline(0,lw=1.1,color='#3e5668')
        ax.grid(axis='x',color=light,zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(cn[dr],fontsize=13)
        ys=[];labs=[]
        for j,p in enumerate(['gpm','station','era5']):
            for z,s in enumerate([43,149,271]):
                a=q.loc[(p,s)];y=9-3.4*j-z
                col=red if a.D_flip else blue
                ax.plot([a.D_42,a.D_ext],[y,y],color=col,lw=1.65,zorder=2)
                ax.scatter(a.D_42,y,facecolor='white',edgecolor=slate,lw=1.6,s=46,zorder=3)
                ax.scatter(a.D_ext,y,facecolor=col,edgecolor='white',lw=.5,s=48,zorder=4)
                ys.append(y);labs.append(cn[p]+'   '+str(s))
        ax.set_xlim(limits.min()-.32,limits.max()+.32)
        ax.set_yticks(ys,labs)
        ax.tick_params(axis='y',pad=6)
        ax.set_ylim(-.5,9.8)
    fig.subplots_adjust(top=.812,bottom=.15,left=.144,right=.98,wspace=.105)
    fig.legend(handles=[Line2D([0],[0],color=slate,markerfacecolor='white',marker='o',markersize=7.8,ls='',label='原 42 轮方案'),
                        Line2D([0],[0],color=blue,marker='o',markersize=7.5,ls='',label='延长后方向相同'),
                        Line2D([0],[0],color=red,marker='o',markersize=7.5,ls='',label='延长后方向反转')],
               loc='upper center',frameon=False,bbox_to_anchor=(.55,1.015),ncol=3,fontsize=11.5)
    fig.text(.55,.018,'D（mm）= 删整层水汽的 RMSE − 删露点的 RMSE',ha='center',fontsize=11)
    fig.savefig(out/'两种训练方案的单删排序.png',dpi=215,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    for dr in ['forward','backcast']:
        for p in ['station','gpm','era5']:
            for seed in [43,149,271]:curves(dr,p,seed)
    compare()

