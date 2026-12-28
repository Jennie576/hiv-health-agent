"""复核主稿表 19—21。调用 python summarize.py，依赖 NumPy、Pandas。"""
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
paired=here.parent/'站点标签修正与SHAP复算_20261120/paired'
ablation=here.parent/'水汽归因三项分析_20261123/models'
runs=here/'runs'
preview='--preview' in sys.argv
report=here/('preview' if preview else '统计表')
report.mkdir(exist_ok=True)
stages=['42轮','延长']
if preview: stages=stages[:1]
dirs=['forward','backcast']
seeds=[43,149,271]
names=['gpm','era5','station']
modes=['full','drop_tcwv','drop_d2m','drop_both']
cn={'forward':'正向','backcast':'回溯','gpm':'IMERG','era5':'ERA5','station':'实测','full':'完整',
    'drop_tcwv':'删整层水汽','drop_d2m':'删露点','drop_both':'同时删除','own':'各自目标'}
def save(a,name):
    a.to_csv(report/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.10g')
def getinfo(dr,name,s,mode):
    old=(paired/dr if mode=='full' else ablation/dr/mode)/f'{name}_{s}'
    new=runs/dr/f'{name}_{s}'/mode
    return old,new
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def rms(e):return np.mean(e*e)**.5
def metrics(y,p):
    err=p-y
    return rms(err),np.mean(abs(err)),1-np.mean(err**2)/np.var(y)
def calcR(f):
    with np.load(f) as z:
        a=np.abs(z['phi'].astype(float).sum(1)).mean(0)
        assert len(z['phi'])==1440
        return a[1]/a[6],a[1],a[6],np.mean(abs(z['residual']))
def get_orig(dr,name,s,mode):
    folder,_=getinfo(dr,name,s,mode)
    log=read(folder/'complete.json')
    v=log.get('validation_huber',log.get('val_loss'))
    assert len(v)==42 and np.argmin(v)+1==log.get('best_epoch',log.get('epoch'))
    if mode=='full':
        with np.load(folder/'evaluation.npz') as z: pred=z['predicted']
    else:
        pred=np.load(folder/'predicted.npy')
    return v,pred.astype(float)
def design(dr):
    with np.load(paired/dr/'design.npz') as f:
        return f['test_times'],f['explain_rows']
def gather():
    with np.load(paired/'paired_data.npz') as data:
        target=data['target'].astype(float)
    logits=[];results=[];rr=[];E={};curves=[]
    for dr in dirs:
        t,ex=design(dr)
        y=target[t].reshape(-1,3)
        assert y.shape==(19560,3)
        for j,pr in enumerate(names):
            for s in seeds:
                old,new=getinfo(dr,pr,s,'full')
                for stage in stages:
                    r,w,d,add=calcR(old/'evaluation.npz' if stage=='42轮' else new/'shap.npz')
                    rr.append([stage,dr,pr,s,r,w,d,add])
                for mode in modes:
                    v,po=get_orig(dr,pr,s,mode)
                    a=np.array(v)
                    key=dict(dr=dr,product=pr,seed=s,mode=mode)
                    row=dict(**key,old_best=np.argmin(a)+1,old_loss=a.min(),old_last=a[-1],
                             gain35_42_pct=100*(1-a.min()/a[:35].min()),
                             tail_slope_pct=100*np.polyfit(np.arange(8),a[-8:],1)[0]/a[-8:].mean(),
                             mean_drop_pct=100*(1-a[38:42].mean()/a[34:38].mean()))
                    if not preview:
                        _,folder=getinfo(dr,pr,s,mode)
                        log=read(folder/'metrics.json')
                        z=np.array(log['val'])
                        tr=np.array(log['train'])
                        assert log['stop']==len(z)==len(tr) and np.argmin(z)+1==log['best']
                        assert (len(z)==168 or len(z)-log['best']==7)
                        assert len(z)>=42
                        row.update(new_best=log['best'],stop=log['stop'],new_loss=min(z),
                                   max_diff42=np.max(abs(a-z[:42])),gain_pct=100*(1-z.min()/a.min()),
                                   new_train_best=tr[log['best']-1],new_train_stop=tr[-1])
                        for epoch,(tv,vv) in enumerate(zip(tr,z),1):
                            curves.append([dr,pr,s,mode,epoch,tv,vv,v[epoch-1] if epoch<=42 else np.nan])
                    logits.append(row)
                    for stage in stages:
                        pred=po if stage=='42轮' else np.load(folder/'predicted.npy').astype(float)
                        assert pred.size==19560 and np.isfinite(pred).all()
                        E[stage,dr,pr,s,mode]=pred
                        for k,ref in enumerate(names):
                            r,m,r2=metrics(y[:,k],pred)
                            sub=metrics(y[ex,k],pred[ex])
                            results.append([stage,dr,pr,s,mode,ref,r,m,r2,*sub[:2]])
    l=pd.DataFrame(logits)
    save(l,'01_训练与验证对照_72次')
    if curves:save(pd.DataFrame(curves,columns=['dr','product','seed','mode','epoch','train_huber_online','valid_huber','archive_valid_huber']),'02_逐轮曲线')
    imp=pd.DataFrame(rr,columns=['stage','dr','product','seed','R','W_mm','Td_mm','resid_mae'])
    score=pd.DataFrame(results,columns=['stage','dr','product','seed','mode','ref','RMSE','MAE','R2','RMSE_1440','MAE_1440'])
    save(imp,'03_完整模型重新归因')
    save(score,'04_逐模型交叉评分')
    return l,imp,score,E,target

def outcome(imp,score):
    ix=['stage','dr','product','seed','ref']
    q=score.pivot(index=ix,columns='mode',values=['RMSE','MAE','R2','RMSE_1440','MAE_1440'])
    data=pd.DataFrame(index=q.index)
    for metric,label in [('RMSE','D'),('MAE','D_mae'),('RMSE_1440','D_1440'),('MAE_1440','D_mae_1440')]:
        z=q[metric]
        data[label]=z.drop_tcwv-z.drop_d2m
        data[metric]=z.full
        for mode in modes[1:]:
            data[metric+'_'+mode]=z[mode]-z.full
    data['R2']=q.R2.full
    a=data.reset_index().merge(imp,on=ix[:-1],validate='many_to_one')
    for code in ['D','D_mae','D_1440','D_mae_1440']:
        a['match_'+code]=(a.R-1)*a[code]>0
    save(a,'05_各删法与归因排序_全部评分口径')
    own=a[a['product']==a.ref].copy()
    assert len(own)==18*len(stages)
    save(own,'06_表19逐模型与表20明细')
    t20=own.groupby(['stage','dr','product'])[['RMSE','RMSE_drop_tcwv','RMSE_drop_d2m','RMSE_drop_both','MAE','MAE_drop_tcwv','MAE_drop_d2m','MAE_drop_both','D','R2']].mean().reset_index()
    save(t20,'07_表20分方向与目标')
    diffs=[]
    a=a.set_index(ix)
    for v,dr,s,ref in product(stages,dirs,seeds,['own']+names):
        first,second=[a.loc[(v,dr,p,s,p if ref=='own' else ref)] for p in names[:2]]
        diffs.append([v,dr,s,ref,first.D,second.D,first.D-second.D,first.D_mae-second.D_mae])
    g=pd.DataFrame(diffs,columns=['stage','dr','seed','ref','D_IMERG','D_ERA5','G','G_mae'])
    save(g,'08_评分参照逐种子')
    t21=g.groupby(['stage','dr','ref'])[['D_IMERG','D_ERA5','G','G_mae']].mean().reset_index()
    save(t21,'09_表21共同评分')
    for v in stages:
        z=own[own.stage==v]
        r=z.pivot(index=['dr','seed'],columns='product',values='R')
        print(v,'R order',sum((r.gpm>r.station)&(r.station>r.era5)), 'gpmera',sum(r.gpm>r.era5))
        print(z.groupby('product')[['match_D','match_D_mae','match_D_1440']].sum().to_string())
        print('both',sum(z.RMSE_drop_both>0),sum(z.MAE_drop_both>0))
    if not preview:
        keys=['dr','product','seed']
        compare=own[own.stage=='42轮'].merge(own[own.stage=='延长'],on=keys,suffixes=('_42','_ext'))
        for c,off in [('D',0),('R',1),('D_mae',0)]:
            compare[c+'_flip']=(compare[c+'_42']-off)*(compare[c+'_ext']-off)<0
        save(compare,'10_新旧训练方向对比')
        print('flips',compare[['D_flip','R_flip','D_mae_flip']].sum())
    print(t21.round(3).to_string(index=False))
    return own,t20,t21

def bootstrap(E,target,own,t21):
    """163站和10整年组成平衡面板。分别抽10个年份、24个空间块，
    保留重复抽中的块的重复次数，在同一记录上使用二者的乘积。
    所有训练方式、删法、随机种子和评分共用同一权重，先求各自RMSE再作差。"""
    B=5000
    with np.load(paired/'paired_data.npz') as data:
        blocks=(data['latitude']//3).astype(int)*1000+(data['longitude']//3).astype(int)
        names0,ib=np.unique(blocks,return_inverse=True)
        K=len(names0); assert K==24
    rec=[]
    for k,dr in enumerate(dirs):
        rng=np.random.default_rng(20261228+k)
        f=rng.multinomial(10,np.ones(10)/10,size=B)
        g=rng.multinomial(K,np.ones(K)/K,size=B)
        weights=(f[:,:,None]*g[:,None,:]).reshape(B,-1).astype(float)
        sums=(weights.reshape(B,10,K).sum(1) @ np.bincount(ib))*12
        t,_=design(dr); obs=target[t].reshape(-1,3)
        assert (t%12==np.tile(np.arange(12),10)).all()
        idx=(np.repeat(np.arange(10),12*163)*K+np.tile(ib,120))
        assert len(sums)==B and min(sums)>0
        keys=[];err=[]
        for stage,pr,s,mode in product(stages,names,seeds,modes):
            p=E[stage,dr,pr,s,mode]
            for ref in {pr,'station'}:
                keys.append((stage,pr,s,mode,ref))
                e=(p-obs[:,names.index(ref)])
                err.append(np.stack([np.bincount(idx,weights=e**2,minlength=10*K),
                                     np.bincount(idx,weights=abs(e),minlength=10*K)]))
        Z=np.stack(err).reshape(-1,10*K)
        M=(weights@Z.T)/sums[:,None]
        point=Z.sum(1)/19560
        stats=np.vstack((point,M)).reshape(B+1,len(keys),2)
        stats[:,:,0]=np.sqrt(stats[:,:,0])
        def reg(metric,stage,tag,prod,seed,vals):
            l,m,h=np.quantile(vals[1:],[.025,.5,.975])
            rec.append([dr,metric,stage,tag,prod,seed,vals[0],l,m,h,bool(l<=0<=h)])
        for mi,metric in enumerate(['RMSE','MAE']):
            lookup={key:stats[:,i,mi] for i,key in enumerate(keys)}
            components={}
            for stage in stages:
                for ref in ['own','station']:
                    d={}
                    for pr in names:
                        scores=lambda mode:np.stack([lookup[stage,pr,s,mode,pr if ref=='own' else 'station']for s in seeds])
                        d[pr]=scores('drop_tcwv')-scores('drop_d2m')
                        if ref=='own':
                            both=scores('drop_both')-scores('full')
                            reg(metric,stage,'双删减完整',pr,0,both.mean(0))
                            for s,m in zip(seeds,d[pr]):
                                sv=own[(own.stage==stage)&(own.dr==dr)&(own.seed==s)&(own['product']==pr)].iloc[0]
                                assert abs(m[0]-sv['D' if mi==0 else 'D_mae'])<1e-7
                                reg(metric,stage,'D各自目标',pr,s,m)
                        reg(metric,stage,'D各自目标' if ref=='own' else 'D统一实测',pr,0,d[pr].mean(0))
                    cur=(d['gpm']-d['era5']).mean(0)
                    row=t21[(t21.stage==stage)&(t21.dr==dr)&(t21.ref==ref)].iloc[0]
                    assert abs(cur[0]-row['G' if mi==0 else 'G_mae'])<1e-7
                    components[stage,ref]=cur
                    reg(metric,stage,'G各自目标' if ref=='own' else 'G统一实测','gpm-era5',0,cur)
                change=components[stage,'own']-components[stage,'station']
                reg(metric,stage,'G各自减统一实测','gpm-era5',0,change)
                components[stage,'difference']=change
                reg(metric,stage,'绝对G各自减统一实测','gpm-era5',0,np.abs(components[stage,'own'])-np.abs(components[stage,'station']))
            if not preview:
                for ref in ['own','station','difference']:
                    reg(metric,'延长减42轮',{'own':'G各自目标','station':'G统一实测','difference':'G各自减统一实测'}[ref],
                        'gpm-era5',0,components['延长',ref]-components['42轮',ref])
    a=pd.DataFrame(rec,columns=['dr','metric','stage','stat','product','seed_0为三种子均值','estimate','q025','median','q975','includes_zero'])
    save(a,'11_整年和空间块交叉重抽样5000次')
    print(a[(a.metric=='RMSE') & a.stat.str.startswith('G')][['dr','stage','stat','estimate','q025','q975']].round(3).to_string(index=False))
    return a

if __name__=='__main__':
    l,imp,score,E,target=gather()
    own,t20,t21=outcome(imp,score)
    a=bootstrap(E,target,own,t21)
    print(l.groupby('mode').agg(n=('seed','size'),best42=('old_best',lambda g:sum(g==42)),gain=('gain35_42_pct','median'),slope=('tail_slope_pct','median')))
    print('late decrease',sum(l.mean_drop_pct>0),sum(l.tail_slope_pct<0),l.gain35_42_pct.median())
    if not preview:
        print(l.groupby('mode').agg(bestmin=('new_best','min'),median=('new_best','median'),max=('new_best','max'),after=('new_best',lambda g:sum(g>42)),gain=('gain_pct','median'),maxerr=('max_diff42','max')))
        print('max stop',l.stop.max(),l.gain_pct.median())
        print(t20.round(3).to_string(index=False))

