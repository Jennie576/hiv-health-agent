"""衔接检验。与 18 个完整模型共用的 12 个产品模型已在 extend_fit.py 复核。
本程序用原库的 run 函数延长另外两种共同历史设置的 24 个产品模型，并将三种设置放在同一张表中。
"""
from extend_fit import HERE,PAIR,configure,torch,rc,np,CAP,BATCH
import time, sys, json
import pandas as pd
base=HERE/'history_check'
def score(path):
    with np.load(path) as z:
        p=z['phi'][:,:,:8].astype(float)
    rows={}
    for key,a in [('net',abs(p.sum(1)).mean(0)),('current',abs(p[:,-1]).mean(0)),('absolute',abs(p).sum(1).mean(0))]:
        rows[key]=[a[1]/a[6],100*a[1]/a.sum(),100*a[6]/a.sum()]
    return rows

def summary():
    rows=[]
    for dr in ('forward','backcast'):
        for h in ['none','gpm','era5']:
            for seed in rc.SEEDS:
                for p in ['gpm','era5']:
                    rel=dr+'/'+p+'_'+str(seed)
                    if h=='none':
                        new=HERE/'runs'/rel/'full';old=PAIR/rel
                        info=json.loads((new/'metrics.json').read_text())
                        ep,v=info['best'],info['val']
                        filename='shap.npz'
                    else:
                        new=base/('history_'+h)/rel;old=PAIR/('history_'+h)/rel
                        info=json.loads((new/'complete.json').read_text())
                        ep,v=info['best_epoch'],info['validation_huber']
                        filename='evaluation.npz'
                    prev=json.loads((old/'complete.json').read_text())
                    v0=prev['validation_huber']
                    assert len(v)>=len(v0) and prev['best_epoch']==np.argmin(v0)+1
                    diff=np.max(abs(np.array(v[:len(v0)])-v0))
                    oldm=score(old/'evaluation.npz');newm=score(new/filename)
                    for key in oldm:
                        rows.append([dr,h,seed,p,key,prev['best_epoch'],ep,len(v),diff,*oldm[key],*newm[key]])
    a=pd.DataFrame(rows,columns=['dr','history','seed','prod','aggregation','old_best','new_best','stop','max_abs_diff','old_R','old_W_share','old_Td_share','new_R','new_W_share','new_Td_share'])
    a.to_csv(base/'配对的36个神经网络_历史输入复核.csv',index=False,encoding='utf-8-sig')
    t=a.pivot(index=['dr','history','seed','aggregation'],columns='prod',values=['old_R','new_R','new_W_share','new_Td_share'])
    g=t.xs('gpm',axis=1,level=1)-t.xs('era5',axis=1,level=1)
    g.to_csv(base/'18对神经网络的IMERG减ERA5差值.csv',encoding='utf-8-sig')
    print('max prefix deviation',a.max_abs_diff.max(),'max stop',a.stop.max())
    print((g>0).groupby(level='aggregation').sum())

if __name__=='__main__':
    configure()
    base.mkdir(exist_ok=True)
    rc.OUT=base
    with np.load(PAIR/'paired_data.npz') as f:
        x,y=f['weather'],f['target']
    if '--after' in sys.argv:
        limit=time.monotonic()+1200
        while len(list((HERE/'runs').glob('*/*/*/metrics.json')))<72:
            if time.monotonic()>limit: raise RuntimeError('未完成主复核')
            time.sleep(6)
    for history in ('gpm','era5'):
        for dr in ('forward','backcast'):
            rc.run(dr,x,y,rc.SEEDS,torch.device('cuda'),CAP,BATCH,history)
    summary()

