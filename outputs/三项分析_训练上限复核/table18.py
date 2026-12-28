"""表18的18对神经网络及图19的数据。对数线性模型无此训练轮数参数。"""
from pathlib import Path
import numpy as np, pandas as pd
base=Path(__file__).resolve().parent
p0=base.parent/'站点标签修正与SHAP复算_20261120/paired'
rows=[]
for v in ['42轮','延长']:
 for h in ['none','gpm','era5']:
  for dr in ['forward','backcast']:
   for s in [43,149,271]:
    pair=[]
    for pr in ['gpm','era5']:
     key=Path(dr)/f'{pr}_{s}'
     if v=='42轮':f=(p0 if h=='none' else p0/('history_'+h))/key/'evaluation.npz'
     else:f=base/'runs'/key/'full/shap.npz' if h=='none' else base/'history_check'/('history_'+h)/key/'evaluation.npz'
     a=np.load(f)['phi'][:,:,:8].astype(float)
     b=np.array([abs(a[:,-1]).mean(0),abs(a).sum(1).mean(0),abs(a.sum(1)).mean(0)])
     pair.append(100*b/b.sum(1,keepdims=True))
    for i,n in enumerate(['当月','绝对值之和','净贡献']):
        rows.append([v,h,dr,s,n,pair[0][i,1]/pair[0][i,6],pair[1][i,1]/pair[1][i,6],*(pair[0][i]-pair[1][i])])
features=['omega500','tcwv','t2m','sh850','rh850','u850','d2m','msl']
t=pd.DataFrame(rows,columns=['方案','历史','方向','种子','口径','R_IMERG','R_ERA5',*features])
t.to_csv(base/'统计表/12_图19神经网络及八项份额差.csv',encoding='utf-8-sig',index=False)
tab=(t.set_index(['方案','口径'])[features]>0).groupby(level=[0,1]).sum().T
tab.to_csv(base/'统计表/13_表18神经网络配对正数计数.csv',encoding='utf-8-sig')
print(tab)

