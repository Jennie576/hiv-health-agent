"""与存档完全同构，唯一训练参数改动为允许的轮数上限。请在本项目内运行。"""
from pathlib import Path
import json, sys, time, os, argparse, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
PAIR=HERE.parent/'站点标签修正与SHAP复算_20261120'/'paired'
ABL=HERE.parent/'水汽归因三项分析_20261123'/'models'
sys.path.insert(0,str(PAIR))
import run_control as rc
import torch
nn=torch.nn
MODES={'full':[], 'drop_tcwv':[1], 'drop_d2m':[6], 'drop_both':[1,6]}
CAP=168
PATIENCE=7
BATCH=768

def inputs(dr):
    with np.load(PAIR/'paired_data.npz') as z:
        w,y=z['weather'],z['target']
    with np.load(PAIR/dr/'design.npz') as z:
        fit,val,test=[z[k] for k in ['fit_times','val_times','test_times']]
        to_gpu=lambda x: torch.as_tensor(x,dtype=torch.float32,device='cuda')
        batch=[to_gpu(rc.sequence_inputs(w,t,floor,z['mean'],z['scale'])) for t,floor in [(fit,fit[0]),(val,fit[0]),(test,0)]]
        bg,ex=z['background_rows'],z['explain_rows']
    return batch,[(to_gpu(np.log1p(y[fit,:,j]).ravel()),to_gpu(np.log1p(y[val,:,j]).ravel())) for j in range(3)],bg,ex

def old_path(dr,p,seed,mode):
    return (PAIR/dr if mode=='full' else ABL/dr/mode)/f'{p}_{seed}'

def old_record(dr,p,seed,mode):
    base=old_path(dr,p,seed,mode)
    js=json.loads((base/'complete.json').read_text(encoding='utf-8'))
    v=js.get('validation_huber',js.get('val_loss'))
    ep=js.get('best_epoch',js.get('epoch'))
    assert len(v)==42 and ep==1+np.argmin(v)
    return v,ep

def configure():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    assert rc.CORE[1]=='tcwv' and rc.CORE[6]=='d2m'
    assert rc.PRODUCTS==('gpm','era5','station')
    assert torch.__version__=='2.8.0+cu129',torch.__version__

def train(xf,yf,xv,yv,seed):
    torch.manual_seed(seed)
    gen=torch.Generator(device=xf.device).manual_seed(seed+1)
    m=rc.CompactCnnLstm(xf.shape[2]).to(xf.device)
    opt=torch.optim.Adam(m.parameters(),lr=3e-4)
    huber=nn.HuberLoss(delta=0.75)
    best=float('inf')
    val=[]; tr=[]
    for epoch in range(1,CAP+1):
        m.train()
        order=torch.randperm(len(xf), device=xf.device,generator=gen)
        losses=[]
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss=huber(m(xf[ids]),yf[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            opt.step()
            losses.append(loss.detach()*len(ids))
        value=float(huber(rc.predictions(m,xv,False),yv).item())
        tr.append(float((torch.stack(losses).sum()/len(xf)).item()))
        assert np.isfinite(value) and np.isfinite(tr[-1])
        val.append(value)
        if value<best:
            best=value
            ep=epoch
            state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if epoch-ep>=PATIENCE:
            break
    m.load_state_dict(state)
    return m,ep,val,tr

def run():
    configure()
    save=HERE/'runs'
    save.mkdir(parents=True,exist_ok=True)
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    rc.write_json(save/'setup.json',dict(torch=torch.__version__,device=torch.cuda.get_device_name(),cap=CAP,patience=PATIENCE,batch=BATCH,
             seeds=rc.SEEDS,files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [PAIR/'paired_data.npz',PAIR/'run_control.py',ABL.parent/'ablate.py',Path(__file__)]}))
    start=time.monotonic()
    for seed in rc.SEEDS:
        for dr in ('forward','backcast'):
            x,labels,bg,ex=inputs(dr)
            for j in (2,0,1):
                prod=rc.PRODUCTS[j]
                for mode,cols in MODES.items():
                    root=save/dr/f'{prod}_{seed}'/mode
                    root.mkdir(parents=True, exist_ok=True)
                    if (root/'metrics.json').exists(): continue
                    vf,ep0=old_record(dr,prod,seed,mode)
                    t0=time.monotonic()
                    xx=[t.clone() for t in x]
                    if cols:
                        for t in xx:t[:,:,cols]=0
                    m,ep,v,tr=train(xx[0],labels[j][0],xx[1],labels[j][1],seed)
                    err=float(np.max(np.abs(np.array(v[:42])-vf[:len(v[:42])])))
                    torch.save(m.state_dict(),root/'best.pt')
                    pred=rc.predictions(m,xx[2],True).cpu().numpy()
                    assert len(pred)==19560 and np.isfinite(pred).all()
                    np.save(root/'predicted.npy',pred)
                    record=dict(dr=dr,product=prod,seed=seed,mode=mode,best=ep,stop=len(v),old_best=ep0,old_loss=min(vf),
                                prefix_diff=err,train=tr,val=v,seconds=time.monotonic()-t0)
                    rc.write_json(root/'metrics.json',record)
                    print(f'{time.monotonic()-start:.1f}s {dr} {prod} {seed} {mode} {ep0}->{ep} ({len(v)}) prefix diff {err:.3g} loss gain {100*(1-min(v)/min(vf)):.2f}% elapsed {record["seconds"]:.1f}',flush=True)

if __name__=='__main__':
    run()

