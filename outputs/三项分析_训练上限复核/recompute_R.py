"""计算延长训练完整模型的期望梯度归因。仅用新模型的最佳验证权重。"""
import time,json,sys
from extend_fit import HERE,PAIR,configure,inputs,torch,np,rc
def run_once():
    done=0
    for dr in ['forward','backcast']:
        pending=[]
        for m in sorted((HERE/'runs'/dr).glob('*/full/metrics.json')):
            folder=m.parent
            if (folder/'attribution.json').exists(): done+=1
            else: pending.append(folder)
        if not pending:continue
        x,_,b,e=inputs(dr)
        bg=x[0][b]; ex=x[2][e]
        with np.load(PAIR/dr/'design.npz') as z: ids=z['quadrature_check_rows']
        for folder in pending:
            t=time.monotonic()
            model=rc.CompactCnnLstm(10).to('cuda')
            model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
            orig=np.load(folder/'predicted.npy').astype(float)
            np.testing.assert_allclose(rc.predictions(model,x[2],True).cpu().numpy(),orig,atol=.002,rtol=1e-5)
            base=rc.predictions(model,bg,True).mean().item()
            phi=rc.attribution(model,ex,bg,8)
            check=rc.attribution(model,ex[ids],bg,16)
            assert np.isfinite(phi).all() and np.isfinite(check).all()
            residual=orig[e]-base-phi.sum(axis=(1,2),dtype=float)
            imp=np.abs(phi.astype(float).sum(1)).mean(0)
            ratio=imp[1]/imp[6]
            np.savez_compressed(folder/'shap.npz',phi=phi,phi_check=check,residual=residual)
            rc.write_json(folder/'attribution.json',dict(n=len(e),background=len(b),base=base,
                          R=ratio,abs_sum_resid_mae=float(np.abs(residual).mean()),
                          integr_8_16_mae=float(np.abs(check-phi[ids]).mean()),seconds=time.monotonic()-t))
            done+=1
            print(dr,folder.parent.name,round(ratio,4),'time',round(time.monotonic()-t,1),'complete',done,flush=True)
    return done
if __name__=='__main__':
    configure()
    deadline=time.monotonic()+5400
    while run_once()<18 and '--follow' in sys.argv:
        if time.monotonic()>deadline:break
        time.sleep(18)

