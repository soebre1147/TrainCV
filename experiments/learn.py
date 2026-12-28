"""Calibration and classifier heads, using only train and validation."""
from pathlib import Path
import numpy as np,torch,os,json,time
from torch import nn
from torch.nn import functional as f
from scipy.optimize import minimize_scalar
root=Path(__file__).resolve().parents[1]
src=Path(os.getenv('TRAINCV_SPLIT',root.parent/'outputs/TrainCV_7000/clean.json'))
data=json.loads(src.read_bytes())
torch.manual_seed(137)
torch.set_num_threads(3)
def split(s):
    x=torch.from_numpy(np.load(root/'cache'/(s+'_dino.npy')))
    y=torch.tensor([data['classes'].index(r['series']) for r in data['parts'][s]])
    assert len(x)==len(y)
    return x,y
def calibrate(z,y):
    return float(minimize_scalar(lambda t: float(f.cross_entropy(z*t,y)),method='bounded',bounds=(.05,5)).x)
def main():
    x,y=split('train');v,g=split('val')
    # rail buses / dual mode / EMUs / passenger electric / freight electric / diesel
    groups=torch.tensor([0]*3+[1]+[2]*9+[3]*4+[4]*4+[5]*3)
    mu=x.mean(0);sd=x.std(0).clamp(min=1e-4)
    x=(x-mu)/sd;v=(v-mu)/sd
    linear=nn.Linear(384,24)
    proj=nn.Linear(384,192);fine=nn.Linear(192,24);coarse=nn.Linear(192,6)
    mods=nn.ModuleList([linear,proj,fine,coarse])
    opt=torch.optim.AdamW(mods.parameters(),lr=.002,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    bal=(len(y)/24/y.bincount().float()).sqrt()
    def loss(z,t):return f.cross_entropy(z,t,label_smoothing=.02,weight=bal)
    hist=[];best=[None,None]
    for e in range(30):
        for ix in torch.randperm(len(x)).split(128):
            a=f.dropout(x[ix],.25)
            h=f.dropout(f.silu(proj(a)),.2)
            L=loss(linear(a),y[ix])+loss(fine(h),y[ix])+.35*f.cross_entropy(coarse(h),groups[y[ix]])
            opt.zero_grad(set_to_none=True);L.backward();opt.step()
        sched.step()
        with torch.no_grad():
            h=f.silu(proj(v))
            scores=[linear(v),fine(h)+.3*coarse(h)[:,groups]]
            row=[]
            for j,z in enumerate(scores):
                q=(int((z.argmax(1)==g).sum()),-float(f.cross_entropy(z,g)))
                if not best[j] or q>best[j][0]:
                    best[j]=q,e+1,[{k:v.clone() for k,v in m.state_dict().items()} for m in mods]
                row.append([q[0],-q[1]])
            hist.append(row)
    for j,m in enumerate(mods):m.load_state_dict(best[int(j>0)][2][j])
    with torch.no_grad():
        h=f.silu(proj(v))
        beta=np.array([calibrate(linear(v),g),calibrate(fine(h),g),calibrate(coarse(h),groups[g])],dtype=np.float32)
    obj=dict(mean=mu.numpy(),std=sd.numpy(),groups=groups.numpy(),t=beta)
    for k,m in zip(['','h','l','f'],mods):
        obj['W'+k]=m.weight.detach().numpy();obj['b'+k]=m.bias.detach().numpy()
    np.savez(root/'app/assets/dino_heads.npz',**obj)
    summary=dict(best=[b[1] for b in best],temperature=(1/beta).tolist(),coarse_correct=int((coarse(h).argmax(1)==groups[g]).sum()))
    print(summary)
    (root/'results/training.json').write_text(json.dumps(dict(**summary,history=hist),indent=2))
if __name__=='__main__':main()
