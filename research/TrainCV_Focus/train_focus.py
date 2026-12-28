"""Supervised training on both automatically cropped views, without text data."""
from features import *
torch.set_num_threads(4)
torch.manual_seed(2027)
def truth(data,part):
    return torch.tensor([data['classes'].index(r['series']) for r in data['parts'][part]])
def quality(y,v):
    order=v.argsort(dim=1,descending=True)
    mat=torch.bincount(y*24+order[:,0],minlength=576).reshape(24,24)
    f1=2*mat.diag().double()/(mat.sum(0)+mat.sum(1)).clamp_min(1)
    return dict(correct=int(mat.trace()),accuracy=float(mat.trace())/len(y),macro_f1=float(f1.mean()),
                top3=float((order[:,:3]==y[:,None]).any(dim=1).double().mean()),nll=float(f.cross_entropy(v,y)))
def temp(z,y):
    low,high=.02,15
    for _ in range(32):
        m=(low+high)*.5
        if ((z*m).softmax(1)*z).sum()>z[torch.arange(len(y)),y].sum():high=m
        else:low=m
    return (low+high)*.5
def fit(train,val,y,v,name):
    mean=train.mean(0)
    scale=train.std(0).clamp(min=.0003)
    x=(train-mean)/scale
    t=(val-mean)/scale
    head=nn.Linear(x.shape[1],24)
    opt=torch.optim.AdamW(head.parameters(),lr=.0017,weight_decay=.05)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    hist=[]
    best=None
    for i in range(24):
        head.train()
        for ids in torch.randperm(len(x)).split(128):
            scores=head(f.dropout(x[ids],p=.28))
            loss=f.cross_entropy(scores,y[ids],weight=(len(y)/24/y.bincount().float()).sqrt(),label_smoothing=.018)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        with torch.no_grad():
            z=head(t)
            q=quality(v,z)
            hist.append(q)
            key=(q['macro_f1'],q['correct'],-q['nll'])
            if best is None or key>best[0]:best=(key,i+1,z.clone(),head.weight.detach().clone(),head.bias.detach().clone())
    _,epoch,z,w,b=best
    beta=temp(z,v)
    W=w/scale*beta
    B=b*beta-W@mean
    assert torch.allclose(val@W.T+B,z*beta,atol=.0002)
    print(name,epoch,beta,quality(v,z*beta),flush=True)
    save(RES/(name+'_training.json'),dict(best_epoch=epoch,temperature=1/beta,history=hist))
    return W,B,z*beta
def train():
    data=load(SRC/'clean.json')
    x=torch.from_numpy(np.load(CACHE/'train_eff.npy'))
    val=torch.from_numpy(np.load(CACHE/'val_eff.npy'))
    y,v=truth(data,'train'),truth(data,'val')
    assert x.shape==(len(y),2,1904) and val.shape==(len(v),2,1904)
    results=[fit(x[:,j],val[:,j],y,v,tag) for j,tag in enumerate(['body','cab'])]
    W,B,Z=[torch.stack(q) for q in zip(*results)]
    np.savez(ROOT/'assets/heads.npz',weight=W.numpy(),bias=B.numpy())
    np.save(CACHE/'val_heads.npy',Z.numpy())
    print('both',quality(v,Z.mean(0)))
if __name__=='__main__':train()

