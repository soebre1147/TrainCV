"""Paired low-data single-cab comparison, 24/7/7 per class (seed 137)."""
import sys,time,json,os
from pathlib import Path
from weights import D,WEIGHTS,get
root=D.parent
work=Path(os.getenv('TRAINCV_WORK',root.parent/'work'))
sys.path.insert(0,str(work/'final/lib'))
import numpy as np, torch,timm
from torchvision import models
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from safetensors.torch import load_file
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
torch.manual_seed(137)
torch.hub.set_dir(str(work/'torch_cache'))
data=json.loads(Path(os.getenv('TRAINCV_SPLIT',root.parent/'outputs/TrainCV_7000/clean.json')).read_bytes())
def get_model(k):
    if k in WEIGHTS:
        args={'dynamic_img_size':True} if k=='dino' else {}
        net=timm.create_model(WEIGHTS[k][0],pretrained=False,**args)
        net.load_state_dict(load_file(get(k)))
        net.reset_classifier(0)
    else:
        net=getattr(models,k)(weights='DEFAULT')
        if k=='resnet18': net.fc=torch.nn.Identity()
        else:net.classifier=torch.nn.Identity()
    return net.requires_grad_(False).eval()
def sample():
    rng=np.random.default_rng(137)
    Y=[];pairs=[];idx={}
    for part,size in [('train',24),('val',7),('test',7)]:
        ys=np.array([data['classes'].index(r['series']) for r in data['parts'][part]])
        ids=np.concatenate([rng.choice(np.where(ys==j)[0],size,replace=False) for j in range(24)])
        idx[part]=[int(data['parts'][part][i]['photo_id']) for i in ids]
        obj=np.load(work/'focus'/(part+'_views.npy'),mmap_mode='r')
        pairs.append(obj[ids,1])
        Y.append(ys[ids])
    (root/'results/probe_split.json').write_text(json.dumps(idx))
    return np.concatenate(pairs),Y
def batch(x):
    v=torch.from_numpy(x).float()
    a=v[:,:,:,3:]/255.
    u=(v[:,:,:,:3]*a+(1-a)*torch.tensor([124.,116.,104.])).round()/255
    return ((u-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2)
@torch.no_grad()
def encode(k,X):
    net=get_model(k);t=time.monotonic()
    if k not in ('dino','vit'):net.to(memory_format=torch.channels_last)
    z=[]
    for i in range(0,len(X),12):
        z.append(net(batch(X[i:i+12])).numpy())
        if i%120==0:print(k,i,round(time.monotonic()-t,1),flush=True)
    return np.concatenate(z),round(time.monotonic()-t,1)
if __name__=='__main__':
    X,(y,v,t)=sample()
    for k in sys.argv[1:] or ['dino','resnet18','convnext','mobilenet_v3_large','efficientnet_b0','vit']:
        p=D/(k+'_probe.npz')
        if not p.exists():
            feats,sec=encode(k,X)
            np.savez(p,x=feats,seconds=sec)
        arr=np.load(p)
        x,a,b=np.split(arr['x'],[len(y),len(y)+len(v)])
        sc=StandardScaler().fit(x)
        model=LogisticRegression(C=.025,max_iter=400).fit(sc.transform(x),y)
        def score(z,q):
            pred=model.predict(sc.transform(z))
            return dict(n=len(q),correct=int(sum(q==pred)),macro_f1=f1_score(q,pred,average='macro'),pred=pred.tolist())
        result=dict(name=k,seconds=float(arr['seconds']),d=x.shape[1],val=score(a,v),test=score(b,t))
        (root/'results'/('probe_'+k+'.json')).write_text(json.dumps(result,indent=2))
        print(k,result['seconds'],result['val']['correct'],result['test']['correct'],flush=True)
