"""Visual representation. Runs under PyTorch in the original training env."""
from pathlib import Path
import numpy as np
import sys, time, json, os, hashlib
import torch
from torch import nn
from torch.nn import functional as f
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
SRC=ROOT.parent/'TrainCV_7000'
CACHE=ROOT.parents[1]/'work/focus'
sys.path.insert(0,str(SRC))
from networks import Network,input_tensor
def load(file):return json.loads(file.read_bytes())
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)
def getnet():
    net=Network('efficientnet_b0',pretrained=True)
    return nn.Sequential(*list(net.prefix),*list(net.last)).eval().requires_grad_(False)
def maps(net,x):
    activations=[]
    for i,layer in enumerate(net):
        x=layer(x)
        if i in (5,6,7,8):activations.append(x)
    return activations
def blend(batch,donors=None,seed=0):
    # train-only augmentations. All validation/test backgrounds use neutral padding.
    v=torch.from_numpy(np.ascontiguousarray(batch)).float()
    alpha=v[:,:,:,3:]/255.
    pad=torch.tensor([124.,116.,104.])
    rgb=v[:,:,:,:3]
    if donors is not None:
        rng=np.random.default_rng(seed)
        typ=rng.choice(3,len(v),p=[.40,.30,.30])
        bg=pad.expand_as(rgb).clone()
        for k in (1,2):
            ix=np.flatnonzero(typ==k)
            if not len(ix):continue
            if k==1:
                source=rgb[ix].permute(0,3,1,2)
                small=f.avg_pool2d(source,16,16)
            else:
                ids=rng.integers(len(donors),size=len(ix))
                small=torch.from_numpy(donors[ids]).permute(0,3,1,2).float()
            bg[ix]=f.interpolate(small,(224,224),mode='bilinear',align_corners=False).permute(0,2,3,1)
        pad=bg
    return (rgb*alpha+pad*(1-alpha)).round().clamp_(0,255).byte().numpy()
def stream(part,net):
    rows=load(SRC/'clean.json')['parts'][part]
    maskfile=CACHE/(part+'_masks.jsonl')
    dst=CACHE/(part+'_eff.npy')
    if dst.exists():return
    start=time.monotonic()
    while not maskfile.exists():time.sleep(2)
    src=np.load(CACHE/(part+'_views.npy'),mmap_mode='r')
    bg=np.load(CACHE/'train_bg.npy',mmap_mode='r') if part=='train' else None
    size=112+192+320+1280
    temp=CACHE/(part+'_eff_tmp.npy')
    state=CACHE/(part+'_index.json')
    if temp.exists() and state.exists():
        target=np.load(temp,mmap_mode='r+')
        k=load(state)['completed']
    else:
        target=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(len(rows),2,size))
        k=0
    with torch.inference_mode():
        while k<len(rows):
            j=min(len(rows),k+16)
            if j>k:
                while True:
                    lines=maskfile.read_bytes().splitlines()
                    if len(lines)>=j and lines[j-1].endswith(b'}'):break
                    time.sleep(2)
                assert [json.loads(v)['sha'] for v in lines[k:j]]==[r['sha256'] for r in rows[k:j]]
            batch=src[k:j].reshape(-1,224,224,4).copy()
            pics=blend(batch,bg[:j] if bg is not None else None,seed=k+524)
            acts=maps(net,input_tensor(pics))
            feats=torch.cat([v.mean((2,3)) for v in acts],1).numpy()
            target[k:j]=feats.reshape(j-k,2,-1)
            k=j
            if k%320==0 or k==len(rows) or k==16:
                print(part,k,round(time.monotonic()-start,1),flush=True)
                target.flush()
                save(state,dict(completed=k))
    del target
    temp.replace(dst)
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(42)
    net=getnet()
    for part in sys.argv[1:] or ['val','train']:stream(part,net)

