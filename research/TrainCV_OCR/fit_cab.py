"""Learn a cab center heat map and vertical extent from manually marked train boxes."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
from torchvision.models import resnet18
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
WORK=ROOT.parents[1]/'work'
sys.path.insert(0,str(WORK/'traincv_export_lib'))
def read(f):return json.loads(f.read_bytes())
def dataset():
    data=read(ROOT.parent/'TrainCV_7000/clean.json')
    marks=(RES/'centers.txt').read_text().split()
    assert len(marks)==288
    groups=[{r['group'] for r in data['parts'][k]} for k in ['train','val','test']]
    assert not (groups[0]&(groups[1]|groups[2]) or groups[1]&groups[2])
    images=[];labels=[]
    for split,start in [('train',0),('val',240)]:
        photos={r['photo_id']:r for r in data['parts'][split]}
        for i,item in enumerate(read(RES/(split+'_cab.json'))):
            tag=marks[start+i]
            if tag=='-':continue
            r=photos[item['photo_id']]
            path=ROOT.parent/'TrainCV_7000/data'/r['path']
            assert item['sha']==r['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as a:
                im=ImageOps.exif_transpose(a).convert('RGB').crop(item['rect']).resize((288,160),Image.Resampling.BILINEAR)
            images.append(np.asarray(im))
            labels.append([int(tag[j:j+2])/100 for j in [0,2,4]])
        if split=='train':n=len(labels)
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
    return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None],torch.tensor(labels),n

torch.set_num_threads(5)
torch.manual_seed(426)
net=resnet18(weights=None)
net.load_state_dict(torch.load(WORK/'torch_cache/hub/checkpoints/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
encoder=nn.Sequential(*list(net.children())[:-3]).eval().requires_grad_(False)
head=nn.Sequential(nn.BatchNorm2d(256),nn.Conv2d(256,64,1),nn.BatchNorm2d(64),nn.ReLU(),
    nn.Dropout2d(.15),nn.Conv2d(64,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),nn.Conv2d(48,2,1))
x,y,n=dataset()
print('annotated train / validation',n,len(y)-n)
tx=x[:n]
ty=y[:n]
fx=torch.cat([tx,tx.flip(3),x[n:]])
fy=ty.clone()
fy[:,0]=1-fy[:,0]
train_y=torch.cat([ty,fy])
with torch.no_grad():features=torch.cat([encoder(t) for t in fx.split(16)])
H,W=features.shape[2:]
def coords(v):
    return torch.stack([v%W/W,(v//W)/H],dim=-1)
xy=coords(torch.arange(H*W)).view(H,W,2)
delta=(xy[None]-train_y[:,None,None,:2])*torch.tensor([W,H])
goal=torch.exp(-.5*((delta/torch.tensor([1.13,.97]))**2).sum(-1))
opt=torch.optim.AdamW(head.parameters(),lr=.004)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs:=22)
for epoch in range(epochs):
    head.train()
    for idx in torch.randperm(n*2).split(32):
        logits,heights=head(features[idx]).unbind(1)
        g=goal[idx]
        loss=((logits.sigmoid()-g).square()*(1+12*g)).mean()+.7*((heights-train_y[idx,2,None,None]).square()*g).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    schedule.step()
    if epoch%6==0:print(epoch,float(loss.detach()))
head.eval()
with torch.no_grad():
    z=head(features[2*n:])
    pred=coords(z[:,0].flatten(1).argmax(1))
    diff=(pred-y[n:,:2]).abs()
    stats={'train':n,'validation':len(diff),'absolute_xy_mean':diff.mean(0).tolist(),
        'within_15pct_both_axes':int((diff.max(1).values<=.15).sum())}
    print(stats)
    (RES/'cab_validation.json').write_text(json.dumps(stats,indent=2))
    torch.onnx.export(nn.Sequential(encoder,head).eval(),x[:1].contiguous(),ROOT/'assets/cab.onnx',
        input_names=['train'],output_names=['planes'],opset_version=17,dynamo=False)

