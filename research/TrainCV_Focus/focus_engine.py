"""Only RGB pixels enter the three local ONNX models. No OCR is loaded."""
from segment import ROOT,read,network,locate,letter,chip,orient
import numpy as np
from PIL import Image
import cv2
ASSETS=ROOT/'assets'
CLASSES=[g['label'] for g in read(ASSETS/'labels.json')['groups']]
def neutral(pair):
    a=pair[:,:,:,3:].astype('f')/255
    return np.rint(pair[:,:,:,:3]*a+(1-a)*np.array([124,116,104],'f')).astype('uint8')
def evaluate(net,pair):
    rgb=neutral(pair)
    x=rgb.astype('f')/255
    x-=np.float32([.485,.456,.406])
    x/=np.float32([.229,.224,.225])
    return net.run(None,{'photo':np.ascontiguousarray(x.transpose(0,3,1,2))})
def probability(z):
    p=np.exp(z-z.max())
    return p/p.sum()
def backmap(meta,planes,target,weight=.5,out=160):
    """Project the signed maps, undoing the padding. Do not mask the heat map."""
    W,H=meta['w'],meta['h']
    combined=np.zeros((out,out),'f')
    for k,(key,ratio) in enumerate([('train',weight),('face',1-weight)]):
        if not ratio:continue
        x,y,r,b=meta[key]
        w,h=r-x,b-y
        s=224/max(w,h)
        a,d=max(1,round(w*s)),max(1,round(h*s))
        l,t=(224-a)//2,(224-d)//2
        left=min(out-1,round(x*out/W));right=max(left+1,round(r*out/W))
        top=min(out-1,round(y*out/H));bottom=max(top+1,round(b*out/H))
        u=planes[k,target]
        crop=tuple(v*u.shape[0]/224 for v in (l,t,l+a,t+d))
        grid=Image.fromarray(u.astype('f')).resize((right-left,bottom-top),Image.Resampling.BILINEAR,box=crop)
        combined[top:bottom,left:right]+=ratio*np.asarray(grid)*u.size*W*H/(max(w,h)*out)**2
    return combined
def open_rgb(p):
    raw=np.fromfile(p,dtype='uint8')
    rgb=cv2.imdecode(raw,cv2.IMREAD_COLOR_RGB)
    if rgb is None or max(rgb.shape)>6400:
        with Image.open(p) as im:rgb=np.asarray(orient(im))
    return rgb
class Engine:
    def __init__(self):
        cfg=read(ASSETS/'chosen.json')
        self.weight=cfg['body_weight']
        self.seg=network(ASSETS/'landscape.onnx',4)
        self.cab=network(ASSETS/'cab.onnx',2)
        self.net=network(ASSETS/'experts.onnx',4)
    def predict(self,rgb):
        meta,mask=locate(self.seg,self.cab,rgb,*letter(rgb))
        pair=np.stack([chip(rgb,mask,meta[field]) for field in ('train','face')])
        z,maps=evaluate(self.net,pair)
        return dict(meta=meta,mask=mask,pics=neutral(pair),logits=z,planes=maps,
                    scores=self.weight*z[0]+(1-self.weight)*z[1])

