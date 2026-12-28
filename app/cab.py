"""Geometry-only cab detector, shared with the previous app."""
import numpy as np
from PIL import Image
def region(box,w,h):
    if not box:return [0,0,w,h]
    x,y,r,b=box
    u,v=(r-x)*.075,(b-y)*.13
    return [max(0,round(x-u)),max(0,round(y-v)),min(w,round(r+u)),min(h,round(b+v))]
def run(net,x):
    return net.run(None,{net.get_inputs()[0].name:np.ascontiguousarray(x,dtype='f')})[0]

def crop_box(cx,cy,w,h,W,H):
    w=min(W,max(1,round(w)))
    h=min(H,max(1,round(h)))
    x=max(0,min(W-w,round(cx-w/2)))
    y=max(0,min(H-h,round(cy-h/2)))
    return [x,y,x+w,y+h]
def localize(net,im,loc):
    l,t,r,b=region(loc['box'],*im.size)
    chip=im.crop((l,t,r,b)).resize((288,160),Image.Resampling.BILINEAR)
    a=np.asarray(chip,dtype='f')/255.
    a=(a-[.485,.456,.406])/[.229,.224,.225]
    z,h=run(net,a.transpose(2,0,1)[None])[0]
    j,i=np.unravel_index(z.argmax(),z.shape)
    Y,X=np.mgrid[:z.shape[0],:z.shape[1]]
    weight=np.exp(8*(z-z.max()))*((abs(X-i)<=1)&(abs(Y-j)<=1))
    weight/=weight.sum()
    cx=float(l+(weight*X).sum()*(r-l)/z.shape[1])
    cy=float(t+(weight*Y).sum()*(b-t)/z.shape[0])
    height=float(np.clip((weight*h).sum(),.32,.94)*(b-t))
    # Bound overestimates on panoramic shots. Leave context on both sides.
    height=min(height,(r-l)*1.5)
    score=float(1/(1+np.exp(-z.max())))
    face=crop_box(cx,cy,.95*height,height,*im.size)
    roi=crop_box(cx,cy+height*.09,1.30*height,1.12*height,*im.size)
    return dict(face=face,roi=roi,score=round(score,4))

