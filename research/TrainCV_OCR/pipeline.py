"""Shared preprocessing for the evaluation scripts and offline desktop app."""
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets'
NAMES=['efficientnet_b0','mobilenet_v3_large','resnet18']
def read(p):return json.loads(Path(p).read_bytes())
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def session(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=5
    opts.inter_op_num_threads=1
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    opts.enable_mem_pattern=False
    return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])

def orient(im):
    photo=ImageOps.exif_transpose(im).convert('RGB')
    if max(photo.size)>6400:
        photo.thumbnail((6400,6400),Image.Resampling.LANCZOS)
    return photo

def padded(box,w,h):
    x,y,X,Y=box
    width=min(w,max(360,(X-x)*1.35,(Y-y)*1.45))
    height=round(min(h,max(300,(Y-y)*1.50,width/1.76)))
    width=round(width)
    l=max(0,min(w-width,round((x+X-width)/2)))
    t=max(0,min(h-height,round((y+Y-height)/2)))
    return [l,t,l+width,t+height]

def select_crop(box,w,h):
    x,y,X,Y=box
    width,height=(X-x)/w,(Y-y)/h
    if width<.39 or height<.23 or width*height<.115:
        l,t,r,b=padded(box,w,h)
        if (r-l)*(b-t)<w*h*.81:
            return [l,t,r,b]
    return None

def detect(det,photo):
    w,h=photo.size
    empty=dict(box=None,crop=None,score=None)
    if min(w,h)<8 or max(w,h)>min(w,h)*30:return empty
    small=ImageOps.contain(photo,(860,860),Image.Resampling.BILINEAR)
    x=np.ascontiguousarray(np.array(small,dtype=np.float32).transpose(2,0,1)[None]/255)
    boxes,labels,scores=det.run(['boxes','labels','scores'],{'photo':x})
    for i in np.argsort(-scores):
        if scores[i]<=.55:break
        if labels[i]!=7:continue
        ratios=[w/small.width,h/small.height]*2
        box=[max(0,min(cap,round(float(a)*b))) for a,b,cap in zip(boxes[i],ratios,[w,h]*2)]
        if box[2]>box[0] and box[3]>box[1]:
            return dict(box=box,crop=select_crop(box,w,h),score=float(scores[i]))
    return empty

def tensor(photo,size):
    side=max(photo.size)
    sq=Image.new('RGB',(side,side),(124,116,104))
    sq.paste(photo,((side-photo.width)//2,(side-photo.height)//2))
    arr=np.array(sq.resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
    arr-=np.array([.485,.456,.406],dtype=np.float32)
    arr/=np.array([.229,.224,.225],dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2,0,1)[None])

def forward(net,photo,size):
    scores,heat=net.run(['logits','signed_gradcam'],{'photo':tensor(photo,size)})
    if scores.shape!=(1,3,24) or heat.shape!=(1,3,24,size//32,size//32):
        raise ValueError(f'Некорректные размеры выхода {scores.shape} и {heat.shape}')
    if not np.isfinite(scores).all() or not np.isfinite(heat).all():
        raise ValueError('Некорректные значения модели')
    return scores[0],heat[0]
