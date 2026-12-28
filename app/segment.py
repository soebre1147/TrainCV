"""Make ROI caches, foreground masks and a train-only donor texture bank."""
import sys,json,time,hashlib,io
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
from PIL import Image,ImageOps
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
SRC=ROOT.parent/'TrainCV_7000'
APP=ROOT.parent/'TrainCV_OCR'
CACHE=ROOT.parents[1]/'work/focus'
from cab import localize
def read(p):return json.loads(Path(p).read_bytes())
def write(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def orient(im):
    photo=ImageOps.exif_transpose(im).convert("RGB")
    if max(photo.size)>6400:photo.thumbnail((6400,6400),Image.Resampling.LANCZOS)
    return photo
cv2.setNumThreads(1)
def network(p,n=4):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=n
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider'])
def getdata():
    d=read(SRC/'clean.json')
    groups=[{v['group'] for v in d['parts'][k]} for k in ('train','val','test')]
    assert not (groups[0]&(groups[1]|groups[2]) or groups[1]&groups[2])
    return d
def letter(rgb):
    h,w=rgb.shape[:2]
    s=min(448/w,320/h)
    a,b=round(s*w),round(s*h)
    l,t=(448-a)//2,(320-b)//2
    buf=np.full((320,448,3),114,'uint8')
    buf[t:t+b,l:l+a]=cv2.resize(rgb,(a,b))
    return buf.transpose(2,0,1)[None].astype('f')/255,(l,t,a,b)
def decode(row):
    raw=(SRC/'data'/row['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    rgb=cv2.imdecode(np.frombuffer(raw,'uint8'),cv2.IMREAD_COLOR_RGB)
    if rgb is None or max(rgb.shape)>6400:
        with Image.open(io.BytesIO(raw)) as pic:rgb=np.asarray(orient(pic))
    return rgb,*letter(rgb)
def expand(rect,w,h,k):
    x,y,r,b=rect
    u,v=(r-x)*k,(b-y)*k
    return [int(max(0,x-u)),int(max(0,y-v)),int(min(w,r+u)),int(min(h,b+v))]
def locate(net,cab,rgb,arr,params):
    h,w=rgb.shape[:2]
    l,t,a,b=params
    z,proto=net.run(None,{'input':arr})
    z=z[0];idx=int(z[10].argmax());score=float(z[10,idx])
    X,Y,U,V=z[:4,idx].tolist()
    L,T,R,B=X-U/2,Y-V/2,X+U/2,Y+V/2
    box=[max(0,round((L-l)*w/a)),max(0,round((T-t)*h/b)),min(w,round((R-l)*w/a)),min(h,round((B-t)*h/b))]
    if score<.13 or box[2]-box[0]<10 or box[3]-box[1]<10:box=None
    mask=None
    if box:
        logits=np.einsum('i,ihw->hw',z[84:,idx],proto[0])
        small=(cv2.resize(logits,(448,320))[t:t+b,l:l+a]>0).astype('uint8')
        x,y,r,d=box
        small[:max(0,int(T-t)-1)]=0;small[:, :max(0,int(L-l)-1)]=0
        small[round(B-t)+1:]=0;small[:,round(R-l)+1:]=0
        if small.sum()>.18*(r-x)*(d-y)*a*b/(w*h):
            mask=cv2.resize(small,(w,h),interpolation=cv2.INTER_NEAREST)
    if mask is None:
        mask=np.zeros((h,w),'uint8')
    cf=localize(cab,Image.fromarray(rgb),{'box':box})
    train=expand(box,w,h,.075) if box else [0,0,w,h]
    face=expand(cf['face'],w,h,.09)
    return dict(w=w,h=h,box=box,score=round(score,5),train=train,face=face,center=cf['face'],loc=cf['score'],
                valid=bool(mask.any()),area=round(float(mask.mean()),5)),mask
def chip(rgb,mask,rect):
    x,y,r,b=rect;w,h=r-x,b-y
    side=max(w,h)
    s=224/side
    a,d=max(1,round(w*s)),max(1,round(h*s))
    l,t=(224-a)//2,(224-d)//2
    out=np.full((224,224,4),[124,116,104,0],dtype=np.uint8)
    dst=out[t:t+d,l:l+a]
    dst[:,:,:3]=cv2.resize(rgb[y:b,x:r],(a,d),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC)
    m=cv2.resize(mask[y:b,x:r].astype('f'),(a,d),interpolation=cv2.INTER_LINEAR)
    if m.mean()<.12:m[:]=1
    dst[:,:,3]=np.clip(255*cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),'uint8')),(9,9),1.6),0,255)
    return out
def donor(rgb,m):
    low=cv2.resize(m.astype('f'),(24,16),interpolation=cv2.INTER_AREA)
    pos=np.unravel_index(cv2.boxFilter(low,-1,(7,7))[3:-3,3:-3].argmin(),(10,18))
    y,x=pos
    h,w=m.shape
    return cv2.resize(rgb[round(y*h/16):round((y+7)*h/16),round(x*w/24):round((x+7)*w/24)],(64,64),interpolation=cv2.INTER_AREA)
def make(split,net,cab):
    rows=getdata()['parts'][split]
    target=CACHE/(split+'_masks.jsonl')
    done=target.read_text().splitlines() if target.exists() else []
    assert all(json.loads(value)['sha']==rows[i]['sha256'] for i,value in enumerate(done))
    def alloc(name,shape):
        file=CACHE/(split+'_'+name+'.npy')
        if done:return np.load(file,mmap_mode='r+')
        return np.lib.format.open_memmap(file,'w+',dtype='uint8',shape=(len(rows),*shape))
    views=alloc('views',(2,224,224,4))
    masks=alloc('obj',(160,160))
    if split=='train':bg=alloc('bg',(64,64,3))
    start=time.monotonic()
    with target.open('a') as f,ThreadPoolExecutor(2) as pool:
        for i0 in range(len(done),len(rows),24):
            for i,(rgb,tensor,p) in enumerate(pool.map(decode,rows[i0:i0+24]),i0):
                meta,m=locate(net,cab,rgb,tensor,p)
                for k,field in enumerate(['train','face']):views[i,k]=chip(rgb,m,meta[field])
                masks[i]=cv2.resize(m*255,(160,160),interpolation=cv2.INTER_AREA)
                if split=='train':bg[i]=donor(rgb,m)
                print(json.dumps(dict(**meta,id=rows[i]['photo_id'],sha=rows[i]['sha256'])),file=f,flush=True)
                if (i+1)%300==0 or i in [0,len(rows)-1]:
                    print(split,i+1,round(time.monotonic()-start,1),flush=True)
    views.flush();masks.flush()
    if split=='train':bg.flush()
    assert len(target.read_text().splitlines())==len(rows)
    (RES/target.name).write_bytes(target.read_bytes())
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    net=network(ROOT/'assets/landscape.onnx',4)
    cab=network(ROOT/'assets/cab.onnx',2)
    for split in (sys.argv[1:] or ['val','train','test']):make(split,net,cab)

