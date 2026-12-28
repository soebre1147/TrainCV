"""ONNX ensemble, automatic ROI and spatially aligned Grad-CAM."""
from PIL import Image,ImageDraw,ImageOps
from pipeline import ASSETS,NAMES,read,orient,session,forward,detect
from text_reader import Reader
from fusion import extract,update
import numpy as np

MODES={
    'ocr':'Кабина + OCR • ансамбль',
    'amb':'Ансамбль • пять проходов',
    'weighted':'Ансамбль • веса по валидации',
    'equal':'Ансамбль • равные веса',
    'efficientnet_b0':'EfficientNet-B0',
    'mobilenet_v3_large':'MobileNetV3-Large',
    'resnet18':'ResNet18',
}
def tight_crop(box,w,h):
    if not box:return None
    l,t,r,b=box
    width=min(w,round(max((r-l)*1.18,(b-t)*1.25,180)))
    height=min(h,round(max((b-t)*1.28,width/1.9,144)))
    x=max(0,min(w-width,round((l+r-width)/2)))
    y=max(0,min(h-height,round((t+b-height)/2)))
    return (x,y,x+width,y+height)

def softmax(z):
    p=np.exp(z-z.max())
    return p/p.sum()

def side_text(sizes):
    return ' + '.join(f'{s}×{s}' for s in sizes)

class Analysis:
    def __init__(self,views,cfg,loc,auto):
        self.logits=np.mean([v[0].astype(float) for v in views],axis=0)
        self.maps=[v[1] for v in views]
        self.rules=cfg['rules']
        self.sizes=cfg['sizes']
        self.auto=auto
        self.box=loc['box']
        self.crop=loc['crop'] if auto else None
        self.det_score=loc['score']
        self.hit=self.cab=self.reading=None
        self.amb=None

    def extend(self,extra,rect,photo,reading,rule):
        self.reading=reading
        self.cab=reading['cab']
        hit=extract(reading)
        if hit and hit['score']>=rule['min_score']:self.hit=hit
        self.size=photo.size
        self.rect=rect
        self.extra=[v[1] for v in extra]
        w=np.asarray(self.rules['weighted'])
        self.amb=(w@self.logits+w@np.mean([v[0].astype(float) for v in extra[:2]],axis=0)+w@extra[2][0].astype(float))/3
        self.ocr=update(self.amb,self.hit,rule)

    def map_crop(self,mode):
        return None if mode in ('ocr','amb') else self.crop

    def caption(self,mode):
        if not self.auto:return 'Автокадр и OCR отключены'
        if mode not in ('ocr','amb'):return self.status()
        if mode=='amb':return 'Пять проходов без OCR'
        if self.hit:
            action='изменён ответ' if self.amb.argmax()!=self.ocr.argmax() else 'учтено'
            raw=self.hit['raw'][:20]
            return f"OCR   {raw}  →  {self.hit['series']}   ·   {action}"
        return 'Серия не прочитана уверенно • ответ по изображению'

    def scores(self,mode):
        if mode in ('ocr','amb'):
            if self.amb is not None:return self.ocr if mode=='ocr' else self.amb
            mode='weighted'
        return np.asarray(self.rules[mode])@self.logits

    def rank(self,mode):
        return np.argsort(-self.scores(mode))

    def status(self):
        if not self.auto:return 'Автокадр отключён'
        if not self.box:return 'Поезд не найден уверенно. Прогноз по всему фото'
        if self.crop:
            x,y,r,b=self.crop
            return f'Фрагмент {r-x}×{b-y} • детектор {self.det_score:.0%}'
        return f'Полный кадр • детектор {self.det_score:.0%}'

    def heat(self,mode,target):
        if mode in ('ocr','amb'):
            if self.amb is not None:return self.combined_map(target)
            mode='weighted'
        # Gradients are signed until all model and scale contributions are added.
        # Convert cell mass to density before mapping different grids to one area.
        side=max(self.sizes)//32
        raw=np.zeros((side,side),np.float64)
        for maps in self.maps:
            h=np.einsum('i,ihw->hw',self.rules[mode],maps[:,target])
            if h.shape[0]!=side:
                area=h.size
                h=np.asarray(Image.fromarray(h.astype('f')).resize((side,side),Image.Resampling.BILINEAR))*area/side**2
            raw+=h/len(self.maps)
        positive=np.maximum(raw,0)
        return (positive/max(1e-10,positive.max())).astype(np.float32)

    def combined_map(self,target):
        # OCR is an independent additive term. Explain only the CNN scores.
        side=192
        w,h=self.size
        span=max(w,h)
        ox,oy=(span-w)//2,(span-h)//2
        total=np.zeros((side,side),'f')
        for k,maps in enumerate(self.maps+self.extra):
            scores=np.einsum('i,ihw->hw',self.rules['weighted'],maps[:,target])
            if k in [2,3]:scores=scores[:,::-1]
            box=self.rect if k==4 else self.crop
            x,y,r,b=box or (0,0,w,h)
            a,c,d,e=scaled_box((x+ox,y+oy,r+ox,b+oy),(span,span),(side,side))
            density=scores.size*(span/(side*max(r-x,b-y)))**2
            total[c:e,a:d]+=project(scores,(r-x,b-y),(d-a,e-c))*density/(3 if k==4 else 6)
        return np.maximum(total,0)/max(1e-10,float(total.max()))

class Predictor:
    def __init__(self,assets=ASSETS):
        self.cfg=read(assets/'ensemble.json')
        if self.cfg['components']!=NAMES or set(self.cfg['rules'])!=set(MODES)-{'amb','ocr'}:
            raise ValueError('Конфигурация ансамбля не соответствует приложению')
        self.classes=self.cfg['class_order']
        self.detector=session(assets/'detector.onnx')
        self.session=session(assets/'heat.onnx')
        self.reader=Reader(assets)
        self.rule=read(assets/'rule.json')
        self.photo=None
        self.cache={}

    def predict(self,photo,auto=True):
        if self.photo is not photo:
            self.photo=photo
            self.loc=None
            self.cache={}
            self.prepared=None
        if auto and self.prepared is not None:return self.prepared
        if auto and self.loc is None:
            self.loc=detect(self.detector,photo)
        loc=self.loc if auto else dict(box=None,crop=None,score=None)
        key=tuple(loc['crop'] or ())
        if key not in self.cache:
            roi=photo.crop(key) if key else photo
            self.cache[key]=[forward(self.session,roi,size) for size in self.cfg['sizes']]
        result=Analysis(self.cache[key],self.cfg,loc,auto)
        if auto:
            roi=photo.crop(key) if key else photo
            flip=ImageOps.mirror(roi)
            rect=tight_crop(loc['box'],*photo.size)
            tight=photo.crop(rect) if rect else photo
            extra=[forward(self.session,flip,size) for size in self.cfg['sizes']]
            extra.append(forward(self.session,tight,320))
            result.extend(extra,rect,photo,self.reader(photo,loc),self.rule)
            self.prepared=result
        return result

def scaled_box(box,src,dst):
    sx,sy=dst[0]/src[0],dst[1]/src[1]
    l,t,r,b=[round(v*f) for v,f in zip(box,[sx,sy,sx,sy])]
    l=max(0,min(dst[0]-1,l));t=max(0,min(dst[1]-1,t))
    return l,t,max(l+1,min(dst[0],r)),max(t+1,min(dst[1],b))

def project(grid,source_size,output_size):
    w,h=source_size
    side=max(w,h)
    x,y=(side-w)//2,(side-h)//2
    box=tuple(k*grid.shape[0]/side for k in (x,y,x+w,y+h))
    return np.array(Image.fromarray(grid.astype('f')).resize(output_size,Image.Resampling.BILINEAR,box=box))

PALETTE=np.array([[19,53,113],[24,131,172],[43,206,191],[252,220,72],[255,112,26],[223,33,27]],float)
LUT=np.stack([np.interp(np.arange(256),np.linspace(0,255,len(PALETTE)),c) for c in PALETTE.T],1).astype('uint8')

def outline(pic,box,source_size):
    if not box:return pic
    result=pic.copy()
    l,t,r,b=scaled_box(box,source_size,result.size)
    rect=(l,t,r-1,b-1)
    draw=ImageDraw.Draw(result)
    draw.rectangle(rect,outline='#103544',width=4)
    draw.rectangle(rect,outline='#6AF3D7',width=2)
    return result

def cab_overlay(pic,result,source_size,zoom=False):
    if not result.cab:return pic
    img=pic.copy()
    draw=ImageDraw.Draw(img)
    if not zoom:
        rect=scaled_box(result.cab['roi'],source_size,img.size)
        draw.rectangle(rect,outline='#142B3C',width=4)
        draw.rectangle(rect,outline='#FFCD62',width=2)
    if result.hit:
        x,y,X,Y=result.cab['roi'] if zoom else (0,0,*source_size)
        pts=[(round((u-x)*img.width/(X-x)),round((v-y)*img.height/(Y-y))) for u,v in result.hit['box']]
        draw.line(pts+[pts[0]],fill='#112A3A',width=4)
        draw.line(pts+[pts[0]],fill='#77FFAD',width=2)
    return img

def overlay(rgb,grid,strength=.62,size=None,crop=None):
    img=rgb.copy() if size is None or size==rgb.size else rgb.resize(size,Image.Resampling.LANCZOS)
    if strength<=0 or not grid.any():return img
    x,y,X,Y=crop or (0,0,rgb.width,rgb.height)
    l,t,r,b=scaled_box((x,y,X,Y),rgb.size,img.size)
    z=np.clip(project(grid,(X-x,Y-y),(r-l,b-t)),0,1)
    colors=Image.fromarray(LUT[np.rint(255*z).astype('uint8')])
    alpha=Image.fromarray(np.rint(255*strength*(.12+.88*np.sqrt(z))).astype('uint8'))
    img.paste(colors,(l,t),alpha)
    return img
