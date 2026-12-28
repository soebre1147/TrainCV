"""Localize cab first, then detect lines and read their original pixels via CTC."""
import cv2
import numpy as np
from pipeline import ASSETS,session,read,Image
from annotate import region
cv2.setNumThreads(1)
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

def lines(det,bgr,side=608):
    h,w=bgr.shape[:2]
    W,H=[max(32,round(s*side/max(h,w)/32)*32) for s in (w,h)]
    pic=cv2.resize(bgr,(W,H),interpolation=cv2.INTER_CUBIC)
    x=(pic.astype('f')/255.-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    prob=run(det,x.transpose(2,0,1)[None])[0,0]
    contours=cv2.findContours((prob>.215).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    proposals=[]
    for cnt in contours:
        (cx,cy),(a,b),alpha=cv2.minAreaRect(cnt)
        if b>a:a,b,alpha=b,a,alpha-90
        # Equivalent OpenCV rectangles may differ by 180 degrees.
        alpha=(alpha+90)%180-90
        if b<3 or a<11 or a<b*1.08 or b>H*.27 or abs(alpha)>44:continue
        l,t,ww,hh=cv2.boundingRect(cnt)
        mask=np.zeros((hh,ww),'uint8')
        cv2.drawContours(mask,[cnt],-1,1,-1,offset=(-l,-t))
        score=cv2.mean(prob[t:t+hh,l:l+ww],mask)[0]
        if score<.32:continue
        rect=((cx,cy),(a,b),alpha)
        proposals.append((score,rect))
    for score,((cx,cy),(a,b),alpha) in sorted(proposals,reverse=True)[:12]:
        # Enlarge the shrunk DB text region before sampling the original frame.
        margin=.78*a*b/(a+b)
        pw,ph=a+2*margin,b+2*margin
        ang=np.deg2rad(alpha)
        rx=np.array([np.cos(ang),np.sin(ang)])*pw/2
        ry=np.array([-np.sin(ang),np.cos(ang)])*ph/2
        q=np.float32([np.array([cx,cy])+i*rx+j*ry for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        q*=[w/W,h/H]
        width=int(np.clip(round(48*pw/ph),32,480))
        dest=np.float32([[0,0],[width-1,0],[width-1,47],[0,47]])
        img=cv2.warpPerspective(bgr,cv2.getPerspectiveTransform(q,dest),(width,48),
            flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        yield q,img,score

class Reader:
    def __init__(self,assets=ASSETS):
        self.cab=session(assets/'cab.onnx')
        self.det=session(assets/'ch_PP-OCRv4_det_mobile.onnx')
        self.recs=[]
        for v in [5,3]:
            net=session(assets/f'cyrillic_PP-OCRv{v}_rec_mobile.onnx')
            chars=['']+net.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
            assert len(chars)==net.get_outputs()[0].shape[-1]
            self.recs.append((net,chars))
    def __call__(self,photo,loc):
        cab=localize(self.cab,photo,loc)
        roi=cab['roi']
        bgr=np.asarray(photo.crop(roi))[:,:,::-1].copy()
        regions=list(lines(self.det,bgr))
        out=[]
        if regions:
            width=max(160,max(im.shape[1] for _,im,_ in regions))
            batch=np.zeros((len(regions),3,48,width),'f')
            for j,(box,im,score) in enumerate(regions):
                batch[j,:,:,:im.shape[1]]=im.transpose(2,0,1).astype('f')/127.5-1
                out.append(dict(box=np.rint(box+roi[:2]).astype(int).tolist(),det=round(score,3),readings=[]))
            for net,chars in self.recs:
                ctc=run(net,batch)
                for entry,z in zip(out,ctc):
                    ids=z.argmax(1)
                    use=(ids!=0)&(np.r_[True,ids[1:]!=ids[:-1]])
                    txt=''.join(chars[j] for j in ids[use])
                    conf=float(z.max(1)[use].mean()) if use.any() else 0
                    entry['readings'].append([txt,round(conf,4)])
        return dict(cab=cab,items=out)

