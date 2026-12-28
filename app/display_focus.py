"""Visual diagnostics on the original image, including responses off the object."""
from focus_engine import *
def heatmap(im,raw,level=.69):
    # Same relative scale for every photo, independent of the classifier's probability.
    a=raw.clip(min=0)
    if a.max()<1e-10:return im.copy()
    t=cv2.resize(a/a.max(),im.size,interpolation=cv2.INTER_LINEAR)
    colors=cv2.applyColorMap(np.uint8(t*255),cv2.COLORMAP_TURBO)[:,:,::-1]
    alpha=(level*t.clip(0,1)**.68)[:,:,None]
    return Image.fromarray(np.uint8(np.clip(np.asarray(im)*(1-alpha)+colors*alpha,0,255)))
def area_scores(meta,mask,h):
    if not meta['valid'] or h.max()<1e-10:return None
    t=h.clip(min=0)
    s=t.shape[0]
    m=cv2.resize(mask*255,(s,s),interpolation=cv2.INTER_AREA).astype(float)/255.
    w,ht=meta['w'],meta['h']
    x,y,r,b=meta['center']
    cab=np.zeros_like(m)
    cab[round(y*s/ht):round(b*s/ht),round(x*s/w):round(r*s/w)]=1
    return (t*m).sum()/t.sum(),(t*m*cab).sum()/t.sum()
def outlined(im,meta,mask):
    a=np.asarray(im).copy()
    h,w=a.shape[:2]
    m=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    if meta['valid']:
        a[m==0]=(a[m==0]*.39).astype('uint8')
        cv2.drawContours(a,cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(82,245,194),2)
    x,y,r,b=meta['center']
    cv2.rectangle(a,(round(x*w/meta['w']),round(y*h/meta['h'])),(round(r*w/meta['w']),round(b*h/meta['h'])),(255,199,62),2)
    return Image.fromarray(a)

