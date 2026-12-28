"""Reproduce the deployed five passes, excluding all OCR and text recognition."""
from segment import *
sys.path.insert(0,str(APP))
from runtime import tight_crop,scaled_box,project,softmax
from pipeline import forward
CFG=read(APP/'assets/ensemble.json')
ORIG=ROOT.parent/'TrainCV_7000_GradCAM/results'
VIEWS=ROOT.parents[1]/'work/errors85'
def readlog(f):return [json.loads(v) for v in f.read_text(encoding='utf-8').splitlines()]
def amb(split):
    rows=getdata()['parts'][split]
    vv=readlog(VIEWS/(split+'_views.jsonl'))
    orig=readlog(ORIG/(split+'.jsonl'))
    assert [r['photo_id'] for r in rows]==[x['id'] for x in vv] and [r['sha256'] for r in rows]==[o['sha'] for o in orig]
    z=np.array([np.mean([l['z'][k] for k in 'AMB'],axis=0) for l in vv])
    return rows,z,orig
def old_predict(net,photo,loc):
    roi=photo.crop(loc['crop']) if loc['crop'] else photo
    flip=ImageOps.mirror(roi)
    rect=tight_crop(loc['box'],*photo.size)
    tight=photo.crop(rect) if rect else photo
    weights=np.asarray(CFG['rules']['weighted'])
    all_maps=[];z=np.zeros(24)
    for pic,size,back,area,f in [(roi,384,0,loc['crop'],6),(roi,224,0,loc['crop'],6),
            (flip,384,1,loc['crop'],6),(flip,224,1,loc['crop'],6),(tight,320,0,rect,3)]:
        value,planes=forward(net,pic,size)
        z+=weights@value/f
        signed=np.einsum('i,ijhw->jhw',weights,planes)/f
        all_maps.append((signed[:,:,::-1] if back else signed,area))
    return z,all_maps
def dense(planes,size,idx,out=160):
    w,h=size
    total=np.zeros((out,out),'f')
    for maps,area in planes:
        u=maps[idx]
        x,y,r,b=area or (0,0,w,h)
        a,c,d,e=scaled_box((x,y,r,b),(w,h),(out,out))
        density=u.size*w*h/(out**2*max(r-x,b-y)**2)
        total[c:e,a:d]+=project(u,(r-x,b-y),(d-a,e-c))*density
    return total
def recover():
    rows,z,orig=amb('test')
    classes=CFG['class_order']
    assert hashlib.sha256((APP/'assets/heat.onnx').read_bytes()).hexdigest()==CFG['model_checksums']['heat']
    net=network(APP/'assets/heat.onnx',4)
    start=time.monotonic()
    path=CACHE/'original'
    path.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        f=path/(r['sha256']+'.npz')
        if f.exists():continue
        raw=(SRC/'data'/r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        with Image.open(io.BytesIO(raw)) as im:photo=orient(im)
        value,planes=old_predict(net,photo,orig[i]['loc'])
        assert np.allclose(z[i],value,atol=.0002),i
        with f.with_suffix('.tmp').open('wb') as io_file:
            np.savez(io_file,z=value,**{'m'+str(k):p[0].astype('f') for k,p in enumerate(planes)})
        f.with_suffix('.tmp').replace(f)
        if i%100==0 or i==len(rows)-1:print(i+1,round(time.monotonic()-start,1),flush=True)
def cached(r,loc):
    rect=tight_crop(loc['box'],r['width'],r['height'])
    with np.load(CACHE/'original'/(r['sha256']+'.npz')) as file:
        return [(file['m'+str(k)],loc['crop'] if k<4 else rect) for k in range(5)]
if __name__=='__main__':recover()

