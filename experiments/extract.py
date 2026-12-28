from measure import *
from transformer import encode
from segment import network
from focus_engine import neutral
def extract(part):
    net=network(ASSETS/'dino.onnx',4)
    dst=cache/(part+'_dino.npy')
    if dst.exists():return
    rows=source(part);n=len(rows)
    t=time.monotonic()
    if part in ('train','val','test'):
        views=np.load(W/'focus'/(part+'_views.npy'),mmap_mode='r')
        assert [x['sha'] for x in lines(W/'focus'/(part+'_masks.jsonl'))]==[x[1] for x in rows]
    else:engine=Engine()
    buf=[]
    for i in range(0,n,12):
        if part in ('train','val','test'):
            x=neutral(views[i:i+12,1])
        else:x=np.stack([engine.predict(open_rgb(p))['pics'][1] for pid,sh,y,p in rows[i:i+12]])
        buf.append(encode(net,x))
        if i%240==0:print(part,i,round(time.monotonic()-t,1),flush=True)
    data=np.concatenate(buf)
    assert data.shape==(n,384) and np.isfinite(data).all()
    np.save(dst,data)
    print(part,n,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:extract(s)
