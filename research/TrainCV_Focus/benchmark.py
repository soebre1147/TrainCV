from baseline import *
from focus_engine import evaluate,backmap,CLASSES,ASSETS
import csv
def metrics(z,y):
    idx=np.argsort(-z,axis=1)
    mat=np.bincount(y*24+idx[:,0],minlength=576).reshape(24,24)
    f=2*mat.diagonal()/np.maximum(mat.sum(0)+mat.sum(1),1)
    return dict(correct=int(mat.trace()),n=len(y),accuracy=float(mat.trace()/len(y)),macro_f1=float(f.mean()),
                top3=float(np.mean((idx[:,:3]==y[:,None]).any(1))))
def ci(y,rows,z,z0):
    _,g=np.unique([r['group'] for r in rows],return_inverse=True)
    n=int(g.max()+1)
    b=z0.argmax(1)==y;a=z.argmax(1)==y
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    delta=100*(weights@np.bincount(g,weights=a.astype(int)-b.astype(int)))/(weights@np.bincount(g))
    return dict(groups=n,fixed=int((a&~b).sum()),lost=int((~a&b).sum()),delta_pp=float(100*(a.mean()-b.mean())),
                ci95_pp=np.quantile(delta,[.025,.975]).tolist())
def mixture(z,w):return z[:,0]*w+z[:,1]*(1-w)
def meta(split):return readlog(RES/(split+'_masks.jsonl'))
def verify(split,rows):
    table=meta(split)
    assert [r['sha256'] for r in rows]==[m['sha'] for m in table]
    assert [r['photo_id'] for r in rows]==[m['id'] for m in table]
    return table
def validation():
    rows,z0,_=amb('val')
    verify('val',rows)
    y=np.array([CLASSES.index(r['series']) for r in rows])
    z=np.load(CACHE/'val_heads.npy').transpose(1,0,2)
    net=network(ASSETS/'experts.onnx')
    crops=np.load(CACHE/'val_views.npy',mmap_mode='r')
    onnx_z=np.stack([evaluate(net,pic)[0] for pic in crops])
    diffs=np.abs(onnx_z-z).max((1,2))
    print('full validation export',max(diffs),int((onnx_z.mean(1).argmax(1)!=z.mean(1).argmax(1)).sum()),flush=True)
    assert max(diffs)<.002 and np.array_equal(onnx_z.mean(1).argmax(1),z.mean(1).argmax(1))
    z=onnx_z
    grid=[dict(body_weight=j/10,**metrics(mixture(z,j/10),y)) for j in range(11)]
    winner=max(grid,key=lambda v:(v['correct'],v['macro_f1']))
    cfg=dict(body_weight=winner['body_weight'],ref_mix=.2,criterion='validation top-1 then macro F1',
             models={name:hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() for name in ['cab.onnx','experts.onnx','landscape.onnx']})
    path=ASSETS/'chosen.json'
    if (RES/'test.json').exists():assert cfg==read(path)
    write(path,cfg)
    z1=mixture(z,cfg['body_weight'])
    out=dict(visual_before=metrics(z0,y),train=metrics(z[:,0],y),cab=metrics(z[:,1],y),focus=metrics(z1,y),
             with_context=metrics(.8*z1+.2*z0,y),grid=grid,max_export_error=float(max(diffs)))
    write(RES/'val.json',out)
    print('validation',winner,flush=True)
def test():
    cfg=read(ASSETS/'chosen.json')
    for f,sha in cfg['models'].items():assert hashlib.sha256((ASSETS/f).read_bytes()).hexdigest()==sha
    rows,z0,original=amb('test')
    table=verify('test',rows)
    y=np.array([CLASSES.index(r['series']) for r in rows])
    assert metrics(z0,y)['correct']==662
    net=network(ASSETS/'experts.onnx',4)
    crops=np.load(CACHE/'test_views.npy',mmap_mode='r')
    start=time.monotonic()
    ans=[];activations=[]
    for i in range(len(rows)):
        z,m=evaluate(net,crops[i])
        ans.append(z);activations.append(m)
        if i%150==0:print('step',i+1,round(time.monotonic()-start,1),flush=True)
    z=np.stack(ans)
    z1=mixture(z,cfg['body_weight'])
    np.savez(CACHE/'predictions.npz',y=y,z0=z0,z1=z1,z=z,planes=np.stack(activations))
    out=dict(visual_before=metrics(z0,y),train=metrics(z[:,0],y),cab=metrics(z[:,1],y),focus=metrics(z1,y),
             with_context=metrics((1-cfg['ref_mix'])*z1+cfg['ref_mix']*z0,y),comparison=ci(y,rows,z1,z0),
             masks={k:sum(r['valid'] for r in meta(k)) for k in ['train','val','test']})
    write(RES/'test.json',out)
    print(out,flush=True)
    with (RES/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f,delimiter=';')
        wr.writerow(['ID','Поезд','Группа','Ранее без OCR','Силуэт','Кабина','Вместе без OCR','Изменение','Маска','Источник'])
        for i,r in enumerate(rows):
            wr.writerow([r['photo_id'],r['vehicle'],r['series'],CLASSES[z0[i].argmax()],CLASSES[z[i,0].argmax()],
                CLASSES[z[i,1].argmax()],CLASSES[z1[i].argmax()],int(z1[i].argmax()==y[i])-int(z0[i].argmax()==y[i]),
                int(table[i]['valid']),r['source_url']])
    with (RES/'classes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f,delimiter=';')
        wr.writerow(['Группа','Фото','Ошибки ранее','Ошибки теперь','Исправлено','Новых ошибок'])
        for j,c in enumerate(CLASSES):
            mask=y==j
            a=z0.argmax(1)!=y;b=z1.argmax(1)!=y
            wr.writerow([c,int(mask.sum()),int((mask&a).sum()),int((mask&b).sum()),int((mask&a&~b).sum()),int((mask&~a&b).sum())])
if __name__=='__main__':validation();test()

