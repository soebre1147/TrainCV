"""Only validation selects the operating point. Evaluation requires an existing lock."""
from measure import *
from transformer import heads
import itertools,csv
from datetime import datetime,timezone
out=root/'results'
def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(part):
    rows=lines(cache/(part+'.jsonl'))
    assert [r['sha'] for r in rows]==[x[1] for x in source(part)]
    if part in ('val','test','extra'):
        dz=heads(dict(np.load(ASSETS/'dino_heads.npz')),np.load(cache/(part+'_dino.npy')))
        assert len(rows)==len(dz)
        for r,v in zip(rows,dz):r['dino']=v.tolist()
    return rows
def stats(z,y):
    idx=np.argsort(-z,axis=1)
    mat=np.bincount(y*24+idx[:,0],minlength=576).reshape(24,24)
    f=2*mat.diagonal()/np.maximum(mat.sum(0)+mat.sum(1),1)
    hits=(y==idx[:,0])
    ex=np.exp(z-z.max(axis=1,keepdims=True))
    nll=float(np.log(ex.sum(1)).mean()-(z[np.arange(len(y)),y]-z.max(axis=1)).mean())
    return dict(n=len(y),correct=int(hits.sum()),top3=int((idx[:,:3]==y[:,None]).any(axis=1).sum()),f1=float(f[mat.sum(1)>0].mean()),nll=nll)
def candidates():
    for k,j in [(0,0),(.5,0),(.5,1),(1,0),(1,1)]:
        for tile in ([0,.6] if k!=1 else [0]):
            for bonus,gate in [(0,False),(8,True),(8,False)]:
                yield dict(dinoweight=k,hierarchy=j,tile=tile,bonus=bonus,disagree_only=gate,min_score=.60,cutoff=.60)
def grid(rows):
    y=np.array([r['y'] for r in rows])
    return [dict(rule=rule,**stats(np.stack([scores(r,rule) for r in rows]),y)) for rule in candidates()]
def files():
    return {p.name:digest(p) for p in sorted(ASSETS.iterdir()) if p.is_file()}
def select():
    assert not (out/'lock.json').exists()
    table=grid(load('val'))
    save(out/'val_grid.json',table)
    best=max(table,key=lambda d:(d['correct'],d['f1'],-d['nll']))
    save(ASSETS/'rule.json',best['rule'])
    print('SELECTED',best)
    save(out/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),winning=best,assets=files(),
        split={k:digest(root/'data'/(k+'.json')) for k in ('fresh','unknown','coco')},
        code={f.name:digest(f) for f in (root/'app').glob('*.py')},
        criterion='maximize validation top1, then macro F1, then minimize NLL. Use all photos for top1.'))
def assess(part):
    lock=read(out/'lock.json')
    assert lock['assets']==files()
    for f,h in lock['code'].items():assert digest(root/'app'/f)==h
    rows=load(part)
    if part in lock['split']:assert lock['split'][part]==digest(root/'data'/(part+'.json'))
    else:save(out/(part+'_grid.json'),grid(rows))
    rule=lock['winning']['rule']
    z=np.stack([scores(r,rule) for r in rows]);y=np.array([r['y'] for r in rows])
    pred=z.argmax(1);names=['accept','review','unknown','no_detection']
    flags=np.array([status(r,rule) for r in rows])
    seen=bool(y.min()>=0)
    baseline=np.stack([np.asarray(r['z']).mean(0) for r in rows])
    both=np.asarray([not disagreement(r) for r in rows])
    def sub(mask):
        return dict(n=int(mask.sum()),correct=int(((pred==y)&mask).sum()) if seen else None)
    if seen:
        s=stats(z,y)
        s['baseline']=stats(baseline,y)
        s['agreement_focus']=dict(n=int(both.sum()),correct=int((both&(baseline.argmax(1)==y)).sum()))
        s['fixed']=int(((baseline.argmax(1)!=y)&(pred==y)).sum())
        s['lost']=int(((baseline.argmax(1)==y)&(pred!=y)).sum())
        s['small']=sub(np.array([r['area']<.05 for r in rows]))
        cm=np.bincount(y*24+pred,minlength=576).reshape(24,24)
        with (out/(part+'_confusion.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f,delimiter=';');w.writerow(['class']+CLASSES)
            for name,v in zip(CLASSES,cm):w.writerow([name]+list(v))
    else:s=dict(n=len(y))
    s['decisions']={k:sub(flags==k) for k in names}
    s['tiles']=sum(bool(r['tile']) for r in rows)
    s['ocr']=sum(bool(r['hit']) and r['hit']['score']>=rule['min_score'] and (not rule['disagree_only'] or disagreement(r)) for r in rows)
    s['median_ms']=float(np.median([r['ms'] for r in rows]))
    save(out/(part+'.json'),s)
    with (out/(part+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f,delimiter=';')
        wr.writerow(['id','true','prediction','score','status','body','cab','focus','top2','top3','area','tile','ocr_group','ocr_score','hash'])
        for i,r in enumerate(rows):
            top=np.argsort(-z[i]);hit=r.get('hit')
            wr.writerow([r['id'],CLASSES[y[i]] if seen else 'OOD',CLASSES[pred[i]],round(float(probability(z[i]).max()),7),flags[i],
                      *[CLASSES[j] for j in np.asarray(r['z']).argmax(1)],CLASSES[baseline[i].argmax()],CLASSES[top[1]],CLASSES[top[2]],r['area'],int(bool(r.get('tile'))),CLASSES[hit['group']] if hit else '',hit['score'] if hit else '',r['sha']])
    print(part,s,flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:
        if part=='select':select()
        else:assess(part)
