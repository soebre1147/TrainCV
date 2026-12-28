"""Select OCR fusion using validation. Never use review notes or test labels for prediction."""
from evaluate_ocr import *
from fusion import extract, update
import csv
def metrics(z,y):
    pred=(-z).argsort(1)
    cm=np.bincount(y*24+pred[:,0],minlength=576).reshape(24,24)
    f=2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
    return dict(correct=int(cm.trace()),n=len(y),accuracy=float(cm.trace()/len(y)),macro_f1=float(f.mean()),
                top3=float(np.mean((pred[:,:3]==y[:,None]).any(1))))
def delta(rows,y,after,before):
    a=after.argmax(1)==y
    b=before.argmax(1)==y
    _,g=np.unique([r['group'] for r in rows],return_inverse=True)
    n=int(g.max()+1)
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    d=100*(w@np.bincount(g,weights=a.astype(int)-b.astype(int)))/(w@np.bincount(g))
    return dict(fixed=int((a&~b).sum()),lost=int((b&~a).sum()),groups=n,ci95_pp=np.quantile(d,[.025,.975]).tolist())
def scores(part):
    dataset=read(SOURCE/'clean.json')
    rows=dataset['parts'][part]
    c=dataset['classes']
    assert c==read(ASSETS/'ensemble.json')['class_order']
    y=np.array([c.index(r['series']) for r in rows])
    log=load(RES/(part+'_read_v2.jsonl'))
    assert [l['sha'] for l in log]==[r['sha256'] for r in rows]
    original=load(OLD/'results'/(part+'.jsonl'))
    views=load(ROOT.parents[1]/'work/errors85'/(part+'_views.jsonl'))
    assert [l['id'] for l in views]==[l['id'] for l in original]==[r['photo_id'] for r in rows]
    w=read(ASSETS/'ensemble.json')['rules']['weighted']
    A=np.stack([w@np.mean([l['logits'][s] for s in ('384','224')],axis=0) for l in original])
    assert np.allclose(A,np.array([l['z']['A'] for l in views]))
    AMB=np.array([np.mean([l['z'][k] for k in 'AMB'],axis=0) for l in views])
    assert [metrics(z,y)['correct'] for z in [A,AMB]]==([642,655] if part=='val' else [655,662])
    return rows,c,y,A,AMB,log
def apply(z,hits,rule):
    return np.stack([update(v,h,rule) for v,h in zip(z,hits)])
def report(part):
    rows,c,y,A,amb,log=scores(part)
    hits=[extract(r) for r in log]
    path=ASSETS/'rule.json'
    if part=='val':
        choices=[]
        for threshold in [.40,.50,.60,.70,.80,.90]:
            for bonus in [0,2,4,6,8,10,12]:
                rule=dict(min_score=threshold,bonus=bonus)
                z=apply(amb,hits,rule)
                choices.append(dict(rule=rule,**metrics(z,y)))
        best=max(choices,key=lambda v:(v['correct'],v['macro_f1'],v['rule']['min_score'],-v['rule']['bonus']))
        rule=best['rule']
        if (RES/'test_inputs_v2.json').exists():assert read(path)==rule
        write(path,rule)
        write(RES/'val_grid.json',choices)
    else:
        assert part=='test'
        rule=read(path)
        assert read(RES/'test_inputs_v2.json')==dict(signature(),rule=sha(path),fusion=sha(ROOT/'fusion.py'))
    pred=apply(amb,hits,rule)
    base_ocr=apply(A,hits,rule)
    active=[i for i,h in enumerate(hits) if h and h['score']>=rule['min_score']]
    out=dict(part=part,rule=rule,accepted=len(active),correct_group=sum(int(hits[i]['group']==y[i]) for i in active),
        correct_series=sum(hits[i]['series']==rows[i]['source_series'] for i in active),
        median_ocr_ms=round(1000*float(np.median([r['seconds'] for r in log])),2),
        A=metrics(A,y),AMB=metrics(amb,y),A_OCR=metrics(base_ocr,y),AMB_OCR=metrics(pred,y),
        vs_AMB=delta(rows,y,pred,amb),vs_A=delta(rows,y,pred,A))
    print(json.dumps(out,ensure_ascii=False),flush=True)
    write(RES/(part+'.json'),out)
    with (RES/(part+'_predictions.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(['ID','Поезд','Группа','Приложение','AMB','OCR','Серия OCR','Принято','Итог','Топ-2','Топ-3','Изменение к AMB','Кабина','Источник'])
        for i,r in enumerate(rows):
            h=hits[i] or {}
            top=pred[i].argsort()[::-1][:3]
            change=int(top[0]==y[i])-int(amb[i].argmax()==y[i])
            text=h.get('raw','')
            if text[:1] in ('+','-','=','@'):text="'"+text
            writer.writerow([r['photo_id'],r['vehicle'],r['series'],c[A[i].argmax()],c[amb[i].argmax()],text,h.get('series',''),
                int(i in active),*[c[k] for k in top],change,log[i]['cab']['face'],r['source_url']])
    if part=='test':
        with (RES/'classes.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f,delimiter=';')
            writer.writerow(['Группа','Фото','Ошибки A','Ошибки AMB','Ошибки с OCR','Исправлено OCR','Испорчено OCR'])
            for j,name in enumerate(c):
                mask=y==j
                b,a=amb.argmax(1),pred.argmax(1)
                writer.writerow([name,int(mask.sum()),*[int(((v.argmax(1)!=y)&mask).sum()) for v in [A,amb,pred]],
                              int((mask&(a==y)&(b!=y)).sum()),int((mask&(a!=y)&(b==y)).sum())])
if __name__=='__main__':report(sys.argv[1])

