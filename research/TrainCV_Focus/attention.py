"""Paired, image-wise CAM audit in original photo coordinates."""
from benchmark import *
from focus_engine import probability
def regions(mask,m):
    fg=mask.astype('f')/255
    x,y,r,b=m['center']
    h,w=fg.shape
    cab=np.zeros_like(fg)
    cab[round(y*h/m['h']):round(b*h/m['h']),round(x*w/m['w']):round(r*w/m['w'])]=1
    return fg,fg*cab
def audit(heat,train,cab):
    a=heat.clip(min=0)
    if a.max()<1e-10:return None
    d=a.sum()
    return dict(train=float((a*train).sum()/d),cab=float((a*cab).sum()/d),
            background=float((a*(1-train)).sum()/d),peak_inside=int(train.flat[a.argmax()]>=.5))
def summary(items):
    return {k:float(np.mean([r[k] for r in items])) for k in items[0]}
def compare():
    rows,_,orig=amb('test')
    data=np.load(CACHE/'predictions.npz')
    scores,old,new,planes=[data[k] for k in ('y','z0','z1','planes')]
    meta_test=verify('test',rows)
    masks=np.load(CACHE/'test_obj.npy')
    records=[]
    path=CACHE/'maps'
    path.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        m=meta_test[i]
        ref=cached(r,orig[i]['loc'])
        y=int(scores[i])
        z0,z1=int(old[i].argmax()),int(new[i].argmax())
        def before(k):return dense(ref,(m['w'],m['h']),k)
        def after(k):return backmap(m,planes[i],k)
        h0,h1=before(y),after(y)
        a0=h0 if z0==y else before(z0)
        a1=h1 if z1==y else after(z1)
        fg,cab=regions(masks[i],m)
        rec=dict(id=r['photo_id'],vehicle=r['vehicle'],target=y,old=z0,new=z1,valid=m['valid'],
               old_score=float(probability(old[i])[z0]),new_score=float(probability(new[i])[z1]),
               area=float(fg.mean()),cab_area=float(cab.mean()),old_gt=audit(h0,fg,cab),new_gt=audit(h1,fg,cab),
               old_top=audit(a0,fg,cab),new_top=audit(a1,fg,cab))
        records.append(rec)
        if z0!=y or z1!=y or i%12==0 or r['photo_id'] in [664907,733209,704649,358133,767941,244740]:
            np.savez(path/(str(r['photo_id'])+'.npz'),old_gt=h0,new_gt=h1,old_top=a0,new_top=a1)
    result={}
    for target in ['gt','top']:
        left='old_'+target;right='new_'+target
        valid=[v for v in records if v['valid'] and v[left] is not None and v[right] is not None]
        result[target]=dict(n=len(valid),old=summary([v[left] for v in valid]),new=summary([v[right] for v in valid]),
            mean_area=float(np.mean([v['area'] for v in valid])),mean_cab_area=float(np.mean([v['cab_area'] for v in valid])),
            more_on_train=sum(v[left]['train']<v[right]['train'] for v in valid))
    result['example']=next(r for r in records if r['id']==767941)
    write(RES/'attention.json',result)
    write(RES/'cams.json',records)
    print(result,flush=True)
    with (RES/'attention.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(['ID','Поезд','Группа','Ранее','Теперь','Маска','Доля площади поезда','Доля на поезде до','Доля на поезде после','На кабине до','На кабине после','На фоне до','На фоне после'])
        for r in records:
            writer.writerow([r['id'],r['vehicle'],CLASSES[r['target']],CLASSES[r['old']],CLASSES[r['new']],int(r['valid']),r['area'],
               *[r[t][k] if r['valid'] and r[t] else '' for k in ['train','cab','background'] for t in ['old_gt','new_gt']]])
if __name__=='__main__':compare()

