"""Replay all decisions from score vectors, without images or network access."""
from compare import *
from collections import Counter
import math
evidence = out/'evidence'
def verify():
    lock=read(out/'lock.json')
    assert files()==lock['assets']
    for name,value in lock['code'].items():assert digest(root/'app'/name)==value
    for name,value in lock['split'].items():assert digest(root/'data'/(name+'.json'))==value
    split=read(root/'research/TrainCV_7000/clean.json')
    assert CLASSES==split['classes']
    groups=split['parts']
    more=read(root/'research/TrainCV_Independent500/test500.json')
    latest=read(root/'data/fresh.json')
    groups.update(extra=more,fresh=latest,unknown=read(root/'data/unknown.json'),coco=read(root/'data/coco.json'))
    for field in ['sha256','photo_id','unit','group_key']:
        prev=set()
        for part,rows in groups.items():
            name=field
            if name=='unit' and part in ['train','val','test']:name='vehicle_key'
            if name=='group_key':
                if part not in ['train','val','test']:continue
                name='group'
            if name not in rows[0]:continue
            block={x[name] for x in rows}
            if name in ['photo_id','sha256']:assert len(block)==len(rows)
            assert not block&prev,(field,part,block&prev)
            prev.update(block)
    assert len(set(r['unit'] for r in latest))==len(latest)==200
    rule=lock['winning']['rule']
    for part in ('val','test','extra','fresh','unknown','coco'):
        rows=lines(evidence/(part+'.jsonl'))
        with (out/(part+'.csv')).open(encoding='utf-8-sig') as file:
            table=list(csv.DictReader(file,delimiter=';'))
        s=read(out/(part+'.json'))
        assert s['n']==len(rows)==len(groups[part])==len(table)
        for r,q,ref in zip(rows,table,groups[part]):
            assert r['sha']==q['hash']==ref['sha256']
            assert str(r['id'])==q['id']==str(ref['photo_id'])
            ground=ref['series'] if part in ('val','test') else ref.get('group','OOD')
            assert ground==q['true']==(CLASSES[r['y']] if r['y']>=0 else 'OOD')
            z=scores(r,rule)
            assert status(r,rule)==q['status']
            assert abs(float(q['score'])-float(probability(z).max()))<1e-6
            assert [CLASSES[j] for j in np.argsort(-z)[:3]]==[q['prediction'],q['top2'],q['top3']]
            assert CLASSES[np.array(r['z']).mean(0).argmax()]==q['focus']
        counts=Counter(r['status'] for r in table)
        assert all(counts[k]==v['n'] for k,v in s['decisions'].items())
        if part in ('val','test','extra'):
            dz=heads(dict(np.load(ASSETS/'dino_heads.npz')),np.load(evidence/(part+'_dino.npy')))
            for r,v in zip(rows,dz):r['dino']=v.tolist()
            g=grid(rows)
            expected=read(out/(part+'_grid.json'))
            assert len(g)==len(expected)==24
            for a,b in zip(g,expected):
                assert a['rule']==b['rule']
                assert all(abs(a[k]-b[k])<1e-5 for k in ('correct','top3','f1','nll'))
            if part=='val':assert max(g,key=lambda d:(d['correct'],d['f1'],-d['nll']))['rule']==rule
        if 'correct' not in s:
            print(part,counts)
            continue
        y=np.array([r['y'] for r in rows])
        z=np.stack([scores(r,rule) for r in rows])
        a=stats(z,y)
        assert all(abs(a[k]-s[k])<1e-6 for k in a)
        for k,v in s['decisions'].items():
            assert v['correct']==sum(r['prediction']==r['true'] and r['status']==k for r in table)
        n=a['n'];p=a['correct']/n;u=1.96
        ci=[(p+u*u/(2*n)+sign*u*math.sqrt(p*(1-p)/n+u*u/(4*n*n)))/(1+u*u/n) for sign in (-1,1)]
        print(f"{part}: {a['correct']}/{n}, F1={a['f1']:.5f}, Wilson {ci[0]:.4f} to {ci[1]:.4f}")
    print('OK')
if __name__=='__main__':verify()
