"""Paired background desaturation with fresh train, mask and cab localization."""
from benchmark import *
from focus_engine import Engine,probability
from pipeline import detect
def test():
    rows,z0,orig=amb('test')
    y=np.array([CLASSES.index(r['series']) for r in rows])
    rng=np.random.default_rng(2027)
    ids=np.concatenate([rng.choice(np.flatnonzero(y==k),3,replace=False) for k in range(24)])
    ref=network(APP/'assets/heat.onnx',4)
    det=network(APP/'assets/detector.onnx',4)
    engine=Engine()
    expected=np.load(CACHE/'predictions.npz')['z1']
    idx=next(i for i,r in enumerate(rows) if r['photo_id']==767941)
    records=[]
    for j,i in enumerate([idx,*ids]):
        row=rows[i]
        rgb=decode(row)[0]
        a=engine.predict(rgb)
        assert np.allclose(expected[i],a['scores'],atol=.0002)
        mask=a['mask']
        if j==0:
            h,w=mask.shape
            assert (w,h)==(1500,895)
            pts=np.int32([(0,0),(425,0),(519,122),(421,220),(390,403),(407,685),(434,846),(221,895),(0,895)])
            foliage=cv2.fillPoly(np.zeros_like(mask),[pts],1)>0
            hue,sat,_=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
            edit=foliage&(hue>=18)&(hue<=88)&(sat>38)&(mask==0)
        else:
            edit=cv2.dilate(mask,np.ones((9,9),'uint8'))==0 if mask.any() else np.zeros_like(mask,dtype=bool)
        alpha=cv2.GaussianBlur(edit.astype('f'),(17,17),4)[:,:,None]
        grey=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[:,:,None].astype('f')
        changed=np.rint(rgb*(1-alpha)+grey*alpha).clip(0,255).astype('uint8')
        pic=Image.fromarray(changed)
        before,_=old_predict(ref,pic,detect(det,pic))
        after=engine.predict(changed)['scores']
        probs=[probability(v) for v in [z0[i],before,expected[i],after]]
        info=dict(id=row['photo_id'],vehicle=row['vehicle'],truth=int(y[i]),fraction=float(edit.mean()),valid=bool(edit.any()),
                  top=[int(v.argmax()) for v in probs],score=[float(v.max()) for v in probs],
                  target=[float(v[y[i]]) for v in probs],
                  shift=[float(abs(probs[u]-probs[u+1]).sum()/2) for u in [0,2]])
        if j==0:
            print('case',info,flush=True)
            write(RES/'foliage.json',info)
        else:
            records.append(info)
        if j%15==0:print(j,flush=True)
    records_valid=[v for v in records if v['valid']]
    mat=np.array([v['top'] for v in records_valid])
    truth=np.array([v['truth'] for v in records_valid])
    stat=dict(n=len(mat),sampled=len(records),correct=(mat==truth[:,None]).sum(0).tolist(),
        changed=(mat[:,::2]!=mat[:,1::2]).sum(0).tolist(),mean_shift=np.mean([v['shift'] for v in records_valid],axis=0).tolist())
    print(stat,flush=True)
    write(RES/'stress.json',dict(summary=stat,cases=records))
if __name__=='__main__':test()

