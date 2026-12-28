"""Lock unseen unit and rejection sets before predictions."""
from pathlib import Path
import collections,json,hashlib,random,zipfile,io,requests
root=Path(__file__).resolve().parents[1]
src=root.parent/'outputs'; W=root.parent/'work/final'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    p=root/'data'/name
    b=json.dumps(rows,ensure_ascii=False,indent=2).encode()
    if p.exists():assert b==p.read_bytes()
    else:p.write_bytes(b)
    print(name,len(rows),sha(p),flush=True)
def pick(r):
    return {k:r[k] for k in ('photo_id','series','vehicle','unit','author','group','source_url','image_url','file','path','sha256','distance') if k in r}
def main():
    rows=[json.loads(l) for l in (W/'fresh/downloads.jsonl').read_bytes().splitlines()]
    rows=[r for r in rows if r['status']=='saved'][:200]
    a=[r for part in read(src/'TrainCV_7000/clean.json')['parts'].values() for r in part]
    b=read(src/'TrainCV_Independent500/test500.json')
    assert len(set(r['unit'] for r in rows))==len(rows)==200
    assert min(r['distance'] for r in rows)>8
    for field in ('photo_id','sha256','source_url'):
        assert not {r[field] for r in rows}&{r[field] for r in a+b}
    assert not {r['unit'] for r in rows}&({r['vehicle_key'] for r in a}|{r['unit'] for r in b})
    assert all(sha(W/'fresh'/r['file'])==r['sha256'] for r in rows)
    save('fresh.json',list(map(pick,rows)))
    print(collections.Counter(r['group'] for r in rows))
    p=src/'parovoz_parser/dataset'
    older=[json.loads(l) for l in (p/'manifest.jsonl').read_bytes().splitlines()]
    rng=random.Random(137);rng.shuffle(older)
    out=[]
    for s in ('ТЭ3','ЧМЭ3','ЭР2','Л','П36','ВЛ10','ВЛ22М','ВЛ60К','ЧС2','ЧС7'):
        keys=set()
        for r in older:
            if r['series']==s and r['status']=='saved' and r['selection']=='candidate' and r['vehicle'] not in keys and (p/r['path']).exists():
                keys.add(r['vehicle']);out.append(pick(r))
                if len(keys)==10:break
        assert len(keys)==10,(s,len(keys))
    assert not {r['photo_id'] for r in out}&{r['photo_id'] for r in a+b+rows}
    save('unknown.json',out)
    dst=W/'coco';dst.mkdir(exist_ok=True)
    file=W/'coco128.zip'
    if not file.exists():
        r=requests.get('https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip',timeout=60)
        r.raise_for_status();file.write_bytes(r.content)
    z=zipfile.ZipFile(file)
    ids=[]
    for path in sorted(z.namelist()):
        if not path.endswith('.jpg') or '/images/train2017/' not in path:continue
        tag=path.replace('/images/','/labels/').replace('.jpg','.txt')
        if tag not in z.namelist():continue
        if 6 in {int(l.split()[0]) for l in z.read(tag).splitlines() if l}:continue
        img=dst/Path(path).name
        img.write_bytes(z.read(path))
        ids.append(dict(photo_id=-int(img.stem),sha256=sha(img),file=img.name))
        if len(ids)==100:break
    assert len(ids)==100
    save('coco.json',ids)
if __name__=='__main__':main()
