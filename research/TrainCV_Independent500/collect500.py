"""Holdout for TrainCV Focus. Reads only the existing archive index and training manifests."""
import collections as co, csv, hashlib, io, json, random, re, sys, time
from pathlib import Path
from datetime import datetime, timezone
from PIL import Image,ImageOps
import imagehash
D=Path(__file__).resolve().parent
O=D.parent
P=O.parent
W=P/'work/test500'
W.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(P/'work/growth7000'))
from source import regular_train,read,store,key,previous,c,OLD
from gallery_core import Network, process_lock, label_title
SEED=50027
def utc():return datetime.now(timezone.utc).isoformat()
def lines(p):return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
def append(p,r):
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def sha(b):return hashlib.sha256(b).hexdigest()
labels=read(O/'TrainCV_Focus/assets/labels.json')['groups']
groups={s:g['label'] for g in labels for s in g['members']}
base=[r for part in read(O/'TrainCV_7000/clean.json')['parts'].values() for r in part]
assert len(base)==7000
units={key(r['vehicle']) for r in base}|{r['vehicle_key'] for r in base}
ids={int(r['photo_id']) for r in base}
hashes={r[k] for r in base for k in ('sha256','original_sha256') if r.get(k)}
pixels={r[k] for r in base for k in ('pixel_sha256','original_pixel_sha256') if r.get(k)}
perceptual={int(r[k],16) for r in base for k in ('phash','original_phash') if r.get(k)}
for folder in [OLD,OLD.parent/'growth7000',OLD.parent/'growth7000/commons']:
    ids.update(int(r['photo_id']) for r in lines(folder/'downloads.jsonl'))
def queue():
    _,held,ignore,_=previous()
    deny=units|held
    blocked=ids|ignore
    buckets=co.defaultdict(lambda:co.defaultdict(list))
    for r in read(OLD/'queue.json'):
        s,v=r['series'],r['vehicle']
        u=key(v)
        if s not in groups or u in deny or r['photo_id'] in blocked: continue
        if not regular_train(r) or not re.fullmatch(r'[0-9]{3,4}',v.split('-')[1]):continue
        if label_title(r['title'])!=(s,v,'candidate') or re.search(r'[+]|сцеп|сплот|спарк|макет|модел[ьи]|вид из|кабин|салон|авари|интерьер|экспонат|разборк|памятник|обломк|детал[ьи]|поврежд|пожар|перегонк[ае] вагон',r['title'],re.I): continue
        if not r['region_code'].startswith('RU') or not r.get('author') or not r.get('image_url'):continue
        if len(v.split('-')[1]) not in {len(b['vehicle'].split('-')[1]) for b in base if b['source_series']==s}: continue
        buckets[groups[s]][u].append(r)
    rng=random.Random(SEED)
    bygroup={}
    for g,bucket in sorted(buckets.items()):
        records=[rng.choice(items) for u,items in sorted(bucket.items())]
        rng.shuffle(records)
        bygroup[g]=records
    print({k:len(v) for k,v in bygroup.items()})
    return [dict(a[i],provider='Parovoz',group=g,unit=key(a[i]['vehicle'])) for i in range(max(map(len,bygroup.values()))) for g,a in bygroup.items() if i<len(a)]
def info(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.format!='JPEG' or min(im.size)<300 or max(im.size)>10000:raise ValueError('format/size')
        im=ImageOps.exif_transpose(im).convert("RGB")
        image_sha=sha(str(im.size).encode()+im.tobytes())
        ph=str(imagehash.phash(im))
        mirror=str(imagehash.phash(ImageOps.mirror(im)))
        return dict(width=im.width,height=im.height,pixel_sha256=image_sha,phash=ph,mirror=mirror,sha256=sha(raw))
def distance(r,known):
    return min((a^b).bit_count() for a in map(lambda h:int(h,16),(r['phash'],r['mirror'])) for b in known)
def fetch(limit):
    q=W/'queue.json'
    if not q.exists():store(q,queue())
    cache=W/'incoming';cache.mkdir(exist_ok=True)
    log=W/'downloads.jsonl'
    done=lines(log)
    seen={r['photo_id'] for r in done}
    ok=[r for r in done if r['status']=='saved']
    known=perceptual|{int(r['phash'],16) for r in ok}
    count=len(ok)
    net=Network(W,direct=True,delay=2.0)
    for m in read(q):
        if (W/'limit.txt').exists():limit=int((W/'limit.txt').read_text(encoding='ascii').strip())
        if count>=limit:break
        pid=m['photo_id']
        if pid in seen:continue
        try:
            raw=net.get(m['image_url'],image=True)
            data=info(raw)
            d=distance(data,known)
            if d<=8 or data['pixel_sha256'] in pixels or data['sha256'] in hashes:raise ValueError('duplicate/near')
        except (FileNotFoundError,OSError,ValueError) as e:
            row=dict(photo_id=pid,status='skip',reason=str(e))
        else:
            file=cache/f'{pid}.jpg'
            file.write_bytes(raw)
            row=dict(m,status='saved',file=file.relative_to(W).as_posix(),**data,distance=d)
            count+=1
            known.add(int(row['phash'],16))
        append(log,dict(row,downloaded_utc=utc()))
        if count%10==0 or count<3 or row['status']!='saved':print(utc(),count,pid,row['status'],row.get('reason',''),flush=True)
    print('Saved',count,flush=True)
if __name__=='__main__':
    with process_lock(W):fetch(int(sys.argv[1]))
