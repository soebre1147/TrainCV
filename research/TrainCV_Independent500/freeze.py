"""Build an immutable manifest before inference. All exclusions precede prediction."""
from review500 import saved
import shutil
from collect500 import *
from protocol import check,dump,sha as digest
def make(limit):
    check()
    assert not (D/'lock.json').exists()
    rejected=read(D/'exclusions.json')
    oldpixels=set(read(W/'basepixels.json'))|pixels
    assert len(oldpixels)>=7000
    data=D/'images'
    rows=saved('wikimedia.jsonl')+saved()[:limit]
    assert len(saved())>=limit
    assert set(map(int,rejected))<=set(r['photo_id'] for r in rows)
    primary=perceptual.copy()
    new=set()
    blocked=units.copy()
    urls={r['source_url'] for r in base}
    seen_ids=ids.copy()
    seen_hash=hashes.copy()
    accepted=[]
    stats=[]
    for r in rows:
        pid=r['photo_id']
        if str(pid) in rejected:continue
        u=r['unit']
        assert u==key(r['vehicle']) and u not in blocked and r['group']==groups[r['series']]
        assert pid not in seen_ids and r['source_url'] not in urls
        assert r['sha256'] not in seen_hash and r['pixel_sha256'] not in oldpixels
        assert r['author'] and r['source_url'].startswith('https://')
        raw=(W/r['file']).read_bytes()
        assert sha(raw)==r['sha256']
        d1=distance(r,primary)
        d2=distance(r,new) if new else None
        assert d1>8 and (d2 is None or d2>8),(pid,d1,d2)
        stats.append((d1,d2))
        accepted.append(dict(r,number=len(accepted)+1,path='images/'+str(pid)+'.jpg',min_base_phash=d1,min_internal_phash=d2))
        oldpixels.add(r['pixel_sha256']);seen_hash.add(r['sha256']);blocked.add(u)
        urls.add(r['source_url']);seen_ids.add(pid);new.add(int(r['phash'],16))
        if len(accepted)==500:break
    print(len(accepted),co.Counter(r['group'] for r in accepted),flush=True)
    assert len(accepted)==500
    data.mkdir(exist_ok=True)
    for r in accepted:
        f=D/r['path']
        if not f.exists():shutil.copyfile(W/r['file'],f)
        assert digest(f)==r['sha256']
    assert len(list(data.iterdir()))==500
    manifest=D/'test500.json'
    dump(manifest,accepted)
    cols=['number','photo_id','unit','vehicle','series','group','provider','author','source_url','title','license','license_url','attribution','credit','path','width','height','sha256','pixel_sha256','phash','min_base_phash','min_internal_phash','downloaded_utc']
    with (D/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=cols,delimiter=';',extrasaction='ignore')
        out.writeheader()
        for r in accepted:out.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in r.items()})
    lock=dict(utc=utc(),protocol=digest(D/'protocol.json'),manifest=digest(manifest),exclusions=digest(D/'exclusions.json'),
              prior=7000,known_units=len(units),n=len(accepted),distinct_units=len(set(r['unit'] for r in accepted)),
              providers=co.Counter(r['provider'] for r in accepted),series=len(set(r['series'] for r in accepted)),
              groups=co.Counter(r['group'] for r in accepted),phash_to_base=min(a for a,b in stats),phash_within=min(b for a,b in stats if b is not None),
              reviewed_parovoz=limit,reviewed_commons=len(saved('wikimedia.jsonl')),unavailable=[r['photo_id'] for r in lines(W/'downloads.jsonl') if r['status']!='saved'])
    dump(D/'lock.json',lock)
    print(lock)
if __name__=='__main__':make(int(sys.argv[1]))
