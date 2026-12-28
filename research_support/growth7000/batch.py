"""Join two sources without changing indices used by the earlier review."""
from screen7 import *
from source import *
from collections import Counter
import csv,hashlib
import build as legacy
from urllib.parse import urlparse

NEED=1428
WEAKEST={"2ЭС6","ТЭП70БС","ДТ1","РА2","ЭП2ДМ","ЭП2К","2ЭС10"}
W=HERE/"commons"
CO=10000

def commons():
    f=W/"downloads.jsonl"
    if not f.exists():return []
    return [dict(r,origin="download") for r in (json.loads(l) for l in f.read_bytes().splitlines(keepends=True)
                                            if l.endswith(b"\n")) if r["status"]=="saved"]


def allrows():
    rows={i+1:r for i,r in enumerate(inputs())}
    rows.update({CO+i+1:r for i,r in enumerate(commons())})
    return rows

def show_commons():
    todo=[r for r in commons() if not (screen.CHECK/f"{r['photo_id']}.json").exists()]
    if todo:screen.detect(todo)
    rec={i:screen.CHECK/f"{r['photo_id']}.json" for i,r in allrows().items() if i>CO}
    for i in range(CO+1,CO+len(rec)+1,55):
        review.sheet(range(i,min(i+55,CO+len(rec)+1)),rec,"wm"+str(i),8,172,111)

def mark_wm(first,last,excluded):
    review.inputs=lambda: [dict(photo_id=0)]*CO + commons()
    try:review.mark(first,last,excluded)
    finally:review.inputs=inputs

def evaluated(final):
    raw=allrows()
    review_file=read(HERE/'reviewed.json')
    if final: assert set(raw)==set(map(int,review_file)),(len(raw),len(review_file))
    assert len(set(m['photo_id'] for m in raw.values()))==len(raw)
    checks=[]
    for i,m in raw.items():
        d=review_file.get(str(i))
        if not d:continue
        row=read(screen.CHECK/f"{m['photo_id']}.json")
        assert m['photo_id']==d['photo_id']==row['photo_id']
        assert row['sha256']==m['sha256'] and row['output']['sha256']==d['sha256']
        assert all(m[k]==row[k] for k in ('vehicle','series','source_url','author','image_url','title'))
        checks.append((i,row,d['decision']))
    return checks

def decision_table(final=False):
    base=read(BASE/"clean.json")
    strict=read(BASE/"strict5.json")
    start,held,ignore,groups=previous()
    train=base["parts"]["train"]
    initial=start["parts"]["train"]
    frozen=base['parts']['val']+base['parts']['test']
    sg={r['vehicle_key']:r['group'] for r in train}
    reserved={r["group"] for r in frozen}
    old_counts=Counter(r["series"] for r in initial)
    files={}
    technical={r['photo_id']:r for r in read(legacy.TECH)}
    known=set()
    pixels=set()
    phashes=[]
    for r in train+frozen:
        pid=r['photo_id']
        ignore.add(pid)
        known.update({r['sha256'],r.get('original_sha256',r['sha256'])})
        px=r["pixel_sha256"] if "pixel_sha256" in r else technical[pid]["pixel_sha256"]
        pixels.update({px,r.get("original_pixel_sha256",px)})
        phashes.extend((int(ph,16),pid) for ph in sorted({r["phash"],r.get("original_phash",r["phash"])}))
    authors=Counter((r["vehicle_key"],r["author"].strip().casefold()) for r in train)
    numbers=Counter(r["vehicle_key"] for r in train)
    strict_num=Counter(r["vehicle_key"] for r in strict['parts']['train'])
    assert len(train)==4121 and len(frozen)==1451 and len(known)>=5572
    assert all(r["vehicle_key"]==key(r["vehicle"]) for r in train+frozen)
    lengths={s:{len(r['vehicle'].split("-")[1]) for r in initial if r['source_series']==s} for s in groups}
    chosen=[]
    strict_add=[]
    audit=[]
    queue=evaluated(final)
    # Keep scarce Commons sources, then exhaust the lowest seven validation F1
    # classes. Within each group the download order prioritizes unseen units.
    queue.sort(key=lambda t:(t[0]<=CO,groups[t[1]['series']] not in WEAKEST,t[0]))
    for i,r,reviewed in queue:
        pid=r["photo_id"]
        vehicle,series=r['vehicle'],r['series']
        s=groups[series]
        unit=key(vehicle)
        num=vehicle.split("-",1)[1]
        author=r['author'].strip().casefold()
        cap=15 if old_counts[s]<100 else 12
        out=r['output']
        provider=r.get("provider","Parovoz")
        d=dict(index=i,photo_id=pid,provider=provider,source_series=series,series=s,vehicle=vehicle,
               source_url=r["source_url"],author=r["author"],sha256=out["sha256"],
               cropped=bool(out["crop"]),visual=reviewed,status="",similar_id="",distance="",strict5=False)
        audit.append(d)
        if reviewed!="keep":d["status"]="visual_exclusion"
        elif pid in ignore:d["status"]="duplicate_id"
        elif unit in held or sg.get(unit,unit) in reserved:d["status"]="held_out"
        elif not num.isdigit() or not (1<=int(num)<=9999 and len(num) in lengths[series]):d['status']="number_format"
        elif not author or not r["region_code"].startswith("RU"):d["status"]="metadata"
        elif provider=="Parovoz" and (label_title(r['title'])!=(series,vehicle,'candidate') or
                     not r['source_url'].endswith("ID="+str(pid))):d["status"]="caption"
        elif provider=="Wikimedia Commons" and (not r.get('license_url') or
            urlparse(r["source_url"]).hostname!="commons.wikimedia.org" or
            re.search(r" (?:and|и) \d{3,4}(?:\s|$)",r['description'],re.I)):d["status"]="commons_metadata"
        elif min(out['width'],out['height'])<300:d['status']="small"
        elif numbers[unit]>=cap:d["status"]="vehicle_cap"
        elif authors[unit,author]>=2:d['status']="author_cap"
        if d["status"]:continue
        hashes={out['sha256'],r["sha256"]}
        px={out['pixel_sha256'],r["original_hashes"]["pixel_sha256"]}
        if hashes & known or px & pixels:
            d['status']="duplicate"
            continue
        ph=sorted({int(obj["phash"],16) for obj in (out,r['original_hashes'])})
        distance,pair=min(((a^b).bit_count(),j) for a in ph for b,j in phashes)
        d.update(similar_id=pair,distance=distance)
        if distance<=8:
            d['status']="near_duplicate"
            continue
        if len(chosen)>=NEED:
            d['status']="reserve"
            continue
        source=screen.ROI/f"{pid}.jpg" if out["crop"] else screen.original(r)
        path=f"objects/{out['sha256'][:2]}/{out['sha256']}{source.suffix.lower()}"
        row={k:r[k] for k in ("photo_id","vehicle","title","source_url","author","region_code","image_url")}
        row.update({k:out[k] for k in ("width","height","sha256","phash","pixel_sha256")})
        row.update(series=s,source_series=series,vehicle_key=unit,group=sg.get(unit,unit),
                   path=path,content_reviewed=True,content_review_origin="thumbnail_and_caption_7000",
                   provider=provider,origin="download_7000",original_sha256=r["sha256"],
                   original_phash=r["original_hashes"]["phash"],
                   original_pixel_sha256=r["original_hashes"]["pixel_sha256"],crop_xyxy=out["crop"])
        if provider=="Wikimedia Commons":
            row.update({k:r[k] for k in ("commons_page_id","attribution","credit","license","license_url")})
        chosen.append(row)
        files[pid]=source
        d["status"]="added"
        if strict_num[unit]<5:
            strict_add.append(row)
            strict_num[unit]+=1
            d['strict5']=True
        numbers[unit]+=1
        authors[unit,author]+=1
        known.update(hashes)
        pixels.update(px)
        phashes.extend((v,pid) for v in ph)
        ignore.add(pid)
    audit.sort(key=lambda d:d["index"])
    selected={r["vehicle_key"] for r in chosen}
    report=dict(screened=len(audit),accepted=len(chosen),missing=NEED-len(chosen),strict_add=len(strict_add),
           new_units=len(selected-set(sg)),crops=sum(bool(r['crop_xyxy']) for r in chosen),
           statuses=Counter(r["status"] for r in audit),providers=Counter(r['provider'] for r in chosen),
           classes=Counter(r['series'] for r in chosen))
    print(report,flush=True)
    store(HERE/"current.json",report)
    store(HERE/"audit.json",audit)
    if final:assert len(chosen)==NEED
    return base,strict,chosen,strict_add,files,audit,report

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="commons":show_commons()
    else:decision_table()
