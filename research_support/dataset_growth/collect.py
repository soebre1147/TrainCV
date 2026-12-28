"""Extend the project's collection from previously indexed URLs. No DB writes."""
import argparse
import collections
import hashlib
import io
import json
import random
import re
import shutil
import sqlite3
import sys
from pathlib import Path

from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs"
ARCH=OUT/"parovoz_archive/data"
sys.path.insert(0,str(ARCH.parent))
from gallery_core import Network, process_lock, label_title


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def store(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def db(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)


def key(vehicle):
    series,num=vehicle.split("-",1)
    num=re.sub(r"[АБAB]$","",num)
    return series+"-"+"-".join(str(int(x)) if x.isdigit() else x for x in num.split("-"))


def previous():
    base=read(OUT/"TrainCV/training/clean.json")
    parts=read(OUT/"TrainCV/training/grouped.json")["parts"]
    older=read(OUT/"parovoz_modern_classifier/splits.json")["parts"]
    ignore={r["photo_id"] for part in parts.values() for r in part}
    held={key(r["vehicle"]) for source in (parts,older) for part in ("val","test") for r in source[part]}
    hold_review=read(OUT/"parovoz_fresh_classifier/holdout_review.json")
    for k in ("exclude","needs_review"):
        ignore.update(map(int,hold_review.get(k,{})))
    ignore.update(r["photo_id"] for r in read(OUT/"parovoz_assessment_2026-11-12/content_review.json")["decisions"] if r["decision"]!="keep")
    for model in ["parovoz_modern_classifier","parovoz_modern_pilot17"]:
        ignore.update(map(int,read(OUT/model/"content_review.json")["exclude"]))
    with db(OUT/"parovoz_parser/dataset/photos.sqlite") as conn:
        ignore.update(x for x, in conn.execute("select photo_id from quality_review where decision!='keep'"))
    groups={s:g["label"] for g in read(OUT/"TrainCV/models/labels.json")["groups"] for s in g["members"]}
    return base,held,ignore,groups


def queue():
    base,held,ignore,groups=previous()
    pool=collections.defaultdict(list)
    counts=collections.Counter()
    authors=collections.Counter()
    for r in base["parts"]["train"]:
        counts[r["vehicle_key"]]+=1
        authors[r["author"]]+=1
    with db(ARCH/"archive.sqlite") as c:
        for pid,s in c.execute("select photo_id,metadata from photos where status='pending'"):
            m=json.loads(s)
            series=m.get("series")
            if series not in groups or m["selection"]!="candidate" or pid in ignore:
                continue
            if not (m.get("region_code","").startswith("RU") and m.get("image_url") and m.get("author")):
                continue
            unit=key(m["vehicle"])
            if unit in held or not re.fullmatch(r"[1-9]\d{0,3}",unit.split("-",1)[1]):
                continue
            if counts[unit]>=5 or label_title(m["title"])!=(series,m["vehicle"],"candidate"):
                continue
            if re.search(r"салон|кабин|макет|модел[ьи]|тележк|пульт|интерьер|прибор|вагон\s+электро|памятник|фрагмент|табличк|детал[ьи]|рабочее место|пожар|авари|крушени|разрез|схем|вид из|разборк|консервац|рисунок|поврежд",m["title"],re.I):
                continue
            pool[series].append(m)
    # Rotate through underrepresented units before requesting a second view.
    rng=random.Random(42)
    weights={"ЭП2К":5,"ТЭП70БС":4,"2ЭС10":3,"2ЭС6":3,"2ТЭ25КМ":3,"ТЭМ18ДМ":3,"2ЭС4К":3,
             "ЭП1":2,"ЭП1М":2,"РА1":2,"РА2":2,"РА3":2,"ДТ1":2,"ЭП20":2,
             "ЭТ2":2,"ЭТ2М":2,"ЭД2Т":2,"ЭД9Т":2,"ЭВС1":2}
    buckets={}
    for series,records in pool.items():
        by_unit=collections.defaultdict(list)
        rng.shuffle(records)
        for item in records:
            by_unit[key(item["vehicle"])].append(item)
        candidates=[]
        for unit,items in by_unit.items():
            used=set()
            items.sort(key=lambda i:(authors[i["author"]]>12,int(i["photo_id"])<200000))
            for item in items:
                if item["author"] in used:continue
                level=counts[unit]+len(used)
                if level>=5:break
                candidates.append((level,rng.random(),item))
                used.add(item["author"])
        if candidates:
            buckets[series]=[m for level,_,m in sorted(candidates,key=lambda x:x[:2],reverse=True)]
    ready=[]
    freq=collections.Counter()
    while buckets:
        s=min(buckets,key=lambda s:((freq[s]+1)/weights.get(s,1),s))
        freq[s]+=1
        ready.append(buckets[s].pop())
        if not buckets[s]:
            del buckets[s]
    print("Queue",len(ready),collections.Counter(x["series"] for x in ready[:400]),flush=True)
    store(HERE/"queue.json",ready)
    return ready


def main(limit):
    records=read(HERE/"queue.json") if (HERE/"queue.json").exists() else queue()
    cache=HERE/"incoming"
    cache.mkdir(exist_ok=True)
    attempts=HERE/"downloads.jsonl"
    done={int(json.loads(l)["photo_id"]) for l in attempts.read_text(encoding="utf-8").splitlines()} if attempts.exists() else set()
    net=Network(HERE,direct=True,delay=2.5)
    for m in records:
        pid=m["photo_id"]
        if pid in done:continue
        if len(done)>=limit or shutil.disk_usage(HERE).free < 20*1024**3:break
        try:
            raw=net.get(m["image_url"],image=True)
        except FileNotFoundError:
            row=dict(photo_id=pid,status="missing")
        else:
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                w,h=im.size
                fmt=im.format
            if min(w,h)<300 or fmt not in ("JPEG","PNG","WEBP"):
                row=dict(photo_id=pid,status="size_or_format")
            else:
                file=cache/(str(pid)+"."+{"JPEG":"jpg","PNG":"png","WEBP":"webp"}[fmt])
                file.write_bytes(raw)
                row=dict(m,status="saved",path=str(file.relative_to(HERE).as_posix()),width=w,height=h,
                         sha256=hashlib.sha256(raw).hexdigest())
        with attempts.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        done.add(pid)
        if len(done)%25==0 or len(done)==1:
            print(len(done),m["series"],pid,row["status"],flush=True)
    print("Done",len(done),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=400)
    args=parser.parse_args()
    with process_lock(HERE):
        main(args.limit)
