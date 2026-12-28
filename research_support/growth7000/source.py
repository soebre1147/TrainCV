"""Build a new, resumable priority queue. Earlier versions are read-only."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, sys, re, json
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"dataset_growth"
sys.path.insert(0,str(OLD))
import collect as c
from collect import OUT,ARCH,read,store,previous,key,label_title,db
BASE=OUT/"TrainCV_Expanded"
TARGET=OUT/"TrainCV_7000"
# Relative priority for each source series. Old validation scores and small classes first.
PRIORITY={"2ЭС6":192,"2ЭС10":160,"ТЭП70БС":165,"ЭП2К":169,"РА2":110,
          "2ТЭ25КМ":100,"2ЭС4К":88,"ЭП1":88,"ЭП1М":83,"ЭП20":76,"ТЭМ18ДМ":71,
          "РА3":34,"РА1":62,"ЭТ2М":27,"ЭТ2":3,"3ЭС5К":16,"2ЭС5К":14,
          "ДТ1":36,"ЭВС1":18}
def regular_train(r):
    return not re.search(r"\b(?:воинск|эшелон|военн|танков|армейск|минобороны|вооруж|бронетех)",r["title"],re.I)

def prepare():
    train=read(BASE/"clean.json")["parts"]["train"]
    _,held,ignore,groups=previous()
    counts=Counter(r["vehicle_key"] for r in train)
    lengths={s:{len(r["vehicle"].split("-")[1]) for r in train if r["source_series"]==s} for s in PRIORITY}
    by_author=Counter((r["vehicle_key"], r["author"].strip().casefold()) for r in train)
    observed={r["photo_id"] for r in read(OLD/"local.json")}
    observed.update(json.loads(l)["photo_id"] for l in (OLD/"downloads.jsonl").read_text(encoding="utf-8").splitlines())
    pool=defaultdict(list)
    candidates=read(OLD/"queue.json")
    with db(ARCH/"archive.sqlite") as conn:
        for meta, in conn.execute("""select metadata from photos where status='pending' and
                        (metadata like '%ДТ1-%' or metadata like '%ЭВС1-%' or metadata like '%РА3-%')"""):
            r=json.loads(meta)
            if r.get("series") not in {"ДТ1","ЭВС1","РА3"} or r.get("selection")!="candidate":continue
            if not (r.get("region_code","").startswith("RU") and r.get("image_url") and r.get("author")): continue
            if re.search(r"салон|кабин|макет|модел[ьи]|тележк|пульт|интерьер|прибор|вагон\s+электро|памятник|фрагмент|табличк|детал[ьи]|рабочее место|пожар|авари|крушени|разрез|схем|вид из|разборк|консервац|рисунок|поврежд",r["title"],re.I): continue
            candidates.append(r)
    for r in candidates:
        pid=r["photo_id"]; s=r['series']
        if s not in PRIORITY or pid in observed or pid in ignore or not regular_train(r):continue
        observed.add(pid)
        u=key(r['vehicle'])
        number=r['vehicle'].split('-',1)[1]
        if u in held or len(number) not in lengths[s] or not number.isdigit() or int(number)==0: continue
        if label_title(r['title'])!=(s,r["vehicle"],"candidate"):continue
        pool[s].append(r)
    # First pass across units, with different authors for the same train.
    for s,items in pool.items():
        rank=[]
        used=Counter(counts)
        authors=Counter(by_author)
        for i,r in enumerate(items):
            u=key(r["vehicle"]); pair=(u,r['author'].strip().casefold())
            cap=15 if s in ("ДТ1","ЭВС1") else (8 if s=="РА3" else 5)
            if used[u]>=cap or authors[pair]>=2:continue
            rank.append((used[u],authors[pair],i,r))
            used[u]+=1;authors[pair]+=1
        pool[s]=[item for *_,item in sorted(rank,reverse=True)]
    print("available", {s:len(p) for s,p in pool.items()},flush=True)
    ready=[]
    n=Counter()
    pool={s:p for s,p in pool.items() if p}
    while pool:
        s=min(pool,key=lambda k:((n[k]+1)/PRIORITY[k],k))
        ready.append(pool[s].pop()); n[s]+=1
        if not pool[s]:del pool[s]
    store(HERE/"queue.json",ready)
    print("first 1550",Counter(r["series"] for r in ready[:1550]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=1550)
    args=p.parse_args()
    with c.process_lock(HERE):
        if not (HERE/"queue.json").exists():prepare()
        c.HERE=HERE
        c.main(args.limit)
