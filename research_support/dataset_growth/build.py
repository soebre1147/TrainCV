"""Build deterministic training extensions. Keep the 4673 historical records intact."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

from collect import HERE,OUT,ARCH,previous,key,label_title,read,store
from screen import ROI,original,inputs,CHECK

TARGET=OUT/"TrainCV_Expanded"
BASE=OUT/"TrainCV"
REFERENCE=OUT/"TrainCV_Comparison"
TECH=OUT/"parovoz_dataset_validation_2026-11-13/technical_records.json"
PARTS=("train","val","test")


def digest(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def export(file,rows):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","@","-")) else v
                             for k,v in row.items()})


def collect_checks(partial):
    candidates=inputs()
    reviewed=read(HERE/"reviewed.json")
    assert len({r["photo_id"] for r in candidates})==len(candidates)
    if not partial:assert len(reviewed)==len(candidates)
    rows=[]
    for i,source in enumerate(candidates,1):
        if str(i) not in reviewed:
            assert partial
            continue
        r=read(CHECK/f"{source['photo_id']}.json")
        d=reviewed[str(i)]
        assert (r["photo_id"],r["sha256"])==(source["photo_id"],source["sha256"])
        assert (r["photo_id"],r["output"]["sha256"])==(d["photo_id"],d["sha256"])
        assert r["vehicle"]==source["vehicle"] and r["series"]==source["series"]
        rows.append((i,r,d["decision"]))
    return rows


def select(base,held,ignore,groups,rows):
    base_rows=[r for p in PARTS for r in base["parts"][p]]
    train=base["parts"]["train"]
    allowed={s:{len(r["vehicle"].split("-")[1]) for r in train if r["source_series"]==s} for s in groups}
    old_ids={r["photo_id"] for r in base_rows}
    technical={r["photo_id"]:r for r in read(TECH)}
    known={r["vehicle_key"]:r["group"] for r in train}
    reserved={r["group"] for p in ("val","test") for r in base["parts"][p]}
    counts=Counter(r["vehicle_key"] for r in train)
    old_sizes=Counter(r["series"] for r in train)
    authors=Counter((r["vehicle_key"], r["author"].strip().casefold()) for r in train)
    regions=Counter((r["vehicle_key"],r["region_code"]) for r in train)
    orig_sha={r["sha256"] for r in base_rows}
    pixels={technical[r["photo_id"]]["pixel_sha256"] for r in base_rows}
    phashes=[(int(r["phash"],16),r["photo_id"]) for r in base_rows]
    assert len(pixels)==len(orig_sha)==len(base_rows)==4673
    assert all(r["phash"]==technical[r["photo_id"]]["phash"] for r in base_rows)
    added=[]
    strict=[]
    files={}
    decisions={}
    pool=defaultdict(list)
    for i,r,judgement in rows:
        pid=r["photo_id"]
        vehicle,series=r["vehicle"],r["series"]
        u=key(vehicle)
        num=vehicle.split("-",1)[1]
        decision=decisions[pid]=dict(index=i,photo_id=pid,source_series=series,vehicle=vehicle,
                        origin=r["origin"],source_url=r["source_url"],author=r["author"],
                        output_sha256=r["output"]["sha256"],crop=bool(r["output"]["crop"]),
                        review=judgement,result="",similar_id="",distance="",strict5=False)
        if judgement!="keep":
            decision["result"]="visual_exclusion"
        elif r["origin"]=="recovered" and not r["output"]["crop"]:
            decision["result"]="no_suitable_crop"
        elif pid in old_ids or pid in ignore and r["origin"]!="recovered":
            decision["result"]="already_seen_or_rejected"
        elif not num.isdigit() or not (1<=int(num)<=9999) or len(num) not in allowed[series]:
            decision["result"]="ambiguous_vehicle_number"
        elif u in held or known.get(u,u) in reserved:
            decision["result"]="held_out_vehicle"
        elif (label_title(r["title"])!=(series,vehicle,"candidate") or not r["region_code"].startswith("RU")
              or not r.get("author") or not r["source_url"].endswith("ID="+str(pid))):
            decision["result"]="invalid_metadata"
        elif min(r["output"]["width"],r["output"]["height"])<300:
            decision["result"]="too_small"
        else:
            pool[u].append(r)

    # Cycle through vehicles and prefer different authors, regions and clear views.
    while pool:
        for u in sorted(pool,key=lambda k:(counts[k],k)):
            def priority(r):
                author=r["author"].strip().casefold()
                return (authors[u,author],regions[u,r["region_code"]],r["origin"]=="recovered",
                        not r["detections"],-min(r["output"]["width"],r["output"]["height"]),r["photo_id"])
            r=min(pool[u],key=priority)
            pool[u].remove(r)
            if not pool[u]:del pool[u]
            pid=r["photo_id"]
            s=groups[r["series"]]
            cap=15 if old_sizes[s]<100 else 12
            out=r["output"]
            decision=decisions[pid]
            author=r["author"].strip().casefold()
            if counts[u]>=cap:
                decision["result"]="vehicle_cap"
                continue
            # Two additional, individually compared views of the scarce EP2DM:
            # neither duplicates the previous winter shots from the same authors.
            if authors[u,author]>=2 and pid not in {720560,740287}:
                decision["result"]="author_vehicle_cap"
                continue
            hashes={r["sha256"],out["sha256"]}
            px={r["original_hashes"]["pixel_sha256"],out["pixel_sha256"]}
            if hashes & orig_sha or px & pixels:
                decision["result"]="duplicate"
                continue
            ph=sorted({int(d["phash"],16) for d in (r["original_hashes"],out)})
            distance,other=min(((a^b).bit_count(),other_pid) for a in ph for b,other_pid in phashes)
            decision.update(similar_id=other,distance=distance)
            if distance<=8:
                decision["result"]="phash_too_close"
                continue
            src=ROI/f"{pid}.jpg" if out["crop"] else original(r)
            path=f"objects/{out['sha256'][:2]}/{out['sha256']}{src.suffix.lower()}"
            row={k:r[k] for k in ("photo_id","vehicle","title","source_url","author","region_code","image_url")}
            row.update({k:out[k] for k in ("width","height","sha256","phash","pixel_sha256")})
            row.update(series=s,source_series=r["series"],vehicle_key=u,group=known.get(u,u),
                       path=path,content_reviewed=True,content_review_origin="thumbnail_and_caption_v2",
                       origin=r["origin"],original_sha256=r["sha256"],original_phash=r["original_hashes"]["phash"],
                       original_pixel_sha256=r["original_hashes"]["pixel_sha256"],crop_xyxy=out["crop"])
            files[pid]=src
            decision["result"]="added"
            added.append(row)
            if counts[u]<5:
                strict.append(row)
                decision["strict5"]=True
            counts[u]+=1
            authors[u,author]+=1
            regions[u,r["region_code"]]+=1
            orig_sha.update(hashes)
            pixels.update(px)
            phashes.extend((x,pid) for x in ph)
    assert all(d["result"] for d in decisions.values())
    return added,strict,files,list(decisions.values())


def make_split(base,added,variant):
    parts={**base["parts"],"train":base["parts"]["train"]+added}
    return dict(classes=base["classes"],seed=base["seed"],data_root="data",variant=variant,
                base_fingerprint=digest(base["parts"]),fingerprint=digest(parts),parts=parts)


def stats(base,added,strict,review):
    train=base["parts"]["train"]
    def units(rows):
        return {r["vehicle_key"] for r in rows}
    counts=[]
    for s in base["classes"]:
        old,va,te=([r for r in base["parts"][p] if r["series"]==s] for p in PARTS)
        new=[r for r in added if r["series"]==s]
        a=Counter(r["origin"] for r in new)
        counts.append(dict(series=s,previous_train=len(old),download=a["download"],archive=a["archive"],
                           recovered=a["recovered"],added=len(new),new_vehicles=len(units(new)-units(old)),
                           train=len(new)+len(old),val=len(va),test=len(te),total=len(old+va+te+new),
                           strict5_train=len(old)+sum(r["series"]==s for r in strict)))
    total=sum(len(v) for v in base["parts"].values())
    report=dict(reviewed=len(review),previous_total=total,previous_train=len(train),added=len(added),
          train=len(train)+len(added),val=len(base["parts"]["val"]),test=len(base["parts"]["test"]),
          total=total+len(added),strict5_total=total+len(strict),strict5_train=len(train)+len(strict),
          old_train_vehicles=len(units(train)),new_train_vehicles=len(units(added)-units(train)),
          train_vehicles=len(units(train+added)),added_by_source=Counter(r["origin"] for r in added),
          candidates=Counter(r["origin"] for r in review),results=Counter(r["result"] for r in review),
          crops=sum(bool(r["crop_xyxy"]) for r in added),classes_with_growth=sum(c["added"]>0 for c in counts),
          min_phash_distance=min(d["distance"] for d in review if d["result"]=="added"),
          baseline_parts={p:digest(base["parts"][p]) for p in PARTS},
          source_series=len({r["source_series"] for r in train+added}))
    return counts,report


def copy_data(parts,files):
    def copy(r):
        src=files.get(r["photo_id"],ARCH/r["path"])
        dst=TARGET/"data"/r["path"]
        if not dst.exists():
            blob=src.read_bytes()
            assert hashlib.sha256(blob).hexdigest()==r["sha256"]
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(blob)
        return dst.stat().st_size
    with ThreadPoolExecutor(4) as pool:
        return sum(pool.map(copy,[r for rows in parts.values() for r in rows]))


def main(partial=False):
    base,held,ignore,groups=previous()
    assert base["parts"]==read(REFERENCE/"clean.json")["parts"]
    rows=collect_checks(partial)
    added,strict,files,review=select(base,held,ignore,groups,rows)
    counts,report=stats(base,added,strict,review)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("Added by class",[(c['series'],c['added']) for c in counts])
    if partial:
        store(HERE/"preliminary.json",review)
        return
    split=make_split(base,added,"expanded")
    capped=make_split(base,strict,"strict5")
    report["image_bytes"]=copy_data(split["parts"],files)
    report["fingerprints"]={s["variant"]:s["fingerprint"] for s in [split,capped]}
    store(TARGET/"clean.json",split)
    store(TARGET/"strict5.json",capped)
    export(TARGET/"counts.csv",counts)
    export(TARGET/"quality"/"review.csv",review)
    store(TARGET/"quality"/"report.json",report)
    strict_ids={r["photo_id"] for r in strict}
    fields="photo_id series source_series vehicle vehicle_key path width height sha256 phash author region_code source_url title".split()
    manifest=[]
    for part in PARTS:
        for r in split["parts"][part]:
            manifest.append(dict(split=part,origin=r.get("origin","baseline"),
                                strict5="origin" not in r or r["photo_id"] in strict_ids,
                                **{k:r[k] for k in fields},crop_xyxy=r.get("crop_xyxy") or "",
                                original_sha256=r.get("original_sha256",r["sha256"])))
    export(TARGET/"manifest.csv",manifest)
    print("wrote",TARGET,report["image_bytes"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)
