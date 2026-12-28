"""Check the frozen splits, every file and new near-duplicate constraints."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import io
import json

from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def inspect(r):
    root=ROOT/"data"
    file=(root/r["path"]).resolve()
    assert file.is_relative_to(root.resolve())
    data=file.read_bytes()
    assert hashlib.sha256(data).hexdigest()==r["sha256"],file
    with Image.open(io.BytesIO(data)) as img:
        img=ImageOps.exif_transpose(img).convert("RGB")
        assert img.size==(r["width"],r["height"]),file
        pixels=hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()
    if "origin" in r:
        assert pixels==r["pixel_sha256"],file
        assert min(img.size)>=300
    return pixels


def check_split(split,report):
    parts=split["parts"]
    variant=split["variant"]
    assert report["fingerprints"][variant]==digest(parts)==split["fingerprint"]
    assert len(set(split["classes"]))==24
    for p in ("train","val","test"):
        data=parts[p]
        assert set(r["series"] for r in data)==set(split["classes"])
        assert len(data)==report["strict5_train" if p=="train" and variant=="strict5" else p]
        old_count=report["previous_strict_train"] if variant=="strict5" else report["previous_train"]
        frozen=data[:old_count] if p=="train" else data
        assert digest(frozen)==report["baseline_parts"][variant][p],f"Changed baseline {p}"
    for field in ("photo_id","sha256","path","vehicle_key","group"):
        prev=set()
        for p in ("train","val","test"):
            found={r[field] for r in parts[p]}
            assert not found.intersection(prev),f"{field} in multiple splits"
            if field in ("photo_id","sha256","path"):
                assert len(found)==len(parts[p]),f"Duplicate {field}"
            prev.update(found)
    before=Counter(r["series"] for r in parts["train"][:3222])
    counts=Counter(r["vehicle_key"] for r in parts["train"])
    for r in parts["train"]:
        cap=5 if variant=="strict5" else 15 if before[r["series"]]<100 else 12
        assert counts[r["vehicle_key"]]<=cap


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    report=read("quality/report.json")
    split=read("clean.json")
    strict=read("strict5.json")
    check_split(split,report)
    check_split(strict,report)
    parts=split["parts"]
    assert strict["classes"]==split["classes"]
    train={r["photo_id"]:r for r in parts["train"]}
    assert all(r==train[r["photo_id"]] for r in strict["parts"]["train"])
    assert strict["parts"]["val"]==parts["val"] and strict["parts"]["test"]==parts["test"]
    old=parts["train"][:report["previous_train"]]+parts["val"]+parts["test"]
    new=parts["train"][report["previous_train"]:]
    rows=old+new
    assert len(rows)==7000 and len(old)==5572 and len(new)==1428
    assert [len(parts[k]) for k in ("train","val","test")]==[5549,711,740]
    assert len({r["vehicle_key"] for r in new}-{r["vehicle_key"] for r in old})==report["new_train_vehicles"]
    assert all(r["source_url"] and r["author"] for r in new)
    assert all(r.get("license_url") and r.get("commons_page_id") for r in new if r["provider"]=="Wikimedia Commons")
    assert len(rows)==report["total"] and len(new)==report["added"]
    assert {r["path"] for r in rows}=={p.relative_to(ROOT/"data").as_posix() for p in (ROOT/"data").rglob("*") if p.is_file()}
    with (ROOT/"manifest.csv").open("r",encoding="utf-8-sig",newline="") as f:
        actual=[(r["split"],int(r["photo_id"]),r["sha256"],r["series"]) for r in csv.DictReader(f)]
    assert actual==[(p,r["photo_id"],r["sha256"],r["series"]) for p in ("train","val","test") for r in parts[p]]
    with (ROOT/"counts.csv").open("r",encoding="utf-8-sig",newline="") as f:
        counts=list(csv.DictReader(f))
    assert len(counts)==24
    for c in counts:
        for p in ("train","val","test"):
            assert int(c[p])==sum(r["series"]==c["series"] for r in parts[p])
        assert int(c["added"])==sum(r["series"]==c["series"] for r in new)
    print("Both manifests and all class counts checked. Verifying RGB data...",flush=True)
    pixels=set()
    with ThreadPoolExecutor(4) as pool:
        for n,(r,px) in enumerate(zip(rows,pool.map(inspect,rows)),1):
            decoded={px,r.get("original_pixel_sha256",px)}
            assert not decoded.intersection(pixels),f"Duplicate pixels: {r['photo_id']}"
            pixels.update(decoded)
            if n%1000==0:print("Checked",n,flush=True)
    known=[int(ph,16) for r in old for ph in {r["phash"],r.get("original_phash",r["phash"])}]
    minimum=65
    for r in new:
        vals={int(r[k],16) for k in ("phash","original_phash")}
        minimum=min(minimum,min((a^b).bit_count() for a in vals for b in known))
        known.extend(vals)
    assert minimum==report["min_phash_distance"] and minimum>8
    print("Verified",len(rows),"photos,",len(new),"additions. Min pHash distance for additions:",minimum)


if __name__=="__main__":
    main()
