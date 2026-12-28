"""Screen new source photos and propose padded train crops for content review."""
import argparse
import collections
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image,ImageOps

from collect import HERE,OUT,ARCH,key,previous,store,read,db

CHECK=HERE/"checked"
PREVIEW=HERE/"preview"
ROI=HERE/"roi"
for folder in (CHECK,PREVIEW,ROI):folder.mkdir(exist_ok=True)


def build():
    base,held,ignore,groups=previous()
    decisions=read(OUT/"TrainCV/training/all_decisions.json")
    data=read(OUT/"TrainCV/training/direct.json")["parts"]["train"]
    targets={r["photo_id"] for r in data if decisions[str(r["photo_id"])]["decision"]=="needs_crop"}
    assert len(targets)==206
    with db(ARCH/"archive.sqlite") as c:
        rows=[]
        for pid,m,path,sha,w,h in c.execute("select photo_id,metadata,path,sha256,width,height from photos where status='saved'"):
            item=json.loads(m)
            if item.get("series") not in groups or (pid in ignore and pid not in targets):continue
            if not item.get("region_code","").startswith("RU") or min(w,h)<300:continue
            if item.get("selection")!="candidate" or key(item["vehicle"]) in held:continue
            rows.append(dict(item,path=path,sha256=sha,width=w,height=h,origin="recovered" if pid in targets else "archive"))
    assert targets=={r["photo_id"] for r in rows if r["origin"]=="recovered"}
    rows.sort(key=lambda r:(r["origin"]!="recovered",r["series"],key(r["vehicle"]),r["photo_id"]))
    store(HERE/"local.json",rows)
    print("local",collections.Counter(r["origin"] for r in rows),flush=True)


def inputs():
    if not (HERE/"local.json").exists():build()
    rows=read(HERE/"local.json")
    logs=HERE/"downloads.jsonl"
    if logs.exists():
        for line in logs.read_text(encoding="utf-8").splitlines():
            m=json.loads(line)
            if m["status"]=="saved":
                rows.append(dict(m,origin="download"))
    return rows


def original(row):
    return (HERE if row["origin"]=="download" else ARCH)/row["path"]


def hashes(img):
    return dict(pixel_sha256=hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest(),
                phash=str(imagehash.phash(img)))


def open_rgb(file):
    with Image.open(file) as im:return ImageOps.exif_transpose(im).convert("RGB")


def padded(box,w,h):
    left,top,right,bot=box
    bw=right-left
    bh=bot-top
    width=min(w,max(360,bw*1.35,bh*1.45))
    height=min(h,max(300,bh*1.50,width/1.76))
    width=round(width)
    height=round(height)
    x=max(0,min(w-width,round((left+right-width)/2)))
    y=max(0,min(h-height,round((top+bot-height)/2)))
    return [x,y,x+width,y+height]


def finish(row,img,rect):
    source=original(row)
    if rect:
        x,y,X,Y=rect
        assert 0<=x<X<=img.width and 0<=y<Y<=img.height and min(X-x,Y-y)>=300
        file=ROI/f"{row['photo_id']}.jpg"
        img.crop(rect).save(file,"JPEG",quality=96,subsampling=0)
        img=open_rgb(file)
        result=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**hashes(img))
    else:
        file=source
        result=dict(sha256=row["sha256"],**row["original_hashes"])
    result.update(width=img.width,height=img.height,crop=rect)
    row["output"]=result
    img.thumbnail((200,138),Image.Resampling.LANCZOS)
    img.save(PREVIEW/f"{row['photo_id']}.jpg",quality=92)
    store(CHECK/f"{row['photo_id']}.json",row)


def detect(rows):
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    torch.set_num_threads(5)
    net=fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,min_size=480,max_size=832)
    weights=HERE/"fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith("fb6a3cc7")
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.eval()
    for start in range(0,len(rows),6):
        batch=rows[start:start+6]
        images=[]
        for r in batch:
            path=original(r)
            blob=path.read_bytes()
            assert hashlib.sha256(blob).hexdigest()==r["sha256"]
            with Image.open(io.BytesIO(blob)) as img:
                assert img.size==(r["width"],r["height"])
                img.verify()
            img=open_rgb(path)
            assert min(img.size)>=300
            r["original_hashes"]=hashes(img)
            images.append(img)
        with torch.inference_mode():
            small=[ImageOps.contain(im,(860,860),Image.Resampling.BILINEAR) for im in images]
            preds=net([torch.from_numpy(np.array(im)).permute(2,0,1).float()/255 for im in small])
        for item,im,s,det in zip(batch,images,small,preds):
            w,h=im.size
            boxes=[]
            for idx,score,xy in zip(det["labels"].tolist(),det["scores"].tolist(),det["boxes"].tolist()):
                if idx!=7 or score<.15:continue
                box=[round(t*scale) for t,scale in zip(xy,[w/s.width,h/s.height]*2)]
                boxes.append(dict(score=round(score,4),box=box))
            item["detections"]=boxes[:3]
            rect=None
            if boxes:
                x,y,X,Y=boxes[0]["box"]
                wide=(X-x)/w
                high=(Y-y)/h
                if item["origin"]=="recovered" or (boxes[0]["score"]>.55 and (wide<.39 or high<.23 or wide*high<.115)):
                    candidate=padded(boxes[0]["box"],w,h)
                    a,b,c,d=candidate
                    if (c-a)*(d-b)<w*h*.81:
                        rect=candidate
            finish(item,im,rect)
        if start%60==0 or start+6>=len(rows):
            print("processed",min(start+6,len(rows)),len(rows),flush=True)


if __name__=="__main__":
    todo=[r for r in inputs() if not (CHECK/f"{r['photo_id']}.json").exists()]
    print("queue",len(todo),flush=True)
    if todo:detect(todo)
