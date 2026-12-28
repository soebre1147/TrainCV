"""Incrementally inspect each photo before human-visible contact-sheet review."""
from source import HERE, OLD, read, store, Path
import screen,review
import argparse, time, json, shutil
import warnings

for module in [screen,review]:
    module.HERE=HERE
    module.PREVIEW=HERE/"preview"
    module.CHECK=HERE/"checked"
screen.ROI=HERE/"roi"
review.SHEETS=HERE/"sheets"
for d in [screen.PREVIEW,screen.CHECK,screen.ROI,review.SHEETS]:
    d.mkdir(exist_ok=True)
weights="fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"

def logs():
    lines=(HERE/"downloads.jsonl").read_bytes().splitlines(keepends=True)
    return [json.loads(l) for l in lines if l.endswith(b"\n")]

def inputs():
    return [dict(m,origin="download") for m in logs() if m['status']=='saved']

screen.inputs=review.inputs=inputs
BATCH=80

def screen_until(n,watch):
    if not (HERE/weights).exists():shutil.copyfile(OLD/weights,HERE/weights)
    start=time.monotonic()
    last_count=-1
    while True:
        lines=logs()
        completed=len(lines)>=n or not watch
        if len(lines)!=last_count:
            start=time.monotonic()
            last_count=len(lines)
        if time.monotonic()-start>300:
            print("No changes to downloads for 5 minutes. Resume when ready.");break
        items=inputs()
        rec=review.records()
        count=len(items)
        # Work in blocks to avoid loading detector weights for each download.
        todo=[r for r in items if not (screen.CHECK/f"{r['photo_id']}.json").exists()]
        if todo and (completed or len(todo)>=40):
            print("checking",count-len(todo)+1,count,flush=True)
            screen.detect(todo)
        for i in range(1,count+1,BATCH):
            end=min(i+BATCH-1,count)
            if not completed and end-i+1<BATCH:break
            name=f"{i}-{end}"
            if not (review.SHEETS/f"{name}.jpg").exists() and all(rec[j].is_file() for j in range(i,end+1)):
                review.sheet(range(i,end+1),rec,name,cols=10,wide=141,high=90)
                print("sheet",name,flush=True)
        if completed:break
        time.sleep(3)
    print("screened",len(list(screen.CHECK.glob('*.json'))),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--until',type=int,default=1550)
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    screen_until(a.until,a.watch)
