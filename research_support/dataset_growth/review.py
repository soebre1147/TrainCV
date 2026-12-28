import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image,ImageOps,ImageDraw,ImageFont

from screen import HERE,PREVIEW,CHECK,inputs,read,store,original,finish,open_rgb,padded

SHEETS=HERE/"sheets"
SHEETS.mkdir(exist_ok=True)


def records():
    rows=inputs()
    return {i+1:CHECK/f"{row['photo_id']}.json" for i,row in enumerate(rows)}


def sheet(nums,rec,name,cols=10,wide=145,high=96,originals=False):
    rows=math.ceil(len(nums)/cols)
    img=Image.new("RGB",(wide*cols,(high+17)*rows),"#162334")
    draw=ImageDraw.Draw(img)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",12)
    for pos,num in enumerate(nums):
        r=read(rec[num])
        view=open_rgb(original(r) if originals else PREVIEW/f"{r['photo_id']}.jpg")
        dx,dy=(pos%cols)*wide,(pos//cols)*(high+17)
        fitted=ImageOps.contain(view,(wide-2,high))
        img.paste(fitted,(dx+(wide-fitted.width)//2,dy+(high-fitted.height)//2))
        status=" +ROI" if r["output"]["crop"] else ""
        if not r["detections"]:status+=" ?"
        color="#FFD083" if not r["detections"] or (r["origin"]=="recovered" and not r["output"]["crop"]) else "#92EBD8" if r["output"]["crop"] else "white"
        draw.text((dx+4,dy+high),f"{num}  {r['series']}{status}",font=font,fill=color)
    img.save(SHEETS/f"{name}.jpg",quality=92,subsampling=0)


def mark(first,last,excluded,hold=()):
    rec=records()
    decisions=read(HERE/"reviewed.json") if (HERE/"reviewed.json").is_file() else {}
    assert set(excluded)|set(hold)<=set(range(first,last+1))
    for i in range(first,last+1):
        r=read(rec[i])
        decisions[str(i)]=dict(photo_id=r["photo_id"],sha256=r["output"]["sha256"],
                               decision="exclude" if i in excluded else "hold" if i in hold else "keep")
    store(HERE/"reviewed.json",decisions)
    print("reviewed",len(decisions))


if __name__=="__main__":
    first,last=map(int,sys.argv[1:3])
    rec=records()
    for i in range(first,last+1,70):
        nums=range(i,min(i+70,last+1))
        if not all(j in rec and rec[j].is_file() for j in nums):break
        sheet(nums,rec,i)
        print(i,nums[-1])
