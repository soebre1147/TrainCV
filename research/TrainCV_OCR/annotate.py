"""Make uniform contact sheets for manual cab center and scale annotations."""
import random
from PIL import ImageDraw
from pipeline import *
SOURCE=ROOT.parent/'TrainCV_7000'
RES=ROOT/'results'
def region(box,w,h):
    if not box:return [0,0,w,h]
    x,y,r,b=box
    u,v=(r-x)*.075,(b-y)*.13
    return [max(0,round(x-u)),max(0,round(y-v)),min(w,round(r+u)),min(h,round(b+v))]
if __name__=='__main__':
    data=read(SOURCE/'clean.json')
    rng=random.Random(222)
    detector=session(ASSETS/'detector.onnx')
    for split,n in [('train',240),('val',48)]:
        photos=data['parts'][split]
        sel=rng.sample(photos,n)
        known={}
        if split=='val':
            known={q['id']:q['loc'] for l in (ROOT.parent/'TrainCV_7000_GradCAM/results/val.jsonl').read_text().splitlines() if (q:=json.loads(l))}
        items=[]
        for i,r in enumerate(sel):
            if i%80==0:sheet=Image.new('RGB',(8*172,(10 if n>48 else 6)*116),'#12263a')
            with Image.open(SOURCE/'data'/r['path']) as raw:im=orient(raw)
            loc=known.get(r['photo_id']) or detect(detector,im)
            rect=region(loc['box'],*im.size)
            pic=im.crop(rect).resize((168,100))
            x=(i%8)*172;y=(i%80//8)*116
            sheet.paste(pic,(x,y+15))
            draw=ImageDraw.Draw(sheet)
            draw.text((x+1,y),str(i),fill='white')
            for k in range(1,10):
                a=x+round(k*16.8)
                draw.line((a,y+15,a,y+19),fill='cyan')
                draw.line((a,y+111,a,y+115),fill='cyan')
            items.append(dict(photo_id=r['photo_id'],sha=r['sha256'],rect=rect))
            if i%80==79 or i==len(sel)-1:
                sheet.save(RES/(split+str(i//80)+'.jpg'),quality=92)
                print(split,i,flush=True)
        write(RES/(split+'_cab.json'),items)
