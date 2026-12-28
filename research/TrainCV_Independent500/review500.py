"""Human inspection contact sheets made BEFORE inference. No model imports."""
from collect500 import *
from PIL import ImageDraw, ImageFont
def saved(filename='downloads.jsonl'):
    return [r for r in lines(W/filename) if r['status']=='saved']
def sheet(rows,start=0,end=50,fname='sheet',ncols=5,width=240,height=155):
    rows=rows[start:end]
    assert rows
    im=Image.new('RGB',(width*ncols,(height+23)*((len(rows)+ncols-1)//ncols)),(31,39,47))
    f=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    draw=ImageDraw.Draw(im)
    for i,r in enumerate(rows):
        with Image.open(W/r['file']) as orig:
            orig.draft("RGB",(width,height))
            thumb=ImageOps.exif_transpose(orig).convert('RGB')
            thumb.thumbnail((width-2,height-1))
        x=i%ncols*width;y=i//ncols*(height+23)
        im.paste(thumb,(x+(width-thumb.width)//2,y+(height-thumb.height)//2))
        draw.text((x+4,y+height+1),f"{start+i+1}  {r['photo_id']}   {r['vehicle']}",font=f,fill='white')
    im.save(W/(fname+'.jpg'),quality=87)
    print(start+1,start+len(rows))
if __name__=='__main__':
    if sys.argv[1]=='zoom':
        requested=set(map(int,sys.argv[2:]))
        sel=[r for r in saved()+saved('wikimedia.jsonl') if r['photo_id'] in requested]
        sheet(sel,0,len(sel),'zoom',2 if len(sel)>1 else 1,630,395)
    else:
        start=int(sys.argv[1]);count=int(sys.argv[2])
        rows=saved() if len(sys.argv)==3 else saved('wikimedia.jsonl')
        sheet(rows,start,start+count,'sheet')
