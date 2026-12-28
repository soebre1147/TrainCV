"""Find visually close pairs, including crops; never use predictions for acceptance."""
from batch import *
import numpy as np
from PIL import Image,ImageOps,ImageDraw

APP=HERE/"features"
APP.mkdir(exist_ok=True)
def cache_base():
    import sys
    sys.path.insert(0,str(BASE))
    from prepare import cache_file
    old=read(BASE/"clean.json")
    for p,rows in old['parts'].items():
        yield rows,np.load(cache_file(BASE/"cache",p,rows),mmap_mode="r")

def encode():
    import torch,torchvision
    from PIL import Image
    sys.path.insert(0,str(BASE))
    from prepare import resize
    torch.set_num_threads(4)
    state=torch.load(BASE/"imagenet"/"resnet18-f37072fd.pth",map_location="cpu",weights_only=True)
    net=torchvision.models.resnet18(weights=None)
    net.load_state_dict(state)
    net.fc=torch.nn.Identity()
    net.eval()
    @torch.inference_mode()
    def get(rgb):
        x=torch.tensor(np.asarray(rgb),dtype=torch.float32)/255
        x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
        y=net(x.permute(0,3,1,2))
        return torch.nn.functional.normalize(y).numpy()
    if not (APP/"previous.npy").exists():
        features=[]
        for rows,rgb in cache_base():
            for i in range(0,len(rows),32):
                features.append(get(rgb[i:i+32]))
            print("base",len(rows),flush=True)
        np.save(APP/"previous.npy",np.vstack(features))
    data=read(HERE/'audit.json')
    todo=[r for r in data if r['status']=='added' and not (APP/(r['sha256']+'.npy')).exists()]
    print("new",len(todo),flush=True)
    for i in range(0,len(todo),24):
        batch=todo[i:i+24]
        rgb=[]
        for item in batch:
            pid=item['photo_id']
            r=read(screen.CHECK/f"{pid}.json")
            src=screen.ROI/f"{pid}.jpg" if r['output']['crop'] else screen.original(r)
            with Image.open(src) as im:rgb.append(np.asarray(resize(im)))
        for x,r in zip(get(rgb),batch):
            np.save(APP/(r["sha256"]+".npy"),x)


def nearest():
    before=read(BASE/"clean.json")
    base=[dict(r,split=p) for p,rows in before['parts'].items() for r in rows]
    data=read(HERE/"audit.json")
    rows=[r for r in data if r["status"]=="added"]
    a=np.load(APP/"previous.npy")
    b=np.stack([np.load(APP/(r["sha256"]+".npy")) for r in rows])
    assert len(a)==len(base)
    pool=base+rows
    sims=b@np.vstack([a,b]).T
    output=[]
    for i,r in enumerate(rows):
        limit=len(a)+i
        j=int(np.argmax(sims[i,:limit]))
        q=pool[j]
        output.append(dict(pair=[r['photo_id'],q['photo_id']],index=r['index'],file_hash=r['sha256'],
             similarity=round(float(sims[i,j]),5),other=q.get("index",q["photo_id"]),other_split=q.get("split","new"),
             same_author=r['author']==q['author'],same_unit=key(r['vehicle'])==key(q['vehicle']),
             group=r['series'],other_group=q["series"]))
    output.sort(key=lambda t:-t["similarity"])
    store(HERE/'neighbors.json',output)
    print("similarities",[(v,sum(r["similarity"]>=v for r in output)) for v in [.90,.92,.94,.96,.98]])
    print([(r['index'],r['similarity'],r['other_split']) for r in output[:5]])
    return output

def pairs(rows,name="pairs"):
    before=read(BASE/"clean.json")
    paths={r['photo_id']:BASE/"data"/r["path"] for part in before['parts'].values() for r in part}
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        im=Image.new("RGB",(4*356,121*((len(batch)+3)//4)),"#122134")
        draw=ImageDraw.Draw(im)
        for k,r in enumerate(batch):
            x=k%4*356;y=k//4*121
            for j,pid in enumerate(r["pair"]):
                img=screen.open_rgb(paths.get(pid,screen.PREVIEW/f"{pid}.jpg"))
                im.paste(ImageOps.contain(img,(173,101)),(x+175*j,y))
            draw.text((x+3,y+101),f"{r['index']} | {r['other_split']} {r['other']} | {r['similarity']:.3f}",fill='white')
        im.save(review.SHEETS/f"{name}{start}.jpg",quality=92)
if __name__=="__main__":
    encode()
    cases=nearest()
    pairs([r for r in cases if r['similarity']>=.94 or (r['same_author'] or r['same_unit']) and r['similarity']>=.90])
