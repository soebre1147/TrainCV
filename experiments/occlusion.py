"""Paired interventions after localization. Coordinates in the 224x224 cab input."""
from measure import *
from segment import network,cv2
from focus_engine import neutral
# Front windows, two lower lights, visible series and/or number. Manually marked on val.
marks={
18:[[[53,30,151,93]],[[56,94,83,111],[138,94,159,112]],[[61,142,88,164],[136,142,167,163]]],
88:[[[22,43,161,94]],[[22,121,50,143],[121,121,151,144]],[[55,116,76,131],[97,116,117,131]]],
118:[[[35,54,170,95]],[[36,140,57,159],[151,140,173,159]],[[80,116,133,132]]],
123:[[[31,6,202,86]],[[29,107,59,132],[167,106,200,132]],[[29,131,65,147],[165,131,196,147]]],
249:[[[46,65,166,100]],[[48,121,77,137],[141,121,167,137]],[[47,141,78,155],[145,140,169,154]]],
302:[[[46,54,152,99]],[[34,144,65,163],[148,145,173,164]],[[84,134,131,148]]],
318:[[[62,37,177,84]],[[40,130,67,153],[145,130,166,151]],[[40,115,74,130],[133,114,166,130]]],
347:[[[52,52,152,113]],[[41,123,72,144],[151,123,172,143]],[[67,115,85,130],[137,114,153,129]]],
407:[[[51,35,162,94]],[[56,90,81,120],[149,90,170,120]],[[94,121,139,135]]],
447:[[[62,60,153,99]],[[53,107,71,134],[132,106,155,134]],[[78,145,127,160]]],
496:[[[56,24,142,67]],[[49,120,76,148],[109,118,141,149]],[[76,132,108,148]]],
509:[[[64,27,168,74]],[[51,100,78,121],[142,100,178,121]],[[48,132,83,150],[133,131,162,149]]],
519:[[[62,48,153,90]],[[47,122,77,140],[127,122,156,140]],[[55,104,75,118],[82,151,119,166]]],
583:[[[71,54,162,91]],[[70,119,95,137],[141,119,168,137]],[[73,104,95,117],[103,146,139,161]]],
612:[[[68,40,155,76]],[[53,116,79,137],[117,114,146,136]],[[79,121,117,137]]],
625:[[[69,45,165,83]],[[62,103,82,130],[159,102,178,130]],[[100,116,147,131]]],
655:[[[63,40,154,80]],[[55,122,83,140],[125,122,151,140]],[[72,109,135,122]]],
680:[[[68,55,159,89]],[[65,131,94,151],[134,132,160,151]],[[99,119,133,132]]]}
def main():
    np.random.seed(137)
    net=network(ASSETS/'experts.onnx',3)
    v=np.load(W/'focus/val_views.npy',mmap_mode='r')
    bg=np.load(W/'focus/train_bg.npy',mmap_mode='r')
    rows=lines(cache/'val.jsonl')
    def score(pics,y):
        x=(pics.astype('f')/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        z=net.run(['logits'],{'photo':np.ascontiguousarray(x.transpose(0,3,1,2))})[0]
        return probability(z.mean(0))[y].item(),float(z.mean(0).argmax()==y),probability(z[1])[y].item(),float(z[1].argmax()==y)
    ids=[int(i) for j in range(24) for i in np.random.choice([k for k,r in enumerate(rows) if r['y']==j],5,replace=False)]
    area={}
    for i,groups in marks.items():
        p=neutral(v[i]);y=rows[i]['y']
        for field,boxes in zip(['reference','windows','lights','text'],[[],*groups]):
            a=p.copy()
            for l,t,r,b in boxes:a[1,t:b,l:r]=[124,116,104]
            area.setdefault(field,[]).append(score(a,y))
    sets={}
    for j,i in enumerate(ids):
        a=v[i];p=neutral(a);y=rows[i]['y']
        gray=cv2.cvtColor(p.reshape(-1,224,3),cv2.COLOR_RGB2GRAY).reshape(2,224,224,1)
        alpha=a[:,:,:,3:]/255
        repl=np.rint(alpha*a[:,:,:,:3]+(1-alpha)*cv2.resize(bg[j],(224,224))).astype('uint8')
        silhouette=np.where(alpha>.5,230,30).astype('uint8').repeat(3,3)
        for tag,x in [('reference',p),('raw_crop',a[:,:,:,:3]),('gray',gray.repeat(3,3)),('texture',repl),('silhouette',silhouette)]:
            sets.setdefault(tag,[]).append(score(x,y))
        if j%30==0:print(j,flush=True)
    def summary(tbl):
        return {k:dict(n=len(v),mean_true=float(np.mean(v,0)[0]),correct=int(np.sum(v,0)[1]),cab_true=float(np.mean(v,0)[2]),cab_correct=int(np.sum(v,0)[3])) for k,v in tbl.items()}
    out=dict(landmarks=summary(area),controls=summary(sets),ids=ids,marks=marks)
    print(out['landmarks'],out['controls'])
    (root/'results/occlusion.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
