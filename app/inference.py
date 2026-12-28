"""One source of truth for the CLI, desktop user interface and evaluation."""
import numpy as np
from PIL import Image
from focus_engine import Engine, ASSETS, CLASSES, read, probability, open_rgb
from text_reader import Reader
from fusion import extract, update
from transformer import DINO

def summarize(res):
    m=res['meta']
    return dict(area=m['area'],valid=m['valid'],score=m['score'],box=m['box'],
                z=res['logits'].tolist(),center=m['center'])

def tiling(engine,rgb,base):
    # Four overlapping tiles. Do not rank tiles by class or the ground truth.
    h,w=rgb.shape[:2]
    if min(h,w)<64 or base['area']>=.05:return None
    a,b=round(.64*w),round(.64*h)
    best=None
    for y in [0,h-b]:
        for x in [0,w-a]:
            tile=rgb[y:y+b,x:x+a]
            r=engine.predict(tile)
            m=r['meta']
            if not m['valid'] or not m['box']:continue
            u,v,t,d=m['box']
            center=1-abs((2*x+u+t)/w-1)*.25-abs((2*y+v+d)/h-1)*.25
            rank=m['score']*np.sqrt(m['area'])*center
            if best is None or rank>best[0]:best=(rank,r,[x,y,x+a,y+b])
    if not best:return None
    rank,r,xy=best
    if r['meta']['score']<.35 or r['meta']['area']<base['area']*1.35:return None
    return dict(**summarize(r),rect=xy)

def scores(row,rule):
    z=np.array(row['z'],dtype=np.float64).mean(0)
    if row.get('tile') and rule['tile']:
        z=(1-rule['tile'])*z+rule['tile']*np.array(row['tile']['z']).mean(0)
    if rule.get('dinoweight'):
        z=(1-rule['dinoweight'])*z+rule['dinoweight']*np.asarray(row['dino'])[rule['hierarchy']]
    if rule['bonus'] and (not rule['disagree_only'] or disagreement(row)):
        z=update(z,row.get('hit'),rule)
    return z

def disagreement(row):
    return len(set(np.asarray(row['z']).argmax(1)))>1

def status(row,rule):
    z=scores(row,rule)
    p=probability(z)
    trusted=bool(row.get('hit') and rule['bonus'] and row['hit']['score']>=rule['min_score'] and row['hit']['group']==p.argmax() and (not rule['disagree_only'] or disagreement(row)))
    if not row['valid'] and not (row.get('tile') and rule['tile']) and not trusted:return 'no_detection'
    if float(p.max())<rule['cutoff'] and not trusted:return 'unknown'
    if disagreement(row) and not trusted:return 'review'
    return 'accept'

class Final:
    def __init__(self):
        self.engine=Engine()
        self.reader=None
        self.encoder=None
    def measure(self,rgb,rule=None):
        base=self.engine.predict(rgb)
        row=summarize(base)
        if rule is not None and rule.get('dinoweight'):
            if self.encoder is None:self.encoder=DINO()
            row['dino']=self.encoder(base['pics'][1]).tolist()
        row['tile']=tiling(self.engine,rgb,row) if rule is None or rule['tile'] else None
        row['hit']=None
        if rule is None or (rule['bonus'] and (not rule['disagree_only'] or disagreement(row))):
            if self.reader is None:self.reader=Reader()
            row['hit']=extract(self.reader(Image.fromarray(rgb),{'box':row['box']}))
        return row,base
    def predict(self,rgb,rule):
        row,base=self.measure(rgb,rule)
        p=probability(scores(row,rule))
        return row,base,p,status(row,rule)
