"""Additional lockbox for the final model. Run in original project with the cached gallery index."""
from pathlib import Path
import sys,re
P=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(P/'outputs/TrainCV_Independent500'))
import collect500 as c
old=c.W
c.W=P/'work/final/fresh'
c.W.mkdir(exist_ok=True)
rows=c.lines(old/'downloads.jsonl')+c.lines(old/'wikimedia.jsonl')
c.ids.update(r['photo_id'] for r in rows)
for r in rows:
    if r['status']!='saved':continue
    c.units.add(r['unit'])
    c.perceptual.add(int(r['phash'],16))
    c.hashes.add(r['sha256'])
    c.pixels.add(r['pixel_sha256'])
def alias(unit):return unit.replace('ЭД4МК-','ЭД4М-')
if __name__=='__main__':
    with c.process_lock(c.W):
        if not (c.W/'queue.json').is_file():
            known=set(map(alias,c.units)); pool=[]
            for r in c.read(old/'queue.json'):
                if r['photo_id'] in c.ids or alias(r['unit']) in known or re.search('кузов|авари|интерьер|салон|кабин|пожар|поврежд|макет|вагон |вагонов|сплотк',r['title'],re.I):continue
                known.add(alias(r['unit']))
                pool.append(r)
            c.store(c.W/'queue.json',pool)
        c.fetch(205)
