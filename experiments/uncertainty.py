"""Cluster bootstrap of the final lockbox. Groups are gallery author strings."""
from pathlib import Path
import numpy as np, json, csv, math
root=Path(__file__).resolve().parents[1]
src=json.loads((root/'data/fresh.json').read_bytes())
with (root/'results/fresh.csv').open(encoding='utf-8-sig') as file:
    rows=list(csv.DictReader(file,delimiter=';'))
totals={}
for r,q in zip(src,rows,strict=True):
    assert q['hash']==r['sha256']
    stat=totals.setdefault(r['author'],np.zeros(3,dtype=int))
    stat += [1,q['prediction']==q['true'],q['focus']==q['true']]
x=np.array(list(totals.values()))
rng=np.random.default_rng(137)
n,p,b=x[rng.integers(len(x),size=(10000,len(x)))].sum(1).T
def interval(a): return np.quantile(a,[.025,.975]).tolist()
fixed=sum(r['focus']!=r['true']==r['prediction'] for r in rows)
lost=sum(r['prediction']!=r['true']==r['focus'] for r in rows)
m=fixed+lost
exact=min(1.,2*sum(math.comb(m,i) for i in range(min(fixed,lost)+1))/2**m)
result=dict(authors=len(x),replicates=10000,seed=137,accuracy=interval(p/n),
            visual=interval(b/n),delta=interval((p-b)/n),mcnemar_exact=exact)
print(result)
(root/'results/uncertainty.json').write_text(json.dumps(result,indent=2))
