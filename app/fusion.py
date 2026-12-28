"""Domain lexicon. No vehicle numbers, file names or scene metadata in the decision."""
import re
import numpy as np
from pipeline import read,ASSETS
GROUPS=read(ASSETS/'labels.json')['groups']
MEMBERS={m:j for j,g in enumerate(GROUPS) for m in g['members']}
LAT=str.maketrans(dict(zip('ABCEHKMOPTX','АВСЕНКМОРТХ')))
# A letter may resemble a digit. Apply alternatives only at that letter's
# exact position within a known series, never to an arbitrary substring.
ALTS={'Э':'3З','Д':'АD0','П':'NΠ','1':'ІIЇИ','3':'З','9':'Э','Г':'F','В':'8','С':'0','0':'О','Б':'6','5':'S'}
def parse(raw):
    s=re.sub('[^0-9A-ZА-ЯІЇΠ]','',raw.upper().translate(LAT))
    if len(s)<3 or len(s)>13 or s.isdigit():return None
    # Superscript М is frequently lost by CTC on the 2ТЭ25КМ plate.
    # In this closed vocabulary no other group shares the stem.
    if re.fullmatch('[2]Т[Э3З]25К[0-9]{4}',s) and '-' in raw:
        return '2ТЭ25КМ',.14
    guesses=[]
    for tag in MEMBERS:
        if len(s)<len(tag):continue
        suffix=s[len(tag):]
        if suffix and (not suffix.isdigit() or not 2<=len(suffix)<=5):continue
        cost=0
        for want,got in zip(tag,s):
            if want==got:continue
            if got not in ALTS.get(want,''):break
            cost+=.03 if (want=='Э' or want=='1') else .09
        else:
            guesses.append((cost,-len(tag),tag))
    if not guesses:return None
    guesses.sort()
    if len(guesses)>1 and guesses[1][:2]==guesses[0][:2] and MEMBERS[guesses[1][2]]!=MEMBERS[guesses[0][2]]:
        return None
    return guesses[0][2],guesses[0][0]

def extract(result):
    matches=[]
    for item in result['items']:
        for j,(raw,conf) in enumerate(item['readings']):
            candidate=parse(raw)
            if not candidate:continue
            tag,cost=candidate
            score=conf-cost-.12*(1-item['det'])-.08*j
            matches.append(dict(group=MEMBERS[tag],series=tag,raw=raw,score=round(score,4),box=item['box'],net=[5,3][j]))
    if not matches:return None
    matches.sort(key=lambda hit:-hit['score'])
    best=matches[0]
    if any(v['group']!=best['group'] and v['score']>best['score']-.12 for v in matches[1:]):return None
    return best

def update(z,hit,rule):
    ans=np.asarray(z,dtype=float).copy()
    if hit is None or hit['score']<rule['min_score']:return ans
    j=hit['group']
    ans[j]+=rule['bonus']*np.clip(hit['score']+.10,0.,1.)
    return ans

