"""Supplementary source. Retain the licensing metadata from Commons."""
from collect500 import *
from urllib.parse import urlparse
from wm import get
from wm import api,W as CW,textinfo
names={'RA1':'РА1','RA2':'РА2','RA3':'РА3','EG2Tv':'ЭГ2ТВ','ED2T':'ЭД2Т','ED9T':'ЭД9Т','EP2DM':'ЭП2ДМ','ES104':'ЭС104','2ES10':'2ЭС10','2ES4K':'2ЭС4К'}
opts=co.defaultdict(list)
for path in sorted((W/'wm').glob('*.json')):
    sym=path.stem.split(' ')[0]
    if sym not in names:continue
    s=names[sym]
    for r in read(path):
        title=r['title'][5:]
        if not title.lower().endswith(('.jpg','.jpeg')):continue
        regex=r'(?<![а-яa-z0-9])(?:'+s+'|'+sym+r')[-‐–— ]([0-9]{2,4})(?![0-9])'
        numbers={int(x) for x in re.findall(regex,title,re.I)}
        if len(numbers)!=1:continue
        u=f'{s}-{numbers.pop()}'
        if u in units or u.endswith('-0') or r['pageid']+10**9 in ids:continue
        opts[u].append((r['pageid'],title))

choice={u:opts[u] for u in sorted(opts) if u not in {r['unit'] for r in read(W/'queue.json')} and int(u.split('-')[1])<1000 and not re.search('Украина|Ukraine',opts[u][0][1],re.I)}
meta=W/'wm_info.json'
if not meta.exists():
    pageids=[str(pageid) for v in choice.values() for pageid,title in v]
    result=api(prop="imageinfo",pageids="|".join(pageids),iiprop="url|size|extmetadata|sha1",iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl|ImageDescription|Attribution|Credit|DateTimeOriginal")["pages"]
    store(meta,result)
obj=read(meta)

# Manually checked titles against descriptions. Reject a mixed scene and
# a contradictory RA2/RA3 label. Use a single original per new fleet number.
selected=[66673577,104047333,148605258,201595476,139185183,66634645,66690608,66686490,66691367]
def download():
    _,held,ignore,_=previous()
    log=W/'wikimedia.jsonl'
    done={r['photo_id'] for r in lines(log)}
    preview=W/'wm_preview.json'
    if not preview.exists():
        store(preview,api(prop='imageinfo',pageids='|'.join(map(str,selected)),iiprop='url|size',iiurlwidth=960)['pages'])
    previews=read(preview)
    missing=[str(pid) for pid in selected if str(pid) not in previews]
    if missing:
        previews.update(api(prop='imageinfo',pageids='|'.join(missing),iiprop='url|size',iiurlwidth=960)['pages'])
        store(preview,previews)
    for pid in selected:
        p=pid+10**9
        if p in done or p in ids or p in ignore:continue
        u=next(u for u,items in choice.items() if pid in {x[0] for x in items})
        if u in units or u in held:continue
        s,n=u.split('-')
        v=s+'-'+n.zfill(4 if s.startswith('ЭД') else 3)
        page=obj[str(pid)]
        it=page['imageinfo'][0]
        ext=it["extmetadata"]
        lic=textinfo(ext,'LicenseShortName')
        assert lic.startswith('CC BY') and textinfo(ext,'Artist') and textinfo(ext,'LicenseUrl')
        assert urlparse(it['url']).hostname=='upload.wikimedia.org' and it['url'].startswith('https:')
        thumb=previews[str(pid)]['imageinfo'][0]
        url=thumb.get('thumburl')
        if not url or urlparse(url).hostname not in {'thumb.wikimedia.org','upload.wikimedia.org'} or '/thumb/' not in url:continue
        raw=get(url).content
        data=info(raw)
        assert data['width']==thumb['thumbwidth'] and data['height']==thumb['thumbheight']
        dist=distance(data,perceptual)
        assert dist>8 and data['sha256'] not in hashes and data['pixel_sha256'] not in pixels
        path=W/'incoming'/f'{p}.jpg'
        path.write_bytes(raw)
        row=dict(**data,photo_id=p,commons_page_id=pid,unit=u,series=s,vehicle=v,group=groups[s],
                 provider='Wikimedia Commons',source_url=it['descriptionurl'],image_url=url,
                 author=textinfo(ext,"Artist"),credit=textinfo(ext,"Credit"),attribution=textinfo(ext,"Attribution"),
                 license=lic,license_url=textinfo(ext,"LicenseUrl"),title=page['title'][5:],
                 description=textinfo(ext,"ImageDescription"),file=path.relative_to(W).as_posix(),status='saved',
                 downloaded_utc=utc(),distance=dist)
        append(log,row)
        print(u,p,lic,flush=True)
        time.sleep(8)
if __name__=="__main__":download()
