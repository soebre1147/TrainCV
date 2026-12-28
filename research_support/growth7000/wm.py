"""Small supplementary source for weak and scarce classes. Public Wikimedia API only."""
from source import *
import requests,time,html,hashlib,io
from PIL import Image,ImageOps
from urllib.parse import urlparse
W=HERE/"commons"
W.mkdir(exist_ok=True)
ses=requests.Session()
ses.headers.update({"User-Agent":"TrainCV/1.0 (educational train classification dataset; local project) Python-requests"})
cats={
  'EP2DM by fleet number':('ЭП2ДМ','EP2DM',18),
  'ES104':('ЭС104','ES104',12),
  'DT1 (diesel-electric trains)':('ДТ1','DT1',20),
  'RA2 of Russia':('РА2','RA2',25),
  '2ES10':('2ЭС10','2ES10',26),
  '2ES6':('2ЭС6','2ES6',58),
  'EP2K by fleet number':('ЭП2К','EP2K',42),
  'TEP70BS of Russia':('ТЭП70БС','TEP70BS',35),
  'TEP70BS by serial number':('ТЭП70БС','TEP70BS',35)
}
def get(url,params=None):
    time.sleep(6.0)
    r=ses.get(url,params=params,timeout=(10,40))
    if r.status_code in {403,429,401}: raise RuntimeError(f"HTTP {r.status_code}, Retry-After: {r.headers.get('Retry-After')}")
    r.raise_for_status()
    return r
def api(**kw):
    return get("https://commons.wikimedia.org/w/api.php",
          {"action":"query","format":"json",**kw}).json()['query']
def textinfo(info,k):
    t=info.get(k,{}).get("value","")
    return " ".join(html.unescape(re.sub(r"<[^>]*>"," ",t)).split())
def metadata():
    (W/"info").mkdir(exist_ok=True)
    for category,(s,latin,_) in cats.items():
        path=W/(category+'.json')
        if not path.exists():
            items=api(list="categorymembers",cmtitle="Category:"+category,cmlimit=500)['categorymembers']
            store(path,items)
        members=read(path)
        ids=[int(p["pageid"]) for p in members if p["ns"]==6 and p["title"].lower().endswith((".jpg",".jpeg")) and not (W/"info"/f"{p['pageid']}.json").exists()]
        print(category,"metadata",len(ids),flush=True)
        for k in range(0,len(ids),30):
            pages=api(prop="imageinfo",pageids="|".join(map(str,ids[k:k+30])),iiprop="url|size|extmetadata|sha1",
                      iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl|ImageDescription|Attribution|Credit|DateTimeOriginal")["pages"]
            for pageid,obj in pages.items():
                if "imageinfo" in obj:store(W/"info"/f"{pageid}.json",obj)

def plan():
    rows=read(BASE/"clean.json")["parts"]["train"]
    _,held,ignore,groups=previous()
    groups_by=Counter(r["vehicle_key"] for r in rows)
    # Reserve units already prioritized in the other queue.
    groups_by.update(key(r['vehicle']) for r in read(HERE/"queue.json")[:1790])
    options=defaultdict(list)
    accepted=set()
    for category,(s,latin,_) in cats.items():
        if not (W/(category+'.json')).exists():continue
        for p in read(W/(category+'.json')):
            id=p["pageid"]
            file=W/"info"/f"{id}.json"
            if id in accepted or not file.exists():continue
            info=read(file)["imageinfo"][0]; ext=info["extmetadata"]
            title=p["title"][5:]
            desc=textinfo(ext,"ImageDescription")
            full=title+" "+desc
            if re.search(r'кабин[аеуы]|машинн|салон|детал[ьи]|макет|вагон №|экспонат|интерьер|interior|из кабины|driver.s cab|cabin|metal plate|модель поезда|сцепка|тележк|coupled|казахстан|белорус|Литв[аые]|Киргизи|Казакстан|Uzbekistan|Belarus|Кита[йя]|Kazakhstan|Lithuania|Ukraine|Монголия|Mongolia|[+]',full,re.I):continue
            pattern=r"(?<![А-ЯA-Z0-9])(?:"+s+"|"+latin+r")[-‐–— ]([0-9]{2,4})(?![0-9])"
            nums={int(x) for x in re.findall(pattern,full,re.I)}
            if len(nums)!=1 or re.search(r" (?:and|и) \d{3,4}(?:\s|$)",title,re.I):continue
            number=nums.pop()
            if not number or number>=1800 or (s in ["ДТ1","ЭС104"] and number>150):continue
            unit=f"{s}-{number}"
            if unit in held or groups_by[unit]>=(15 if s in {"ДТ1","ЭС104","ЭП2ДМ","2ЭС10"} else 12):continue
            if re.search(r"(?:[А-ЯA-Z0-9]+[А-ЯA-Z]{1,4}\d+[А-ЯA-Z]{0,3})[-‐–—]\d{2,4}",re.sub(pattern," ",full,flags=re.I),re.I):continue
            lic=textinfo(ext,"LicenseShortName")
            url=textinfo(ext,"LicenseUrl")
            artist=textinfo(ext,"Artist")
            if not artist or not lic.startswith(("CC BY","CC0")) or not url:continue
            if min(info["width"],info['height'])<480 or info['size']>16000000:continue
            if urlparse(info["url"]).hostname!="upload.wikimedia.org":continue
            width=4 if s=="ЭП2ДМ" else 3
            options[s].append(dict(photo_id=1_000_000_000+id,commons_page_id=id,title=title,description=desc,
                    vehicle=s+"-"+str(number).zfill(width),series=s,author=artist,
                    attribution=textinfo(ext,"Attribution"),credit=textinfo(ext,"Credit"),license=lic,license_url=url,
                    source_url=info['descriptionurl'],image_url=info["url"],source_sha1=info['sha1'],
                    region_code="RU",provider="Wikimedia Commons"))
            accepted.add(id)
    ready=[]
    for s,bucket in options.items():
        used=Counter()
        for r in sorted(bucket,key=lambda r:(groups_by[key(r["vehicle"])],r["photo_id"])):
            u=key(r['vehicle'])
            if used[u]>=(2 if s in ("ЭП2ДМ","ЭС104","ДТ1") else 1):continue
            used[u]+=1;ready.append(r)
    print("available",Counter(r["series"] for r in ready))
    store(W/"plan.json",ready)

def download():
    ready=read(W/"plan.json")
    file=W/"downloads.jsonl"
    done={json.loads(l)["photo_id"] for l in file.read_text(encoding="utf-8").splitlines()} if file.exists() else set()
    (W/"incoming").mkdir(exist_ok=True)
    count=Counter()
    for r in ready:
        pid=r['photo_id'];s=r['series']
        if count[s]>=next(limit for cat,(label,_,limit) in cats.items() if s==label):continue
        count[s]+=1
        if pid in done:continue
        try:
            raw=get(r["image_url"]).content
            assert hashlib.sha1(raw).hexdigest()==r["source_sha1"]
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                assert im.format=="JPEG"
                w,h=im.size
            path=W/"incoming"/f"{pid}.jpg"
            path.write_bytes(raw)
            row=dict(r,status="saved",path=path.relative_to(HERE).as_posix(),width=w,height=h,sha256=hashlib.sha256(raw).hexdigest())
        except (requests.RequestException,AssertionError,OSError) as exc:
            print("skipping",pid,exc,flush=True)
            row=dict(photo_id=pid,status="unavailable")
        with file.open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
        done.add(pid)
        if len(done)%10==0 or len(done)==1:print("processed",len(done),s,flush=True)
    print("done",len(done))

if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=='metadata':metadata();plan()
    if cmd=='download':download()
