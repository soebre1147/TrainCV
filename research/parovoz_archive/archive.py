"""Resumable public gallery archive with an optional explicit series allowlist.

Originals are immutable, content-addressed objects. Existing objects are retained
when the collection policy changes. Caption guesses are not training approval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from PIL import Image

from gallery_core import Network, StopParsing, parse_html, process_lock, safe_url

HERE=Path(__file__).resolve().parent


def now():return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(6):
        try:
            temp.replace(path)
            return True
        except PermissionError:
            # A Windows file preview may briefly hold the old status file open.
            # The SQLite transaction is authoritative; defer this heartbeat.
            if attempt==5:return False
            time.sleep(.1)


def config(path):
    path=Path(path).resolve()
    c=json.loads(path.read_text(encoding='utf-8-sig'))
    c['out']=(path.parent/c['output']).resolve()
    for key in ['budget_gb','reserve_free_gb','delay_seconds','download_batch','page_batch']:
        if not isinstance(c[key],(int,float)) or isinstance(c[key],bool) or c[key]<=0:raise ValueError(f'{key}: expected positive number')
    if 'allowed_series' in c:
        if not isinstance(c['allowed_series'],list) or not c['allowed_series'] or not all(isinstance(s,str) and s for s in c['allowed_series']):
            raise ValueError('allowed_series must be a non-empty list of series names')
        if len(set(c['allowed_series']))!=len(c['allowed_series']):raise ValueError('Duplicate allowed_series entries')
        if not isinstance(c.get('target_per_series',200),int) or c.get('target_per_series',200)<1:
            raise ValueError('target_per_series must be a positive integer')
    if 'active_source_ids' in c and (not c['active_source_ids'] or not all(type(i) is int for i in c['active_source_ids'])):
        raise ValueError('active_source_ids must be a non-empty list of integers')
    if c['reserve_free_gb']<2:raise ValueError('reserve_free_gb must be at least 2')
    c['seed_database']=(path.parent/c['seed_database']).resolve()
    c['seed_images_root']=(path.parent/c['seed_images_root']).resolve()
    for s in c['sources']:
        s['url']=safe_url(s['url'])
        p=urlsplit(s['url']);q=parse_qs(p.query)
        q['HOWMANY']=['192']
        s['url']=urlunsplit((p.scheme,p.netloc,p.path,urlencode(q,doseq=True),''))
    return c


class Archive:
    def __init__(self,c):
        self.c=c;self.out=c['out'];self.out.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.out/'archive.sqlite',timeout=30)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS photos (
            photo_id INTEGER PRIMARY KEY,metadata TEXT NOT NULL,categories TEXT DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'pending',path TEXT DEFAULT '',sha256 TEXT DEFAULT '',
            width INTEGER DEFAULT 0,height INTEGER DEFAULT 0,bytes INTEGER DEFAULT 0,
            attempts INTEGER DEFAULT 0,last_error TEXT DEFAULT '',updated_at TEXT NOT NULL);
          CREATE INDEX IF NOT EXISTS photos_status ON photos(status,photo_id);
          CREATE TABLE IF NOT EXISTS objects (
            sha256 TEXT PRIMARY KEY,path TEXT UNIQUE NOT NULL,bytes INTEGER NOT NULL,width INTEGER,height INTEGER);
          CREATE TABLE IF NOT EXISTS versions (
            photo_id INTEGER,sha256 TEXT,url TEXT,archived_at TEXT,PRIMARY KEY(photo_id,sha256));
          CREATE TABLE IF NOT EXISTS sources (
            source_id INTEGER PRIMARY KEY,name TEXT NOT NULL,start_url TEXT NOT NULL,next_url TEXT,
            pages INTEGER DEFAULT 0,finished INTEGER DEFAULT 0,total_observed INTEGER DEFAULT 0,last_error TEXT DEFAULT '');
          CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT);
        ''')
        with self.db:
            for s in c['sources']:
                self.db.execute('INSERT OR IGNORE INTO sources(source_id,name,start_url,next_url) VALUES(?,?,?,?)',(s['id'],s['name'],s['url'],s['url']))
        self.total_bytes=self.db.execute('SELECT COALESCE(SUM(bytes),0) FROM objects').fetchone()[0]
        invalid=HERE/'known_invalid_images.json'
        self.invalid_hashes=json.loads(invalid.read_text(encoding='utf-8')) if invalid.exists() else {}

    def meta(self,key,value=None):
        if value is not None:
            with self.db:self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(key,json.dumps(value,ensure_ascii=False)))
        r=self.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        return json.loads(r[0]) if r else None

    def check_space(self,extra=0):
        if (self.out/'STOP').exists():raise StopParsing('Остановка запрошена пользователем')
        if self.total_bytes+extra>self.c['budget_gb']*1024**3:raise StopParsing('Достигнут предел объёма архива')
        if shutil.disk_usage(self.out).free-extra<self.c['reserve_free_gb']*1024**3:raise StopParsing('Достигнут резерв свободного места')

    def add_rows(self,rows,category=None):
        for row in rows:
            m=dict(row,label_origin='automatic caption guess',training_approved=False)
            old=self.db.execute('SELECT metadata,categories,status FROM photos WHERE photo_id=?',(row['photo_id'],)).fetchone()
            cats=set(json.loads(old['categories'])) if old else set()
            if category is not None:cats.add(category)
            if old:
                previous=json.loads(old['metadata'])
                for key in ['license_url','copyright','publication_date','taken_date']:
                    m[key]=m.get(key) or previous.get(key,'')
                # Preserve old objects/version history when the site replaces a photo.
                if previous.get('image_url')!=m.get('image_url') and m.get('image_url'):
                    self.db.execute("UPDATE photos SET status='pending',last_error='source_url_changed' WHERE photo_id=?",(row['photo_id'],))
                self.db.execute('UPDATE photos SET metadata=?,categories=?,updated_at=? WHERE photo_id=?',
                                (json.dumps(m,ensure_ascii=False),json.dumps(sorted(cats)),now(),row['photo_id']))
            else:
                self.db.execute('INSERT INTO photos(photo_id,metadata,categories,status,updated_at) VALUES(?,?,?,?,?)',
                                (row['photo_id'],json.dumps(m,ensure_ascii=False),json.dumps(sorted(cats)),'pending' if m.get('image_url') else 'unavailable',now()))

    def store(self,pid,m,raw):
        digest=hashlib.sha256(raw).hexdigest()
        if digest in self.invalid_hashes:
            with self.db:self.db.execute("UPDATE photos SET status='invalid',last_error=?,updated_at=? WHERE photo_id=?",(self.invalid_hashes[digest],now(),pid))
            return 'invalid'
        existing=self.db.execute('SELECT * FROM objects WHERE sha256=?',(digest,)).fetchone()
        duplicate=False
        if existing and (self.out/existing['path']).is_file() and (self.out/existing['path']).stat().st_size==existing['bytes']:
            relative=existing['path'];width=existing['width'];height=existing['height'];duplicate=True
        else:
            self.check_space(len(raw))
            with Image.open(io.BytesIO(raw)) as im:im.verify()
            with Image.open(io.BytesIO(raw)) as im:
                im.load();width,height=im.size;fmt=im.format
            suffix={'JPEG':'.jpg','PNG':'.png','WEBP':'.webp'}.get(fmt)
            if suffix is None:raise ValueError('Unsupported original image format: '+str(fmt))
            relative=f'objects/{digest[:2]}/{digest}{suffix}'
            target=(self.out/relative).resolve()
            if not target.is_relative_to(self.out/'objects'):raise ValueError('Invalid object path')
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.part');temporary.write_bytes(raw);temporary.replace(target)
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO objects VALUES(?,?,?,?,?)',(digest,relative,len(raw),width,height))
            if not existing:self.total_bytes+=len(raw)
        with self.db:
            self.db.execute('UPDATE photos SET status=?,path=?,sha256=?,width=?,height=?,bytes=?,last_error=\'\',updated_at=? WHERE photo_id=?',
                            ('duplicate' if duplicate else 'saved',relative,digest,width,height,len(raw),now(),pid))
            self.db.execute('INSERT OR IGNORE INTO versions VALUES(?,?,?,?)',(pid,digest,m['image_url'],now()))
        return 'duplicate' if duplicate else 'saved'

    def import_previous(self):
        if self.meta('seed_complete') or not self.c['seed_database'].is_file():return
        print('Импорт уже известных записей и оригиналов...',flush=True)
        uri=self.c['seed_database'].as_uri()+'?mode=ro'
        source=sqlite3.connect(uri,uri=True);source.row_factory=sqlite3.Row
        try:
            for i,row in enumerate(source.execute('SELECT * FROM photos ORDER BY photo_id')):
                self.check_space()
                m=json.loads(row['metadata'])
                with self.db:self.add_rows([m])
                current=self.db.execute('SELECT status FROM photos WHERE photo_id=?',(row['photo_id'],)).fetchone()
                if row['status']=='saved' and current['status']=='pending' and row['path']:
                    path=(self.c['seed_images_root']/row['path']).resolve()
                    if path.is_relative_to(self.c['seed_images_root']) and path.is_file():
                        raw=path.read_bytes()
                        if hashlib.sha256(raw).hexdigest()==row['sha256']:
                            try:self.store(row['photo_id'],m,raw)
                            except (OSError,ValueError,Image.DecompressionBombError) as error:
                                with self.db:self.db.execute("UPDATE photos SET last_error=? WHERE photo_id=?",('seed: '+str(error),row['photo_id']))
                if i%250==0:self.update_status('importing_existing')
            self.meta('seed_complete',True)
        finally:source.close()

    def repair_missing(self):
        missing=[]
        for row in self.db.execute('SELECT sha256,path,bytes FROM objects'):
            p=self.out/row['path']
            if not p.is_file() or p.stat().st_size!=row['bytes']:missing.append(row['sha256'])
        with self.db:
            for sha in missing:
                self.db.execute("UPDATE photos SET status='pending',last_error='missing_or_wrong_size' WHERE sha256=?",(sha,))
                self.db.execute('DELETE FROM objects WHERE sha256=?',(sha,))
        self.total_bytes=self.db.execute('SELECT COALESCE(SUM(bytes),0) FROM objects').fetchone()[0]
        return len(missing)

    def fetch_page(self,network):
        active=self.c.get('active_source_ids')
        if active:
            marks=','.join('?' for _ in active)
            row=self.db.execute(f'SELECT * FROM sources WHERE finished=0 AND source_id IN ({marks}) ORDER BY pages,source_id LIMIT 1',active).fetchone()
        else:
            row=self.db.execute('SELECT * FROM sources WHERE finished=0 ORDER BY pages,source_id LIMIT 1').fetchone()
        if row is None:return False
        self.check_space();url=row['next_url']
        try:html=network.get(url)
        except FileNotFoundError:
            with self.db:self.db.execute("UPDATE sources SET finished=1,last_error='HTTP 404' WHERE source_id=?",(row['source_id'],))
            return True
        cards=parse_html(html,source=url)
        soup=BeautifulSoup(html,'html.parser')
        pager=soup.select_one('nav.pager')
        if not pager:
            empty=soup.select_one('main p.empty')
            heading=soup.select_one('main h1')
            if (not cards and empty and empty.get_text(' ',strip=True)=='Ничего не найдено.'
                    and heading and heading.get_text(' ',strip=True)=='Выбранные фотографии'):
                with self.db:
                    self.db.execute('UPDATE sources SET next_url=NULL,pages=pages+1,finished=1,total_observed=0,last_error=\'\' WHERE source_id=?',
                                    (row['source_id'],))
                print(f"Каталог {row['name']}: пустой раздел, переход к следующему",flush=True)
                return True
            raise StopParsing('Не найдена пагинация; позиция сохранена: '+url)
        total=int(pager.get('data-total',0));offset=int(pager.get('data-from',0));size=int(pager.get('data-howmany',48))
        if not cards and total:raise StopParsing('Не найдены карточки; позиция сохранена: '+url)
        next_offset=offset+size
        finished=next_offset>=total
        next_url=None
        if not finished:
            p=urlsplit(url);q=parse_qs(p.query);q['FROM']=[str(next_offset)]
            next_url=safe_url(urlunsplit((p.scheme,p.netloc,p.path,urlencode(q,doseq=True),'')))
        with self.db:
            self.add_rows(cards,row['source_id'])
            self.db.execute('UPDATE sources SET next_url=?,pages=pages+1,finished=?,total_observed=?,last_error=\'\' WHERE source_id=?',
                            (next_url,int(finished),total,row['source_id']))
        print(f"Каталог {row['name']}: {len(cards)} карточек, FROM={offset}, всего {total}",flush=True)
        return True

    def pending_rows(self,limit):
        allowed=self.c.get('allowed_series')
        if not allowed:
            return self.db.execute("SELECT * FROM photos WHERE status='pending' ORDER BY photo_id DESC LIMIT ?",(limit,)).fetchall()
        counts=Counter()
        for row in self.db.execute("SELECT metadata FROM photos WHERE status='saved'"):
            m=json.loads(row['metadata'])
            if m.get('selection')=='candidate' and m.get('region_code','').startswith('RU'):
                counts[m.get('series','')]+=1
        buckets={s:[] for s in allowed}
        for row in self.db.execute("SELECT * FROM photos WHERE status='pending' ORDER BY photo_id DESC"):
            m=json.loads(row['metadata']);s=m.get('series','')
            if s in buckets and m.get('selection')=='candidate' and m.get('region_code','').startswith('RU'):
                buckets[s].append(row)
        result=[];target=self.c.get('target_per_series',200)
        # Balance new downloads by scarcity rather than downloading common classes first.
        while len(result)<limit:
            choices=[s for s in allowed if buckets[s] and counts[s]<target]
            if not choices:break
            s=min(choices,key=lambda s:(counts[s],allowed.index(s)))
            result.append(buckets[s].pop(0));counts[s]+=1
        return result

    def download_batch(self,network,limit):
        rows=self.pending_rows(limit)
        done=0
        for row in rows:
            self.check_space();m=json.loads(row['metadata']);pid=row['photo_id']
            with self.db:self.db.execute('UPDATE photos SET attempts=attempts+1,updated_at=? WHERE photo_id=?',(now(),pid))
            try:
                raw=network.get(m['image_url'],image=True)
                status=self.store(pid,m,raw)
                print(f"Фото {pid}: {status}; {m.get('series') or 'без метки'}; {m.get('author','')}",flush=True)
            except FileNotFoundError:
                with self.db:self.db.execute("UPDATE photos SET status='unavailable',last_error='HTTP 404',updated_at=? WHERE photo_id=?",(now(),pid))
            except (OSError,ValueError,Image.DecompressionBombError) as error:
                with self.db:self.db.execute("UPDATE photos SET status='invalid',last_error=?,updated_at=? WHERE photo_id=?",(str(error),now(),pid))
                print(f'Фото {pid}: непригодный ответ: {error}',flush=True)
            done+=1
            self.update_status('running')
        return done

    def report(self):
        counts=dict(self.db.execute('SELECT status,COUNT(*) FROM photos GROUP BY status'))
        objects=self.db.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM objects').fetchone()
        sources=self.db.execute('SELECT COUNT(*),COALESCE(SUM(finished),0),COALESCE(SUM(pages),0) FROM sources').fetchone()
        return dict(collection_policy=self.c.get('collection_policy','all_public_categories'),
                    allowed_series=self.c.get('allowed_series'),target_per_series=self.c.get('target_per_series'),
                    known_photos=sum(counts.values()),photo_status=counts,archived_photos=counts.get('saved',0)+counts.get('duplicate',0),
                    unique_files=objects[0],original_bytes=objects[1],original_gb=round(objects[1]/1024**3,3),
                    sources_total=sources[0],sources_finished=sources[1],pages_fetched=sources[2],
                    budget_gb=self.c['budget_gb'],reserve_free_gb=self.c['reserve_free_gb'],
                    free_gb=round(shutil.disk_usage(self.out).free/1024**3,2),gallery_total_observed=self.c['gallery_total_observed'])

    def update_status(self,stage,reason=''):
        value=dict(stage=stage,reason=reason,pid=os.getpid(),updated_at=now(),**self.report())
        atomic_json(self.out/'status.json',value)

    def run(self,max_downloads=None,max_pages=None):
        (self.out/'STOP').unlink(missing_ok=True)
        self.update_status('starting')
        downloaded,pages,recoveries=0,0,0
        try:
            self.repair_missing();self.import_previous()
            network=Network(self.out,direct=self.c['direct'],delay=self.c['delay_seconds'])
            network_loaded=time.monotonic()
            while True:
                try:
                    self.check_space();fetched=0
                    if time.monotonic()-network_loaded>self.c.get('robots_refresh_hours',12)*3600:
                        time.sleep(max(0.,self.c['delay_seconds']-(time.monotonic()-network.last)))
                        network.session.close()
                        network=Network(self.out,direct=self.c['direct'],delay=self.c['delay_seconds'])
                        network_loaded=time.monotonic()
                    for _ in range(int(self.c['page_batch'])):
                        if max_pages is not None and pages>=max_pages:break
                        if not self.fetch_page(network):break
                        pages+=1;fetched+=1
                    limit=int(self.c['download_batch'])
                    if max_downloads is not None:limit=min(limit,max_downloads-downloaded)
                    done=self.download_batch(network,max(0,limit))
                    downloaded+=done;recoveries=0
                    self.update_status('running')
                    if max_downloads is not None and downloaded>=max_downloads:
                        self.update_status('stopped','run_download_limit');break
                    if max_pages is not None and pages>=max_pages:
                        self.update_status('stopped','run_page_limit');break
                    if not fetched and not done:
                        self.update_status('catalogue_exhausted','All discovered sources traversed; inspect unavailable/invalid records');break
                except StopParsing as error:
                    # Only recover connection/5xx failures. Access denial, 429 and robots stop immediately.
                    if str(error).startswith('Сеть недоступна') and recoveries<self.c['max_network_recoveries']:
                        recoveries+=1;self.update_status('waiting_network',str(error))
                        for _ in range(int(self.c['network_recovery_seconds'])):
                            if (self.out/'STOP').exists():raise StopParsing('Остановка запрошена пользователем')
                            time.sleep(1)
                        network=Network(self.out,direct=self.c['direct'],delay=self.c['delay_seconds'])
                        network_loaded=time.monotonic()
                        continue
                    raise
        except (StopParsing,KeyboardInterrupt) as error:
            self.update_status('stopped',str(error) or 'keyboard_interrupt')
            print('Архивирование остановлено:',str(error),flush=True)
            return 3
        except BaseException as error:
            self.update_status('error',f'{type(error).__name__}: {error}')
            raise
        return 0

    def export(self):
        fields=['photo_id','status','path','sha256','width','height','bytes','categories','title','author','region','region_code','series_guess','vehicle_guess','selection_guess','source_url','image_url','license_url','copyright','taken_date','publication_date','last_error']
        with (self.out/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for r in self.db.execute('SELECT * FROM photos ORDER BY photo_id'):
                m=json.loads(r['metadata'])
                item={k:r[k] for k in fields if k in r.keys()}
                item.update(title=m.get('title',''),author=m.get('author',''),series_guess=m.get('series',''),vehicle_guess=m.get('vehicle',''),
                            selection_guess=m.get('selection',''),source_url=m.get('source_url',''),image_url=m.get('image_url',''),license_url=m.get('license_url',''))
                item.update({k:m.get(k,'') for k in ['region','region_code','copyright','taken_date','publication_date']})
                writer.writerow(item)

    def verify(self):
        checked=0;bad=[]
        for row in self.db.execute('SELECT * FROM objects'):
            path=self.out/row['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['path'])
            checked+=1
        atomic_json(self.out/'verification.json',dict(checked=checked,bad=bad,verified_at=now()))
        return dict(checked=checked,bad=bad)


def status(c):
    p=c['out']/'status.json'
    result=json.loads(p.read_text(encoding='utf-8')) if p.exists() else dict(stage='not_started')
    try:
        with process_lock(c['out']):result['running']=False
    except StopParsing:result['running']=True
    return result


def start(c,config_path):
    if status(c)['running']:return dict(already_running=True,**status(c))
    logs=c['out']/'logs';logs.mkdir(exist_ok=True)
    name=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    stdout_path=logs/(name+'.log');stderr_path=logs/(name+'.error.log')
    env=dict(os.environ,PYTHONUTF8='1')
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    with stdout_path.open('ab') as out,stderr_path.open('ab') as err:
        child=subprocess.Popen([sys.executable,'-u',str(HERE/'archive.py'),'run','--config',str(Path(config_path).resolve()),'--log-file',str(stdout_path)],
                               cwd=str(HERE),env=env,stdout=out,stderr=err,creationflags=flags)
    atomic_json(c['out']/'process.json',dict(pid=child.pid,stdout=str(stdout_path),stderr=str(stderr_path),started_at=now()))
    for _ in range(40):
        if child.poll() is not None:raise RuntimeError(f'Archive exited with {child.returncode}; see {stderr_path}')
        observed=status(c)
        if observed['running'] and observed.get('stage') not in {'stopped','error'}:break
        time.sleep(.25)
    result=status(c);result.update(launcher_pid=child.pid,log=str(stdout_path))
    atomic_json(c['out']/'process.json',dict(pid=result.get('pid',child.pid),launcher_pid=child.pid,
                stdout=str(stdout_path),stderr=str(stderr_path),started_at=now()))
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description='Архив всей открытой фотогалереи Паровоз ИС')
    p.add_argument('action',choices=['run','start','status','stop','export','verify'])
    p.add_argument('--config',type=Path,default=HERE/'archive_config.json')
    p.add_argument('--max-downloads',type=int);p.add_argument('--max-pages',type=int)
    p.add_argument('--log-file',type=Path,help='Direct worker logging, also with Windows venv launchers')
    a=p.parse_args(argv);c=config(a.config);c['out'].mkdir(parents=True,exist_ok=True)
    if a.log_file:
        a.log_file.parent.mkdir(parents=True,exist_ok=True)
        stream=a.log_file.open('a',encoding='utf-8',buffering=1)
        sys.stdout=stream;sys.stderr=stream
    if a.action=='status':print(json.dumps(status(c),ensure_ascii=False,indent=2));return 0
    if a.action=='stop':(c['out']/'STOP').touch();print('Остановка после текущего запроса запрошена');return 0
    if a.action=='start':print(json.dumps(start(c,a.config),ensure_ascii=False,indent=2));return 0
    with process_lock(c['out']):
        archive=Archive(c)
        try:
            if a.action=='export':archive.export();return 0
            if a.action=='verify':print(json.dumps(archive.verify(),ensure_ascii=False,indent=2));return 0
            return archive.run(a.max_downloads,a.max_pages)
        finally:archive.db.close()


if __name__=='__main__':raise SystemExit(main())
