"""Import saved HTML into the modern collector's queue without a second downloader."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'parovoz_archive'
sys.path.insert(0, str(ARCHIVE))
from archive import Archive, config, start
from gallery_core import parse_html


def import_pages(paths, cfg):
    allowed = set(cfg.get('allowed_series') or [])
    if not allowed:
        raise ValueError('Modern import requires an explicit allowed_series list')
    files = []
    for value in paths:
        path = Path(value).resolve()
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in {'.html','.htm','.txt'}))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    files = list(dict.fromkeys(files))
    if not files:
        raise ValueError('No saved HTML or text files found')
    rows = []
    for file in files:
        rows.extend(parse_html(file.read_bytes(), source=str(file), only_series=allowed))
    eligible = {m['photo_id']:m for m in rows if m.get('series') in allowed
                and m.get('selection') == 'candidate' and m.get('region_code','').startswith('RU')}
    collector = Archive(cfg)
    added = known = 0
    try:
        # Only insert unseen IDs. Never change a row or URL being downloaded by
        # the existing worker. SQLite serializes this short metadata transaction.
        collector.db.execute('BEGIN IMMEDIATE')
        for pid,m in eligible.items():
            if collector.db.execute('SELECT 1 FROM photos WHERE photo_id=?',(pid,)).fetchone():
                known += 1
            else:
                collector.add_rows([m]); added += 1
        collector.db.commit()
    except BaseException:
        collector.db.rollback()
        raise
    finally:
        collector.db.close()
    return dict(files=len(files), parsed_cards=len(rows), eligible=len(eligible), added_to_queue=added,
                already_known=known, archive=str(cfg['out']))


def main():
    parser=argparse.ArgumentParser(description='Импорт HTML для выбранных современных серий')
    parser.add_argument('--pages',nargs='+',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ARCHIVE/'archive_config.json')
    parser.add_argument('--no-start',action='store_true',help='Только добавить метаданные, не запускать сборщик')
    args=parser.parse_args();cfg=config(args.config)
    result=import_pages(args.pages,cfg)
    if not args.no_start:
        worker=start(cfg,args.config)
        result['running']=worker['running']
        result['already_running']=worker.get('already_running',False)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
